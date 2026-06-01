import asyncio
import contextlib
import logging
import signal
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from queue import Queue
from typing import Any

import orjson
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm.auto import tqdm
from transformers import AutoTokenizer
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm.entrypoints.openai.engine.protocol import ToolCall
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser

from sqlslm import models
from sqlslm.logging import redirect_logging_to_tqdm_async
from sqlslm.methods.config import Config, Runtime
from sqlslm.methods.db_schema import get_basic_schema_info, get_detailed_schema_info
from sqlslm.methods.prompts import format_system_prompt, format_user_prompt
from sqlslm.methods.state import CustomState
from sqlslm.methods.tools import LLMInputError, SimpleTool, Toolkit

logger = logging.getLogger(__name__)

dataset_schema = pa.schema(
    [
        pa.field("question_id", pa.string()),
        pa.field("total_agent_turns", pa.int32()),
        pa.field(
            "messages",
            pa.list_(
                pa.struct(
                    [
                        pa.field("role", pa.string()),
                        pa.field("content", pa.string()),
                        pa.field("tool_call_id", pa.string(), nullable=True),
                        pa.field(
                            "tool_calls",
                            pa.list_(
                                pa.struct(
                                    [
                                        pa.field("id", pa.string()),
                                        pa.field("name", pa.string()),
                                        pa.field("arguments", pa.string()),
                                    ]
                                )
                            ),
                            nullable=True,
                        ),
                    ]
                )
            ),
        ),
        pa.field("error", pa.string(), nullable=True),
    ]
)


class ToolDispatcher:
    def __init__(self, toolkit: Toolkit):
        self._toolkit = toolkit
        self._tools = {tool.name: tool for tool in toolkit.get_simple_tools()}

    def _dispatch_prepare(self, tool_call: ToolCall) -> tuple[SimpleTool, dict[str, Any]]:
        tool = self._tools.get(tool_call.function.name)
        if tool is None:
            raise LLMInputError(f"{tool_call.function.name} is not a valid tool.")

        kwargs = orjson.loads(tool_call.function.arguments)

        return tool, kwargs

    def dispatch(self, tool_call: ToolCall, state: CustomState) -> str:
        try:
            tool, kwargs = self._dispatch_prepare(tool_call)
            tool_runtime = Runtime(state=state, tool_call_id=tool_call.id)
            return tool.run(runtime=tool_runtime, **kwargs)
        except LLMInputError as e:
            return str(f"Error: {e}. Please fix your mistakes.")
        except Exception as e:
            return str(f"Error: Failed to execute tool {tool_call.function.name} with error: {e}")

    async def dispatch_async(self, tool_call: ToolCall, state: CustomState) -> str:
        try:
            tool, kwargs = self._dispatch_prepare(tool_call)
            tool_runtime = Runtime(state=state, tool_call_id=tool_call.id)
            return await tool.run_async(runtime=tool_runtime, **kwargs)
        except LLMInputError as e:
            return str(f"Error: {e}. Please fix your mistakes.")
        except Exception as e:
            return str(f"Error: Failed to execute tool {tool_call.function.name} with error: {e}")


def parquet_writer_worker(write_queue: Queue[list[dict[str, Any]] | None], output_dir: Path, schema: pa.Schema):
    output_dir.mkdir(parents=True, exist_ok=True)
    chunk_idx = 0

    while True:
        batch_results = write_queue.get()
        if batch_results is None:
            write_queue.task_done()
            break

        if batch_results:
            for row in batch_results:
                for msg in row.get("messages", []):
                    if msg.get("tool_calls"):
                        for tool in msg["tool_calls"]:
                            tool["arguments"] = orjson.dumps(tool["arguments"]).decode("utf-8")

            table = pa.Table.from_pylist(batch_results, schema=schema)
            file_path = output_dir / f"chunk_{chunk_idx:04d}.parquet"
            pq.write_table(table, file_path)
            logger.info(f"Saved {len(batch_results)} training instances to {file_path}")
            chunk_idx += 1

        write_queue.task_done()


# as per https://huggingface.co/Qwen/Qwen3.5-9B

QWEN3_5_THINKING_GENERAL_PARAMS = SamplingParams(
    temperature=1.0,
    top_p=0.95,
    top_k=20,
    min_p=0.0,
    presence_penalty=1.5,
    repetition_penalty=1.0,
    max_tokens=8192,
)

QWEN3_5_THINKING_CODING_PARAMS = SamplingParams(
    temperature=0.6,
    top_p=0.95,
    top_k=20,
    min_p=0.0,
    presence_penalty=0.0,
    repetition_penalty=1.0,
    max_tokens=8192,
)

QWEN3_5_NON_THINKING_GENERAL_PARAMS = SamplingParams(
    temperature=0.7,
    top_p=0.8,
    top_k=20,
    min_p=0.0,
    presence_penalty=1.5,
    repetition_penalty=1.0,
    max_tokens=8192,
)

QWEN3_5_NON_THINKING_REASONING_PARAMS = SamplingParams(
    temperature=1.0,
    top_p=0.95,
    top_k=20,
    min_p=0.0,
    presence_penalty=1.5,
    repetition_penalty=1.0,
    max_tokens=8192,
)


CHAT_TEMPLATE_KWARGS_NO_THINKING = {
    "enable_thinking": False,
}


@dataclass(kw_only=True)
class VLLMConfig:
    engine_args: AsyncEngineArgs
    sampling_params: SamplingParams = QWEN3_5_NON_THINKING_REASONING_PARAMS
    chat_template_kwargs: dict[str, Any] = field(default_factory=lambda: CHAT_TEMPLATE_KWARGS_NO_THINKING)
    max_generation_time: float | None = 300.0
    max_concurrent_entries: int
    chunk_size: int
    output_dir: Path


@redirect_logging_to_tqdm_async
async def run_batch_inference(config: Config, vllm_config: VLLMConfig):
    dataset = config.data
    if isinstance(dataset, str):
        dataset = Path(dataset)
    if isinstance(dataset, Path):
        dataset = [
            models.ExampleEntry.model_validate_json(line, strict=False) for line in dataset.read_text().splitlines()
        ]

    semaphore = asyncio.Semaphore(vllm_config.max_concurrent_entries)

    save_queue = Queue()
    writer_thread = threading.Thread(
        target=parquet_writer_worker, args=(save_queue, vllm_config.output_dir, dataset_schema)
    )
    writer_thread.start()

    loop = asyncio.get_running_loop()
    main_task = asyncio.current_task()

    def _cancel_main_task():
        logger.warning("Interrupt signal received. Initiating graceful shutdown...")
        if main_task:
            main_task.cancel()

    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, _cancel_main_task)

    engine = AsyncLLMEngine.from_engine_args(vllm_config.engine_args)
    sampling_params = vllm_config.sampling_params
    tokenizer = AutoTokenizer.from_pretrained(vllm_config.engine_args.model, trust_remote_code=True)
    chunk_size = vllm_config.chunk_size

    current_chunk = []
    pbar = tqdm(total=len(dataset), desc="Agent Trajectories", unit="req")

    async def bounded_process(entry: models.SupportsInference):
        async with semaphore:
            try:
                result = await process_entry(
                    example=entry,
                    config=config,
                    engine=engine,
                    sampling_params=sampling_params,
                    tokenizer=tokenizer,
                    chat_template_kwargs=vllm_config.chat_template_kwargs,
                    max_generation_time=vllm_config.max_generation_time,
                )
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"Catastrophic failure on entry {getattr(entry, 'question_id', 'unknown')}", exc_info=True)
                raise RuntimeError(f"Processing failed for entry {getattr(entry, 'question_id', 'unknown')}") from e

            current_chunk.append(result)
            pbar.update(1)

            if len(current_chunk) >= chunk_size:
                chunk_to_flush = list(current_chunk)
                current_chunk.clear()
                save_queue.put_nowait(chunk_to_flush)

    tasks = [asyncio.create_task(bounded_process(entry)) for entry in dataset]
    try:
        await asyncio.gather(*tasks)

    except asyncio.CancelledError:
        logger.warning("Batch inference cancelled. Cleaning up tasks...")
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    except Exception as main_e:
        logger.error(f"Aborting batch inference due to failure: {main_e}")
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    finally:
        logger.info("Commencing graceful shutdown of writer thread...")

        try:
            engine.shutdown()
        except Exception as shutdown_e:
            logger.error(f"Error during engine shutdown: {shutdown_e}")

        if current_chunk:
            save_queue.put_nowait(list(current_chunk))

        save_queue.put_nowait(None)
        pbar.close()

        await asyncio.to_thread(save_queue.join)
        writer_thread.join()

        logger.info("Writer thread closed safely.")


async def process_entry(
    *,
    config: Config,
    engine: AsyncLLMEngine,
    sampling_params: SamplingParams,
    tokenizer: TokenizerLike,
    chat_template_kwargs: dict[str, Any],
    example: models.SupportsInference,
    max_generation_time: float | None,
):
    state = CustomState(
        db_env=config.db_env,
        search_env=config.search_env,
        example=example,
        messages=[],
    )
    tool_parser = Qwen3CoderToolParser(
        tokenizer=tokenizer, tools=[tool.to_vllm() for tool in config.tools.get_simple_tools()]
    )
    chat_template_kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": False,
        **chat_template_kwargs,
    }
    tool_dispatcher = ToolDispatcher(config.tools)
    question_id = str(example.question_id)
    agent_turns = 0
    error_msg = None

    messages: list[dict[str, Any]] = state["messages"] + [
        {
            "role": "system",
            "content": format_system_prompt(enable_tools=bool(config.tools.get_tools())),
        },
        {
            "role": "user",
            "content": format_user_prompt(
                dialect="SQLite",
                schema=(
                    get_basic_schema_info(config.db_env.get_db_info(example.db_id))
                    if config.schema_detail == "basic"
                    else get_detailed_schema_info(config.db_env.get_db_info(example.db_id))
                ),
                question=example.question,
                evidence=example.evidence,
            ),
        },
    ]

    while agent_turns < config.max_turns:
        prompt_str = tokenizer.apply_chat_template(
            messages,  # pyright: ignore[reportArgumentType]
            tools=[tool.schema for tool in config.tools.get_simple_tools()],
            **chat_template_kwargs,
        )

        request_id = f"{question_id}_t{agent_turns}_{uuid.uuid4().hex[:4]}"

        try:
            final_output = None
            async with asyncio.timeout(max_generation_time):
                async for request_output in engine.generate(prompt_str, sampling_params, request_id):
                    final_output = request_output

            assert final_output is not None, "Error: No output generated by the model."
        except TimeoutError:
            error_msg = f"Generation timed out on turn {agent_turns}. Engine likely deadlocked."
            messages.append({"role": "assistant", "content": f"System Error: {error_msg}"})
            break
        except asyncio.CancelledError:
            await engine.abort(request_id)
            raise
        except Exception as e:
            error_msg = f"Generation failed on turn {agent_turns}: {str(e)}"
            messages.append({"role": "assistant", "content": f"System Error: {error_msg}"})
            break

        agent_turns += 1
        completion_text = final_output.outputs[0].text

        extracted_tools = tool_parser.extract_tool_calls(
            completion_text,
            None,  # pyright: ignore[reportArgumentType]
        )
        completion_content = extracted_tools.content or ""

        has_valid_tools = hasattr(extracted_tools, "tool_calls") and len(extracted_tools.tool_calls) > 0

        parsed_tool_dicts = (
            [
                {"id": t.id, "name": t.function.name, "arguments": orjson.loads(t.function.arguments)}
                for t in extracted_tools.tool_calls
            ]
            if has_valid_tools
            else []
        )

        messages.append({"role": "assistant", "content": completion_content, "tool_calls": parsed_tool_dicts})

        if not has_valid_tools:
            break

        tasks = [tool_dispatcher.dispatch_async(call, state) for call in extracted_tools.tool_calls]
        tool_results = await asyncio.gather(*tasks)

        for original_call, result_str in zip(extracted_tools.tool_calls, tool_results):
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": original_call.id,
                    "name": original_call.function.name,
                    "content": result_str,
                }
            )
    else:
        messages.append({"role": "assistant", "content": "Error: Max turns reached"})

    return {
        "question_id": question_id,
        "total_agent_turns": agent_turns,
        "messages": messages,
        "error": error_msg,
    }


_TEST_LOCAL_CPU_ARGS = AsyncEngineArgs(
    gpu_memory_utilization=0.15,
    max_model_len=4096,
    trust_remote_code=True,
    kv_cache_dtype="fp8",
    tensor_parallel_size=1,
)

A100_CUDA_ARGS = AsyncEngineArgs(
    model="qwen/Qwen3.5-9B",
    trust_remote_code=True,
    max_model_len=8192,
    tensor_parallel_size=1,
    gpu_memory_utilization=0.95,
    kv_cache_dtype="fp8",
    max_num_seqs=256,
    max_num_batched_tokens=32768,
    language_model_only=True,
    enable_chunked_prefill=True,
    enable_prefix_caching=True,
)
