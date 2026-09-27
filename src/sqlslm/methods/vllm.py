import asyncio
import contextlib
import hashlib
import logging
import signal
import threading
import uuid
from collections.abc import Collection
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Queue
from typing import TYPE_CHECKING, Any, TypedDict

import orjson
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator
from tqdm.auto import tqdm
from transformers import AutoTokenizer
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm.entrypoints.openai.engine.protocol import ToolCall
from vllm.lora.request import LoRARequest
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser
from vllm.v1.engine.exceptions import EngineDeadError

from sqlslm import models
from sqlslm.logging import redirect_logging_to_tqdm_async
from sqlslm.methods.config import Config, ConfigArgs, Runtime
from sqlslm.methods.db_schema import get_basic_schema_info, get_detailed_schema_info
from sqlslm.methods.prompts import SYSTEM_PROMPT, format_user_prompt
from sqlslm.methods.state import CustomState
from sqlslm.methods.tools import AgentToolkit, LLMInputError, SimpleTool

if TYPE_CHECKING:
    from vllm import AsyncEngineArgs as AsyncEngineArgsT
else:
    AsyncEngineArgsT = Any | None

logger = logging.getLogger(__name__)


def derive_request_sampling_seed(
    base_seed: int,
    *,
    question_id: str,
    candidate_id: int,
    agent_turn: int,
) -> int:
    """Derive a stable per-request seed without reusing one RNG stream each turn."""
    digest = hashlib.sha256()
    for value in (base_seed, question_id, candidate_id, agent_turn):
        digest.update(str(value).encode("utf-8"))
        digest.update(b"\0")
    return int.from_bytes(digest.digest()[:4], byteorder="big", signed=False)


def sampling_params_for_request(
    sampling_params: SamplingParams,
    *,
    question_id: str,
    candidate_id: int,
    agent_turn: int,
) -> SamplingParams:
    """Clone seeded parameters and specialize the seed for one agent turn."""
    if sampling_params.seed is None:
        return sampling_params

    request_sampling_params = sampling_params.clone()
    request_sampling_params.seed = derive_request_sampling_seed(
        sampling_params.seed,
        question_id=question_id,
        candidate_id=candidate_id,
        agent_turn=agent_turn,
    )
    return request_sampling_params


dataset_schema = pa.schema(
    [
        pa.field("question_id", pa.string()),
        pa.field("candidate_id", pa.int32()),
        pa.field("total_agent_turns", pa.int32()),
        pa.field(
            "messages",
            pa.list_(
                pa.struct(
                    [
                        pa.field("role", pa.string()),
                        pa.field("content", pa.string()),
                        pa.field("name", pa.string(), nullable=True),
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
    def __init__(self, toolkit: AgentToolkit):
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


@dataclass
class Progress:
    completed: int = 0
    total: int = 0
    failed_trajectories: int = 0


def parquet_writer_worker(
    write_queue: Queue[list[dict[str, Any]] | None],
    output_dir: Path,
    schema: pa.Schema,
    progress: Progress,
    chunk_idx: int = 0,
):
    output_dir.mkdir(parents=True, exist_ok=True)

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
            progress.completed += len(batch_results)
            logger.info("Saved %d evaluation trajectories to %s", len(batch_results), file_path)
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


class InferenceArgs(BaseModel):
    model: str
    engine_args: AsyncEngineArgsT = Field(default=None, exclude=True)  # pyright: ignore[reportAssignmentType]
    sampling_params: SamplingParams = QWEN3_5_NON_THINKING_REASONING_PARAMS
    chat_template_kwargs: dict[str, Any] = Field(default_factory=lambda: CHAT_TEMPLATE_KWARGS_NO_THINKING.copy())
    max_generation_time: float | None = 300.0
    max_concurrent_entries: int
    system_prompt: str = SYSTEM_PROMPT
    lora_path: Path | None = None
    lora_name: str = "sft-adapter"
    lora_int_id: int = 1


class FullExperimentConfig(BaseModel):
    output_dir: Path = Field(exclude=True)
    config_args: ConfigArgs
    inference_args: InferenceArgs
    writer_chunk_size: int
    dataset_name: str
    candidate_start: int = Field(default=0, ge=0)
    num_candidates: int = Field(default=1, ge=1)
    resume_existing: bool = False
    status: str = "pending"
    progress: Progress = Field(default_factory=Progress)

    @model_validator(mode="before")
    @classmethod
    def inject_context_vars(cls, data: Any, info: ValidationInfo) -> Any:
        if isinstance(data, dict) and info.context and "output_dir" in info.context:
            data["output_dir"] = str(info.context["output_dir"])
        return data

    def with_dataset(self, dataset: Collection[models.SupportsInference]) -> "FullExperimentConfigWithDataset":
        return FullExperimentConfigWithDataset(
            output_dir=self.output_dir,
            writer_chunk_size=self.writer_chunk_size,
            config_args=self.config_args,
            inference_args=self.inference_args,
            dataset_name=self.dataset_name,
            candidate_start=self.candidate_start,
            num_candidates=self.num_candidates,
            resume_existing=self.resume_existing,
            status=self.status,
            progress=self.progress,
            dataset=dataset,
        )

    def save(self):
        save_path = self.output_dir / "config.json"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        save_path.write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path) -> "FullExperimentConfig":
        return cls.model_validate_json(path.read_text(), context={"output_dir": path.parent})


class FullExperimentConfigWithDataset(FullExperimentConfig):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    dataset: Collection[models.SupportsInference] = Field(exclude=True)


@redirect_logging_to_tqdm_async
async def run_batch_inference(experiment_config: FullExperimentConfigWithDataset):
    config = Config.from_args(experiment_config.config_args)
    vllm_config = experiment_config.inference_args
    dataset = experiment_config.dataset
    progress = experiment_config.progress
    expected_pairs = {
        (str(entry.question_id), candidate_id)
        for entry in dataset
        for candidate_id in range(
            experiment_config.candidate_start,
            experiment_config.candidate_start + experiment_config.num_candidates,
        )
    }
    existing_pairs: set[tuple[str, int]] = set()
    existing_chunk_paths = sorted(experiment_config.output_dir.glob("chunk_*.parquet"))
    if existing_chunk_paths and not experiment_config.resume_existing:
        raise FileExistsError(
            f"Trajectory chunks already exist in {experiment_config.output_dir}; "
            "enable resume_existing to preserve them."
        )
    for chunk_path in existing_chunk_paths:
        table = pq.read_table(chunk_path, columns=["question_id", "candidate_id", "error"])
        for row in table.to_pylist():
            pair = (str(row["question_id"]), int(row["candidate_id"]))
            if pair in existing_pairs:
                raise ValueError(f"Duplicate existing trajectory key {pair!r} in {experiment_config.output_dir}")
            existing_pairs.add(pair)

    unexpected_pairs = existing_pairs - expected_pairs
    if unexpected_pairs:
        examples = sorted(unexpected_pairs)[:5]
        raise ValueError(f"Existing chunks contain unexpected trajectory keys, for example: {examples}")

    progress.total = len(expected_pairs)
    progress.completed = len(existing_pairs)
    if existing_pairs:
        logger.info(
            "Resuming %s with %d/%d trajectories already present; %d remain.",
            experiment_config.output_dir,
            len(existing_pairs),
            len(expected_pairs),
            len(expected_pairs - existing_pairs),
        )

    semaphore = asyncio.Semaphore(vllm_config.max_concurrent_entries)

    experiment_config.save()

    def _update_status(*, error: Exception | None = None, message: str | None = None):
        new_status = ""
        if message is not None:
            new_status += message
        if error is not None:
            if new_status:
                new_status += ": "
            new_status += str(error)

        if new_status:
            experiment_config.status = new_status

        experiment_config.save()

    save_queue = Queue()
    next_chunk_idx = (
        max(
            (int(path.stem.removeprefix("chunk_")) for path in existing_chunk_paths),
            default=-1,
        )
        + 1
    )
    writer_thread = threading.Thread(
        target=parquet_writer_worker,
        args=(save_queue, experiment_config.output_dir, dataset_schema, progress, next_chunk_idx),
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

    engine_args = replace(
        vllm_config.engine_args or AsyncEngineArgs(),
        model=vllm_config.model,
        enable_lora=vllm_config.lora_path is not None,
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    lora_request = (
        LoRARequest(vllm_config.lora_name, vllm_config.lora_int_id, str(vllm_config.lora_path))
        if vllm_config.lora_path is not None
        else None
    )
    sampling_params = vllm_config.sampling_params
    tokenizer = AutoTokenizer.from_pretrained(engine_args.model, trust_remote_code=True)
    writer_chunk_size = experiment_config.writer_chunk_size

    current_chunk = []
    pbar = tqdm(total=progress.total, initial=progress.completed, desc="Agent Trajectories", unit="req")

    async def bounded_process(entry: models.SupportsInference, candidate_id: int):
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
                    system_prompt=vllm_config.system_prompt,
                    lora_request=lora_request,
                    candidate_id=candidate_id,
                )
                if result["error"]:
                    progress.failed_trajectories += 1
                    pbar.set_postfix({"failed": progress.failed_trajectories})

            except asyncio.CancelledError:
                raise
            except Exception as e:
                err_msg = f"Catastrophic failure on entry {getattr(entry, 'question_id', 'unknown')}"
                _update_status(error=e, message=err_msg)
                logger.error(err_msg, exc_info=True)
                raise RuntimeError(err_msg) from e

            current_chunk.append(result)
            pbar.update(1)

            if len(current_chunk) >= writer_chunk_size:
                chunk_to_flush = list(current_chunk)
                current_chunk.clear()
                save_queue.put_nowait(chunk_to_flush)

    tasks = [
        asyncio.create_task(bounded_process(entry, candidate_id))
        for entry in dataset
        for candidate_id in range(
            experiment_config.candidate_start,
            experiment_config.candidate_start + experiment_config.num_candidates,
        )
        if (str(entry.question_id), candidate_id) not in existing_pairs
    ]
    try:
        await asyncio.gather(*tasks)
        _update_status(message="completed")

    except asyncio.CancelledError:
        logger.warning("Batch inference cancelled. Cleaning up tasks...")
        _update_status(message="cancelled")
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    except Exception as main_e:
        logger.error(f"Aborting batch inference due to failure: {main_e}")
        _update_status(error=main_e, message="aborting due to error")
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
        _update_status()  # trigger save

        logger.info("Writer thread closed safely.")


class EntryResult(TypedDict):
    question_id: str
    candidate_id: int
    total_agent_turns: int
    messages: list[dict[str, Any]]
    error: str | None


async def process_entry(
    *,
    config: Config,
    engine: AsyncLLMEngine,
    sampling_params: SamplingParams,
    tokenizer: TokenizerLike,
    chat_template_kwargs: dict[str, Any],
    example: models.SupportsInference,
    max_generation_time: float | None,
    system_prompt: str,
    lora_request: LoRARequest | None = None,
    candidate_id: int = 0,
) -> EntryResult:
    state = CustomState(db_env=config.db_env, search_env=config.search_env, example=example, messages=[])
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

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": system_prompt,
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
                evidence=example.evidence if config.include_evidence else None,
            ),
        },
    ]
    state["messages"] = messages

    while agent_turns < config.max_turns:
        prompt_str = tokenizer.apply_chat_template(
            messages,  # pyright: ignore[reportArgumentType]
            tools=[tool.schema for tool in config.tools.get_simple_tools()],
            **chat_template_kwargs,
        )

        request_id = f"{question_id}_c{candidate_id}_t{agent_turns}_{uuid.uuid4().hex[:4]}"
        request_sampling_params = sampling_params_for_request(
            sampling_params,
            question_id=question_id,
            candidate_id=candidate_id,
            agent_turn=agent_turns,
        )

        try:
            final_output = None
            async with asyncio.timeout(max_generation_time):
                async for request_output in engine.generate(
                    prompt_str,
                    request_sampling_params,
                    request_id,
                    lora_request=lora_request,
                ):
                    final_output = request_output

            assert final_output is not None, "Error: No output generated by the model."
        except TimeoutError:
            error_msg = f"Generation timed out on turn {agent_turns}. Engine likely deadlocked."
            messages.append({"role": "system", "content": f"System Error: {error_msg}"})
            break
        except asyncio.CancelledError:
            await engine.abort(request_id)
            raise
        except EngineDeadError as e:
            error_msg = f"Engine dead error on turn {agent_turns}: {str(e)}"
            messages.append({"role": "system", "content": f"System Error: {error_msg}"})
            raise
        except Exception as e:
            error_msg = f"Generation failed on turn {agent_turns}: {str(e)}"
            messages.append({"role": "system", "content": f"System Error: {error_msg}"})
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

        for original_call, result_str in zip(extracted_tools.tool_calls, tool_results, strict=True):
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": original_call.id,
                    "name": original_call.function.name,
                    "content": result_str,
                }
            )
    else:
        error_msg = f"Max turns ({config.max_turns}) reached without reaching a final answer."
        messages.append({"role": "system", "content": "Error: Max turns reached"})

    return {
        "question_id": question_id,
        "candidate_id": candidate_id,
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
