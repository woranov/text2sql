# vllm setup for batch inference with tracked progress, parquet export, tool execution.
# mostly manually implemented. later Codex improved robustness, error handling, provenance;
# like expanding config, `run_batch_inference`, error handling etc.

import asyncio
import contextlib
import hashlib
import logging
import signal
import uuid
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

import orjson
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field
from tqdm.auto import tqdm
from transformers import AutoTokenizer
from vllm import SamplingParams
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm.entrypoints.openai.engine.protocol import ToolCall
from vllm.lora.request import LoRARequest
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser
from vllm.v1.engine.exceptions import EngineDeadError

from sqlslm import models
from sqlslm.agent.db_schema import render_schema
from sqlslm.agent.prompts import format_user_prompt
from sqlslm.agent.tools import AgentToolkit, CustomState, LLMInputError, SimpleTool
from sqlslm.inference.config import Config, ConfigArgs, Runtime, validate_resume
from sqlslm.logging import redirect_logging_to_tqdm_async

if TYPE_CHECKING:
    from vllm import AsyncEngineArgs as AsyncEngineArgsT
else:
    AsyncEngineArgsT = Any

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
        self._tools = {tool.name: tool for tool in toolkit.get_simple_tools()}

    def _dispatch_prepare(self, tool_call: ToolCall) -> tuple[SimpleTool, dict[str, Any]]:
        tool = self._tools.get(tool_call.function.name)
        if tool is None:
            raise LLMInputError(f"{tool_call.function.name} is not a valid tool.")

        kwargs = orjson.loads(tool_call.function.arguments)

        return tool, kwargs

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


def write_chunk(rows: list["EntryResult"], path: Path) -> None:
    """Only expose complete Parquet files to resume and evaluation."""
    for row in rows:
        for msg in row["messages"]:
            for call in msg.get("tool_calls") or ():
                call["arguments"] = orjson.dumps(call["arguments"]).decode()
    tmp = path.with_suffix(".tmp")
    try:
        pq.write_table(pa.Table.from_pylist(rows, schema=dataset_schema), tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class InferenceArgs(BaseModel):
    model: str
    engine_args: AsyncEngineArgsT = Field(exclude=True)
    sampling_params: SamplingParams
    chat_template_kwargs: dict[str, Any] = Field(default_factory=lambda: {"enable_thinking": False})
    max_generation_time: float | None = 300.0
    max_concurrent_entries: int = Field(gt=0)
    system_prompt: str
    lora_path: Path | None = None
    lora_name: str = "sft-adapter"
    lora_int_id: int = 1


class FullExperimentConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    dataset: Collection[models.InferenceExample] = Field(exclude=True)
    output_dir: Path = Field(exclude=True)
    config_args: ConfigArgs
    inference_args: InferenceArgs
    writer_chunk_size: int = Field(gt=0)
    dataset_name: str
    num_candidates: int = Field(default=1, ge=1)
    resume_existing: bool = False
    status: str = "pending"
    progress: Progress = Field(default_factory=Progress)

    def save(self):
        save_path = self.output_dir / "config.json"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        tmp = save_path.with_suffix(".tmp")
        tmp.write_text(self.model_dump_json(indent=2))
        tmp.replace(save_path)


@redirect_logging_to_tqdm_async
async def run_batch_inference(experiment_config: FullExperimentConfig):
    vllm_config = experiment_config.inference_args
    dataset = experiment_config.dataset
    progress = experiment_config.progress
    candidates = range(experiment_config.num_candidates)
    expected_pairs = {(str(entry.question_id), cid) for entry in dataset for cid in candidates}
    existing_pairs: set[tuple[str, int]] = set()
    existing_chunk_paths = sorted(experiment_config.output_dir.glob("chunk_*.parquet"))
    if existing_chunk_paths and not experiment_config.resume_existing:
        raise FileExistsError(
            f"Trajectory chunks already exist in {experiment_config.output_dir}; "
            "enable resume_existing to preserve them."
        )
    if existing_chunk_paths:
        validate_resume(experiment_config.output_dir / "config.json", experiment_config.model_dump(mode="json"))
    progress.failed_trajectories = 0
    for chunk_path in existing_chunk_paths:
        table = pq.read_table(chunk_path, columns=["question_id", "candidate_id", "error"])
        for row in table.to_pylist():
            pair = (str(row["question_id"]), int(row["candidate_id"]))
            if pair in existing_pairs:
                raise ValueError(f"Duplicate existing trajectory key {pair!r} in {experiment_config.output_dir}")
            existing_pairs.add(pair)
            if row["error"]:
                progress.failed_trajectories += 1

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

    if existing_pairs == expected_pairs:
        experiment_config.status = "completed"
        experiment_config.save()
        return

    next_chunk = 1 + max((int(p.stem.removeprefix("chunk_")) for p in existing_chunk_paths), default=-1)
    semaphore = asyncio.Semaphore(vllm_config.max_concurrent_entries)
    pending: list[EntryResult] = []

    def flush():
        nonlocal next_chunk, pending
        if not pending:
            return
        rows, pending = pending, []
        path = experiment_config.output_dir / f"chunk_{next_chunk:04d}.parquet"
        write_chunk(rows, path)
        progress.completed += len(rows)
        next_chunk += 1
        logger.info("Saved %d trajectories to %s", len(rows), path)

    async def bounded_process(entry: models.InferenceExample, candidate_id: int):
        async with semaphore:
            result = await process_entry(
                example=entry,
                config=config,
                engine=engine,
                sampling_params=vllm_config.sampling_params,
                tokenizer=tokenizer,
                chat_template_kwargs=vllm_config.chat_template_kwargs,
                max_generation_time=vllm_config.max_generation_time,
                system_prompt=vllm_config.system_prompt,
                lora_request=lora_request,
                candidate_id=candidate_id,
            )
            pending.append(result)
            pbar.update(1)
            if result["error"]:
                progress.failed_trajectories += 1
                pbar.set_postfix({"failed": progress.failed_trajectories})
            if len(pending) >= experiment_config.writer_chunk_size:
                flush()

    experiment_config.status = "running"
    experiment_config.save()
    try:
        with contextlib.ExitStack() as stack:
            config = Config.from_args(experiment_config.config_args)
            stack.enter_context(config.db_env)
            if config.search_env is not None:
                stack.enter_context(config.search_env)
            tokenizer = AutoTokenizer.from_pretrained(vllm_config.model)
            engine = AsyncLLMEngine.from_engine_args(vllm_config.engine_args)
            stack.callback(engine.shutdown)
            lora_request = (
                LoRARequest(vllm_config.lora_name, vllm_config.lora_int_id, str(vllm_config.lora_path))
                if vllm_config.lora_path is not None
                else None
            )
            pbar = stack.enter_context(
                tqdm(total=progress.total, initial=progress.completed, desc="Agent Trajectories", unit="req")
            )
            loop = asyncio.get_running_loop()
            main_task = asyncio.current_task()
            if main_task is not None:
                for sig in (signal.SIGINT, signal.SIGTERM):
                    with contextlib.suppress(NotImplementedError):
                        previous = signal.getsignal(sig)
                        if previous is not None:
                            stack.callback(signal.signal, sig, previous)
                        loop.add_signal_handler(sig, main_task.cancel)
                        stack.callback(loop.remove_signal_handler, sig)
            try:
                async with asyncio.TaskGroup() as group:
                    for entry in dataset:
                        for cid in candidates:
                            if (str(entry.question_id), cid) not in existing_pairs:
                                group.create_task(bounded_process(entry, cid))
            finally:
                flush()
    except asyncio.CancelledError:
        experiment_config.status = "cancelled"
        raise
    except Exception as exc:
        experiment_config.status = f"failed: {exc}"
        raise
    else:
        experiment_config.status = "completed"
    finally:
        experiment_config.save()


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
    example: models.InferenceExample,
    max_generation_time: float | None,
    system_prompt: str,
    lora_request: LoRARequest | None = None,
    candidate_id: int = 0,
) -> EntryResult:
    state = CustomState(example=example)
    tool_parser = Qwen3CoderToolParser(
        tokenizer=tokenizer, tools=[tool.to_vllm() for tool in config.tools.get_simple_tools()]
    )
    chat_template_kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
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
                schema=render_schema(config.db_env.get_db_info(example.db_id), config.schema_detail),
                question=example.question,
                evidence=example.evidence if config.include_evidence else None,
            ),
        },
    ]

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
