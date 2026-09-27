from __future__ import annotations

import argparse
import asyncio
import copy
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from vllm.config.lora import MaxLoRARanks

from sqlslm import models
from sqlslm.bird import datasets
from sqlslm.methods.config import ConfigArgs
from sqlslm.methods.sft import render_comprehensive_eval_system_prompt, render_sft_system_prompt

if TYPE_CHECKING:
    from sqlslm.methods.vllm import FullExperimentConfigWithDataset

Condition = Literal["all-tools", "schema-only", "sql-only", "no-tools"]
PromptPreset = Literal["sft", "comprehensive"]


@dataclass(frozen=True, slots=True)
class ConditionConfig:
    tools: tuple[str, ...]
    schema_detail: Literal["basic", "detailed"]
    enable_search_env: bool


CONDITIONS: dict[Condition, ConditionConfig] = {
    "all-tools": ConditionConfig(
        tools=("search", "get_column_info", "run_sql"),
        schema_detail="basic",
        enable_search_env=True,
    ),
    "schema-only": ConditionConfig(
        tools=("search", "get_column_info"),
        schema_detail="basic",
        enable_search_env=True,
    ),
    "sql-only": ConditionConfig(
        tools=("run_sql",),
        schema_detail="detailed",
        enable_search_env=False,
    ),
    "no-tools": ConditionConfig(
        tools=(),
        schema_detail="detailed",
        enable_search_env=False,
    ),
}


@dataclass(frozen=True, slots=True, kw_only=True)
class SftEvaluationConfig:
    adapter: Path | None
    output_dir: Path
    dataset: datasets.BirdDataset
    condition: Condition
    model: str = "qwen/Qwen3.5-9B"
    include_evidence: bool = False
    system_prompt: str | None = None
    system_prompt_preset: PromptPreset = "sft"
    max_turns: int = 10
    max_model_len: int = 32_768
    max_concurrent_entries: int = 16
    max_num_batched_tokens: int = 32_768
    gpu_memory_utilization: float = 0.9
    writer_chunk_size: int = 64
    max_generation_time: float = 300.0
    candidate_start: int = 0
    num_candidates: int = 1
    sampling_seed: int | None = None
    sql_tool_timeout_sec: float | None = 60.0
    resume_existing: bool = False


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run agentic BIRD evaluation with a base model or SFT LoRA adapter.")
    parser.add_argument(
        "adapter",
        type=lambda value: None if value.lower() in {"none", "base", "-"} else Path(value),
        help="PEFT adapter directory, or 'none' to evaluate the base model without LoRA.",
    )
    parser.add_argument("output_dir", type=Path, help="New directory for config.json and trajectory Parquet chunks.")
    datasets.add_parser_dataset_arguments(parser)
    parser.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
    parser.add_argument("--model", default="qwen/Qwen3.5-9B")
    parser.add_argument(
        "--include-evidence",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include BIRD evidence in the user prompt. Disabled by default to match the assembled SFT data.",
    )
    parser.add_argument(
        "--system-prompt-preset",
        choices=("sft", "comprehensive"),
        default="sft",
        help="Built-in system prompt. A prompt file, when supplied, overrides this preset.",
    )
    parser.add_argument(
        "--system-prompt-file",
        type=Path,
        default=None,
        help="UTF-8 prompt file. Defaults to the exact raw system prompt stored in the assembled SFT data.",
    )
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-model-len", type=int, default=32_768)
    parser.add_argument("--max-concurrent-entries", type=int, default=16)
    parser.add_argument("--max-num-batched-tokens", type=int, default=32_768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--writer-chunk-size", type=int, default=64)
    parser.add_argument("--max-generation-time", type=float, default=300.0)
    sql_tool_timeout = parser.add_mutually_exclusive_group()
    sql_tool_timeout.add_argument(
        "--sql-tool-timeout",
        "--sql-tool-timeout-sec",
        dest="sql_tool_timeout_sec",
        type=float,
        default=60.0,
        help="Per-call run_sql execution timeout in seconds (default: %(default)s).",
    )
    sql_tool_timeout.add_argument(
        "--no-sql-tool-timeout",
        dest="sql_tool_timeout_sec",
        action="store_const",
        const=None,
        help="Disable the inference-time run_sql execution timeout.",
    )
    parser.add_argument(
        "--sampling-seed",
        type=int,
        default=None,
        help=(
            "Base vLLM sampling seed. Each question, candidate, and agent turn "
            "derives a distinct deterministic request seed. Omit for "
            "nondeterministic sampling."
        ),
    )
    parser.add_argument(
        "--candidate-start",
        type=int,
        default=0,
        help="First candidate ID to generate (default: 0).",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=1,
        help="Number of consecutive candidate IDs to generate per question.",
    )
    parser.add_argument(
        "--resume-existing",
        action="store_true",
        help="Keep existing trajectory chunks and generate only missing question/candidate pairs.",
    )
    return parser


def _adapter_rank(adapter: Path) -> MaxLoRARanks:
    config_path = adapter / "adapter_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"PEFT adapter config not found: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    rank = config.get("r")
    if not isinstance(rank, int) or rank <= 0:
        raise ValueError(f"Invalid LoRA rank in {config_path}: {rank!r}")
    return cast(MaxLoRARanks, rank)


def build_sft_experiment(config: SftEvaluationConfig) -> FullExperimentConfigWithDataset:
    """Build a vLLM experiment with the dataset attached, without running it."""
    adapter = config.adapter.resolve() if config.adapter is not None else None
    if config.candidate_start < 0:
        raise ValueError("candidate_start must be non-negative")
    if config.num_candidates < 1:
        raise ValueError("num_candidates must be positive")
    rank = _adapter_rank(adapter) if adapter is not None else None
    output_dir = config.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not config.resume_existing:
        raise FileExistsError(f"Evaluation output directory is not empty: {output_dir}")
    condition = CONDITIONS[config.condition]
    if config.system_prompt is not None:
        system_prompt = config.system_prompt
    elif config.system_prompt_preset == "sft":
        system_prompt = render_sft_system_prompt(tools=condition.tools)
    elif config.system_prompt_preset == "comprehensive":
        system_prompt = render_comprehensive_eval_system_prompt(tools=condition.tools)
    else:
        raise ValueError(f"Unknown system prompt preset: {config.system_prompt_preset}")

    # vLLM is deliberately imported only inside the Runpod entry point. It is
    # installed by the GPU image rather than as a base project dependency.
    from vllm.engine.arg_utils import AsyncEngineArgs

    from sqlslm.methods.vllm import (
        QWEN3_5_NON_THINKING_REASONING_PARAMS,
        FullExperimentConfig,
        InferenceArgs,
    )

    sampling_params = copy.copy(QWEN3_5_NON_THINKING_REASONING_PARAMS)
    sampling_params.seed = config.sampling_seed

    engine_args = AsyncEngineArgs(
        model=config.model,
        trust_remote_code=True,
        max_model_len=config.max_model_len,
        tensor_parallel_size=1,
        gpu_memory_utilization=config.gpu_memory_utilization,
        kv_cache_dtype="fp8",
        max_num_seqs=config.max_concurrent_entries,
        max_num_batched_tokens=config.max_num_batched_tokens,
        language_model_only=True,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        enable_lora=adapter is not None,
        max_lora_rank=rank or 16,
    )
    experiment = FullExperimentConfig(
        output_dir=output_dir,
        config_args=ConfigArgs(
            tools=list(condition.tools),
            schema_detail=condition.schema_detail,
            enable_db_env_for=[config.dataset.databases.name],
            enable_search_env=condition.enable_search_env,
            include_evidence=config.include_evidence,
            max_turns=config.max_turns,
            model=config.model,
            sql_tool_timeout_sec=config.sql_tool_timeout_sec,
        ),
        inference_args=InferenceArgs(
            model=config.model,
            engine_args=engine_args,
            sampling_params=sampling_params,
            max_generation_time=config.max_generation_time,
            max_concurrent_entries=config.max_concurrent_entries,
            system_prompt=system_prompt,
            lora_path=adapter,
            lora_name=f"{config.condition}-{adapter.name}" if adapter is not None else "base-model",
        ),
        writer_chunk_size=config.writer_chunk_size,
        dataset_name=config.dataset.name,
        candidate_start=config.candidate_start,
        num_candidates=config.num_candidates,
        resume_existing=config.resume_existing,
    )
    examples = models.InferenceExample.load_all(config.dataset.annotations_path)
    return experiment.with_dataset(examples)


async def run_sft_evaluation(config: SftEvaluationConfig) -> FullExperimentConfigWithDataset:
    """Build and run one SFT adapter evaluation, returning its experiment state."""
    from sqlslm.methods.vllm import run_batch_inference

    experiment = build_sft_experiment(config)
    logging.basicConfig(level=logging.INFO)
    await run_batch_inference(experiment)
    return experiment


def main() -> None:
    args = _build_parser().parse_args()
    if args.system_prompt_file is not None and not args.system_prompt_file.is_file():
        raise FileNotFoundError(args.system_prompt_file)
    system_prompt = args.system_prompt_file.read_text(encoding="utf-8") if args.system_prompt_file is not None else None
    config = SftEvaluationConfig(
        adapter=args.adapter,
        output_dir=args.output_dir,
        dataset=cast(datasets.BirdDataset, args.dataset),
        condition=cast(Condition, args.condition),
        model=args.model,
        include_evidence=args.include_evidence,
        system_prompt=system_prompt,
        system_prompt_preset=cast(PromptPreset, args.system_prompt_preset),
        max_turns=args.max_turns,
        max_model_len=args.max_model_len,
        max_concurrent_entries=args.max_concurrent_entries,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        writer_chunk_size=args.writer_chunk_size,
        max_generation_time=args.max_generation_time,
        candidate_start=args.candidate_start,
        num_candidates=args.num_candidates,
        sampling_seed=args.sampling_seed,
        sql_tool_timeout_sec=args.sql_tool_timeout_sec,
        resume_existing=args.resume_existing,
    )
    asyncio.run(run_sft_evaluation(config))


if __name__ == "__main__":
    main()
