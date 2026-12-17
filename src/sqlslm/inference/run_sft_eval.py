# vllm batch inference for evaluation. inital bare implementation manually implemented,
# expanded and iterated with Codex.

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from sqlslm.agent.conditions import Condition, add_condition_flags
from sqlslm.agent.prompts import (
    render_comprehensive_eval_system_prompt,
    render_sft_system_prompt,
)
from sqlslm.bird import datasets
from sqlslm.inference.config import ConfigArgs

if TYPE_CHECKING:
    from vllm.config.lora import MaxLoRARanks

    from sqlslm.inference.vllm import FullExperimentConfig

PromptPreset = Literal["sft", "comprehensive"]


@dataclass(frozen=True, slots=True, kw_only=True)
class SftEvaluationConfig:
    adapter: Path | None
    output_dir: Path
    condition: Condition
    split: datasets.EvalSplit = datasets.EvalSplit.TEST
    model: str = "qwen/Qwen3.5-9B"
    include_evidence: bool = True
    system_prompt_preset: PromptPreset = "sft"
    max_turns: int = 35
    max_model_len: int = 32_768
    max_concurrent_entries: int = 16
    max_num_batched_tokens: int = 32_768
    gpu_memory_utilization: float = 0.9
    writer_chunk_size: int = 64
    max_generation_time: float = 300.0
    num_candidates: int = 1
    sampling_seed: int = 42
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
    add_condition_flags(parser, required=True)
    parser.add_argument(
        "--split",
        choices=[s.name.lower() for s in datasets.EvalSplit],
        default="test",
        help="Arcwise test (498), internal validation (499) or checkpoint selection (200).",
    )
    parser.add_argument("--model", default="qwen/Qwen3.5-9B")
    parser.add_argument(
        "--include-evidence",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include BIRD evidence, as in the reported evaluations.",
    )
    parser.add_argument(
        "--system-prompt-preset",
        choices=("sft", "comprehensive"),
        default="sft",
    )
    parser.add_argument("--max-turns", type=int, default=35)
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
        "--sampling-seed", type=int, default=42, help="Base seed for per-question, candidate and turn sampling."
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
    return cast("MaxLoRARanks", rank)


def build_sft_experiment(config: SftEvaluationConfig) -> FullExperimentConfig:
    """Build a vLLM experiment with the dataset attached, without running it."""
    adapter = config.adapter.resolve() if config.adapter is not None else None
    if config.num_candidates < 1:
        raise ValueError("num_candidates must be positive")
    rank = _adapter_rank(adapter) if adapter is not None else None
    output_dir = config.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not config.resume_existing:
        raise FileExistsError(f"Evaluation output directory is not empty: {output_dir}")
    condition = Condition(config.condition)
    if config.system_prompt_preset == "sft":
        system_prompt = render_sft_system_prompt(tools=condition.tools)
    elif config.system_prompt_preset == "comprehensive":
        system_prompt = render_comprehensive_eval_system_prompt(tools=condition.tools)
    else:
        raise ValueError(f"Unknown system prompt preset: {config.system_prompt_preset}")

    # vLLM is deliberately imported only inside the Runpod entry point. It is
    # installed by the GPU image rather than as a base project dependency.
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs

    from sqlslm.inference.vllm import FullExperimentConfig, InferenceArgs

    sampling_params = SamplingParams(
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        max_tokens=8_192,
        seed=config.sampling_seed,
    )
    engine_args = AsyncEngineArgs(
        model=config.model,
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
    return FullExperimentConfig(
        dataset=datasets.load_eval_examples(config.split),
        output_dir=output_dir,
        config_args=ConfigArgs(
            tools=list(condition.tools),
            schema_detail=condition.schema_detail,
            enable_db_env_for=[config.split.databases.name],
            enable_search_env=condition.schema_tools,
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
        dataset_name=config.split.value,
        num_candidates=config.num_candidates,
        resume_existing=config.resume_existing,
    )


async def run_sft_evaluation(config: SftEvaluationConfig) -> FullExperimentConfig:
    """Build and run one SFT adapter evaluation, returning its experiment state."""
    from sqlslm.inference.vllm import run_batch_inference

    experiment = build_sft_experiment(config)
    await run_batch_inference(experiment)
    return experiment


def main() -> None:
    args = _build_parser().parse_args()
    args.split = datasets.EvalSplit[args.split.upper()]
    config = SftEvaluationConfig(**vars(args))
    asyncio.run(run_sft_evaluation(config))


if __name__ == "__main__":
    main()
