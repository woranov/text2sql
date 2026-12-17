# batch runner for teacher synthesis workflow. mostly constructed by Codex.

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import random
import traceback
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import httpx
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from openrouter.errors import OpenRouterError

from sqlslm.agent.conditions import Condition, add_condition_flags
from sqlslm.agent.envs import DbEnvironment
from sqlslm.bird import databases, db_metadata

from .schema_linking import link_next
from .schemas import Environment, SqlScore, StepResults
from .shared import (
    DEFAULT_SYNTHESIS_PATH,
    load_outcomes,
    load_results,
    new_results,
    persist_results,
    setup_environment,
)
from .sql_generation import generate_sql
from .teacher import DEFAULT_TEACHER, ConsecutiveModelErrorLimitExceeded

logger = logging.getLogger(__name__)


NEG_INF = float("-inf")


@dataclass(slots=True)
class CandidateAttempt:
    label: str
    model: str
    score: float
    results: StepResults | None
    error: str | None


class AllCandidatesFailedError(RuntimeError):
    """All candidate attempts failed without producing a usable result."""


@dataclass(slots=True)
class QuestionRunOutcome:
    question_id: str
    status: Literal["accepted", "rejected", "skipped", "failed", "cancelled"]
    model: str = DEFAULT_TEACHER
    linking_score: float | None = None
    completion_score: float | None = None
    linking_attempts: int = 0
    completion_attempts: int = 0
    rejection_reason: str | None = None
    error: str | None = None


@dataclass(slots=True)
class BatchConfig:
    linking_score_threshold: float = 80.0
    question_concurrency: int = 1
    candidate_concurrency: int = 12
    model: str = DEFAULT_TEACHER
    fallback_models: tuple[str, ...] = ()
    fallback_candidates: tuple[int, ...] = ()
    condition: Condition = Condition.ALL_TOOLS
    rerun_accepted: bool = False
    retry_rejected: bool = False


def _is_complete_trace(results: StepResults, *, expected_steps: int) -> bool:
    if len(results.step_results) != expected_steps:
        return False

    return all(step.sql_trace is not None for step in results.step_results)


def _linking_score(results: StepResults) -> float:
    if not results.step_results:
        return NEG_INF

    grading = results.step_results[0].linking_trace.grading
    return float(grading.total_score) if grading is not None else NEG_INF


def _final_grade(results: StepResults) -> SqlScore | None:
    trace = results.step_results[-1].sql_trace if results.step_results else None
    return trace.grading if trace else None


def _completion_score(results: StepResults) -> float:
    grade = _final_grade(results)
    return grade.total_score if grade else NEG_INF


def _has_bird_ex(results: StepResults) -> bool:
    grade = _final_grade(results)
    return bool(grade and grade.execution_success and grade.lenient_equivalence)


def _existing_accepted_outcome(*, env: Environment, question_id: str, config: BatchConfig) -> QuestionRunOutcome | None:
    if config.rerun_accepted:
        return None
    existing = load_results(question_id, env.synthesis_dir, config.condition)
    if not (
        existing is not None
        and _is_complete_trace(existing, expected_steps=len(env.query_plans_by_id[question_id].steps))
        and _has_bird_ex(existing)
    ):
        return None

    return QuestionRunOutcome(
        question_id=question_id,
        status="skipped",
        model=config.model,
        linking_score=_linking_score(existing),
        completion_score=_completion_score(existing),
    )


def _existing_rejected_outcome(
    *,
    previous: dict[str, Any],
    question_id: str,
    config: BatchConfig,
) -> QuestionRunOutcome | None:
    if config.retry_rejected or previous.get("status") != "rejected":
        return None

    return QuestionRunOutcome(
        question_id=question_id,
        status="skipped",
        model=previous.get("model", config.model),
        linking_score=previous.get("linking_score"),
        completion_score=previous.get("completion_score"),
        linking_attempts=previous.get("linking_attempts", 0),
        completion_attempts=previous.get("completion_attempts", 0),
        rejection_reason="previously_rejected",
    )


def _outcome_to_json_row(outcome: QuestionRunOutcome) -> dict[str, Any]:
    row = asdict(outcome)
    for score_name in ("linking_score", "completion_score"):
        score = row[score_name]
        if isinstance(score, float) and not math.isfinite(score):
            row[score_name] = None
    return row


def _compact_manifest(path: Path, outcomes: dict[str, dict[str, Any]]) -> None:
    """Keep one row per question after a run, including results of earlier runs."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for question_id in sorted(outcomes, key=lambda qid: int(qid.rpartition("/")[-1])):
            stream.write(json.dumps(outcomes[question_id], ensure_ascii=False) + "\n")
    tmp.replace(path)


def _model_candidate_tiers(config: BatchConfig) -> tuple[tuple[str, int], ...]:
    """Return the primary one-candidate tier followed by configured fallback tiers."""
    if len(config.fallback_models) != len(config.fallback_candidates):
        raise ValueError("--fallback-models and --fallback-candidates must have the same number of entries.")
    if not config.model.strip() or any(not model.strip() for model in config.fallback_models):
        raise ValueError("Model IDs must not be empty.")
    if any(candidate_count < 1 for candidate_count in config.fallback_candidates):
        raise ValueError("Each fallback candidate count must be at least 1.")

    return ((config.model, 1), *zip(config.fallback_models, config.fallback_candidates, strict=True))


async def _run_model_candidate_tiers(
    *,
    tiers: tuple[tuple[str, int], ...],
    semaphore: asyncio.Semaphore,
    question_id: str,
    phase: str,
    run_candidate: Callable[[str, int], Awaitable[CandidateAttempt]],
    is_acceptable: Callable[[CandidateAttempt], bool],
) -> tuple[list[CandidateAttempt], CandidateAttempt | None]:
    """Advance when a model tier has no acceptable candidate.

    The selected tier is the latest one that produced a usable trace. This
    ensures a fallback model is actually preferred over the lower-scoring model
    that triggered it, while retaining an earlier result if a fallback tier
    entirely errors.
    """

    async def limited_candidate(model: str, index: int) -> CandidateAttempt:
        async with semaphore:
            return await run_candidate(model, index)

    all_attempts: list[CandidateAttempt] = []
    best = None

    for tier_index, (model, candidate_count) in enumerate(tiers):
        if tier_index:
            logger.info(
                "[%s] No acceptable %s candidate on the prior model. Trying %d parallel candidate(s) on %s",
                question_id,
                phase,
                candidate_count,
                model,
            )

        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(limited_candidate(model, i)) for i in range(candidate_count)]
        tier_attempts = [task.result() for task in tasks]
        all_attempts.extend(tier_attempts)
        usable = [attempt for attempt in tier_attempts if attempt.results is not None]
        if usable:
            # Prefer passing completions, then the highest score in the latest usable tier.
            passing = [attempt for attempt in usable if is_acceptable(attempt)]
            best = max(passing or usable, key=lambda attempt: attempt.score)
            if passing:
                break

    return all_attempts, best


def _candidate_failure(attempts: list[CandidateAttempt], question_id: str, phase: str) -> AllCandidatesFailedError:
    error_blocks = [f"[{attempt.label}]\n{attempt.error}" for attempt in attempts if attempt.error]
    details = "\n\n".join(error_blocks) if error_blocks else "No candidate produced a usable result."
    return AllCandidatesFailedError(f"All {phase} candidates failed for {question_id}.\n{details}")


async def _run_linking_candidate(
    *,
    env: Environment,
    question_id: str,
    attempt_idx: int,
    condition: Condition,
    model: str,
) -> CandidateAttempt:
    label = f"linking-cand-{attempt_idx}[{model}]"

    try:
        results = new_results(env, question_id, condition)
        await link_next(env, results, model)

        return CandidateAttempt(
            label=label,
            model=model,
            score=_linking_score(results),
            results=results,
            error=None,
        )

    except (ConsecutiveModelErrorLimitExceeded, ModelCallLimitExceededError, httpx.HTTPError, OpenRouterError) as exc:
        error = traceback.format_exc()
        logger.warning("[%s] Schema-linking candidate %s failed: %s", question_id, label, exc, exc_info=True)
        return CandidateAttempt(label=label, model=model, score=NEG_INF, results=None, error=error)


async def _run_completion_candidate(
    *,
    env: Environment,
    question_id: str,
    seed_results: StepResults,
    attempt_idx: int,
    model: str,
    relink: bool = False,
) -> CandidateAttempt:
    label = f"completion-cand-{attempt_idx}[{model}]"

    try:
        if relink:
            label += "-with-step0-relink"
            results = new_results(env, question_id, seed_results.condition)
            await link_next(env, results, model)
        else:
            # Each parallel completion owns its copy of the initial linking result.
            results = seed_results.model_copy(deep=True)

        await generate_sql(env, results, model)
        while len(results.step_results) < len(results.query_plan.steps):
            await link_next(env, results, model)
            await generate_sql(env, results, model)

        return CandidateAttempt(
            label=label,
            model=model,
            score=_completion_score(results),
            results=results,
            error=None,
        )

    except (ConsecutiveModelErrorLimitExceeded, ModelCallLimitExceededError, httpx.HTTPError, OpenRouterError) as exc:
        error = traceback.format_exc()
        logger.warning("[%s] Completion candidate %s failed: %s", question_id, label, exc, exc_info=True)
        return CandidateAttempt(label=label, model=model, score=NEG_INF, results=None, error=error)


async def _process_question(
    *,
    env: Environment,
    question_id: str,
    config: BatchConfig,
    candidate_semaphore: asyncio.Semaphore,
) -> QuestionRunOutcome:
    linking_attempts: list[CandidateAttempt] = []
    completion_attempts: list[CandidateAttempt] = []

    def acceptable_completion(attempt: CandidateAttempt) -> bool:
        return attempt.results is not None and _has_bird_ex(attempt.results)

    try:
        model_tiers = _model_candidate_tiers(config)
        logger.info("[%s] Running initial schema-linking candidate on %s", question_id, config.model)
        linking_attempts, best_linking = await _run_model_candidate_tiers(
            tiers=model_tiers,
            semaphore=candidate_semaphore,
            is_acceptable=lambda attempt: (
                attempt.results is not None and attempt.score >= config.linking_score_threshold
            ),
            question_id=question_id,
            phase="schema-linking",
            run_candidate=lambda model, attempt_idx: _run_linking_candidate(
                env=env,
                question_id=question_id,
                attempt_idx=attempt_idx,
                condition=config.condition,
                model=model,
            ),
        )

        if best_linking is None:
            raise _candidate_failure(linking_attempts, question_id, "schema-linking")
        assert best_linking.results is not None
        best_linking_results = best_linking.results

        logger.info(
            "[%s] Selected linking candidate %s on %s with score %.2f",
            question_id,
            best_linking.label,
            best_linking.model,
            best_linking.score,
        )

        logger.info("[%s] Running initial full-trace completion candidate on %s", question_id, config.model)
        should_relink_fallback_completion = best_linking.score < 100.0
        completion_attempts, best_completion = await _run_model_candidate_tiers(
            tiers=model_tiers,
            semaphore=candidate_semaphore,
            question_id=question_id,
            phase="full-completion",
            is_acceptable=acceptable_completion,
            run_candidate=lambda model, attempt_idx: _run_completion_candidate(
                env=env,
                question_id=question_id,
                seed_results=best_linking_results,
                attempt_idx=attempt_idx,
                model=model,
                relink=(should_relink_fallback_completion and model != config.model),
            ),
        )

        for attempt in completion_attempts:
            if attempt.results is not None:
                persist_results(attempt.results, env.synthesis_dir / "all", file_name_suffix="-" + uuid4().hex[:8])

        if best_completion is None:
            raise _candidate_failure(completion_attempts, question_id, "full-completion")
        assert best_completion.results is not None

        logger.info(
            "[%s] Selected completion candidate %s on %s with score %.2f",
            question_id,
            best_completion.label,
            best_completion.model,
            best_completion.score,
        )

        accepted = _has_bird_ex(best_completion.results)
        if accepted:
            persist_results(best_completion.results, env.synthesis_dir)
        else:
            logger.warning("[%s] Rejected trace: final SQL does not satisfy BIRD EX", question_id)
        return QuestionRunOutcome(
            question_id=question_id,
            status="accepted" if accepted else "rejected",
            rejection_reason=None if accepted else "final_sql_not_bird_ex",
            model=best_completion.model,
            linking_score=best_linking.score,
            completion_score=best_completion.score,
            linking_attempts=len(linking_attempts),
            completion_attempts=len(completion_attempts),
        )

    except AllCandidatesFailedError as e:
        logger.warning("[%s] No usable candidate trace: %s", question_id, e)
        return QuestionRunOutcome(
            question_id=question_id,
            status="failed",
            model=config.model,
            linking_score=max((attempt.score for attempt in linking_attempts), default=None),
            completion_score=max((attempt.score for attempt in completion_attempts), default=None),
            linking_attempts=len(linking_attempts),
            completion_attempts=len(completion_attempts),
            error=str(e),
        )


async def batch_generate_traces_async(
    *,
    synthesis_dir: Path = DEFAULT_SYNTHESIS_PATH,
    output_dir: Path = DEFAULT_SYNTHESIS_PATH / "batch_outputs",
    question_ids: list[str] | None = None,
    limit: int | None = None,
    shuffle: bool = False,
    config: BatchConfig | None = None,
) -> list[QuestionRunOutcome]:
    cfg = config or BatchConfig()
    tiers = _model_candidate_tiers(cfg)

    synthesis_dir = synthesis_dir.resolve()

    output_dir = output_dir.resolve() / cfg.condition
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "batch_outcomes.jsonl"
    previous_outcomes = load_outcomes(manifest) if manifest.exists() else {}

    bird_db_infos = db_metadata.load_or_create_db_metadata(databases.TRAIN)
    env = setup_environment(
        synthesis_dir=output_dir,
        plans_file=synthesis_dir / "plans.jsonl",
        enable_schema_tools=cfg.condition.schema_tools,
        db_infos=bird_db_infos,
    )

    semaphore = asyncio.Semaphore(max(1, cfg.question_concurrency))
    candidate_semaphore = asyncio.Semaphore(max(1, cfg.candidate_concurrency))

    async def run_one(question_id: str) -> QuestionRunOutcome:
        previous = previous_outcomes.get(question_id, {})
        if previous.get("status") not in {"cancelled", "failed"}:
            existing = _existing_rejected_outcome(
                previous=previous, question_id=question_id, config=cfg
            ) or _existing_accepted_outcome(env=env, question_id=question_id, config=cfg)
            if existing is not None:
                existing.model = previous.get("model") or cfg.model
                return existing

        async with semaphore:
            try:
                with DbEnvironment(bird_db_infos) as db_env:
                    return await _process_question(
                        env=replace(env, db_env=db_env),
                        question_id=question_id,
                        config=cfg,
                        candidate_semaphore=candidate_semaphore,
                    )
            except Exception:
                logger.exception("[%s] Batch generation failed", question_id)
                return QuestionRunOutcome(question_id, "failed", model=cfg.model, error=traceback.format_exc())

    async def record(question_id: str) -> QuestionRunOutcome:
        try:
            outcome = await run_one(question_id)
        except asyncio.CancelledError:
            previous_outcomes[question_id] = _outcome_to_json_row(
                QuestionRunOutcome(question_id, "cancelled", model=cfg.model, error="Batch interrupted.")
            )
            raise
        if outcome.status != "skipped":
            # No await between writing the row and updating the in-memory index.
            row = _outcome_to_json_row(outcome)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            previous_outcomes[question_id] = row
        return outcome

    try:
        selected = set(question_ids) if question_ids is not None else env.exs_by_id.keys()
        if unknown := selected - env.exs_by_id.keys():
            raise ValueError(f"Unknown synthesis questions: {sorted(unknown)}")
        resolved_question_ids = sorted(selected, key=lambda qid: int(qid.rpartition("/")[-1]))

        if shuffle:
            random.shuffle(resolved_question_ids)

        if limit is not None:
            resolved_question_ids = resolved_question_ids[:limit]

        if not resolved_question_ids:
            logger.warning("No question ids to process.")
            return []

        logger.info(
            "Batch: %d questions | linking>=%.1f | completion=BIRD EX | q=%d | candidates=%d",
            len(resolved_question_ids),
            cfg.linking_score_threshold,
            cfg.question_concurrency,
            cfg.candidate_concurrency,
        )
        logger.info(
            "Model tiers=%s",
            " -> ".join(f"{model} x{candidate_count}" for model, candidate_count in tiers),
        )
        logger.info("Input synthesis_dir=%s", synthesis_dir)
        logger.info("Output dir=%s", output_dir)

        try:
            with manifest.open("a", encoding="utf-8", buffering=1) as stream:
                async with asyncio.TaskGroup() as group:
                    tasks = [group.create_task(record(qid)) for qid in resolved_question_ids]
        finally:
            _compact_manifest(manifest, previous_outcomes)
    finally:
        if env.search_env is not None:
            env.search_env.close()
        env.db_env.close()

    return [task.result() for task in tasks]


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Batch trace generation with model fallback tiers")
    parser.add_argument(
        "--synthesis-dir", type=Path, default=DEFAULT_SYNTHESIS_PATH, help="Directory with plans.jsonl."
    )
    parser.add_argument("-o", "--output-dir", type=Path, default=DEFAULT_SYNTHESIS_PATH / "batch_outputs")
    parser.add_argument("-q", "--question-id", action="append", dest="question_ids", help="Repeat to select questions.")
    parser.add_argument("--limit", type=int, help="Limit questions after filtering and shuffling.")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--linking-threshold", type=float, default=80.0, help="Retry linking below this score.")
    parser.add_argument("--question-concurrency", type=int, default=10)
    parser.add_argument("--candidate-concurrency", type=int, default=12, help="Across all questions and retries.")
    parser.add_argument("--model", default=DEFAULT_TEACHER, help="Primary OpenRouter model for both stages.")
    parser.add_argument(
        "--fallback-models",
        nargs="+",
        default=(),
        metavar="MODEL",
        help="Try these models in order if linking falls below threshold or no completion passes BIRD EX.",
    )
    parser.add_argument(
        "--fallback-candidates",
        nargs="+",
        type=int,
        default=(),
        metavar="COUNT",
        help="Parallel candidate count for each corresponding --fallback-models tier.",
    )
    add_condition_flags(parser)
    parser.add_argument("--rerun-accepted", action="store_true", help="Regenerate previously accepted traces.")
    parser.add_argument("--retry-rejected", action="store_true", help="Retry previously rejected questions.")
    parser.set_defaults(condition=Condition.ALL_TOOLS)
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()

    cfg = BatchConfig(
        linking_score_threshold=args.linking_threshold,
        question_concurrency=args.question_concurrency,
        candidate_concurrency=args.candidate_concurrency,
        model=args.model,
        fallback_models=tuple(args.fallback_models),
        fallback_candidates=tuple(args.fallback_candidates),
        condition=args.condition,
        rerun_accepted=args.rerun_accepted,
        retry_rejected=args.retry_rejected,
    )

    try:
        _model_candidate_tiers(cfg)
    except ValueError as exc:
        _build_arg_parser().error(str(exc))

    outcomes = asyncio.run(
        batch_generate_traces_async(
            synthesis_dir=args.synthesis_dir,
            output_dir=args.output_dir,
            question_ids=args.question_ids,
            limit=args.limit,
            shuffle=args.shuffle,
            config=cfg,
        )
    )

    counts = Counter(outcome.status for outcome in outcomes)
    logger.info(
        "Summary: accepted=%d rejected=%d skipped=%d failed=%d",
        counts["accepted"],
        counts["rejected"],
        counts["skipped"],
        counts["failed"],
    )


if __name__ == "__main__":
    main()
