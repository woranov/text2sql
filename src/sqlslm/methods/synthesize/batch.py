from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import random
import sys
import traceback
from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, TextIO
from uuid import uuid4

import dotenv
import httpx
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from openrouter.errors import OpenRouterError

from sqlslm import models
from sqlslm.bird import datasets, db_metadata, paths
from sqlslm.methods.config import DEFAULT_LLM_MODEL
from sqlslm.methods.envs import DbEnvironment, SemanticSearchEnvironment
from sqlslm.methods.synthesize.decomposition import QueryPlan

from .schema_linking import run_linking_step_async
from .schemas import Environment, LoadResultsFn, StepResults
from .shared import ConsecutiveModelErrorLimitExceeded, has_tool_call_without_reasoning, load_results, persist_results
from .sql_generation import run_sql_gen_step_async

dotenv.load_dotenv()

logger = logging.getLogger(__name__)


DEFAULT_PLANS_FILE = "plans_merged_train-polished-train.jsonl"
NEG_INF = float("-inf")
_TASK_STDOUT: ContextVar[TextIO | None] = ContextVar("task_stdout", default=None)


class _TaskStdoutRouter:
    """Dispatch stdout to a task-local stream while retaining a batch-wide fallback."""

    def __init__(self, fallback: TextIO):
        self._fallback = fallback

    def _stream(self) -> TextIO:
        return _TASK_STDOUT.get() or self._fallback

    def write(self, text: str) -> int:
        return self._stream().write(text)

    def flush(self) -> None:
        self._stream().flush()

    def __getattr__(self, name: str):
        return getattr(self._stream(), name)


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
    model: str = DEFAULT_LLM_MODEL
    linking_score: float | None = None
    completion_score: float | None = None
    linking_attempts: int = 0
    completion_attempts: int = 0
    rejection_reason: str | None = None
    error: str | None = None
    log_path: str | None = None


@dataclass(slots=True)
class BatchConfig:
    linking_score_threshold: float = 80.0
    completion_score_threshold: float = 60.0
    question_concurrency: int = 1
    candidate_concurrency: int = 12
    model: str = DEFAULT_LLM_MODEL
    fallback_models: tuple[str, ...] = ()
    fallback_candidates: tuple[int, ...] = ()
    enable_schema_tools: bool = True
    enable_run_sql: bool = True
    skip_existing_complete: bool = True
    skip_rejected_outcomes: bool = True
    silence_worker_output: bool = True


class InMemoryCheckpointStore:
    def __init__(self, seed_results: StepResults | None = None):
        self._results_by_question_id: dict[str, StepResults] = {}
        if seed_results is not None:
            self.save(seed_results)

    def save(self, results: StepResults) -> None:
        # isolate candidates from each other
        self._results_by_question_id[results.question_id] = results.model_copy(deep=True)

    def load(self, question_id: str, _synthesis_dir: Path) -> StepResults | None:
        return self._results_by_question_id.get(question_id)

    @property
    def load_fn(self) -> LoadResultsFn:
        return self.load


def _is_complete_trace(results: StepResults, *, expected_steps: int) -> bool:
    if len(results.step_results) != expected_steps:
        return False

    return all(step.sql_trace is not None for step in results.step_results)


def _linking_score(results: StepResults, *, step_idx: int) -> float:
    if step_idx < 0 or step_idx >= len(results.step_results):
        return NEG_INF

    grading = results.step_results[step_idx].linking_trace.grading
    return float(grading.total_score) if grading is not None else NEG_INF


def _completion_score(results: StepResults) -> float:
    if not results.step_results:
        return NEG_INF

    final_step = results.step_results[-1]
    if final_step.sql_trace is None or final_step.sql_trace.grading is None:
        return NEG_INF

    return float(final_step.sql_trace.grading.total_score)


def _has_bird_ex(results: StepResults) -> bool:
    if not results.step_results:
        return False

    final_sql_trace = results.step_results[-1].sql_trace
    grading = final_sql_trace.grading if final_sql_trace is not None else None
    return bool(grading and grading.execution_success and grading.lenient_equivalence)


def _existing_accepted_outcome(*, env: Environment, question_id: str, config: BatchConfig) -> QuestionRunOutcome | None:
    query_plan = env.query_plans_by_id[question_id]
    existing = load_results(question_id, env.synthesis_dir)
    if not (
        config.skip_existing_complete
        and existing is not None
        and _is_complete_trace(existing, expected_steps=len(query_plan.steps))
        and _has_bird_ex(existing)
        and not has_tool_call_without_reasoning(existing)
    ):
        return None

    return QuestionRunOutcome(
        question_id=question_id,
        status="skipped",
        model=config.model,
        linking_score=_linking_score(existing, step_idx=0),
        completion_score=_completion_score(existing),
    )


def _existing_rejected_outcome(
    *,
    previous_outcomes: dict[str, dict[str, Any]],
    question_id: str,
    config: BatchConfig,
) -> QuestionRunOutcome | None:
    if not config.skip_rejected_outcomes:
        return None

    previous = previous_outcomes.get(question_id)
    if previous is None or previous.get("status") != "rejected":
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


def _load_latest_outcomes(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}

    outcomes_by_question_id: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not (line := line.strip()):
                continue

            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(question_id := row.get("question_id"), str):
                raise ValueError(f"Invalid outcome entry at {path}:{line_number}: missing string question_id.")

            # A legacy manifest may contain duplicate rows; the last one is its latest outcome.
            outcomes_by_question_id[question_id] = row

    return outcomes_by_question_id


def _persist_outcomes(outcomes: list[QuestionRunOutcome], output_dir: Path) -> Path:
    """Merge this invocation into an atomic latest-outcome registry keyed by question ID."""
    path = output_dir / "batch_outcomes.jsonl"
    outcomes_by_question_id = _load_latest_outcomes(path)
    # A skipped item did not run generation, so it must not replace the prior
    # manifest entry (including its original model and outcome metadata).
    outcomes_by_question_id.update(
        {outcome.question_id: _outcome_to_json_row(outcome) for outcome in outcomes if outcome.status != "skipped"}
    )
    tmp_path = path.with_suffix(".tmp")

    with tmp_path.open("w", encoding="utf-8") as f:
        for question_id in sorted(outcomes_by_question_id, key=lambda qid: int(qid.rpartition("/")[-1])):
            f.write(json.dumps(outcomes_by_question_id[question_id], ensure_ascii=False) + "\n")

    tmp_path.replace(path)
    logger.info(
        "Updated %d outcome(s); registry now contains %d question(s): %s",
        len(outcomes),
        len(outcomes_by_question_id),
        path,
    )
    return path


@contextmanager
def _route_task_stdout(*, silence_fallback: bool):
    """Route stdout to per-task files, falling back to the terminal or /dev/null."""
    original_stdout = sys.stdout
    with open(os.devnull, "w") as devnull:
        fallback = devnull if silence_fallback else original_stdout
        sys.stdout = _TaskStdoutRouter(fallback)  # type: ignore[assignment]
        try:
            yield
        finally:
            sys.stdout = original_stdout


async def _run_with_candidate_slot(
    candidate_semaphore: asyncio.Semaphore, candidate_factory: Callable[[], Awaitable[CandidateAttempt]]
) -> CandidateAttempt:
    """Limit concurrent model workflows without serializing whole questions."""
    async with candidate_semaphore:
        return await candidate_factory()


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
    score_threshold: float,
    question_id: str,
    phase: str,
    run_candidate: Callable[[str, int], Awaitable[CandidateAttempt]],
    is_acceptable: Callable[[CandidateAttempt], bool] | None = None,
) -> tuple[list[CandidateAttempt], list[CandidateAttempt]]:
    """Advance when a model tier has no acceptable candidate.

    The selected tier is the latest one that produced a usable trace. This
    ensures a fallback model is actually preferred over the lower-scoring model
    that triggered it, while retaining an earlier result if a fallback tier
    entirely errors.

    Linking uses the phase score threshold. Completion may additionally supply
    an oracle-backed acceptance predicate so a high self-grade cannot displace
    a protocol-valid, BIRD-equivalent trace.
    """
    if is_acceptable is None:

        def meets_score_threshold(attempt: CandidateAttempt) -> bool:
            return attempt.results is not None and attempt.score >= score_threshold

        is_acceptable = meets_score_threshold

    all_attempts: list[CandidateAttempt] = []
    selected_tier_attempts: list[CandidateAttempt] = []

    for tier_index, (model, candidate_count) in enumerate(tiers):
        if tier_index:
            logger.info(
                "[%s] No acceptable %s candidate on the prior model (score threshold %.2f); "
                "trying %d parallel candidate(s) on %s",
                question_id,
                phase,
                score_threshold,
                candidate_count,
                model,
            )

        tier_attempts = await asyncio.gather(
            *(run_candidate(model, attempt_idx) for attempt_idx in range(candidate_count))
        )
        all_attempts.extend(tier_attempts)
        if any(attempt.results is not None for attempt in tier_attempts):
            selected_tier_attempts = tier_attempts
        if any(is_acceptable(attempt) for attempt in tier_attempts):
            return all_attempts, selected_tier_attempts

    # If all candidates error, retain all attempts so _pick_best_attempt can
    # include their error details in AllCandidatesFailedError.
    return all_attempts, selected_tier_attempts or all_attempts


def _pick_best_attempt(
    attempts: list[CandidateAttempt],
    *,
    question_id: str,
    phase: str,
    is_preferred: Callable[[CandidateAttempt], bool] | None = None,
) -> CandidateAttempt:
    valid_attempts = [attempt for attempt in attempts if attempt.results is not None]
    if valid_attempts:
        if is_preferred is not None:
            preferred_attempts = [attempt for attempt in valid_attempts if is_preferred(attempt)]
            if preferred_attempts:
                valid_attempts = preferred_attempts
        return max(valid_attempts, key=lambda attempt: attempt.score)

    error_blocks = [
        f"[{attempt.label}]\n{attempt.error or 'No error details captured.'}" for attempt in attempts if attempt.error
    ]
    details = "\n\n".join(error_blocks) if error_blocks else "No candidate produced a usable result."
    raise AllCandidatesFailedError(f"All {phase} candidates failed for {question_id}.\n{details}")


async def _complete_trace_from_seed(
    *,
    env: Environment,
    question_id: str,
    seed_results: StepResults,
    start_step: int,
    model: str,
) -> StepResults:
    query_plan = env.query_plans_by_id[question_id]

    store = InMemoryCheckpointStore(seed_results)
    load_results_fn = store.load_fn

    results = store.load(question_id, env.synthesis_dir)
    if results is None:
        raise FileNotFoundError(f"Cannot complete trace for {question_id}: missing seeded in-memory results.")

    total_steps = len(query_plan.steps)
    for step_idx in range(start_step, total_steps):
        _, results = await run_sql_gen_step_async(
            env=env,
            load_results_fn=load_results_fn,
            question_id=question_id,
            step=step_idx,
            model=model,
            persist=False,
        )
        store.save(results)

        if step_idx < total_steps - 1:
            _, results = await run_linking_step_async(
                env=env,
                load_results_fn=load_results_fn,
                question_id=question_id,
                step=step_idx + 1,
                model=model,
                persist=False,
            )
            store.save(results)

    return results


async def _run_linking_candidate(
    *,
    env: Environment,
    question_id: str,
    seed_results: StepResults | None,
    step_idx: int,
    attempt_idx: int,
    enable_schema_tools: bool,
    enable_run_sql: bool,
    model: str,
) -> CandidateAttempt:
    label = f"linking-step-{step_idx}-cand-{attempt_idx}[{model}]"

    try:
        store = InMemoryCheckpointStore(seed_results)
        _, results = await run_linking_step_async(
            env=env,
            load_results_fn=store.load_fn,
            question_id=question_id,
            step=step_idx,
            enable_schema_tools=enable_schema_tools,
            enable_run_sql=enable_run_sql,
            model=model,
            persist=False,
        )
        store.save(results)

        return CandidateAttempt(
            label=label,
            model=model,
            score=_linking_score(results, step_idx=step_idx),
            results=results,
            error=None,
        )

    except (ConsecutiveModelErrorLimitExceeded, ModelCallLimitExceededError, httpx.HTTPError, OpenRouterError) as exc:
        error = traceback.format_exc()
        logger.warning("[%s] Schema-linking candidate %s failed: %s", question_id, label, exc)
        print(f"Schema-linking candidate {label} failed.\n{error}", end="")
        return CandidateAttempt(label=label, model=model, score=NEG_INF, results=None, error=error)


async def _run_completion_candidate(
    *,
    env: Environment,
    question_id: str,
    seed_results: StepResults,
    start_step: int,
    attempt_idx: int,
    model: str,
    rerun_step0_linking_if_nonperfect: bool = False,
) -> CandidateAttempt:
    label = f"completion-from-{start_step}-cand-{attempt_idx}[{model}]"

    try:
        working_seed = seed_results

        if rerun_step0_linking_if_nonperfect and _linking_score(seed_results, step_idx=0) < 100.0:
            label += "-with-step0-relink"
            relink_store = InMemoryCheckpointStore()
            _, relinked_results = await run_linking_step_async(
                env=env,
                load_results_fn=relink_store.load_fn,
                question_id=question_id,
                step=0,
                enable_schema_tools=seed_results.enable_schema_tools,
                enable_run_sql=seed_results.enable_run_sql,
                model=model,
                persist=False,
            )
            relink_store.save(relinked_results)
            working_seed = relinked_results

        results = await _complete_trace_from_seed(
            env=env,
            question_id=question_id,
            seed_results=working_seed,
            start_step=start_step,
            model=model,
        )

        return CandidateAttempt(
            label=label,
            model=model,
            score=_completion_score(results),
            results=results,
            error=None,
        )

    except (ConsecutiveModelErrorLimitExceeded, ModelCallLimitExceededError, httpx.HTTPError, OpenRouterError) as exc:
        error = traceback.format_exc()
        logger.warning("[%s] Completion candidate %s failed: %s", question_id, label, exc)
        print(f"Completion candidate {label} failed.\n{error}", end="")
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
        return bool(
            attempt.results is not None
            and _has_bird_ex(attempt.results)
            and not has_tool_call_without_reasoning(attempt.results)
        )

    try:
        model_tiers = _model_candidate_tiers(config)
        logger.info("[%s] Running initial schema-linking candidate on %s", question_id, config.model)
        linking_attempts, linking_selection_attempts = await _run_model_candidate_tiers(
            tiers=model_tiers,
            score_threshold=config.linking_score_threshold,
            question_id=question_id,
            phase="schema-linking",
            run_candidate=lambda model, attempt_idx: _run_with_candidate_slot(
                candidate_semaphore,
                lambda model=model, attempt_idx=attempt_idx: _run_linking_candidate(
                    env=env,
                    question_id=question_id,
                    seed_results=None,
                    step_idx=0,
                    attempt_idx=attempt_idx,
                    enable_schema_tools=config.enable_schema_tools,
                    enable_run_sql=config.enable_run_sql,
                    model=model,
                ),
            ),
        )

        best_linking = _pick_best_attempt(linking_selection_attempts, question_id=question_id, phase="schema-linking")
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
        should_relink_fallback_completion = _linking_score(best_linking_results, step_idx=0) < 100.0
        completion_attempts, completion_selection_attempts = await _run_model_candidate_tiers(
            tiers=model_tiers,
            score_threshold=config.completion_score_threshold,
            question_id=question_id,
            phase="full-completion",
            is_acceptable=acceptable_completion,
            run_candidate=lambda model, attempt_idx: _run_with_candidate_slot(
                candidate_semaphore,
                lambda model=model, attempt_idx=attempt_idx: _run_completion_candidate(
                    env=env,
                    question_id=question_id,
                    seed_results=best_linking_results,
                    start_step=0,
                    attempt_idx=attempt_idx,
                    model=model,
                    rerun_step0_linking_if_nonperfect=(should_relink_fallback_completion and model != config.model),
                ),
            ),
        )

        for attempt in completion_attempts:
            if attempt.results is not None:
                persist_results(attempt.results, env.synthesis_dir / "all", file_name_suffix="-" + uuid4().hex[:8])

        best_completion = _pick_best_attempt(
            completion_selection_attempts,
            question_id=question_id,
            phase="full-completion",
            is_preferred=acceptable_completion,
        )
        assert best_completion.results is not None

        logger.info(
            "[%s] Selected completion candidate %s on %s with score %.2f",
            question_id,
            best_completion.label,
            best_completion.model,
            best_completion.score,
        )

        if has_tool_call_without_reasoning(best_completion.results):
            logger.warning("[%s] Rejected trace: tool call without reasoning", question_id)
            return QuestionRunOutcome(
                question_id=question_id,
                status="rejected",
                model=best_completion.model,
                linking_score=best_linking.score,
                completion_score=best_completion.score,
                linking_attempts=len(linking_attempts),
                completion_attempts=len(completion_attempts),
                rejection_reason="tool_call_without_reasoning",
            )

        if not _has_bird_ex(best_completion.results):
            logger.warning("[%s] Rejected trace: final SQL does not satisfy BIRD EX", question_id)
            return QuestionRunOutcome(
                question_id=question_id,
                status="rejected",
                model=best_completion.model,
                linking_score=best_linking.score,
                completion_score=best_completion.score,
                linking_attempts=len(linking_attempts),
                completion_attempts=len(completion_attempts),
                rejection_reason="final_sql_not_bird_ex",
            )

        # Persist only traces whose final SQL satisfies BIRD EX.
        persist_results(best_completion.results, env.synthesis_dir)
        return QuestionRunOutcome(
            question_id=question_id,
            status="accepted",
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
    except Exception:
        logger.exception("[%s] Failed during batch generation", question_id)
        raise


async def batch_generate_traces_async(
    *,
    synthesis_dir: Path = Path("./synthesis"),  # pyright: ignore[reportCallInDefaultInitializer]
    output_dir: Path = Path("./synthesis/batch_outputs"),  # pyright: ignore[reportCallInDefaultInitializer]
    question_ids: list[str] | None = None,
    limit: int | None = None,
    shuffle: bool = False,
    config: BatchConfig | None = None,
) -> list[QuestionRunOutcome]:
    cfg = config or BatchConfig()
    _model_candidate_tiers(cfg)

    synthesis_dir = synthesis_dir.resolve()

    output_dir = output_dir.resolve()

    if config and not config.enable_schema_tools:
        output_dir = output_dir.with_name(output_dir.name + "_no_schema_tools")
    if config and not config.enable_run_sql:
        output_dir = output_dir.with_name(output_dir.name + "_no_run_sql")

    output_dir.mkdir(parents=True, exist_ok=True)
    previous_outcomes = _load_latest_outcomes(output_dir / "batch_outcomes.jsonl")

    plans_path = synthesis_dir / DEFAULT_PLANS_FILE
    bird_db_infos = db_metadata.load_or_create_db_metadata(datasets.BIRD_DB_TRAIN)
    db_env = DbEnvironment(bird_db_infos)
    search_env = SemanticSearchEnvironment()
    query_plans = [QueryPlan.model_validate_json(line) for line in plans_path.read_text().splitlines()]
    query_plans = [plan for plan in query_plans if len(plan.steps) <= 4]
    plans_by_id = {p.question_id: p for p in query_plans}

    exs = [
        ex
        for line in paths.DEFAULT_MERGED_POLISHED_TRAIN_PATH.read_text().splitlines()
        if "revisql" in (ex := models.ExampleEntry.model_validate_json(line)).original_question_id
        if ex.current_sql.sql is not None
        if ex.question_id in plans_by_id
    ]

    env = Environment(
        db_env=db_env,
        search_env=search_env,
        exs_by_id={ex.question_id: ex for ex in exs},
        query_plans_by_id=plans_by_id,
        synthesis_dir=output_dir,
    )

    # env = setup_environment(synthesis_dir=output_dir, plans_file=plans_path)

    resolved_question_ids = sorted(question_ids or env.exs_by_id.keys(), key=lambda qid: int(qid.rpartition("/")[-1]))

    if shuffle:
        random.shuffle(resolved_question_ids)

    if limit is not None:
        resolved_question_ids = resolved_question_ids[:limit]

    if not resolved_question_ids:
        logger.warning("No question ids to process.")
        return []

    logger.info(
        "Batch: %d questions | linking>=%.1f | completion>=%.1f | q=%d | candidates=%d | silence=%s",
        len(resolved_question_ids),
        cfg.linking_score_threshold,
        cfg.completion_score_threshold,
        cfg.question_concurrency,
        cfg.candidate_concurrency,
        cfg.silence_worker_output,
    )
    logger.info(
        "Model tiers=%s",
        " -> ".join(f"{model} x{candidate_count}" for model, candidate_count in _model_candidate_tiers(cfg)),
    )
    logger.info("Input synthesis_dir=%s", synthesis_dir)
    logger.info("Output dir=%s", output_dir)

    semaphore = asyncio.Semaphore(max(1, cfg.question_concurrency))
    candidate_semaphore = asyncio.Semaphore(max(1, cfg.candidate_concurrency))
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(exist_ok=True)
    question_log_paths = {
        question_id: logs_dir / f"{question_id.replace('/', '_').replace(' ', '_')}.log"
        for question_id in resolved_question_ids
    }
    outcome_persist_lock = asyncio.Lock()

    async def persist_one(outcome: QuestionRunOutcome) -> QuestionRunOutcome:
        # A long synthesis invocation can be interrupted between questions.
        # Persist every completed result immediately instead of losing the
        # whole invocation's progress at the final manifest write.
        async with outcome_persist_lock:
            _persist_outcomes([outcome], output_dir)
        return outcome

    async def run_one(question_id: str) -> QuestionRunOutcome:
        log_path = question_log_paths[question_id]
        previous = previous_outcomes.get(question_id, {})
        previous_status = previous.get("status")

        force_retry = previous_status in {"cancelled", "failed"}

        if not force_retry:
            if existing_outcome := _existing_rejected_outcome(
                previous_outcomes=previous_outcomes,
                question_id=question_id,
                config=cfg,
            ):
                if isinstance(previous_model := previous.get("model"), str):
                    existing_outcome.model = previous_model
                return await persist_one(existing_outcome)

            if existing_outcome := _existing_accepted_outcome(
                env=env,
                question_id=question_id,
                config=cfg,
            ):
                if isinstance(previous_model := previous.get("model"), str):
                    existing_outcome.model = previous_model
                if log_path.exists():
                    existing_outcome.log_path = str(log_path.relative_to(output_dir))
                return await persist_one(existing_outcome)

        with log_path.open("w", encoding="utf-8", buffering=1) as log_file:
            token = _TASK_STDOUT.set(log_file)
            try:
                async with semaphore:
                    question_db_env = DbEnvironment(bird_db_infos)
                    question_env = replace(env, db_env=question_db_env)
                    try:
                        outcome = await _process_question(
                            env=question_env,
                            question_id=question_id,
                            config=cfg,
                            candidate_semaphore=candidate_semaphore,
                        )
                    finally:
                        question_db_env.close()

                outcome.log_path = str(log_path.relative_to(output_dir))
                return await persist_one(outcome)

            except Exception as exc:
                traceback.print_exc(file=log_file)
                return await persist_one(
                    QuestionRunOutcome(
                        question_id=question_id,
                        status="failed",
                        model=cfg.model,
                        error="".join(traceback.format_exception(exc)),
                        log_path=str(log_path.relative_to(output_dir)),
                    )
                )
            finally:
                _TASK_STDOUT.reset(token)

    tasks = {
        asyncio.create_task(run_one(question_id), name=f"trace-generation:{question_id}"): question_id
        for question_id in resolved_question_ids
    }

    interrupted_error: asyncio.CancelledError | None = None
    failures: list[tuple[str, BaseException]] = []
    with _route_task_stdout(silence_fallback=cfg.silence_worker_output):
        try:
            done, pending = await asyncio.wait(tasks)
            failures = [
                (tasks[task], error) for task in done if not task.cancelled() if (error := task.exception()) is not None
            ]
        except asyncio.CancelledError as exc:
            # Ctrl-C cancels this coordinator task. Finish collecting task state
            # and persist it before propagating the interruption to the caller.
            interrupted_error = exc
            done = {task for task in tasks if task.done()}
            pending = set(tasks) - done
            logger.warning(
                "Interrupted; cancelling %d pending question task(s) before persisting outcomes", len(pending)
            )

        if failures or interrupted_error is not None:
            reason = "batch interruption" if interrupted_error is not None else "another question task failed"
            logger.error("Cancelling %d pending question task(s) after %s", len(pending), reason)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    outcomes_by_question_id: dict[str, QuestionRunOutcome] = {}
    cancellation_error = (
        "Cancelled after keyboard interruption."
        if interrupted_error is not None
        else "Cancelled after another question task failed."
    )
    for task, question_id in tasks.items():
        if task.cancelled():
            outcomes_by_question_id[question_id] = QuestionRunOutcome(
                question_id=question_id,
                status="cancelled",
                model=cfg.model,
                error=cancellation_error,
                log_path=str(question_log_paths[question_id].relative_to(output_dir)),
            )
            continue

        error = task.exception()
        if error is not None:
            outcomes_by_question_id[question_id] = QuestionRunOutcome(
                question_id=question_id,
                status="failed",
                model=cfg.model,
                error="".join(traceback.format_exception(error)),
                log_path=str(question_log_paths[question_id].relative_to(output_dir)),
            )
            continue

        outcomes_by_question_id[question_id] = task.result()

    outcomes = [outcomes_by_question_id[question_id] for question_id in resolved_question_ids]
    _persist_outcomes(outcomes, output_dir)

    accepted_count = sum(1 for outcome in outcomes if outcome.status == "accepted")
    rejected_count = sum(1 for outcome in outcomes if outcome.status == "rejected")
    skipped_count = sum(1 for outcome in outcomes if outcome.status == "skipped")
    failed_count = sum(1 for outcome in outcomes if outcome.status == "failed")
    cancelled_count = sum(1 for outcome in outcomes if outcome.status == "cancelled")

    logger.info(
        "Batch finished: accepted=%d rejected=%d skipped=%d failed=%d cancelled=%d",
        accepted_count,
        rejected_count,
        skipped_count,
        failed_count,
        cancelled_count,
    )

    if interrupted_error is not None:
        logger.warning("Batch interrupted; persisted outcomes to %s", output_dir / "batch_outcomes.jsonl")
        raise interrupted_error

    if failures:
        failed_ids = ", ".join(question_id for question_id, _ in failures)
        first_error = failures[0][1]
        raise RuntimeError(
            f"Trace generation failed for {len(failures)} question(s): {failed_ids}. "
            + f"Pending tasks were cancelled; all outcomes were persisted to {output_dir / 'batch_outcomes.jsonl'}."
        ) from first_error

    return outcomes


def batch_generate_traces(
    synthesis_dir: Path = Path("./synthesis"),  # pyright: ignore[reportCallInDefaultInitializer]
    output_dir: Path = Path("./synthesis/batch_outputs"),  # pyright: ignore[reportCallInDefaultInitializer]
    question_ids: list[str] | None = None,
    limit: int | None = None,
    shuffle: bool = False,
    config: BatchConfig | None = None,
) -> list[QuestionRunOutcome]:
    return asyncio.run(
        batch_generate_traces_async(
            synthesis_dir=synthesis_dir,
            output_dir=output_dir,
            question_ids=question_ids,
            limit=limit,
            shuffle=shuffle,
            config=config,
        )
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Batch trace generation with model fallback tiers")
    parser.add_argument(
        "--synthesis-dir",
        type=Path,
        default=Path("./synthesis"),
        help="Input synthesis directory containing plans file.",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=Path("./synthesis/batch_outputs"),
        help="Directory where selected traces are persisted.",
    )
    parser.add_argument(
        "--question-id",
        "-q",
        action="append",
        dest="question_ids",
        default=None,
        help="Specific question ID to process. Can be repeated.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N questions after filtering/shuffling.",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle question order before applying --limit.",
    )
    parser.add_argument(
        "--linking-threshold",
        type=float,
        default=80.0,
        help="Minimum schema-linking score to stop advancing through fallback model tiers.",
    )
    parser.add_argument(
        "--completion-threshold",
        type=float,
        default=60.0,  # 20 (valid SQL) + 40 (lenient match)
        help="Minimum full-completion score to stop advancing through fallback model tiers.",
    )

    parser.add_argument(
        "--question-concurrency",
        type=int,
        default=10,
        help="How many questions to process concurrently.",
    )
    parser.add_argument(
        "--candidate-concurrency",
        type=int,
        default=12,
        help="Maximum concurrent model workflows across all questions and retries.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_LLM_MODEL,
        help="Primary OpenRouter model ID used for schema linking and SQL generation.",
    )
    parser.add_argument(
        "--fallback-models",
        nargs="+",
        default=(),
        metavar="MODEL",
        help="Ordered fallback model IDs, used when no prior-tier candidate reaches its phase score threshold.",
    )
    parser.add_argument(
        "--fallback-candidates",
        nargs="+",
        type=int,
        default=(),
        metavar="COUNT",
        help="Parallel candidate count for each corresponding --fallback-models tier.",
    )
    parser.add_argument(
        "--no-schema-tools",
        "-S",
        action="store_false",
        dest="enable_schema_tools",
        help="Disable schema tools for the initial linking attempt when starting from scratch.",
    )
    parser.add_argument(
        "--no-run-sql",
        "-R",
        action="store_false",
        dest="enable_run_sql",
        help="Disable run_sql for the initial linking attempt when starting from scratch.",
    )

    parser.add_argument(
        "--no-silence-workers",
        action="store_false",
        dest="silence_worker_output",
        help="Do not globally suppress stdout (print output) during batch execution.",
    )
    parser.add_argument(
        "--no-skip-existing",
        action="store_false",
        dest="skip_existing_complete",
        help="Re-run questions even if a complete output trace already exists.",
    )
    parser.add_argument(
        "--retry-rejected",
        action="store_false",
        dest="skip_rejected_outcomes",
        help="Re-run questions whose latest batch outcome was rejected.",
    )
    parser.set_defaults(
        enable_schema_tools=True,
        enable_run_sql=True,
        skip_existing_complete=True,
        skip_rejected_outcomes=True,
        silence_worker_output=True,
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = BatchConfig(
        linking_score_threshold=args.linking_threshold,
        completion_score_threshold=args.completion_threshold,
        question_concurrency=max(1, args.question_concurrency),
        candidate_concurrency=max(1, args.candidate_concurrency),
        model=args.model,
        fallback_models=tuple(args.fallback_models),
        fallback_candidates=tuple(args.fallback_candidates),
        enable_schema_tools=args.enable_schema_tools,
        enable_run_sql=args.enable_run_sql,
        skip_existing_complete=args.skip_existing_complete,
        skip_rejected_outcomes=args.skip_rejected_outcomes,
        silence_worker_output=args.silence_worker_output,
    )

    try:
        _model_candidate_tiers(cfg)
    except ValueError as exc:
        _build_arg_parser().error(str(exc))

    outcomes = batch_generate_traces(
        synthesis_dir=args.synthesis_dir,
        output_dir=args.output_dir,
        question_ids=args.question_ids,
        limit=args.limit,
        shuffle=args.shuffle,
        config=cfg,
    )

    accepted = sum(1 for outcome in outcomes if outcome.status == "accepted")
    rejected = sum(1 for outcome in outcomes if outcome.status == "rejected")
    skipped = sum(1 for outcome in outcomes if outcome.status == "skipped")
    failed = sum(1 for outcome in outcomes if outcome.status == "failed")

    logger.info(
        "Summary: accepted=%d rejected=%d skipped=%d failed=%d",
        accepted,
        rejected,
        skipped,
        failed,
    )


if __name__ == "__main__":
    main()
