from __future__ import annotations

import argparse
import asyncio
import logging
import os
import random
import sys
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import dotenv

from sqlslm import models
from sqlslm.bird import datasets, db_metadata, paths
from sqlslm.methods.envs import DbEnvironment, SemanticSearchEnvironment
from sqlslm.methods.synthesize.decomposition import QueryPlan

from .schema_linking import run_linking_step_async
from .schemas import Environment, LoadResultsFn, StepResults
from .shared import load_results, persist_results
from .sql_generation import run_sql_gen_step_async

dotenv.load_dotenv()

logger = logging.getLogger(__name__)


DEFAULT_PLANS_FILE = "plans_merged_train-polished-train.jsonl"
NEG_INF = float("-inf")


@dataclass(slots=True)
class CandidateAttempt:
    label: str
    score: float
    results: StepResults | None
    error: str | None


@dataclass(slots=True)
class QuestionRunOutcome:
    question_id: str
    status: Literal["ok", "skipped", "failed"]
    linking_score: float | None = None
    completion_score: float | None = None
    linking_attempts: int = 0
    completion_attempts: int = 0
    error: str | None = None


@dataclass(slots=True)
class BatchConfig:
    linking_score_threshold: float = 80.0
    completion_score_threshold: float = 60.0
    retry_candidates: int = 5
    question_concurrency: int = 1
    enable_schema_tools: bool = True
    enable_run_sql: bool = True
    skip_existing_complete: bool = True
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


@contextmanager
def _suppress_stdout(enabled: bool):
    if not enabled:
        yield
        return

    original_stdout = sys.stdout
    with open(os.devnull, "w") as devnull:
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = original_stdout


def _pick_best_attempt(attempts: list[CandidateAttempt], *, question_id: str, phase: str) -> CandidateAttempt:
    valid_attempts = [attempt for attempt in attempts if attempt.results is not None]
    if valid_attempts:
        return max(valid_attempts, key=lambda attempt: attempt.score)

    error_blocks = [
        f"[{attempt.label}]\n{attempt.error or 'No error details captured.'}" for attempt in attempts if attempt.error
    ]
    details = "\n\n".join(error_blocks) if error_blocks else "No candidate produced a usable result."
    raise RuntimeError(f"All {phase} candidates failed for {question_id}.\n{details}")


async def _complete_trace_from_seed(
    *,
    env: Environment,
    question_id: str,
    seed_results: StepResults,
    start_step: int,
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
            persist=False,
        )
        store.save(results)

        if step_idx < total_steps - 1:
            _, results = await run_linking_step_async(
                env=env,
                load_results_fn=load_results_fn,
                question_id=question_id,
                step=step_idx + 1,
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
) -> CandidateAttempt:
    label = f"linking-step-{step_idx}-cand-{attempt_idx}"

    try:
        store = InMemoryCheckpointStore(seed_results)
        _, results = await run_linking_step_async(
            env=env,
            load_results_fn=store.load_fn,
            question_id=question_id,
            step=step_idx,
            enable_schema_tools=enable_schema_tools,
            enable_run_sql=enable_run_sql,
            persist=False,
        )
        store.save(results)

        return CandidateAttempt(
            label=label,
            score=_linking_score(results, step_idx=step_idx),
            results=results,
            error=None,
        )

    except Exception:
        return CandidateAttempt(
            label=label,
            score=NEG_INF,
            results=None,
            error=traceback.format_exc(),
        )


async def _run_completion_candidate(
    *,
    env: Environment,
    question_id: str,
    seed_results: StepResults,
    start_step: int,
    attempt_idx: int,
    rerun_step0_linking_if_nonperfect: bool = False,
) -> CandidateAttempt:
    label = f"completion-from-{start_step}-cand-{attempt_idx}"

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
                persist=False,
            )
            relink_store.save(relinked_results)
            working_seed = relinked_results

        results = await _complete_trace_from_seed(
            env=env,
            question_id=question_id,
            seed_results=working_seed,
            start_step=start_step,
        )

        return CandidateAttempt(
            label=label,
            score=_completion_score(results),
            results=results,
            error=None,
        )

    except Exception:
        return CandidateAttempt(
            label=label,
            score=NEG_INF,
            results=None,
            error=traceback.format_exc(),
        )


async def _process_question(
    *,
    env: Environment,
    question_id: str,
    config: BatchConfig,
) -> QuestionRunOutcome:
    query_plan = env.query_plans_by_id[question_id]

    existing = load_results(question_id, env.synthesis_dir)
    if (
        config.skip_existing_complete
        and existing is not None
        and _is_complete_trace(existing, expected_steps=len(query_plan.steps))
    ):
        return QuestionRunOutcome(
            question_id=question_id,
            status="skipped",
            linking_score=_linking_score(existing, step_idx=0),
            completion_score=_completion_score(existing),
        )

    linking_attempts: list[CandidateAttempt] = []
    completion_attempts: list[CandidateAttempt] = []

    try:
        logger.info("[%s] Running initial schema-linking candidate", question_id)
        initial_linking = await _run_linking_candidate(
            env=env,
            question_id=question_id,
            seed_results=None,
            step_idx=0,
            attempt_idx=0,
            enable_schema_tools=config.enable_schema_tools,
            enable_run_sql=config.enable_run_sql,
        )
        linking_attempts.append(initial_linking)

        if initial_linking.score < config.linking_score_threshold:
            logger.info(
                "[%s] Initial linking score %.2f < %.2f; launching %d parallel retries",
                question_id,
                initial_linking.score,
                config.linking_score_threshold,
                config.retry_candidates,
            )
            extra_linking_attempts = await asyncio.gather(
                *[
                    _run_linking_candidate(
                        env=env,
                        question_id=question_id,
                        seed_results=None,
                        step_idx=0,
                        attempt_idx=i,
                        enable_schema_tools=config.enable_schema_tools,
                        enable_run_sql=config.enable_run_sql,
                    )
                    for i in range(1, config.retry_candidates + 1)
                ]
            )
            linking_attempts.extend(extra_linking_attempts)

        best_linking = _pick_best_attempt(linking_attempts, question_id=question_id, phase="schema-linking")
        assert best_linking.results is not None

        logger.info(
            "[%s] Selected linking candidate %s with score %.2f",
            question_id,
            best_linking.label,
            best_linking.score,
        )

        logger.info("[%s] Running initial full-trace completion candidate", question_id)
        initial_completion = await _run_completion_candidate(
            env=env,
            question_id=question_id,
            seed_results=best_linking.results,
            start_step=0,
            attempt_idx=0,
        )
        completion_attempts.append(initial_completion)

        if initial_completion.score < config.completion_score_threshold:
            should_rerun_step0_linking = _linking_score(best_linking.results, step_idx=0) < 100.0
            logger.info(
                "[%s] Initial completion score %.2f < %.2f; launching %d parallel retries%s",
                question_id,
                initial_completion.score,
                config.completion_score_threshold,
                config.retry_candidates,
                " with step-0 relinking" if should_rerun_step0_linking else "",
            )
            extra_completion_attempts = await asyncio.gather(
                *[
                    _run_completion_candidate(
                        env=env,
                        question_id=question_id,
                        seed_results=best_linking.results,
                        start_step=0,
                        attempt_idx=i,
                        rerun_step0_linking_if_nonperfect=should_rerun_step0_linking,
                    )
                    for i in range(1, config.retry_candidates + 1)
                ]
            )
            completion_attempts.extend(extra_completion_attempts)

        best_completion = _pick_best_attempt(completion_attempts, question_id=question_id, phase="full-completion")
        assert best_completion.results is not None

        # Persist only the selected final trace.
        persist_results(best_completion.results, env.synthesis_dir)

        logger.info(
            "[%s] Selected completion candidate %s with score %.2f",
            question_id,
            best_completion.label,
            best_completion.score,
        )

        return QuestionRunOutcome(
            question_id=question_id,
            status="ok",
            linking_score=best_linking.score,
            completion_score=best_completion.score,
            linking_attempts=len(linking_attempts),
            completion_attempts=len(completion_attempts),
        )

    except Exception:
        logger.exception("[%s] Failed during batch generation", question_id)
        return QuestionRunOutcome(
            question_id=question_id,
            status="failed",
            linking_score=None,
            completion_score=None,
            linking_attempts=len(linking_attempts),
            completion_attempts=len(completion_attempts),
            error=traceback.format_exc(),
        )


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

    synthesis_dir = synthesis_dir.resolve()

    output_dir = output_dir.resolve()

    if config and not config.enable_schema_tools:
        output_dir = output_dir.with_name(output_dir.name + "_no_schema_tools")
    if config and not config.enable_run_sql:
        output_dir = output_dir.with_name(output_dir.name + "_no_run_sql")

    output_dir.mkdir(parents=True, exist_ok=True)

    plans_path = synthesis_dir / DEFAULT_PLANS_FILE
    db_env = DbEnvironment(db_metadata.load_or_create_db_metadata(datasets.BIRD_DB_TRAIN))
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
        "Batch start: %d questions | linking>=%.1f | completion>=%.1f | retries=%d | q_concurrency=%d | silence=%s",
        len(resolved_question_ids),
        cfg.linking_score_threshold,
        cfg.completion_score_threshold,
        cfg.retry_candidates,
        cfg.question_concurrency,
        cfg.silence_worker_output,
    )
    logger.info("Input synthesis_dir=%s", synthesis_dir)
    logger.info("Output dir=%s", output_dir)

    semaphore = asyncio.Semaphore(max(1, cfg.question_concurrency))

    async def run_one(question_id: str) -> QuestionRunOutcome:
        async with semaphore:
            return await _process_question(env=env, question_id=question_id, config=cfg)

    with _suppress_stdout(cfg.silence_worker_output):
        outcomes = await asyncio.gather(*(run_one(question_id) for question_id in resolved_question_ids))

    ok_count = sum(1 for outcome in outcomes if outcome.status == "ok")
    skipped_count = sum(1 for outcome in outcomes if outcome.status == "skipped")
    failed_count = sum(1 for outcome in outcomes if outcome.status == "failed")

    logger.info(
        "Batch finished: ok=%d skipped=%d failed=%d",
        ok_count,
        skipped_count,
        failed_count,
    )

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
    parser = argparse.ArgumentParser(description="Batch trace generation with retry + parallel candidates")
    parser.add_argument(
        "--synthesis-dir",
        type=Path,
        default=Path("./synthesis"),
        help="Input synthesis directory containing plans file.",
    )
    parser.add_argument(
        "--output-dir",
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
        help="Minimum schema-linking score to avoid parallel retries.",
    )
    parser.add_argument(
        "--completion-threshold",
        type=float,
        default=60.0,  # 20 (valid SQL) + 40 (lenient match)
        help="Minimum full-completion score to avoid parallel retries.",
    )
    parser.add_argument(
        "--retry-candidates",
        type=int,
        default=5,
        help="Number of parallel retry candidates when a stage is below threshold.",
    )
    parser.add_argument(
        "--question-concurrency",
        type=int,
        default=10,
        help="How many questions to process concurrently.",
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
    parser.set_defaults(
        enable_schema_tools=True,
        enable_run_sql=True,
        skip_existing_complete=True,
        silence_worker_output=True,
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = BatchConfig(
        linking_score_threshold=args.linking_threshold,
        completion_score_threshold=args.completion_threshold,
        retry_candidates=max(0, args.retry_candidates),
        question_concurrency=max(1, args.question_concurrency),
        enable_schema_tools=args.enable_schema_tools,
        enable_run_sql=args.enable_run_sql,
        skip_existing_complete=args.skip_existing_complete,
        silence_worker_output=args.silence_worker_output,
    )

    outcomes = batch_generate_traces(
        synthesis_dir=args.synthesis_dir,
        output_dir=args.output_dir,
        question_ids=args.question_ids,
        limit=args.limit,
        shuffle=args.shuffle,
        config=cfg,
    )

    ok = sum(1 for outcome in outcomes if outcome.status == "ok")
    skipped = sum(1 for outcome in outcomes if outcome.status == "skipped")
    failed = sum(1 for outcome in outcomes if outcome.status == "failed")

    logger.info("Summary: ok=%d skipped=%d failed=%d", ok, skipped, failed)


if __name__ == "__main__":
    main()
