import json
import logging
from argparse import ArgumentParser
from collections import Counter
from collections.abc import Iterable, MutableMapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast

import pyarrow.parquet as pq
import sqlglot.errors
from tqdm.auto import tqdm

from sqlslm import models
from sqlslm.bird import datasets, eval
from sqlslm.db_utils import execute_with_timeout, query_output_hash_bird_ex
from sqlslm.logging import redirect_logging_to_tqdm
from sqlslm.methods.envs import CrossDbPool

from .vllm import FullExperimentConfig

logger = logging.getLogger(__name__)


class CalledTool(TypedDict):
    id: str
    name: str
    arguments: str


class Message(TypedDict):
    role: str
    content: str
    tool_call_id: str | None
    tool_calls: NotRequired[list[CalledTool] | None]
    # temp backwards compatibility:
    called_tools: NotRequired[list[CalledTool] | None]


class DatasetRow(TypedDict):
    question_id: str
    candidate_id: NotRequired[int]
    total_agent_turns: int
    messages: list[Message]
    error: str | None


type FailureReason = (
    Literal[
        "missing_prediction",
        "trajectory_error",
        "invalid_answer_format",
        "invalid_sql",
        "sql_execution_error",
    ]
    | None
)


class TrajectoryEval(TypedDict):
    source: str
    question_id: str
    candidate_id: int
    difficulty: eval.Difficulty
    trajectory_error: str | None
    total_agent_turns: int
    valid_reasoning_format_messages: int
    valid_answer_format: bool
    valid_sql: bool
    sql_error: str | None
    failure_reason: FailureReason
    correct_answer: bool


def has_valid_reasoning_tag(message: Message) -> tuple[bool, str | None]:
    content = message["content"].strip()
    if not ("<reasoning>" in content and "</reasoning>" in content):
        return False, None

    content_before_reasoning, reasoning_and_after = content.split("<reasoning>", 1)
    if content_before_reasoning.strip():  # noqa: SIM103
        return False, None

    reasoning_content, content_after_reasoning = reasoning_and_after.split("</reasoning>", 1)
    reasoning_content = reasoning_content.strip()

    has_answer = "```sql" in content_after_reasoning or "<answer>" in content_after_reasoning
    has_tool_calls = bool(message.get("tool_calls") or message.get("called_tools"))

    if not has_answer or has_tool_calls:
        return False, reasoning_content

    return True, reasoning_content


def has_valid_answer_tag(message: Message) -> tuple[bool, str | None]:
    content = message["content"]
    if "<answer>" not in content or "</answer>" not in content:
        return False, None

    answer_body = content.rsplit("<answer>", 1)[1].split("</answer>")[0].strip()
    if not answer_body.startswith("```sql"):
        return False, None
    post_sql = answer_body.removeprefix("```sql")
    if "```" not in post_sql:
        return False, None
    sql_content, after_sql = post_sql.split("```", 1)
    sql_content = sql_content.strip()
    valid = bool(sql_content) and not after_sql.strip() and answer_body.endswith("```")
    return valid, sql_content or None


def is_sql_parseable(sql: str) -> tuple[bool, str | None]:
    try:
        sqlglot.parse_one(sql, dialect="sqlite")
        return True, None
    except (sqlglot.errors.SqlglotError, RecursionError) as e:
        logger.warning(f"SQL parsing failed for: {sql}\nError: {e}")
        return False, str(e)


@redirect_logging_to_tqdm
def eval_trajectory(
    trajectory: DatasetRow,
    *,
    ground_truth: eval.GroundTruthResult,
    databases: datasets.BirdDatabases,
    config: "FullExperimentConfig",
    db_pool: CrossDbPool,
    sql_timeout_sec: float | None = 60.0,
) -> TrajectoryEval:
    result = TrajectoryEval(
        source=str(config.output_dir),
        question_id=trajectory["question_id"],
        candidate_id=trajectory.get("candidate_id", 0),
        difficulty=ground_truth["difficulty"],
        trajectory_error=None,
        total_agent_turns=0,
        valid_reasoning_format_messages=0,
        valid_answer_format=False,
        valid_sql=False,
        sql_error=None,
        failure_reason=None,
        correct_answer=False,
    )

    if trajectory["error"]:
        result["trajectory_error"] = trajectory["error"]
        result["failure_reason"] = "trajectory_error"

    for message in trajectory["messages"]:
        if message["role"] != "assistant":
            continue
        result["total_agent_turns"] += 1
        valid_reasoning, _ = has_valid_reasoning_tag(message)
        result["valid_reasoning_format_messages"] += valid_reasoning

    last_message = next((msg for msg in reversed(trajectory["messages"]) if msg["role"] == "assistant"), None)
    if result["failure_reason"] == "trajectory_error":
        return result
    if last_message is None:
        result["failure_reason"] = "invalid_answer_format"
        return result

    valid_answer, answer_sql = has_valid_answer_tag(last_message)
    result["valid_answer_format"] = valid_answer
    if not valid_answer or answer_sql is None:
        result["failure_reason"] = "invalid_answer_format"
        return result

    parseable = is_sql_parseable(answer_sql)
    result["valid_sql"], result["sql_error"] = parseable
    if not parseable:
        result["failure_reason"] = "invalid_sql"
        return result

    try:
        db_path = str(databases.databases_path / ground_truth["db_id"] / (ground_truth["db_id"] + ".sqlite"))
        conn = db_pool.acquire(db_path)
        try:
            cursor = conn.cursor()
            query_result = execute_with_timeout(cursor, conn, answer_sql, timeout_sec=sql_timeout_sec)
            output_hash = query_output_hash_bird_ex(query_result)
            result["correct_answer"] = output_hash == ground_truth["output_hash_ex"]
        finally:
            db_pool.release(db_path, conn)
    except Exception as e:
        logger.warning(f"SQL execution failed for: {answer_sql}\nError: {e}")
        result["sql_error"] = f"{type(e).__name__}: {e}"
        result["failure_reason"] = "sql_execution_error"
    return result


type StatsDifficulty = Literal[eval.Difficulty, "all"]


def load_ground_truths(dataset: datasets.BirdDataset) -> dict[str, eval.GroundTruthResult]:
    def get_assert[T](val: T | None) -> T:
        if val is None:
            raise ValueError(f"Dataset {dataset.name} has incomplete ground-truth data.")
        return val

    dataset_entries = {str(ex.question_id): ex for ex in models.InferenceExample.load_all(dataset.annotations_path)}
    try:
        dataset_ground_truths_list = eval.load_ground_truth_results_for_dataset(dataset)
    except FileNotFoundError:
        refined_entries = models.ExampleEntry.load_all(dataset.annotations_path)
        dataset_ground_truths_list = [
            eval.GroundTruthResult(
                question_id=str(ex.question_id),
                db_id=ex.db_id,
                SQL=get_assert(ex.current_sql.sql),
                evidence=ex.evidence or "",
                question=ex.question,
                output_hash=get_assert(ex.current_sql.result.output_hash),
                output_hash_ex=get_assert(ex.current_sql.result.output_hash_ex),
                difficulty=get_assert(ex.extra)["llm_structured_output"]["difficulty"],
            )
            for ex in refined_entries
        ]
    if dataset_ground_truths_list and "difficulty" not in dataset_ground_truths_list[0]:
        difficulty_by_id = {
            str(entry["question_id"]): entry["difficulty"]
            for entry in models.load_json_records(datasets.BIRD_DEV_NEW.annotations_path)
        }
        dataset_ground_truths_list = [
            cast(
                eval.GroundTruthResult,
                {**entry, "difficulty": difficulty_by_id[str(entry["question_id"])]},
            )
            for entry in dataset_ground_truths_list
        ]
    ground_truths = {str(gt["question_id"]): gt for gt in dataset_ground_truths_list}
    if len(ground_truths) != len(dataset_ground_truths_list):
        raise ValueError(f"Dataset {dataset.name} has duplicate ground-truth question IDs.")
    if set(ground_truths) != set(dataset_entries):
        missing = sorted(set(dataset_entries) - set(ground_truths))
        unexpected = sorted(set(ground_truths) - set(dataset_entries))
        raise ValueError(
            f"Ground truths do not match dataset {dataset.name}: missing={missing[:5]}, unexpected={unexpected[:5]}."
        )
    return ground_truths


type TrajectoryKey = tuple[str, int]


def load_trajectories(parquet_paths: Iterable[Path]) -> dict[TrajectoryKey, DatasetRow]:
    """Load trajectories keyed by question and candidate, accepting legacy candidate-less rows."""
    trajectories: dict[TrajectoryKey, DatasetRow] = {}
    for parquet_path in parquet_paths:
        for raw_trajectory in pq.read_table(parquet_path).to_pylist():
            trajectory = cast(DatasetRow, raw_trajectory)
            question_id = trajectory["question_id"]
            candidate_id = trajectory.get("candidate_id", 0)
            if not isinstance(candidate_id, int) or candidate_id < 0:
                raise ValueError(f"Invalid candidate_id={candidate_id!r} for question_id={question_id!r}.")
            key = (question_id, candidate_id)
            if key in trajectories:
                raise ValueError(f"Duplicate trajectory for question_id={question_id!r}, candidate_id={candidate_id}.")
            trajectory["candidate_id"] = candidate_id
            trajectories[key] = trajectory
    return trajectories


def failed_evaluation(
    *,
    question_id: str,
    ground_truth: eval.GroundTruthResult,
    source: Path,
    reason: Literal["missing_prediction", "trajectory_error"],
    error: str,
    candidate_id: int = 0,
) -> TrajectoryEval:
    return TrajectoryEval(
        source=str(source),
        question_id=question_id,
        candidate_id=candidate_id,
        difficulty=ground_truth["difficulty"],
        trajectory_error=error,
        total_agent_turns=0,
        valid_reasoning_format_messages=0,
        valid_answer_format=False,
        valid_sql=False,
        sql_error=None,
        failure_reason=reason,
        correct_answer=False,
    )


def evaluate_trajectories(
    trajectories: dict[TrajectoryKey, DatasetRow],
    *,
    ground_truths: dict[str, eval.GroundTruthResult],
    databases: datasets.BirdDatabases,
    config: FullExperimentConfig,
    max_workers: int = 16,
    sql_timeout_sec: float | None = 60.0,
) -> list[TrajectoryEval]:
    if max_workers < 1:
        raise ValueError("max_workers must be positive")
    unexpected_ids = sorted({question_id for question_id, _ in trajectories} - set(ground_truths))
    if unexpected_ids:
        raise ValueError(f"Trajectories contain unexpected question IDs: {unexpected_ids[:5]}.")

    expected_keys = {
        (question_id, candidate_id)
        for question_id in ground_truths
        for candidate_id in range(config.candidate_start, config.candidate_start + config.num_candidates)
    }
    out = [
        failed_evaluation(
            question_id=question_id,
            ground_truth=ground_truths[question_id],
            source=config.output_dir,
            reason="missing_prediction",
            error="No trajectory was produced for this dataset entry.",
            candidate_id=candidate_id,
        )
        for question_id, candidate_id in sorted(expected_keys - set(trajectories))
    ]

    with CrossDbPool() as db_pool, ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_question_id = {
            executor.submit(
                eval_trajectory,
                trajectory,
                ground_truth=ground_truths[question_id],
                databases=databases,
                config=config,
                db_pool=db_pool,
                sql_timeout_sec=sql_timeout_sec,
            ): (question_id, candidate_id)
            for (question_id, candidate_id), trajectory in trajectories.items()
        }

        for future in tqdm(as_completed(future_to_question_id), total=len(future_to_question_id), desc="Evaluating"):
            question_id, candidate_id = future_to_question_id[future]
            try:
                out.append(future.result())
            except Exception as exc:
                logger.exception("Evaluation failed for question_id=%s", question_id)
                out.append(
                    failed_evaluation(
                        question_id=question_id,
                        ground_truth=ground_truths[question_id],
                        source=config.output_dir,
                        reason="trajectory_error",
                        error=f"Evaluation failed: {type(exc).__name__}: {exc}",
                        candidate_id=candidate_id,
                    )
                )

    return sorted(out, key=lambda entry: (entry["question_id"], entry["candidate_id"]))


def summarize_evaluations(out: Sequence[TrajectoryEval]) -> dict[StatsDifficulty, dict[str, int | float]]:
    summary_stats = cast(
        MutableMapping[StatsDifficulty, MutableMapping[str, int | float]],
        {"all": Counter[str]()}
        | {cast(eval.Difficulty, difficulty): Counter[str]() for difficulty in ["simple", "moderate", "challenging"]},
    )

    def stats_for_entry(entry: TrajectoryEval) -> dict[str, int]:
        failure_reason = entry["failure_reason"]
        return {
            "count": 1,
            "total_agent_turns": entry["total_agent_turns"],
            "valid_reasoning_format_messages": entry["valid_reasoning_format_messages"],
            "valid_answer_format": int(entry["valid_answer_format"]),
            "valid_sql": int(entry["valid_sql"]),
            "sql_execution_error": int(failure_reason == "sql_execution_error"),
            "trajectory_error": int(failure_reason == "trajectory_error"),
            "missing_prediction": int(failure_reason == "missing_prediction"),
            "invalid_answer_format": int(failure_reason == "invalid_answer_format"),
            "invalid_sql": int(failure_reason == "invalid_sql"),
            "correct_answer": int(entry["correct_answer"]),
        }

    for entry in out:
        entry_stats = stats_for_entry(entry)
        summary_stats[entry["difficulty"]].update(entry_stats)
        summary_stats["all"].update(entry_stats)

    ratio_stats = [
        "total_agent_turns",
        "valid_reasoning_format_messages",
        "valid_answer_format",
        "valid_sql",
        "sql_execution_error",
        "trajectory_error",
        "missing_prediction",
        "invalid_answer_format",
        "invalid_sql",
        "correct_answer",
    ]
    result: dict[StatsDifficulty, dict[str, int | float]] = {}
    for difficulty in tuple[StatsDifficulty, ...](("simple", "moderate", "challenging", "all")):
        totals = dict(summary_stats[difficulty])
        totals.setdefault("count", 0)
        count = int(totals.get("count", 0))
        for stat in ratio_stats:
            totals.setdefault(stat, 0)
            totals[f"{stat}_ratio"] = totals[stat] / count if count else 0.0
        result[difficulty] = totals
    return result


def evaluate_experiment(
    output_dir: Path,
    *,
    dataset: datasets.BirdDataset | None = None,
    trajectory_paths: Iterable[Path] | None = None,
    trajectory_glob: str = "chunk_*.parquet",
    max_workers: int = 16,
    sql_timeout_sec: float | None = 60.0,
    output_path: Path | None = None,
    summary_path: Path | None = None,
    write_outputs: bool = True,
) -> dict[StatsDifficulty, dict[str, int | float]]:
    """Evaluate a saved vLLM experiment.

    ``dataset`` can override the dataset recorded in ``config.json``. This is
    useful when evaluating trajectories against a separately selected BIRD
    annotation set. ``trajectory_paths`` supports callers that have a custom
    set of Parquet chunks; otherwise ``trajectory_glob`` is resolved below
    ``output_dir``. Set ``write_outputs=False`` for an in-memory evaluation.
    """
    config = FullExperimentConfig.load(output_dir / "config.json")
    dataset = dataset or datasets.dataset_map[config.dataset_name]
    ground_truths = load_ground_truths(dataset)
    paths = list(trajectory_paths) if trajectory_paths is not None else sorted(output_dir.glob(trajectory_glob))
    trajectories = load_trajectories(paths)
    out = evaluate_trajectories(
        trajectories,
        ground_truths=ground_truths,
        databases=dataset.databases,
        config=config,
        max_workers=max_workers,
        sql_timeout_sec=sql_timeout_sec,
    )

    summary_stats = summarize_evaluations(out)
    if write_outputs:
        output_path = output_path or output_dir / "trajectory_evaluation.jsonl"
        summary_path = summary_path or output_dir / "trajectory_evaluation_summary.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            for entry in out:
                f.write(json.dumps(entry) + "\n")
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary_stats, f, indent=2)
        logger.info("Results written to: %s", output_path)
        logger.info("Summary stats written to: %s", summary_path)
    return summary_stats


# Backwards compatibility for notebooks written before SFT adapter evaluation.
eval_icl_experiment = evaluate_experiment


def main():
    parser = ArgumentParser(description="Evaluate saved SQLSLM trajectory Parquet files.")
    parser.add_argument("output_dir", type=Path, help="Directory containing the experiment outputs to evaluate.")
    datasets.add_parser_dataset_arguments(parser, default=None)
    parser.add_argument(
        "--trajectory-glob",
        default="chunk_*.parquet",
        help="Glob relative to output_dir for trajectory chunks (default: %(default)s).",
    )
    parser.add_argument(
        "--trajectory-path",
        type=Path,
        action="append",
        help="Explicit trajectory Parquet path; repeat for multiple files. Overrides --trajectory-glob.",
    )
    parser.add_argument("--max-workers", type=int, default=16, help="Concurrent database evaluations.")
    timeout = parser.add_mutually_exclusive_group()
    timeout.add_argument("--sql-timeout", type=float, default=60.0, help="Per-query timeout in seconds.")
    timeout.add_argument("--no-sql-timeout", dest="sql_timeout", action="store_const", const=None)
    parser.add_argument("--output-path", type=Path, help="JSONL result path; defaults inside output_dir.")
    parser.add_argument("--summary-path", type=Path, help="Summary JSON path; defaults inside output_dir.")
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Evaluate and print the summary without writing result files.",
    )
    args = parser.parse_args()

    summary = evaluate_experiment(
        args.output_dir,
        dataset=args.dataset,
        trajectory_paths=args.trajectory_path,
        trajectory_glob=args.trajectory_glob,
        max_workers=args.max_workers,
        sql_timeout_sec=args.sql_timeout,
        output_path=args.output_path,
        summary_path=args.summary_path,
        write_outputs=not args.no_write,
    )
    if args.no_write:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
