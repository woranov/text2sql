# trajectory evaluator. initially manually implemented with core metrics.
# later iterated with Codex.

from __future__ import annotations

import json
import logging
from argparse import ArgumentParser
from collections import Counter
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast

import pyarrow.parquet as pq
import sqlglot.errors
from tqdm.auto import tqdm

from sqlslm.agent.envs import CrossDbPool
from sqlslm.bird import datasets
from sqlslm.bird.databases import BirdDatabases
from sqlslm.bird.db_utils import execute_with_timeout, query_output_hash_bird_ex
from sqlslm.bird.ground_truths import GroundTruthResult, load_ground_truths
from sqlslm.logging import redirect_logging_to_tqdm
from sqlslm.models import Difficulty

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


class DatasetRow(TypedDict):
    question_id: str
    candidate_id: int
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
    with_self_consistency: NotRequired[dict[str, MajorityVoteEval | None]]
    source: str
    question_id: str
    candidate_id: int
    difficulty: NotRequired[Difficulty]
    trajectory_error: str | None
    total_agent_turns: int
    valid_reasoning_format_messages: int
    valid_answer_format: bool
    valid_sql: bool
    sql_error: str | None
    output_hash_ex: str | None
    failure_reason: FailureReason
    correct_answer: bool


class MajorityVoteEval(TypedDict):
    """Per-question result of self-consistency voting over candidate trajectories."""

    source: str
    question_id: str
    difficulty: NotRequired[Difficulty]
    candidate_limit: int
    population_candidate_ids: list[int]
    candidate_count: int
    valid_candidate_count: int
    abstained_candidate_count: int
    vote_key: str | None
    vote_key_type: Literal["result_hash_ex", "none"]
    vote_count: int
    vote_share: float
    strict_majority: bool
    tie: bool
    selection: Literal["result_hash_mode", "tie_break_lowest_candidate", "no_valid_result"]
    winner_candidate_ids: list[int]
    selected_candidate_id: int | None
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
    has_tool_calls = bool(message.get("tool_calls"))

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
    ground_truth: GroundTruthResult,
    databases: BirdDatabases,
    output_dir: Path,
    db_pool: CrossDbPool,
    sql_timeout_sec: float | None = 60.0,
) -> TrajectoryEval:
    result = _evaluation(
        source=output_dir,
        question_id=trajectory["question_id"],
        candidate_id=trajectory["candidate_id"],
        ground_truth=ground_truth,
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
        with db_pool.connection(databases.sqlite_path(ground_truth["db_id"])) as conn:
            query_result = execute_with_timeout(conn.cursor(), conn, answer_sql, timeout_sec=sql_timeout_sec)
        output_hash = query_output_hash_bird_ex(query_result)
        result["output_hash_ex"] = output_hash
        result["correct_answer"] = output_hash == ground_truth["output_hash_ex"]
    except Exception as e:
        logger.warning(f"SQL execution failed for: {answer_sql}\nError: {e}")
        result["sql_error"] = f"{type(e).__name__}: {e}"
        result["failure_reason"] = "sql_execution_error"
    return result


type TrajectoryKey = tuple[str, int]


def load_trajectories(parquet_paths: Iterable[Path]) -> dict[TrajectoryKey, DatasetRow]:
    """Load trajectories keyed by question and candidate."""
    trajectories: dict[TrajectoryKey, DatasetRow] = {}
    for parquet_path in parquet_paths:
        for raw_trajectory in pq.read_table(parquet_path).to_pylist():
            trajectory = cast(DatasetRow, raw_trajectory)
            question_id = trajectory["question_id"]
            candidate_id = trajectory["candidate_id"]
            if not isinstance(candidate_id, int) or candidate_id < 0:
                raise ValueError(f"Invalid candidate_id={candidate_id!r} for question_id={question_id!r}.")
            key = (question_id, candidate_id)
            if key in trajectories:
                raise ValueError(f"Duplicate trajectory for question_id={question_id!r}, candidate_id={candidate_id}.")
            trajectories[key] = trajectory
    return trajectories


def load_evaluations(path: Path) -> dict[TrajectoryKey, TrajectoryEval]:
    """Load candidate-level evaluation results for incremental rescoring."""
    evaluations: dict[TrajectoryKey, TrajectoryEval] = {}
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            entry = cast(TrajectoryEval, json.loads(line))
            key = (str(entry["question_id"]), int(entry["candidate_id"]))
            if key in evaluations:
                raise ValueError(f"Duplicate evaluation key {key!r} in {path}:{line_number}.")
            evaluations[key] = entry
    return evaluations


def is_sql_timeout(entry: TrajectoryEval) -> bool:
    """Return whether an evaluation failed due to a transient SQL timeout."""
    if entry.get("failure_reason") != "sql_execution_error":
        return False
    error = (entry.get("sql_error") or "").casefold()
    return "timeout" in error or "timed out" in error or "query execution exceeded" in error


def refresh_cached_evaluation(
    entry: TrajectoryEval,
    *,
    ground_truth: GroundTruthResult,
    source: Path,
) -> TrajectoryEval:
    """Refresh ground-truth-dependent fields without executing SQL again."""
    refreshed = cast(TrajectoryEval, dict(entry))
    refreshed.pop("with_self_consistency", None)
    refreshed["source"] = str(source)
    if "difficulty" in ground_truth:
        refreshed["difficulty"] = ground_truth["difficulty"]
    else:
        refreshed.pop("difficulty", None)
    output_hash = refreshed["output_hash_ex"]
    refreshed["correct_answer"] = output_hash is not None and output_hash == ground_truth["output_hash_ex"]
    return refreshed


def preserve_prior_successes_after_timeouts(
    evaluations: list[TrajectoryEval],
    *,
    cached_evaluations: dict[TrajectoryKey, TrajectoryEval],
    ground_truths: dict[str, GroundTruthResult],
    source: Path,
) -> int:
    """Replace fresh timeout failures with prior successful executions in place."""
    preserved = 0
    for index, entry in enumerate(evaluations):
        if not is_sql_timeout(entry):
            continue
        key = (str(entry["question_id"]), entry["candidate_id"])
        previous = cached_evaluations.get(key)
        if previous is None or is_sql_timeout(previous) or previous["output_hash_ex"] is None:
            continue
        evaluations[index] = refresh_cached_evaluation(
            previous,
            ground_truth=ground_truths[str(entry["question_id"])],
            source=source,
        )
        preserved += 1
    return preserved


def _evaluation(
    *,
    question_id: str,
    ground_truth: GroundTruthResult,
    source: Path,
    reason: Literal["missing_prediction", "trajectory_error"] | None = None,
    error: str | None = None,
    candidate_id: int,
) -> TrajectoryEval:
    result = TrajectoryEval(
        source=str(source),
        question_id=question_id,
        candidate_id=candidate_id,
        trajectory_error=error,
        total_agent_turns=0,
        valid_reasoning_format_messages=0,
        valid_answer_format=False,
        valid_sql=False,
        sql_error=None,
        output_hash_ex=None,
        failure_reason=reason,
        correct_answer=False,
    )
    if "difficulty" in ground_truth:
        result["difficulty"] = ground_truth["difficulty"]
    return result


def evaluate_trajectories(
    trajectories: dict[TrajectoryKey, DatasetRow],
    *,
    ground_truths: dict[str, GroundTruthResult],
    databases: BirdDatabases,
    output_dir: Path,
    candidate_ids: range,
    max_workers: int = 16,
    sql_timeout_sec: float | None = 60.0,
    cached_evaluations: dict[TrajectoryKey, TrajectoryEval] | None = None,
) -> list[TrajectoryEval]:
    if max_workers < 1:
        raise ValueError("max_workers must be positive")
    expected_keys = {(question_id, candidate_id) for question_id in ground_truths for candidate_id in candidate_ids}
    if unexpected := trajectories.keys() - expected_keys:
        raise ValueError(f"Unexpected trajectory keys: {sorted(unexpected)[:5]}.")
    cached_evaluations = cached_evaluations or {}
    unexpected_cached_keys = sorted(set(cached_evaluations) - expected_keys)
    if unexpected_cached_keys:
        raise ValueError(f"Cached evaluations contain unexpected keys: {unexpected_cached_keys[:5]}.")

    reusable = {
        key: refresh_cached_evaluation(
            entry,
            ground_truth=ground_truths[key[0]],
            source=output_dir,
        )
        for key, entry in cached_evaluations.items()
        if key in trajectories and not is_sql_timeout(entry)
    }
    out = list(reusable.values()) + [
        _evaluation(
            question_id=question_id,
            ground_truth=ground_truths[question_id],
            source=output_dir,
            reason="missing_prediction",
            error="No trajectory was produced for this dataset entry.",
            candidate_id=candidate_id,
        )
        for question_id, candidate_id in sorted(expected_keys - trajectories.keys())
    ]

    with CrossDbPool() as db_pool, ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_question_id = {
            executor.submit(
                eval_trajectory,
                trajectory,
                ground_truth=ground_truths[question_id],
                output_dir=output_dir,
                db_pool=db_pool,
                databases=databases,
                sql_timeout_sec=sql_timeout_sec,
            ): (question_id, candidate_id)
            for (question_id, candidate_id), trajectory in trajectories.items()
            if (question_id, candidate_id) not in reusable
        }

        for future in tqdm(as_completed(future_to_question_id), total=len(future_to_question_id), desc="Evaluating"):
            question_id, candidate_id = future_to_question_id[future]
            try:
                out.append(future.result())
            except Exception as exc:
                logger.exception("Evaluation failed for question_id=%s", question_id)
                out.append(
                    _evaluation(
                        question_id=question_id,
                        ground_truth=ground_truths[question_id],
                        source=output_dir,
                        reason="trajectory_error",
                        error=f"Evaluation failed: {type(exc).__name__}: {exc}",
                        candidate_id=candidate_id,
                    )
                )

    return sorted(out, key=lambda entry: (entry["question_id"], entry["candidate_id"]))


def _summarize(
    rows: Iterable[tuple[str | None, dict[str, int]]], metrics: Sequence[str]
) -> dict[str, dict[str, int | float]]:
    counts: dict[str, Counter[str]] = {"all": Counter(count=0)}
    for difficulty, stats in rows:
        counts["all"].update(stats)
        if difficulty is not None:
            counts.setdefault(difficulty, Counter()).update(stats)

    summary = {}
    for group, stats in counts.items():
        total = stats["count"]
        ratios = {f"{key}_ratio": stats[key] / total if total else 0.0 for key in metrics}
        summary[group] = {**stats, **ratios}
    return summary


def summarize_evaluations(out: Sequence[TrajectoryEval]) -> dict[str, dict[str, int | float]]:
    """Summarize the first candidate per question, grouped by BIRD difficulty when available."""
    primary: dict[str, TrajectoryEval] = {}
    for entry in out:
        qid = entry["question_id"]
        if qid not in primary or entry["candidate_id"] < primary[qid]["candidate_id"]:
            primary[qid] = entry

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
    return _summarize(((entry.get("difficulty"), stats_for_entry(entry)) for entry in primary.values()), ratio_stats)


def majority_vote_evaluations(
    out: Sequence[TrajectoryEval],
    *,
    ground_truths: dict[str, GroundTruthResult],
    candidate_limit: int | None = None,
) -> list[MajorityVoteEval]:
    """Choose one answer per question from multiple candidate trajectories.

    Voting is deliberately performed on BIRD's lenient execution-result hash
    (``output_hash_ex``), so equivalent SQL with different formatting or
    ordering receives the same vote.  Candidates with no valid, successfully
    executed answer abstain: invalid formats, unparseable SQL, trajectory
    errors, and SQL execution errors never become a vote key.  If no candidate
    has a result the question is recorded as an abstention.  Ties are resolved
    deterministically by the lowest candidate id and are marked as such in the
    output; this keeps a single selected answer without hiding the ambiguity.
    """
    if candidate_limit is not None and candidate_limit < 1:
        raise ValueError("candidate_limit must be positive or None.")
    population_candidate_ids = sorted({entry["candidate_id"] for entry in out})[:candidate_limit]
    candidate_limit = len(population_candidate_ids)
    grouped: dict[str, list[TrajectoryEval]] = {}
    for entry in out:
        if entry["candidate_id"] in population_candidate_ids:
            grouped.setdefault(entry["question_id"], []).append(entry)

    votes: list[MajorityVoteEval] = []
    for question_id in sorted(grouped):
        entries = sorted(grouped[question_id], key=lambda entry: entry["candidate_id"])
        ground_truth = ground_truths.get(question_id)
        if ground_truth is None:
            raise ValueError(f"No ground truth found for question_id={question_id!r}.")

        by_result: dict[str, list[TrajectoryEval]] = {}
        for entry in entries:
            result_hash = entry["output_hash_ex"]
            if result_hash is not None:
                by_result.setdefault(result_hash, []).append(entry)

        valid_count = sum(len(candidates) for candidates in by_result.values())
        abstained_count = len(entries) - valid_count
        if not by_result:
            votes.append(
                MajorityVoteEval(
                    source=entries[0]["source"],
                    question_id=question_id,
                    candidate_limit=candidate_limit,
                    population_candidate_ids=population_candidate_ids,
                    candidate_count=len(entries),
                    valid_candidate_count=0,
                    abstained_candidate_count=abstained_count,
                    vote_key=None,
                    vote_key_type="none",
                    vote_count=0,
                    vote_share=0.0,
                    strict_majority=False,
                    tie=False,
                    selection="no_valid_result",
                    winner_candidate_ids=[],
                    # vote1 is the unfiltered first candidate baseline.  Keep
                    # its identity even when it cannot cast an execution-result
                    # vote, so downstream evaluators see that exact attempt.
                    selected_candidate_id=entries[0]["candidate_id"] if candidate_limit == 1 else None,
                    correct_answer=False,
                )
            )
            continue

        highest_count = max(len(candidates) for candidates in by_result.values())
        tied_keys = [key for key, candidates in by_result.items() if len(candidates) == highest_count]
        # Candidate ids are stable across vLLM output chunks and independent of
        # Parquet ordering, making the tie-break reproducible.
        selected_key = min(tied_keys, key=lambda key: min(e["candidate_id"] for e in by_result[key]))
        winner_entries = by_result[selected_key]
        votes.append(
            MajorityVoteEval(
                source=entries[0]["source"],
                question_id=question_id,
                candidate_limit=candidate_limit,
                population_candidate_ids=population_candidate_ids,
                candidate_count=len(entries),
                valid_candidate_count=valid_count,
                abstained_candidate_count=abstained_count,
                vote_key=selected_key,
                vote_key_type="result_hash_ex",
                vote_count=highest_count,
                vote_share=highest_count / valid_count,
                strict_majority=highest_count * 2 > valid_count,
                tie=len(tied_keys) > 1,
                selection="tie_break_lowest_candidate" if len(tied_keys) > 1 else "result_hash_mode",
                winner_candidate_ids=[entry["candidate_id"] for entry in winner_entries],
                selected_candidate_id=min(entry["candidate_id"] for entry in winner_entries),
                correct_answer=selected_key == ground_truth["output_hash_ex"],
            )
        )

    for vote in votes:
        reference = ground_truths[vote["question_id"]]
        if "difficulty" in reference:
            vote["difficulty"] = reference["difficulty"]
    return votes


def summarize_majority_votes(votes: Sequence[MajorityVoteEval]) -> dict[str, dict[str, int | float]]:
    """Summarize voting for all questions and any available BIRD difficulty groups."""

    def stats_for_vote(vote: MajorityVoteEval) -> dict[str, int]:
        return {
            "count": 1,
            "candidate_count": vote["candidate_count"],
            "valid_candidate_count": vote["valid_candidate_count"],
            "abstained_candidate_count": vote["abstained_candidate_count"],
            "valid_vote": int(vote["valid_candidate_count"] > 0),
            "strict_majority": int(vote["strict_majority"]),
            "tie": int(vote["tie"]),
            "correct_answer": int(vote["correct_answer"]),
        }

    return _summarize(
        ((vote.get("difficulty"), stats_for_vote(vote)) for vote in votes),
        ("valid_vote", "strict_majority", "tie", "correct_answer"),
    )


def build_evaluation_summary(
    out: Sequence[TrajectoryEval],
    *,
    ground_truths: dict[str, GroundTruthResult],
    num_candidates: int,
) -> tuple[dict[str, object], dict[int, list[MajorityVoteEval]]]:
    """Combine first-candidate metrics and votes at each available candidate count."""
    primary_summary = summarize_evaluations(out)
    majority_votes_by_k = {
        candidate_limit: majority_vote_evaluations(
            out,
            ground_truths=ground_truths,
            candidate_limit=candidate_limit,
        )
        for candidate_limit in (1, 3, 5, 7)
        if candidate_limit <= num_candidates
    }
    majority_summaries_by_k = {
        candidate_limit: summarize_majority_votes(votes) for candidate_limit, votes in majority_votes_by_k.items()
    }
    summary_stats: dict[str, object] = {
        difficulty: {
            **stats,
            "with_self_consistency": {
                str(candidate_limit): (
                    majority_summaries_by_k[candidate_limit][difficulty]
                    if candidate_limit in majority_summaries_by_k
                    else None
                )
                for candidate_limit in (3, 5, 7)
            },
        }
        for difficulty, stats in primary_summary.items()
    }
    return summary_stats, majority_votes_by_k


def attach_self_consistency(out: Sequence[TrajectoryEval], votes_by_k: dict[int, list[MajorityVoteEval]]) -> None:
    """Attach question-level outcomes without changing candidate-level correctness."""
    indexed = {k: {vote["question_id"]: vote for vote in votes} for k, votes in votes_by_k.items()}
    for entry in out:
        entry["with_self_consistency"] = {str(k): indexed.get(k, {}).get(entry["question_id"]) for k in (1, 3, 5, 7)}


def evaluate_experiment(
    output_dir: Path,
    *,
    max_workers: int = 16,
    sql_timeout_sec: float | None = 60.0,
    write_outputs: bool = True,
    refresh_cached_only: bool = False,
    retry_sql_timeouts: bool = False,
    preserve_prior_on_timeout: bool = False,
) -> dict[str, object]:
    """Score saved development or test trajectories without importing the GPU inference stack."""
    config = json.loads((output_dir / "config.json").read_bytes())
    split = datasets.EvalSplit(config["dataset_name"])
    candidate_ids = range(config["num_candidates"])
    ground_truths = load_ground_truths(split)
    output_path = output_dir / "trajectory_evaluation.jsonl"
    if refresh_cached_only and (retry_sql_timeouts or preserve_prior_on_timeout):
        raise ValueError("A cached refresh cannot be combined with SQL execution options.")
    cached = (
        load_evaluations(output_path) if refresh_cached_only or retry_sql_timeouts or preserve_prior_on_timeout else {}
    )
    if refresh_cached_only:
        expected = {(qid, cid) for qid in ground_truths for cid in candidate_ids}
        if cached.keys() != expected:
            raise ValueError("Refreshing scores requires a complete evaluation for this split and candidate range.")
        out = [
            refresh_cached_evaluation(cached[key], ground_truth=ground_truths[key[0]], source=output_dir)
            for key in sorted(expected)
        ]
    else:
        paths = sorted(output_dir.glob("chunk_*.parquet"))
        if not paths:
            raise FileNotFoundError(f"No trajectory chunks in {output_dir}")
        trajectories = load_trajectories(paths)
        out = evaluate_trajectories(
            trajectories,
            ground_truths=ground_truths,
            output_dir=output_dir,
            candidate_ids=candidate_ids,
            databases=split.databases,
            max_workers=max_workers,
            sql_timeout_sec=sql_timeout_sec,
            cached_evaluations=cached if retry_sql_timeouts else None,
        )
        if preserve_prior_on_timeout:
            preserved = preserve_prior_successes_after_timeouts(
                out,
                cached_evaluations=cached,
                ground_truths=ground_truths,
                source=output_dir,
            )
            logger.info("Preserved %d prior successful evaluation(s) after fresh SQL timeout(s).", preserved)

    summary_stats, majority_votes_by_k = build_evaluation_summary(
        out,
        ground_truths=ground_truths,
        num_candidates=len(candidate_ids),
    )
    attach_self_consistency(out, majority_votes_by_k)
    if write_outputs:
        with output_path.open("w", encoding="utf-8") as f:
            for entry in out:
                f.write(json.dumps(entry) + "\n")
        with (output_dir / "majority_vote_evaluation.jsonl").open("w", encoding="utf-8") as f:
            for votes in majority_votes_by_k.values():
                for vote in votes:
                    f.write(json.dumps(vote) + "\n")
        (output_dir / "trajectory_evaluation_summary.json").write_text(json.dumps(summary_stats, indent=2))
        logger.info("Wrote candidate evaluations, votes and summary to %s", output_dir)
    return summary_stats


def main():
    parser = ArgumentParser(description="Evaluate saved SQLSLM trajectory Parquet files.")
    parser.add_argument("output_dir", type=Path, help="Directory containing the experiment outputs to evaluate.")
    parser.add_argument("--max-workers", type=int, default=16, help="Concurrent database evaluations.")
    timeout = parser.add_mutually_exclusive_group()
    timeout.add_argument("--sql-timeout", type=float, default=60.0, help="Per-query timeout in seconds.")
    timeout.add_argument("--no-sql-timeout", dest="sql_timeout", action="store_const", const=None)
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Evaluate and print the summary without writing result files.",
    )
    parser.add_argument(
        "--refresh-cached-only", action="store_true", help="Rescore saved SQL outcomes without executing queries."
    )
    parser.add_argument(
        "--retry-sql-timeouts",
        action="store_true",
        help=(
            "Reuse existing candidate evaluations, rerun only SQL timeout failures, "
            "and rebuild correctness and voting against the current ground truth."
        ),
    )
    parser.add_argument(
        "--preserve-prior-on-timeout",
        action="store_true",
        help="On full reevaluation, retain a prior successful result when fresh execution times out.",
    )
    args = parser.parse_args()

    summary = evaluate_experiment(
        args.output_dir,
        max_workers=args.max_workers,
        sql_timeout_sec=args.sql_timeout,
        write_outputs=not args.no_write,
        refresh_cached_only=args.refresh_cached_only,
        retry_sql_timeouts=args.retry_sql_timeouts,
        preserve_prior_on_timeout=args.preserve_prior_on_timeout,
    )
    if args.no_write:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
