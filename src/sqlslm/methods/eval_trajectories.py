import itertools
import json
import logging
from collections import Counter
from collections.abc import MutableMapping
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
    total_agent_turns: int
    messages: list[Message]
    error: str | None


class TrajectoryEval(TypedDict):
    source: str
    question_id: str
    difficulty: eval.Difficulty
    trajectory_error: str | None
    total_agent_turns: int
    valid_reasoning_format_messages: int
    valid_answer_format: bool
    valid_sql: bool
    sql_error: str | None
    correct_answer: bool


def has_valid_reasoning_tag(message: Message) -> tuple[bool, str | None]:
    content = message["content"].strip()
    if not ("<reasoning>" in content and "</reasoning>" in content):
        return False, None

    content_before_reasoning = content.split("<reasoning>")[0]
    if content_before_reasoning.strip():  # noqa: SIM103
        return False, None

    content_after_reasoning = content.split("</reasoning>")[1]

    reasoning_content = content.removeprefix("<reasoning>").removesuffix("</reasoning>").strip()

    has_answer = "```sql" in content_after_reasoning or "<answer>" in content_after_reasoning
    has_tool_calls = bool(message.get("tool_calls") or message.get("called_tools"))

    if not has_answer or has_tool_calls:
        return False, reasoning_content

    return True, reasoning_content


def has_valid_answer_tag(message: Message) -> tuple[bool, str | None]:
    content = message["content"]
    sql_content = None

    if "```sql" in content:
        post_sql = content.rsplit("```sql", 1)[1]
        if "```" in post_sql:
            sql_content = post_sql.split("```", 1)[0].strip()

    if not sql_content:
        return False, None

    if "<answer>" not in content or "</answer>" not in content:
        return False, sql_content

    answer_body = content.rsplit("<answer>", 1)[1].split("</answer>")[0].strip()

    if not answer_body.startswith("```sql") or not answer_body.endswith("```"):
        return False, sql_content

    parts = answer_body.rsplit("```sql", 1)
    before_sql = parts[0].strip()
    after_sql = parts[1].split("```", 1)[1].strip()

    if before_sql or after_sql:
        return False, sql_content

    return True, sql_content


def is_sql_parseable(sql: str) -> tuple[bool, str | None]:
    try:
        sqlglot.parse_one(sql)
        return True, None
    except sqlglot.errors.SqlglotError as e:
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
) -> TrajectoryEval:
    result = TrajectoryEval(
        source=str(config.output_dir),
        question_id=trajectory["question_id"],
        difficulty=ground_truth["difficulty"],
        trajectory_error=None,
        total_agent_turns=0,
        valid_reasoning_format_messages=0,
        valid_answer_format=False,
        valid_sql=False,
        sql_error=None,
        correct_answer=False,
    )

    if trajectory["error"]:
        result["trajectory_error"] = trajectory["error"]

    for message in trajectory["messages"]:
        if message["role"] != "assistant":
            continue
        result["total_agent_turns"] += 1
        valid_reasoning, _ = has_valid_reasoning_tag(message)
        result["valid_reasoning_format_messages"] += valid_reasoning

    last_message = next((msg for msg in reversed(trajectory["messages"]) if msg["role"] == "assistant"), None)
    if last_message:
        valid_answer, answer_sql = has_valid_answer_tag(last_message)
        result["valid_answer_format"] = valid_answer
        if answer_sql:
            parseable = is_sql_parseable(answer_sql)
            result["valid_sql"], result["sql_error"] = parseable
            if parseable:
                try:
                    db_path = str(
                        databases.databases_path / ground_truth["db_id"] / (ground_truth["db_id"] + ".sqlite")
                    )
                    conn = db_pool.acquire(db_path)
                    try:
                        cursor = conn.cursor()
                        query_result = execute_with_timeout(cursor, conn, answer_sql)
                        output_hash = query_output_hash_bird_ex(query_result)
                        result["correct_answer"] = output_hash == ground_truth["output_hash_ex"]
                    finally:
                        db_pool.release(db_path, conn)
                except Exception as e:
                    logger.warning(f"SQL execution failed for: {answer_sql}\nError: {e}")
                    result["sql_error"] = str(e)
    return result


type StatsDifficulty = Literal[eval.Difficulty, "all"]


def eval_icl_experiment(output_dir: Path):
    config = FullExperimentConfig.load(output_dir / "config.json")
    dataset = datasets.dataset_map[config.dataset_name]
    databases = dataset.databases

    def get_assert[T](val: T | None) -> T:
        assert val is not None
        return val

    dataset_entries = {ex.question_id: ex for ex in models.ExampleEntry.load_all(dataset.annotations_path)}
    try:
        dataset_ground_truths_list = eval.load_ground_truth_results_for_dataset(dataset)
    except FileNotFoundError:
        dataset_ground_truths_list = [
            eval.GroundTruthResult(
                question_id=ex.question_id,
                db_id=ex.db_id,
                SQL=get_assert(ex.current_sql.sql),
                evidence=ex.evidence or "",
                question=ex.question,
                output_hash=get_assert(ex.current_sql.result.output_hash),
                output_hash_ex=get_assert(ex.current_sql.result.output_hash_ex),
                difficulty=get_assert(ex.extra)["llm_structured_output"]["difficulty"],
            )
            for ex in dataset_entries.values()
        ]

    dataset_ground_truths = {gt["question_id"]: gt for gt in dataset_ground_truths_list}

    parquets = sorted(output_dir.glob("chunk_*.parquet"))
    trajectories = itertools.chain.from_iterable(pq.read_table(parquet).to_pylist() for parquet in parquets)

    out: list[TrajectoryEval] = []
    with CrossDbPool() as db_pool, ThreadPoolExecutor(max_workers=16) as executor:
        futures = [
            executor.submit(
                eval_trajectory,
                trajectory,
                ground_truth=dataset_ground_truths[trajectory["question_id"]],
                databases=databases,
                config=config,
                db_pool=db_pool,
            )
            for trajectory in trajectories
        ]

        for future in tqdm(as_completed(futures), total=config.progress.total, desc="Evaluating Trajectories"):
            out.append(future.result())

    output_path = output_dir / "trajectory_evaluation.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for entry in out:
            f.write(json.dumps(entry) + "\n")

    logger.info(f"Results written to: {output_path}")

    summary_stats = cast(
        MutableMapping[StatsDifficulty, MutableMapping[str, int | float]],
        {"all": Counter[str]()}
        | {cast(eval.Difficulty, difficulty): Counter[str]() for difficulty in ["simple", "moderate", "challenging"]},
    )

    for entry in out:
        difficulty = entry["difficulty"]
        summary_stats[difficulty].update(
            {
                "count": 1,
                "total_agent_turns": entry["total_agent_turns"],
                "valid_reasoning_format_messages": entry["valid_reasoning_format_messages"],
                "valid_answer_format": int(entry["valid_answer_format"]),
                "valid_sql": int(entry["valid_sql"]),
                "correct_answer": int(entry["correct_answer"]),
            }
        )
        summary_stats["all"].update(
            {
                "count": 1,
                "total_agent_turns": entry["total_agent_turns"],
                "valid_reasoning_format_messages": entry["valid_reasoning_format_messages"],
                "valid_answer_format": int(entry["valid_answer_format"]),
                "valid_sql": int(entry["valid_sql"]),
                "correct_answer": int(entry["correct_answer"]),
            }
        )

    for difficulty in tuple[StatsDifficulty, ...](("simple", "moderate", "challenging", "all")):
        summary_stats[difficulty] = totals = dict(summary_stats[difficulty])
        if not totals:
            continue

        with_ratio_stats = [
            "total_agent_turns",
            "valid_reasoning_format_messages",
            "valid_answer_format",
            "valid_sql",
            "correct_answer",
        ]
        count = totals.get("count", 0) or 1
        for stat in with_ratio_stats:
            totals[f"{stat}_ratio"] = (totals[stat] / count) if count else 0

    output_path_summary = output_dir / "trajectory_evaluation_summary.json"
    with output_path_summary.open("w", encoding="utf-8") as f:
        json.dump(summary_stats, f, indent=2)

    logger.info(f"Summary stats written to: {output_path_summary}")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path, help="Directory containing the experiment outputs to evaluate.")
    args = parser.parse_args()

    eval_icl_experiment(args.output_dir)


if __name__ == "__main__":
    main()
