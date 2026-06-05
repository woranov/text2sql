import logging
from typing import NotRequired, TypedDict

import pyarrow.parquet as pq
import sqlglot.errors

from sqlslm import models
from sqlslm.bird import datasets, eval, paths
from sqlslm.db_utils import connect_readonly, query_output_hash_bird_ex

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
    question_id: str
    difficulty: eval.Difficulty
    error: str | None
    total_agent_turns: int
    valid_reasoning_format_messages: int
    valid_answer_format: bool
    valid_sql: bool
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
    if not ("<answer>" in content and "</answer>" in content):
        return False, None

    answer_content = content.split("<answer>")[1].split("</answer>")[0].strip()
    if not answer_content:
        return False, None

    if not answer_content.startswith("```sql") or not answer_content.endswith("```"):
        logger.warning(f"Answer content does not start with ```sql or end with ```: {answer_content}")

    has_sql_block = "```sql" in answer_content and "```" in answer_content
    if not has_sql_block:
        return False, None

    sql_content = answer_content.split("```sql")[1].split("```")[0].strip()
    if not sql_content:
        return False, None

    before_sql_block = answer_content.split("```sql")[0]
    after_sql_block = answer_content.split("```")[1]
    is_valid = not before_sql_block.strip() and not after_sql_block.strip()

    return is_valid, sql_content


def is_sql_parseable(sql: str) -> bool:
    try:
        sqlglot.parse_one(sql)
        return True
    except sqlglot.errors.SqlglotError as e:
        logger.warning(f"SQL parsing failed for: {sql}\nError: {e}")
        return False


def eval_trajectory(trajectory: DatasetRow, ground_truth: eval.GroundTruthResult, databases: datasets.BirdDatabases):
    result = TrajectoryEval(
        question_id=trajectory["question_id"],
        difficulty=ground_truth["difficulty"],
        error=None,
        total_agent_turns=0,
        valid_reasoning_format_messages=0,
        valid_answer_format=False,
        valid_sql=False,
        correct_answer=False,
    )

    if trajectory["error"]:
        result["error"] = trajectory["error"]

    for message in trajectory["messages"]:
        if message["role"] != "assistant":
            continue
        result["total_agent_turns"] += 1
        valid_reasoning, _ = has_valid_reasoning_tag(message)
        result["valid_reasoning_format_messages"] += valid_reasoning

    last_message = next((msg for msg in reversed(trajectory["messages"]) if msg["role"] == "assistant"), None)
    if last_message:
        valid_answer, answer_sql = has_valid_answer_tag(last_message)
        if not answer_sql:
            logger.warning(f"Message with valid answer tag did not yield SQL content: {last_message['content']}")
        result["valid_answer_format"] = valid_answer
        if answer_sql:
            parseable = is_sql_parseable(answer_sql)
            result["valid_sql"] = parseable
            if parseable:
                try:
                    with connect_readonly(
                        databases.databases_path / ground_truth["db_id"] / (ground_truth["db_id"] + ".sqlite")
                    ) as conn:
                        cursor = conn.cursor()
                        cursor.execute(answer_sql)
                        result_set = cursor.fetchall()
                        output_hash = query_output_hash_bird_ex(result_set)
                        result["correct_answer"] = output_hash == ground_truth["output_hash_ex"]
                except Exception as e:
                    logger.warning(f"SQL execution failed for: {answer_sql}\nError: {e}")
    return result


# 1. Read the Parquet file back into a PyArrow Table
table = pq.read_table("./chunk_0000.parquet")

# 2. Convert to standard Python lists and dictionaries for easy access
records: list[DatasetRow] = table.to_pylist()

train_dataset = datasets.BIRD_TRAIN_REVISQL
examples = [
    ex
    for ex in (
        models.ExampleEntry.model_validate_json(line)
        for line in paths.DEFAULT_MERGED_REFINED_PATH.read_text(encoding="utf-8").splitlines()
    )
]
examples_as_ground_truths = [
    eval.GroundTruthResult(
        question_id=ex.question_id,
        db_id=ex.db_id,
        SQL=ex.current_sql.sql,
        evidence=ex.evidence or "",
        question=ex.question,
        output_hash=ex.current_sql.result.output_hash,
        output_hash_ex=ex.current_sql.result.output_hash_ex,
        difficulty=ex.extra["llm_structured_output"]["difficulty"],
    )
    for ex in examples
]
# ground_truths = eval.load_ground_truth_results_for_dataset(train_dataset)
databases = train_dataset.databases


def _eval_trajectory(t: DatasetRow):
    t_ground_truth = next(gt for gt in examples_as_ground_truths if gt["question_id"] == t["question_id"])
    return eval_trajectory(t, t_ground_truth, databases)
