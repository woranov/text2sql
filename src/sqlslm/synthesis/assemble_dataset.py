"""Export accepted raw teacher conversations as Qwen training examples."""

import argparse
import json
import logging
from collections.abc import Iterable, Mapping
from copy import deepcopy
from functools import cache
from pathlib import Path
from typing import Any

from sqlslm import models
from sqlslm.agent.conditions import Condition, add_condition_flags
from sqlslm.agent.db_schema import render_schema
from sqlslm.agent.prompts import format_user_prompt, render_sft_system_prompt
from sqlslm.agent.tools import TOOL_TYPES, AgentToolkit
from sqlslm.bird import databases, datasets, db_metadata
from sqlslm.training.sft import IGNORE_INDEX, tokenize_sft_example

from .schemas import StepResults
from .shared import DEFAULT_SYNTHESIS_PATH, load_outcomes, load_results
from .transcript import TERMINAL_TOOLS, reasoning, turns

logger = logging.getLogger(__name__)
DEFAULT_TOKENIZER = "qwen/Qwen3.5-9B"


def assemble_final_trace(results: StepResults) -> list[dict[str, Any]]:
    """Join the two stages of each objective, flushing reasoning at each student-visible tool call."""
    messages = []
    pending = []
    total = len(results.query_plan.steps)
    if not total or len(results.step_results) != total:
        raise ValueError(f"Incomplete trajectory for {results.question_id}.")

    for index, step in enumerate(results.step_results):
        if step.step_idx != index or step.sql_trace is None:
            raise ValueError(f"Missing objective {index + 1} for {results.question_id}.")
        for stage, terminal in ((step.linking_trace, "note_columns"), (step.sql_trace, "submit_sql")):
            complete = False
            for reply, observations in turns(stage.raw_messages):
                if complete:
                    raise ValueError(f"Unexpected response after {terminal} for {results.question_id}.")
                body = reasoning(reply)
                if not body:
                    raise ValueError(f"Invalid reasoning in {results.question_id}, message {reply.id}.")
                pending.append(body)

                call = reply.tool_calls[0]
                if call["name"] in TERMINAL_TOOLS:
                    if call["name"] != terminal:
                        raise ValueError(f"Unexpected stage completion for {results.question_id}.")
                    if terminal == "submit_sql" and call["args"]["sql"] != step.sql_trace.final_sql:
                        raise ValueError(f"Submitted and graded SQL differ for {results.question_id}.")
                    complete = True
                    continue

                messages.append(
                    {
                        "role": "assistant",
                        "content": "<reasoning>\n" + "\n\n".join(pending) + "\n</reasoning>",
                        "tool_calls": [
                            {
                                "type": "function",
                                "id": c["id"],
                                "function": {"name": c["name"], "arguments": deepcopy(c["args"])},
                            }
                            for c in reply.tool_calls
                        ],
                    }
                )
                pending.clear()
                for tool in observations:
                    messages.append(
                        {
                            "role": "tool",
                            "name": tool.name,
                            "tool_call_id": tool.tool_call_id,
                            "content": tool.text,
                        }
                    )
            if not complete:
                raise ValueError(f"Missing successful {terminal} for {results.question_id}.")

    # A draft inside reasoning can be the subject of a later review, even when it matches the answer.
    sql = results.step_results[-1].sql_trace.final_sql
    body = "\n\n".join(pending)
    messages.append(
        {
            "role": "assistant",
            "content": f"<reasoning>\n{body}\n</reasoning>\n\n<answer>\n```sql\n{sql}\n```\n</answer>",
        }
    )
    return messages


def _user_prompt(results: StepResults, example: models.TrainingExample, db_info: models.DbInfo) -> str:
    return format_user_prompt(
        schema=render_schema(db_info, results.condition.schema_detail),
        question=example.question,
        evidence=example.evidence if results.includes_evidence else None,
    )


@cache
def _tool_schemas(condition: Condition) -> list[dict[str, Any]]:
    toolkit = AgentToolkit([TOOL_TYPES[name] for name in condition.tools])
    return [tool.schema for tool in toolkit.get_simple_tools()]


def _assemble_rows(
    *,
    accepted_question_ids: Iterable[str],
    synthesis_dir: Path,
    condition: Condition | None = None,
    tokenizer: Any,
    tokenizer_name: str,
    examples_by_question_id: Mapping[str, models.TrainingExample],
    db_infos: models.DatabaseInfos,
) -> list[dict[str, Any]]:
    rows = []
    for question_id in sorted(accepted_question_ids, key=lambda qid: int(qid.rpartition("/")[-1])):
        results = load_results(question_id, synthesis_dir, condition)
        if results is None or results.question_id != question_id:
            raise ValueError(f"Missing or mismatched accepted trace for {question_id}.")
        example = examples_by_question_id[question_id]
        condition = results.condition
        tools = _tool_schemas(condition)
        names = [tool["function"]["name"] for tool in tools]
        messages = [
            {"role": "system", "content": render_sft_system_prompt(tools=names)},
            {"role": "user", "content": _user_prompt(results, example, db_infos.databases[example.db_id])},
            *assemble_final_trace(results),
        ]
        for message in messages:
            for call in message.get("tool_calls", []):
                if call["function"]["name"] not in names:
                    raise ValueError(f"Unavailable tool {call['function']['name']} for {question_id}.")

        tokenized = tokenize_sft_example(tokenizer, messages=messages, tools=tools)
        rows.append(
            {
                "question_id": question_id,
                "messages": messages,
                "tools": tools,
                "token_count": len(tokenized["input_ids"]),
                "assistant_token_count": sum(label != IGNORE_INDEX for label in tokenized["labels"]),
                "tokenizer": tokenizer_name,
            }
        )
    return rows


def _load_accepted_question_ids(manifest_path: Path) -> set[str]:
    outcomes = load_outcomes(manifest_path)
    return {qid for qid, row in outcomes.items() if row["status"] == "accepted"}


def assemble_fine_tuning_dataset(
    *,
    synthesis_dir: Path,
    condition: Condition | None = None,
    manifest_path: Path,
    output_path: Path,
    tokenizer_name: str = DEFAULT_TOKENIZER,
) -> Path:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Token counting requires transformers. Install the project's `local` dependency group."
        ) from exc

    accepted_question_ids = _load_accepted_question_ids(manifest_path)
    examples_by_question_id = {ex.question_id: ex for ex in datasets.load_training_examples()}
    db_infos = db_metadata.load_or_create_db_metadata(databases.TRAIN)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    rows = _assemble_rows(
        accepted_question_ids=accepted_question_ids,
        synthesis_dir=synthesis_dir,
        condition=condition,
        tokenizer=tokenizer,
        tokenizer_name=tokenizer_name,
        examples_by_question_id=examples_by_question_id,
        db_infos=db_infos,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_path.replace(output_path)

    logger.info(
        "Exported %d accepted trajectories (%d total tokens, longest sequence: %d tokens) to %s",
        len(rows),
        sum(row["token_count"] for row in rows),
        max((row["token_count"] for row in rows), default=0),
        output_path,
    )
    return output_path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Assemble accepted synthesis traces into a token-counted fine-tuning JSONL."
    )
    add_condition_flags(parser)
    parser.add_argument(
        "--synthesis-dir",
        type=Path,
        help="Exact trace directory. Defaults to synthesis/batch_outputs/<condition>.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Batch outcome manifest. Defaults to <synthesis-dir>/batch_outcomes.jsonl.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL path. Defaults to <synthesis-dir>/fine_tuning_traces.jsonl.",
    )
    parser.add_argument(
        "--tokenizer",
        default=DEFAULT_TOKENIZER,
        help="Hugging Face tokenizer used with its chat template for token counts.",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()

    condition = args.condition
    if args.synthesis_dir is None:
        condition = condition or Condition.ALL_TOOLS
        args.synthesis_dir = DEFAULT_SYNTHESIS_PATH / "batch_outputs" / condition
    synthesis_dir = args.synthesis_dir.resolve()
    manifest_path = args.manifest.resolve() if args.manifest else synthesis_dir / "batch_outcomes.jsonl"
    output_path = args.output.resolve() if args.output else synthesis_dir / "fine_tuning_traces.jsonl"
    assemble_fine_tuning_dataset(
        synthesis_dir=synthesis_dir,
        condition=condition,
        manifest_path=manifest_path,
        output_path=output_path,
        tokenizer_name=args.tokenizer,
    )


if __name__ == "__main__":
    main()
