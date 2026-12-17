"""Classify SQL errors for a canonical trajectory evaluation.

python -m sqlslm.evaluation.classify_errors --help
"""

# classifier for error taxonomy (./error_taxonomy.py), created by Codex.

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import Field

from sqlslm.agent.db_schema import get_detailed_schema_info
from sqlslm.bird import datasets
from sqlslm.bird.db_metadata import load_or_create_db_metadata
from sqlslm.bird.db_utils import connect_readonly, execute_with_timeout, query_output_hash_bird_ex
from sqlslm.bird.ground_truths import load_ground_truths
from sqlslm.evaluation.error_taxonomy import Assessment, StrictModel, classification_prompt
from sqlslm.evaluation.eval_trajectories import has_valid_answer_tag, load_trajectories

DEFAULT_MODEL = "gpt-5.6-luna"
COMPARISON_POLICY = (
    "Numeric-normalized unordered row-set hash; ignores duplicate rows and row order, preserves column order. "
    "This comparator alone cannot detect missing DISTINCT, wrong ordering, or an incorrect shared gold answer. "
    "Outputs include the first rows up to the configured cap; truncation is explicit. "
    "Schema examples are not exhaustive value domains. Generic database-integrity checks are supplied, "
    "but no case-specific diagnostic queries were run."
)


class Case(StrictModel):
    case_id: str
    question: str
    evidence: str = ""
    schema_text: str
    predicted_sql: str | None
    reference_sql: str
    execution: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)

    def payload(self) -> dict[str, Any]:
        # Model/checkpoint/run labels and old judgments stay local.
        return {
            "question": self.question,
            "evidence": self.evidence,
            "schema": self.schema_text,
            "predicted_sql": self.predicted_sql,
            "reference_sql": self.reference_sql,
            "execution": self.execution,
        }


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def probe(db: Path, sql: str | None, timeout: float = 30, output_rows: int = 50) -> dict[str, Any]:
    if not sql:
        return {"status": "missing_sql"}
    conn = connect_readonly(db)
    try:
        conn.execute("PRAGMA query_only=ON")
        cursor = conn.cursor()
        rows = execute_with_timeout(cursor, conn, sql, timeout_sec=timeout)
        if cursor.description is None:
            return {"status": "no_result_set"}
        return {
            "status": "ok",
            "columns": [c[0] for c in cursor.description],
            "row_count": len(rows),
            "rows": rows[:output_rows],
            "rows_truncated": len(rows) > output_rows,
            "set_hash": query_output_hash_bird_ex(rows),
        }
    except TimeoutError as exc:
        return {"status": "timeout", "error": str(exc)}
    except sqlite3.Error as exc:
        return {"status": "error", "error": str(exc)}
    finally:
        conn.close()


def probe_database_integrity(db: Path, timeout: float = 30) -> dict[str, Any]:
    """Return basic SQLite integrity facts without interpreting a particular case."""
    conn = connect_readonly(db)
    try:
        conn.execute("PRAGMA query_only=ON")
        cursor = conn.cursor()
        foreign_keys = execute_with_timeout(cursor, conn, "PRAGMA foreign_keys", timeout_sec=timeout)
        violations = execute_with_timeout(cursor, conn, "PRAGMA foreign_key_check", timeout_sec=timeout)
        violations_by_table = Counter(str(row[0]) for row in violations)
        return {
            "status": "ok",
            "foreign_keys_enabled": bool(foreign_keys[0][0]) if foreign_keys else None,
            "foreign_key_violation_count": len(violations),
            "foreign_key_violations_by_table": dict(sorted(violations_by_table.items())),
        }
    except TimeoutError as exc:
        return {"status": "timeout", "error": str(exc)}
    except sqlite3.Error as exc:
        return {"status": "error", "error": str(exc)}
    finally:
        conn.close()


def _selected_votes(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    """Each candidate repeats the same question-level vote. Read it once per question."""
    selected = {}
    seen = set()
    for row in read_jsonl(args.evaluation):
        qid = str(row["question_id"])
        if qid in seen or (args.question_id and qid not in args.question_id):
            continue
        seen.add(qid)
        vote = row["with_self_consistency"].get(str(args.vote_population))
        if vote is None:
            raise ValueError(f"Question {qid} has no voting outcome for k={args.vote_population}.")
        if not vote["correct_answer"]:
            selected[qid] = vote
            if args.limit and len(selected) == args.limit:
                break
    return selected


def prepare_cases(args: argparse.Namespace, votes: dict[str, dict[str, Any]]) -> list[Case]:
    config = json.loads((args.evaluation.parent / "config.json").read_bytes())
    split = datasets.EvalSplit(config["dataset_name"])
    questions = load_ground_truths(split, question_ids=set(votes))
    metadata = load_or_create_db_metadata(split.databases)
    schemas = {
        db_id: get_detailed_schema_info(metadata.databases[db_id]) for db_id in {q["db_id"] for q in questions.values()}
    }

    paths = sorted(args.evaluation.parent.glob("chunk_*.parquet"))
    trajectories = load_trajectories(paths)

    probe_cache: dict[tuple[str, str | None], dict[str, Any]] = {}
    integrity_cache: dict[str, dict[str, Any]] = {}
    cases: list[Case] = []

    for question_id, vote in votes.items():
        candidate_id = vote["selected_candidate_id"]
        predicted_sql = None

        if candidate_id is not None:
            trajectory = trajectories.get((question_id, candidate_id))
            if trajectory is None:
                raise ValueError(f"Missing trajectory for question {question_id}, candidate {candidate_id}.")

            assistant = next((m for m in reversed(trajectory["messages"]) if m["role"] == "assistant"), None)
            if assistant is not None:
                valid, sql = has_valid_answer_tag(assistant)
                if valid:
                    predicted_sql = sql

        question = questions[question_id]
        database_id = question["db_id"]
        database_path = split.databases.sqlite_path(database_id)
        if not database_path.is_file():
            raise FileNotFoundError(database_path)

        execution: dict[str, Any] = {}
        sql_by_role = {
            "prediction": predicted_sql,
            "reference": question["SQL"],
        }
        for role, sql in sql_by_role.items():
            cache_key = (str(database_path), sql)
            if cache_key not in probe_cache:
                probe_cache[cache_key] = probe(database_path, sql, args.timeout, args.output_rows)
            execution[role] = probe_cache[cache_key]

        prediction_execution = execution["prediction"]
        reference_execution = execution["reference"]
        prediction_hash = prediction_execution.get("set_hash")
        reference_hash = reference_execution.get("set_hash")

        if prediction_hash and reference_hash:
            execution["set_result_match"] = prediction_hash == reference_hash
        else:
            execution["set_result_match"] = None
        execution["comparison_policy"] = COMPARISON_POLICY
        database_cache_key = str(database_path)
        if database_cache_key not in integrity_cache:
            integrity_cache[database_cache_key] = probe_database_integrity(database_path, args.timeout)
        execution["database_integrity"] = integrity_cache[database_cache_key]

        cases.append(
            Case(
                case_id=f"{question_id}:k{args.vote_population}",
                question=question["question"],
                evidence=question.get("evidence") or "",
                schema_text=schemas[database_id],
                predicted_sql=predicted_sql,
                reference_sql=question["SQL"],
                execution=execution,
                provenance={
                    "question_id": question_id,
                    "db_id": database_id,
                    "candidate_id": candidate_id,
                    "vote_population": args.vote_population,
                },
            )
        )

    return cases


def validate_evidence(case: Case, assessment: Assessment) -> None:
    payload = case.payload()
    for finding in assessment.findings:
        for evidence in finding.evidence:
            text = payload[evidence.source]
            if not isinstance(text, str):
                text = canonical_json(text)

            normalized_quote = "".join(evidence.quote.split())
            normalized_source = "".join(text.split())
            if normalized_quote not in normalized_source:
                raise ValueError(f"Ungrounded evidence quote for {finding.code}/{evidence.source}")

    if not case.predicted_sql and assessment.verdict != "out_of_scope":
        raise ValueError("A missing submitted query is outside the SQL taxonomy.")


async def classify(
    case: Case,
    client: Any,
    model: str,
    effort: str,
    max_tokens: int,
    attempts: int = 3,
) -> dict[str, Any]:
    if not case.predicted_sql:
        assessment = Assessment(
            verdict="out_of_scope",
            findings=[],
            uncertainties=[],
            summary="No selected SQL query; classify the agent failure separately.",
        )
        return {"status": "ok", "assessment": assessment.model_dump()}

    error = "Incomplete or refused response."
    for _ in range(attempts):
        try:
            response = await client.responses.parse(
                model=model,
                reasoning={"effort": effort},
                max_output_tokens=max_tokens,
                store=False,
                input=[
                    {"role": "system", "content": classification_prompt()},
                    {"role": "user", "content": canonical_json(case.payload())},
                ],
                text_format=Assessment,
            )
            if response.status != "completed" or response.output_parsed is None:
                error = "Incomplete or refused response."
                continue

            validate_evidence(case, response.output_parsed)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            continue
        return {"status": "ok", "assessment": response.output_parsed.model_dump(mode="json")}
    return {"status": "error", "error": error}


def compact_record(case: Case, args: argparse.Namespace, result: dict[str, Any]) -> dict[str, Any]:
    record = {
        "case_id": case.case_id,
        "question_id": case.provenance["question_id"],
        "db_id": case.provenance["db_id"],
        "candidate_id": case.provenance["candidate_id"],
        "vote_population": case.provenance["vote_population"],
        "model": args.model,
        "reasoning_effort": args.effort,
        "status": result["status"],
    }
    if result["status"] == "ok":
        record["assessment"] = result["assessment"]
    else:
        record["error"] = result["error"]
    return record


def write_records(path: Path, records: dict[str, dict[str, Any]]) -> None:
    def sort_key(record: dict[str, Any]) -> tuple[int, str]:
        question_id = str(record["question_id"])
        return (int(question_id), "") if question_id.isdigit() else (2**63 - 1, question_id)

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        for record in sorted(records.values(), key=sort_key):
            stream.write(canonical_json(record) + "\n")
    temporary.replace(path)


def summary(records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    verdicts: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    failed = 0
    for row in records.values():
        if row["status"] != "ok":
            failed += 1
            continue
        assessment = Assessment.model_validate(row["assessment"])
        verdicts[assessment.verdict] += 1
        labels.update(finding.code.value for finding in assessment.findings)
    return {
        "classified": sum(verdicts.values()),
        "failed": failed,
        "verdicts": dict(verdicts),
        "labels": dict(labels),
    }


def write_summary(path: Path, records: dict[str, dict[str, Any]]) -> None:
    path.write_text(json.dumps(summary(records), indent=2) + "\n")


async def run(args: argparse.Namespace) -> None:
    votes = _selected_votes(args)
    output = args.evaluation.parent / "error_classification.jsonl"
    summary_output = output.with_name("error_classification_summary.json")
    records = {row["case_id"]: row for row in read_jsonl(output)} if output.exists() else {}

    # A limited run must leave classifications outside its selection alone.
    if not args.limit and not args.question_id:
        records = {
            key: row
            for key, row in records.items()
            if row["vote_population"] != args.vote_population or str(row["question_id"]) in votes
        }

    pending = {}
    for qid, vote in votes.items():
        case_id = f"{qid}:k{args.vote_population}"
        previous = records.get(case_id)
        if (
            not previous
            or previous["status"] != "ok"
            or previous["model"] != args.model
            or previous["reasoning_effort"] != args.effort
            or previous["candidate_id"] != vote["selected_candidate_id"]
        ):
            records.pop(case_id, None)
            pending[qid] = vote

    if args.dry_run:
        print(canonical_json({"cases": len(votes), "pending": len(pending), "model": args.model}))
        return
    if not pending:
        write_records(output, records)
        write_summary(summary_output, records)
        return

    from openai import AsyncOpenAI

    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY in the environment or repository .env.")

    cases = prepare_cases(args, pending)
    semaphore = asyncio.Semaphore(args.concurrency)

    async with AsyncOpenAI(base_url="https://api.openai.com/v1", timeout=120, max_retries=2) as client:

        async def worker(case: Case) -> None:
            async with semaphore:
                try:
                    result = await classify(
                        case, client, args.model, args.effort, args.max_output_tokens, args.classification_attempts
                    )
                except Exception as exc:
                    result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                records[case.case_id] = compact_record(case, args, result)
                write_records(output, records)
                write_summary(summary_output, records)
                print(f"{case.case_id}: {result['status']}", flush=True)

        await asyncio.gather(*(worker(case) for case in cases))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "evaluation",
        type=Path,
        help="trajectory_evaluation.jsonl alongside trajectory chunks.",
    )
    parser.add_argument("--vote-population", type=int, choices=(1, 3, 5, 7), default=7)
    parser.add_argument("--question-id", action="append")
    parser.add_argument("--limit", type=int, default=20, help="0 means all matching rows.")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--output-rows", type=int, default=50)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--effort",
        choices=["none", "low", "medium", "high", "xhigh", "max"],
        default="high",
    )
    parser.add_argument("--max-output-tokens", type=int, default=8000)
    parser.add_argument("--classification-attempts", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.limit < 0 or args.concurrency < 1 or args.classification_attempts < 1:
        parser.error("limit must be nonnegative; concurrency and classification attempts must be positive")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
