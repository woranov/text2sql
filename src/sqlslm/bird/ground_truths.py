"""Audited internal development and Arcwise-Plat-Full test references."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from typing import NotRequired, TypedDict

from tqdm.auto import tqdm

from sqlslm.bird.db_utils import connect_readonly, query_output_hash, query_output_hash_bird_ex
from sqlslm.models import Difficulty

from .datasets import ARCWISE_RESULTS, DEVELOPMENT_RESULTS, EvalSplit, load_eval_rows


class GroundTruthResult(TypedDict):
    question_id: int | str
    db_id: str
    question: str
    evidence: str | None
    SQL: str
    difficulty: NotRequired[Difficulty]
    output_hash: str
    output_hash_ex: str


def load_ground_truths(
    split: EvalSplit = EvalSplit.TEST, *, question_ids: set[str] | None = None
) -> dict[str, GroundTruthResult]:
    rows = load_eval_rows(split)
    questions = {str(row["question_id"]): GroundTruthResult(**row) for row in rows}
    if len(questions) != len(rows):
        raise ValueError(f"Duplicate question IDs in {split.name}.")
    results_path = ARCWISE_RESULTS if split is EvalSplit.TEST else DEVELOPMENT_RESULTS
    results = json.loads(results_path.read_bytes())
    if split is EvalSplit.TEST and questions.keys() != results.keys():
        raise ValueError(f"{split.name} questions and execution results have inconsistent IDs.")
    for qid, row in questions.items():
        row.update(results[qid])
    if question_ids is None:
        return questions
    if missing := question_ids - questions.keys():
        raise ValueError(f"Unknown question IDs in {split.name}: {sorted(missing)[:5]}")
    return {qid: row for qid, row in questions.items() if qid in question_ids}


def execute_reference(entry: GroundTruthResult) -> dict[str, str]:
    if "difficulty" not in entry:
        raise ValueError("Expected a BIRD difficulty label for the Arcwise test question.")
    with closing(connect_readonly(EvalSplit.TEST.databases.sqlite_path(entry["db_id"]))) as conn:
        rows = conn.execute(entry["SQL"]).fetchall()
    return {
        "difficulty": entry["difficulty"],
        "output_hash": query_output_hash(rows),
        "output_hash_ex": query_output_hash_bird_ex(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recompute Arcwise execution hashes, retaining BIRD difficulty labels."
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="Replace the saved Arcwise test hashes.")
    args = parser.parse_args()
    if not args.force:
        print(f"Using saved results in {ARCWISE_RESULTS}. Pass --force to recompute.")
        return
    questions = load_ground_truths()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = executor.map(execute_reference, questions.values())
        by_id = dict(zip(questions, tqdm(results, total=len(questions)), strict=True))
    tmp = ARCWISE_RESULTS.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(by_id, indent=2) + "\n", encoding="utf-8")
    tmp.replace(ARCWISE_RESULTS)


if __name__ == "__main__":
    main()
