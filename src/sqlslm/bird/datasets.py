"""Source annotations and database splits for training, internal development and testing."""

import json
from collections.abc import Iterator
from enum import Enum
from typing import Literal

from sqlslm import models
from sqlslm.config import config

from . import databases

DATASETS = config.DATA_ROOT / "datasets"
SOURCES = DATASETS / "sources"
RESULTS = DATASETS / "results"
REVISQL = SOURCES / "revisql.json"
BIRD_FILTERED = SOURCES / "bird_filtered.jsonl"
PATCHES = DATASETS / "dataset_patches.json"
SPLITS = DATASETS / "splits.json"
TRAINING_RESULTS = RESULTS / "training.json"
DEVELOPMENT_RESULTS = RESULTS / "development.json"
ARCWISE = SOURCES / "arcwise_plat_full.json"
ARCWISE_RESULTS = RESULTS / "arcwise.json"


class EvalSplit(Enum):
    """Split identifiers stored in the evaluation runs."""

    TEST = "bird-dev-arcwise-full"
    VALIDATION = "bird-train-polished-dev-500-audited"
    SELECTION = "bird-train-polished-dev-200-audited"

    @property
    def databases(self) -> databases.BirdDatabases:
        return databases.DEV if self is EvalSplit.TEST else databases.TRAIN


def _load_partition(partition: Literal["training", "development"]) -> Iterator[tuple[dict, dict]]:
    """Pair each split entry with its patched source row in the original question order."""
    splits = json.loads(SPLITS.read_bytes())
    patches = json.loads(PATCHES.read_bytes())
    sources = {"revisql": {row["question_id"]: row for row in json.loads(REVISQL.read_bytes())}}
    if partition == "development":
        with BIRD_FILTERED.open(encoding="utf-8") as f:
            sources["bird_filtered"] = {str(i): json.loads(line) for i, line in enumerate(f)}

    for entry in splits[partition]:
        source, source_id = entry["source"], entry["source_id"]
        if source_id in splits["excluded"][source]:
            raise ValueError(f"Excluded question {source}/{source_id} in {partition}.")
        row = sources[source][source_id]
        held_out = row["db_id"] in splits["held_out_databases"]
        if held_out != (partition == "development"):
            raise ValueError(f"Database {row['db_id']} does not belong to {partition}.")
        yield entry, {**row, **patches[source].get(source_id, {})}


def load_training_examples() -> list[models.TrainingExample]:
    """Load training questions and the reference hashes used for synthesis grading."""
    results = json.loads(TRAINING_RESULTS.read_bytes())
    examples = []
    for entry, row in _load_partition("training"):
        question_id = entry["question_id"]
        examples.append(
            models.TrainingExample(
                question_id=question_id,
                source_id=entry["source_id"],
                db_id=row["db_id"],
                question=row["question"],
                evidence=row["evidence"],
                sql=row["SQL"],
                result=models.QueryResultSuccess(**results[question_id]),
            )
        )
    if len({ex.question_id for ex in examples}) != len(examples) or len(examples) != len(results):
        raise ValueError("Training questions and execution results have inconsistent IDs.")
    return examples


def load_eval_rows(split: EvalSplit) -> list[dict]:
    """Apply the same text and SQL corrections for inference and reference scoring."""
    if not isinstance(split, EvalSplit):
        raise ValueError(f"Unknown evaluation split: {split!r}")
    if split is EvalSplit.TEST:
        patches = json.loads(PATCHES.read_bytes())["arcwise"]
        return [{**row, **patches.get(str(row["question_id"]), {})} for row in json.loads(ARCWISE.read_bytes())]

    rows = []
    for entry, row in _load_partition("development"):
        if not entry.get(split.name.lower()):
            continue
        rows.append(
            {
                "question_id": entry["question_id"],
                "db_id": row["db_id"],
                "question": row["question"],
                "evidence": row["evidence"],
                "SQL": row["SQL"],
            }
        )
    return rows


def load_eval_examples(split: EvalSplit = EvalSplit.TEST) -> list[models.InferenceExample]:
    return [models.InferenceExample.model_validate(row) for row in load_eval_rows(split)]
