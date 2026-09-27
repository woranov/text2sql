import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple, override

from sqlslm.bird import paths
from sqlslm.config import config

BIRD_DIR = config.DATA_ROOT / "datasets/bird-bench"
BIRD_TRAIN_ORIGINAL_DIR = BIRD_DIR / "bird_train_original"
BIRD_TRAIN_FILTERED_DIR = BIRD_DIR / "bird_train_filtered_annotations"
BIRD_TRAIN_REVISQL_DIR = BIRD_DIR / "bird_train_revisql_annotations"
BIRD_DEV_ORIGINAL_DIR = BIRD_DIR / "bird_dev_20240627"
BIRD_DEV_NEW_DIR = BIRD_DIR / "bird_dev_20251106_annotations"
BIRD_DEV_MINI_DIR = BIRD_DIR / "bird_dev_mini_annotations"
BIRD_DEV_ARCWISE_DIR = BIRD_DIR / "bird_dev_arcwise_annotations"
BIRD_DEV_ARCWISE_SCHEMAS_DIR = BIRD_DIR / "bird_dev_arcwise_schemas"

BIRD_DB_META_OUTPUT_DIR = config.DATA_ROOT / "datasets"
BIRD_PROCESSED_DIR = paths.PROCESSED_DIR
BIRD_REFINED_DIR = paths.REFINED_DIR


type BirdDatabaseName = Literal["bird-train", "bird-dev", "bird-dev-arcwise", "train", "dev", "dev-arcwise"]


class BirdDatabases(NamedTuple):
    name: BirdDatabaseName
    databases_path: Path
    descriptions_path: Path
    descriptions_type: Literal["csv", "json"]

    @property
    def meta_output_path(self) -> Path:
        return BIRD_DB_META_OUTPUT_DIR / f"{self.name}-db-meta.json"


class BirdDataset(NamedTuple):
    name: str
    databases: BirdDatabases
    annotations_path: Path

    @property
    def outputs_dir(self) -> Path:
        return BIRD_PROCESSED_DIR / self.name

    @property
    def ground_truths_path(self) -> Path:
        return BIRD_DIR / f"{self.name}-ground-truth-results.json"


BIRD_DB_TRAIN = BirdDatabases(
    name="bird-train",
    databases_path=BIRD_TRAIN_ORIGINAL_DIR / "train_databases",
    descriptions_path=BIRD_TRAIN_FILTERED_DIR / "train_column_meaning.json",
    descriptions_type="json",
)

BIRD_DB_DEV = BirdDatabases(
    name="bird-dev",
    databases_path=BIRD_DEV_ORIGINAL_DIR / "dev_databases",
    descriptions_path=BIRD_DEV_ORIGINAL_DIR / "dev_databases",
    descriptions_type="csv",
)

BIRD_DB_DEV_ARCWISE = BirdDatabases(
    name="bird-dev-arcwise",
    databases_path=BIRD_DB_DEV.databases_path,
    descriptions_path=BIRD_DEV_ARCWISE_SCHEMAS_DIR,
    descriptions_type="csv",
)


BIRD_DEV_ORIGINAL = BirdDataset(
    name="bird-dev-20240627",
    databases=BIRD_DB_DEV,
    annotations_path=BIRD_DEV_ORIGINAL_DIR / "dev.json",
)

BIRD_DEV_NEW = BirdDataset(
    name="bird-dev-20251106",
    databases=BIRD_DB_DEV,
    annotations_path=BIRD_DEV_NEW_DIR / "data" / "dev_20251106-00000-of-00001.json",
)

BIRD_DEV_MINI = BirdDataset(
    name="bird-dev-mini",
    databases=BIRD_DB_DEV,
    annotations_path=BIRD_DEV_MINI_DIR / "data" / "mini_dev_sqlite-00000-of-00001.json",
)

BIRD_DEV_ARCWISE = BirdDataset(
    name="bird-dev-arcwise",
    databases=BIRD_DB_DEV,
    annotations_path=BIRD_DEV_ARCWISE_DIR / "arcwise_plat_full.json",
)

BIRD_DEV_ARCWISE_FULL = BirdDataset(
    name="bird-dev-arcwise-full",
    databases=BIRD_DB_DEV_ARCWISE,
    annotations_path=BIRD_DEV_ARCWISE_DIR / "arcwise_plat_full.json",
)

BIRD_TRAIN_ORIGINAL = BirdDataset(
    name="bird-train-original",
    databases=BIRD_DB_TRAIN,
    annotations_path=BIRD_TRAIN_ORIGINAL_DIR / "train.json",
)

BIRD_TRAIN_FILTERED = BirdDataset(
    name="bird-train-filtered",
    databases=BIRD_DB_TRAIN,
    annotations_path=BIRD_TRAIN_FILTERED_DIR / "data" / "train-00000-of-00001.jsonl",
)

BIRD_TRAIN_REVISQL = BirdDataset(
    name="bird-train-revisql",
    databases=BIRD_DB_TRAIN,
    annotations_path=BIRD_TRAIN_REVISQL_DIR / "bird-verified-train.json",
)

BIRD_TRAIN_MERGED = BirdDataset(
    name="bird-train-merged",
    databases=BIRD_DB_TRAIN,
    annotations_path=BIRD_REFINED_DIR / "bird-train-merged.jsonl",
)

BIRD_TRAIN_POLISHED = BirdDataset(
    name="bird-train-polished",
    databases=BIRD_DB_TRAIN,
    annotations_path=BIRD_REFINED_DIR / "bird-train-merged-polished.jsonl",
)

BIRD_TRAIN_POLISHED_TRAIN_SPLIT = BirdDataset(
    name="bird-train-polished-unaudited-train-split",
    databases=BIRD_DB_TRAIN,
    annotations_path=BIRD_REFINED_DIR / "bird-train-merged-polished.train.jsonl",
)

BIRD_TRAIN_POLISHED_AUDITED_TRAIN_SPLIT = BirdDataset(
    name="bird-train-polished-train-split",
    databases=BIRD_DB_TRAIN,
    annotations_path=BIRD_REFINED_DIR / "bird-train-merged-polished.train.audited.jsonl",
)

BIRD_TRAIN_POLISHED_DEV_SPLIT = BirdDataset(
    name="bird-train-polished-dev-split",
    databases=BIRD_DB_TRAIN,
    annotations_path=BIRD_REFINED_DIR / "bird-train-merged-polished.dev.jsonl",
)

BIRD_TRAIN_POLISHED_DEV_200 = BirdDataset(
    name="bird-train-polished-dev-200",
    databases=BIRD_DB_TRAIN,
    annotations_path=BIRD_REFINED_DIR / "bird-train-merged-polished.dev-200.jsonl",
)

BIRD_TRAIN_POLISHED_DEV_200_AUDITED = BirdDataset(
    name="bird-train-polished-dev-200-audited",
    databases=BIRD_DB_TRAIN,
    annotations_path=BIRD_REFINED_DIR / "bird-train-merged-polished.dev-200.audited.jsonl",
)

BIRD_TRAIN_POLISHED_DEV_500 = BirdDataset(
    name="bird-train-polished-dev-500",
    databases=BIRD_DB_TRAIN,
    annotations_path=BIRD_REFINED_DIR / "bird-train-merged-polished.dev-500.jsonl",
)

BIRD_TRAIN_POLISHED_DEV_500_AUDITED = BirdDataset(
    name="bird-train-polished-dev-500-audited",
    databases=BIRD_DB_TRAIN,
    annotations_path=BIRD_REFINED_DIR / "bird-train-merged-polished.dev-500.audited.jsonl",
)

BIRD_TRAIN_POLISHED_DEV_500_AUDITS = BirdDataset(
    name="bird-train-polished-dev-500-audits",
    databases=BIRD_DB_TRAIN,
    annotations_path=BIRD_REFINED_DIR / "bird-train-merged-polished.dev-500.audits.jsonl",
)

BIRD_TRAIN_POLISHED_DEV_500_ADDITIONS = BirdDataset(
    name="bird-train-polished-dev-500-additions",
    databases=BIRD_DB_TRAIN,
    annotations_path=BIRD_REFINED_DIR / "bird-train-merged-polished.dev-500-additions.jsonl",
)

BIRD_TRAIN_POLISHED_DEV_500_ADDITIONS_AUDITED = BirdDataset(
    name="bird-train-polished-dev-500-additions-audited",
    databases=BIRD_DB_TRAIN,
    annotations_path=BIRD_REFINED_DIR / "bird-train-merged-polished.dev-500-additions.audited.jsonl",
)


database_map_user: dict[str, BirdDatabases] = {
    "train": BIRD_DB_TRAIN,
    "dev": BIRD_DB_DEV,
    "dev-arcwise": BIRD_DB_DEV_ARCWISE,
}


database_map: dict[BirdDatabaseName, BirdDatabases] = {
    database.name: database for database in database_map_user.values()
}

dataset_map_user = {
    "train": BIRD_TRAIN_FILTERED,
    "train-verified": BIRD_TRAIN_REVISQL,
    "dev": BIRD_DEV_ORIGINAL,
    "dev-original": BIRD_DEV_ORIGINAL,
    "dev-new": BIRD_DEV_NEW,
    "dev-verified": BIRD_DEV_ARCWISE,
    "dev-verified-full": BIRD_DEV_ARCWISE_FULL,
    "dev-mini": BIRD_DEV_MINI,
    "train-original": BIRD_TRAIN_ORIGINAL,
    "train-filtered": BIRD_TRAIN_FILTERED,
    "train-merged": BIRD_TRAIN_MERGED,
    "train-polished": BIRD_TRAIN_POLISHED,
    "train-custom-split-train-unaudited": BIRD_TRAIN_POLISHED_TRAIN_SPLIT,
    "train-custom-split-train": BIRD_TRAIN_POLISHED_AUDITED_TRAIN_SPLIT,
    "train-custom-split-dev": BIRD_TRAIN_POLISHED_DEV_SPLIT,
    "train-custom-split-dev-200": BIRD_TRAIN_POLISHED_DEV_200,
    "train-custom-split-dev-200-audited": BIRD_TRAIN_POLISHED_DEV_200_AUDITED,
    "train-custom-split-dev-500": BIRD_TRAIN_POLISHED_DEV_500,
    "train-custom-split-dev-500-audited": BIRD_TRAIN_POLISHED_DEV_500_AUDITED,
    "train-custom-split-dev-500-audits": BIRD_TRAIN_POLISHED_DEV_500_AUDITS,
    "train-custom-split-dev-500-additions": BIRD_TRAIN_POLISHED_DEV_500_ADDITIONS,
    "train-custom-split-dev-500-additions-audited": BIRD_TRAIN_POLISHED_DEV_500_ADDITIONS_AUDITED,
    "dev-20240627": BIRD_DEV_ORIGINAL,
    "dev-20251106": BIRD_DEV_NEW,
}

dataset_map = {dataset.name: dataset for dataset in dataset_map_user.values()}


def add_parser_dataset_arguments(parser: argparse.ArgumentParser, **add_argument_kwargs: Any):
    class ResolveDatasetAction(argparse.Action):
        @override
        def __call__(
            self,
            parser: argparse.ArgumentParser,
            namespace: argparse.Namespace,
            values: str | Sequence[Any] | None,
            option_string: str | None = None,
        ) -> None:
            assert isinstance(values, str)
            setattr(namespace, self.dest, dataset_map_user[values])

    parser_kwargs: Any = {
        "choices": list(dataset_map_user.keys()),
        "action": ResolveDatasetAction,
        "help": "the dataset to use",
        "required": "default" not in add_argument_kwargs,
    } | add_argument_kwargs

    parser.add_argument("--dataset", **parser_kwargs)


def add_parser_database_arguments(parser: argparse.ArgumentParser, **add_argument_kwargs: Any):
    class ResolveDatabaseAction(argparse.Action):
        @override
        def __call__(
            self,
            parser: argparse.ArgumentParser,
            namespace: argparse.Namespace,
            values: str | Sequence[Any] | None,
            option_string: str | None = None,
        ) -> None:
            assert isinstance(values, str)
            setattr(namespace, self.dest, database_map_user[values])

    parser_kwargs: Any = {
        "choices": list(database_map_user.keys()),
        "action": ResolveDatabaseAction,
        "help": "the database to use",
        "required": "default" not in add_argument_kwargs,
    } | add_argument_kwargs

    parser.add_argument("--database", **parser_kwargs)
