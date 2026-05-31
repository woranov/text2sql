import argparse
from pathlib import Path
from typing import Literal, NamedTuple

from sqlslm.config import config

BIRD_DIR = config.DATA_ROOT / "datasets/bird-bench"
BIRD_TRAIN_ORIGINAL_DIR = BIRD_DIR / "bird_train_original"
BIRD_TRAIN_FILTERED_DIR = BIRD_DIR / "bird_train_filtered_annotations"
BIRD_TRAIN_REVISQL_DIR = BIRD_DIR / "bird_train_revisql_annotations"
BIRD_DEV_ORIGINAL_DIR = BIRD_DIR / "bird_dev_20240627"
BIRD_DEV_NEW_DIR = BIRD_DIR / "bird_dev_20251106_annotations"
BIRD_DEV_MINI_DIR = BIRD_DIR / "bird_dev_mini_annotations"
BIRD_DEV_ARCWISE_DIR = BIRD_DIR / "bird_dev_arcwise_annotations"

BIRD_DB_META_OUTPUT_DIR = config.DATA_ROOT / "datasets"
BIRD_OUTPUTS_DIR = config.DATA_ROOT / "data/processed"


class BirdDatabases(NamedTuple):
    name: str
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
        return BIRD_OUTPUTS_DIR / self.name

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


database_map_user = {
    "train": BIRD_DB_TRAIN,
    "dev": BIRD_DB_DEV,
}


database_map = {database.name: database for database in database_map_user.values()}

dataset_map_user = {
    "train": BIRD_TRAIN_FILTERED,
    "train-verified": BIRD_TRAIN_REVISQL,
    "dev": BIRD_DEV_NEW,
    "dev-verified": BIRD_DEV_ARCWISE,
    "dev-mini": BIRD_DEV_MINI,
    "train-original": BIRD_TRAIN_ORIGINAL,
    "train-filtered": BIRD_TRAIN_FILTERED,
    "dev-20240627": BIRD_DEV_ORIGINAL,
    "dev-20251106": BIRD_DEV_NEW,
}

dataset_map = {dataset.name: dataset for dataset in dataset_map_user.values()}


def add_parser_dataset_arguments(parser: argparse.ArgumentParser, **add_argument_kwargs):
    class ResolveDatasetAction(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            assert isinstance(values, str)
            setattr(namespace, self.dest, dataset_map_user[values])

    parser.add_argument(
        "--dataset",
        choices=list(dataset_map_user.keys()),
        action=ResolveDatasetAction,
        help="the dataset to use",
        required="default" not in add_argument_kwargs,
        **add_argument_kwargs,
    )


def add_parser_database_arguments(parser: argparse.ArgumentParser, **add_argument_kwargs):
    class ResolveDatabaseAction(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            assert isinstance(values, str)
            setattr(namespace, self.dest, database_map_user[values])

    parser.add_argument(
        "--database",
        choices=list(database_map_user.keys()),
        action=ResolveDatabaseAction,
        help="the database to use",
        required="default" not in add_argument_kwargs,
        **add_argument_kwargs,
    )
