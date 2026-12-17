"""BIRD SQLite collections, column descriptions and cached schema metadata."""

from pathlib import Path
from typing import NamedTuple

from sqlslm import models
from sqlslm.config import config

DATABASE_DIR = config.DATA_ROOT / "databases"


class BirdDatabases(NamedTuple):
    name: models.BirdDatabaseName
    databases_path: Path
    descriptions_path: Path

    @property
    def meta_output_path(self) -> Path:
        return self.databases_path.parent / "metadata.json"

    def sqlite_path(self, db_id: str) -> Path:
        return self.databases_path / db_id / f"{db_id}.sqlite"


TRAIN = BirdDatabases(
    name="bird-train",
    databases_path=DATABASE_DIR / "train/train_databases",
    descriptions_path=DATABASE_DIR / "train/train_column_meaning.json",
)
DEV = BirdDatabases(
    name="bird-dev-arcwise",
    databases_path=DATABASE_DIR / "dev/dev_databases",
    descriptions_path=DATABASE_DIR / "dev/arcwise_schemas",
)
DATABASES = {db.name: db for db in (TRAIN, DEV)}
