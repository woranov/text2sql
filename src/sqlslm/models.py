import json
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol, Self

import sqlglot
from pydantic import BaseModel, Field
from sqlglot.dialects.dialect import Dialect
from typing_extensions import TypedDict

from sqlslm.bird import datasets


class ColumnInfo(BaseModel):
    name: str
    dtype: str
    visible: bool = True
    nullable: bool
    description: str = ""
    sample_values: list[Any] = Field(default_factory=list)


class Relationship(BaseModel):
    from_cols: list[tuple[str, str]]
    to_cols: list[tuple[str, str]]


class TableInfo(BaseModel):
    name: str
    visible: bool = True
    ddl: str
    columns: dict[str, ColumnInfo]
    primary_key: tuple[str, ...]
    relationships: list[Relationship]


type DbComments = dict[str, dict[str, str]]
"`table_name` -> `column_name` -> `comment`"


class SchemaCaseMappingTable(TypedDict, extra_items=str):
    __name__: str


type SchemaCaseMapping = dict[str, SchemaCaseMappingTable]


class DbInfo(BaseModel):
    db_id: str
    tables: dict[str, TableInfo]

    def get_path(self, base_path: Path) -> Path:
        return base_path / self.db_id / f"{self.db_id}.sqlite"

    def get_mapping_schema(self, dialect: Dialect) -> sqlglot.MappingSchema:
        return sqlglot.MappingSchema(
            {table.name: {col.name: col.dtype for col in table.columns.values()} for table in self.tables.values()},
            dialect=dialect,
        )

    def get_schema_case_mapping(self) -> SchemaCaseMapping:
        return {
            table.name.lower(): SchemaCaseMappingTable(
                __name__=table.name,
                **{col.name.lower(): col.name for col in table.columns.values()},
            )
            for table in self.tables.values()
        }


class DbDescriptions:
    def __init__(self, mapping: dict[str, DbComments]):
        self.mapping = mapping

    def get_db_comments(self, db_id: str) -> DbComments:
        return self.mapping[db_id]


class DatabaseInfos(BaseModel):
    name: datasets.BirdDatabaseName
    databases: dict[str, DbInfo]

    @property
    def base_path(self) -> Path:
        resolved_database = datasets.database_map[self.name]
        return resolved_database.databases_path

    @classmethod
    def load(cls: type[Self], path: Path) -> Self:
        return cls.model_validate_json(path.read_text())


class QueryResultSuccess(BaseModel):
    success: Literal[True] = True
    err_msg: None = None
    output_hash: str
    output_hash_ex: str


class QueryResultFailure(BaseModel):
    success: Literal[False] = False
    err_msg: str
    output_hash: None = None
    output_hash_ex: None = None


type QueryResult = Annotated[QueryResultSuccess | QueryResultFailure, Field(discriminator="success")]


class SqlWithResultInfo[R: str | None](BaseModel):
    sql: R
    result: QueryResult


class PipelineRevision(BaseModel):
    step_name: str
    applied: bool
    metadata: dict[str, Any] | None = None


class ExampleEntry(BaseModel):
    db_id: str
    question_id: str
    original_question_id: str
    # dataset_source: str

    question: str
    evidence: str | None = None
    current_sql: SqlWithResultInfo[str | None]

    original_question: str
    original_evidence: str | None = None
    original_sql: SqlWithResultInfo[str]

    revisions: list[PipelineRevision] = Field(default_factory=list)
    extra: dict[str, Any] | None = None

    @classmethod
    def load_all(cls: type[Self], path: Path) -> list[Self]:
        return [cls.model_validate(entry) for entry in load_json_records(path)]


class InferenceExample(BaseModel):
    """Dataset fields required by the inference loop across BIRD formats."""

    db_id: str
    question_id: str | int
    question: str
    evidence: str | None = None

    @classmethod
    def load_all(cls: type[Self], path: Path) -> list[Self]:
        return [cls.model_validate(entry) for entry in load_json_records(path)]


def load_json_records(path: Path) -> list[dict[str, Any]]:
    """Load a JSON array or newline-delimited JSON objects from ``path``."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        records = json.loads(text)
        if not isinstance(records, list):
            raise ValueError(f"Expected a JSON array in {path}.")
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not all(isinstance(record, dict) for record in records):
        raise ValueError(f"Expected JSON objects in {path}.")
    return records


class SupportsInference(Protocol):
    @property
    def db_id(self) -> str: ...
    @property
    def question_id(self) -> str | int: ...
    @property
    def question(self) -> str: ...
    @property
    def evidence(self) -> str | None: ...
