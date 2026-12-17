from typing import Annotated, Any, Literal

import sqlglot
from pydantic import BaseModel, Field
from sqlglot.dialects.dialect import Dialect
from typing_extensions import TypedDict

type BirdDatabaseName = Literal["bird-train", "bird-dev-arcwise"]
type Difficulty = Literal["simple", "moderate", "challenging"]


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
    name: BirdDatabaseName
    databases: dict[str, DbInfo]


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


class InferenceExample(BaseModel):
    question_id: str | int
    db_id: str
    question: str
    evidence: str | None = None


class TrainingExample(InferenceExample):
    # Saved plans, traces and training orders use the same stable question_id.
    question_id: str
    source_id: str
    sql: str
    result: QueryResultSuccess
