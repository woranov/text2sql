import functools
import json
from typing import Any

from langchain.tools import ToolRuntime, tool

from sqlslm import db_utils, models, retrieval
from sqlslm.bird import datasets, db_metadata

from .state import CustomState

# TODO: don't hardcode datasets.
#   probably create an actual `class SearchTool(BaseTool)`, etc with actual dependencies injected.
#   or have dependencies in runtime context


class DbEnv:
    def __init__(self, dataset: datasets.BirdDataset, db_info: models.DatabaseInfos):
        self.dataset = dataset
        self.db_info = db_info

    def connect(self, db_id: str):
        return db_utils.connect_readonly(self.dataset.databases.databases_path / db_id / f"{db_id}.sqlite")

    def get_db_info(self, db_id: str) -> models.DbInfo:
        return self.db_info.databases[db_id]


@functools.cache
def create_db_env(dataset: datasets.BirdDataset) -> DbEnv:
    db_info = db_metadata.load_or_create_db_metadata(dataset)
    return DbEnv(dataset, db_info)


@tool
def search(keywords: str, table: str | None = None, *, runtime: ToolRuntime[Any, CustomState]):
    """
    Searches for columns containing relevant business logic based on the space-separated keywords. Results can be
    optionally constrained to a specific table by providing the table name.

    Generally, keywords should be related to one another. Prefer multiple different tools calls for different
    information needs rather than trying to get everything in one call with a long list of keywords.
    """
    db_id = runtime.state["example"].db_id
    db_info = create_db_env(
        datasets.BIRD_TRAIN_REVISQL if "train" in runtime.state["example"].question_id else datasets.BIRD_DEV_ARCWISE
    ).get_db_info(db_id)

    results = retrieval.retrieve_schema_elements(query=keywords, target_db_id=db_id, target_table_name=table)
    if not results:
        return "No relevant schema elements found."

    out = []

    for res in results:
        assert res.payload is not None
        assert res.payload["db_id"] == db_id
        tbl = res.payload["table_name"]
        col = res.payload["column_name"]
        col_info = db_info.tables[tbl].columns[col]
        out.append(
            f"{tbl}.{col} ({col_info.dtype}): {col_info.description} (sample values: {col_info.sample_values!r})"
        )

    return "\n".join(out)


@tool
def get_column_info(columns: list[str], runtime: ToolRuntime[Any, CustomState]):
    """
    Fetches column information from the database schema. Columns must be provided as a string "{table}.{column}".
    """
    db_info = create_db_env(
        datasets.BIRD_TRAIN_REVISQL if "train" in runtime.state["example"].question_id else datasets.BIRD_DEV_ARCWISE
    ).get_db_info(runtime.state["example"].db_id)

    out = []

    for tbl, col in (x.split(".") for x in columns):
        tbl = tbl.strip('"`')
        col = col.strip('"`')
        try:
            col_info = db_info.tables[tbl].columns[col]
        except KeyError:
            out.append(f"Warning: Column {tbl}.{col} not found in database schema.")
        else:
            data = {
                "name": col_info.name,
                "dtype": col_info.dtype,
                "description": col_info.description,
                "sample_values": col_info.sample_values,
            }
            out.append(json.dumps(data))

    return "\n".join(out)


@tool
def run_sql(sql: str, runtime: ToolRuntime[Any, CustomState]):
    """
    Executes SQL on the SQLite database.
    """
    db_id = runtime.state["example"].db_id

    try:
        conn = create_db_env(
            datasets.BIRD_TRAIN_REVISQL
            if "train" in runtime.state["example"].question_id
            else datasets.BIRD_DEV_ARCWISE
        ).connect(db_id)
        res = conn.execute(sql).fetchall()
        total_rows = len(res)
        res_trunc = res[:10]

    except Exception as e:
        return f"Error occurred while executing SQL: {e}"

    return "\n".join([f"Showing {len(res_trunc)} out of {total_rows} total rows", *map(repr, res_trunc)])
