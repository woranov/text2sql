from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, cast

from langchain.tools import BaseTool, tool
from langchain_core.tools import BaseToolkit, StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from sqlslm.methods.db_schema import get_detailed_column_info, quote_identifier

from .state import CustomState

if TYPE_CHECKING:

    class ToolRuntime(Protocol):
        state: CustomState
        tool_call_id: str | None
else:
    from langchain.tools import ToolRuntime as ToolRuntimeLc

    ToolRuntime = ToolRuntimeLc


@tool
def search(keywords: str, table: str | None = None, *, runtime: ToolRuntime) -> str:
    """
    Searches for columns containing relevant business logic based on the space-separated keywords. Results can be
    optionally constrained to a specific table by providing the table name.

    Generally, keywords should be related to one another. Prefer multiple different tools calls for different
    information needs rather than trying to get everything in one call with a long list of keywords.
    """
    db_env = runtime.state.get("db_env")
    if db_env is None:
        raise ValueError("Database environment not found in runtime state.")

    search_env = runtime.state.get("search_env")
    if search_env is None:
        raise ValueError("Search environment not found in runtime state.")

    db_id = runtime.state["example"].db_id
    db_info = db_env.get_db_info(db_id)

    results = search_env.search(query=keywords, target_db_id=db_id, target_table_name=table)
    if not results:
        return "No relevant schema elements found."

    out = []

    for res in results:
        assert res is not None
        assert res["db_id"] == db_id
        tbl = res["table_name"]
        col = res["column_name"]
        col_info = db_info.tables[tbl].columns[col]
        out.append(
            f"{tbl}.{col} ({col_info.dtype}): {col_info.description} (sample values: {col_info.sample_values!r})"
        )

    return "\n".join(out)


@tool
def get_column_info(columns: list[str], *, runtime: ToolRuntime):
    """
    Fetches column information from the database schema. Columns must be provided as a string "{table}.{column}".
    """
    db_env = runtime.state.get("db_env")
    if db_env is None:
        raise ValueError("Database environment not found in runtime state.")

    db_info = db_env.get_db_info(runtime.state["example"].db_id)

    out = []

    for tbl, col in (x.split(".") for x in columns):
        tbl = tbl.strip('"`')
        col = col.strip('"`')
        try:
            col_info = db_info.tables[tbl].columns[col]
        except KeyError:
            col_fqn = quote_identifier(f"{tbl}.{col}")
            out.append(f"- Warning: Column {col_fqn} not found in database schema.")
        else:
            out.append(get_detailed_column_info(col_info))

    return "\n".join(out)


@tool
def run_sql(sql: str, *, runtime: ToolRuntime):
    """
    Executes SQL on the database.
    """
    db_id = runtime.state["example"].db_id

    try:
        db_env = runtime.state.get("db_env")
        if db_env is None:
            raise ValueError("Database environment not found in runtime state.")

        res = db_env.execute_query(db_id=db_id, query=sql)
        total_rows = len(res)
        res_trunc = res[:10]

    except Exception as e:
        return f"Error occurred while executing SQL: {e}"

    return "\n".join([f"Showing {len(res_trunc)} out of {total_rows} total rows", *map(repr, res_trunc)])


@dataclass
class SimpleTool:
    fn: Callable[..., str]
    schema: dict

    @classmethod
    def from_langchain_tool(cls, tool: StructuredTool) -> SimpleTool:
        assert tool.func is not None
        return cls(fn=tool.func, schema=convert_to_openai_tool(tool))

    def __call__(self, args: dict[str, Any], runtime: ToolRuntime) -> str:
        return self.fn(**args, runtime=runtime)


class Toolkit(BaseToolkit):
    def get_tools(self) -> list[BaseTool]:
        return [search, get_column_info, run_sql]

    def get_simple_tools(self) -> list[SimpleTool]:
        return [SimpleTool.from_langchain_tool(cast(StructuredTool, tool)) for tool in self.get_tools()]
