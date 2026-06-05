from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, cast, override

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
    from langchain.tools import ToolRuntime


class LLMInputError(ValueError):
    pass


@tool
async def search(keywords: str, table: str | None = None, *, runtime: ToolRuntime) -> str:
    """
    Searches for columns containing relevant business logic based on the space-separated keywords. Results can be
    optionally constrained to a specific table by providing the table name.

    Generally, keywords should be related to one another. Prefer multiple different tools calls for different
    information needs rather than trying to get everything in one call with a long list of keywords.
    """

    db_env = runtime.state.get("db_env")
    if db_env is None:
        raise ValueError("Database environment not available.")

    search_env = runtime.state.get("search_env")
    if search_env is None:
        raise ValueError("Search environment not available.")

    db_id = runtime.state["example"].db_id
    db_info = db_env.get_db_info(db_id)

    results = await search_env.search_async(query=keywords, target_db_id=db_id, target_table_name=table)
    if not results:
        return "No relevant schema elements found."

    out = []

    for res in results:
        assert res is not None
        assert res["db_id"] == db_id
        tbl = res["table_name"]
        col = res["column_name"]
        col_info = db_info.tables[tbl].columns[col]
        col_detail_info = get_detailed_column_info(col_info).lstrip("- ")
        col_detail_info = quote_identifier(tbl) + "." + col_detail_info
        out.append(f"- {col_detail_info}")

    return "\n".join(out)


@tool
def get_column_info(columns: list[str], *, runtime: ToolRuntime):
    """
    Fetches column information from the database schema. Columns must be provided as a string "{table}.{column}".
    """

    if not isinstance(columns, list):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise LLMInputError("'columns' must be a list of strings in the format '{table}.{column}'.")  # pyright: ignore[reportUnreachable]

    db_env = runtime.state.get("db_env")
    if db_env is None:
        raise ValueError("Database environment not available.")

    db_info = db_env.get_db_info(runtime.state["example"].db_id)

    out = []

    for col in columns:
        try:
            tbl, col = col.split(".")
        except ValueError:
            out.append(f"- Warning: Invalid column format '{col}'. Expected format is '{{table}}.{{column}}'.")
            continue

        tbl = tbl.strip('"`')
        col = col.strip('"`')
        try:
            col_info = db_info.tables[tbl].columns[col]
        except KeyError:
            col_fqn = quote_identifier(f"{tbl}.{col}")
            out.append(f"- Warning: Column {col_fqn} not found in database schema.")
        else:
            detail_info = get_detailed_column_info(col_info).lstrip("- ")
            detail_info = quote_identifier(tbl) + "." + detail_info
            out.append(f"- {detail_info}")

    return "\n".join(out)


@tool
async def run_sql(sql: str, *, runtime: ToolRuntime):
    """
    Executes SQL on the database.
    """
    db_id = runtime.state["example"].db_id

    try:
        db_env = runtime.state.get("db_env")
        if db_env is None:
            raise ValueError("Database environment not available.")

        res = await db_env.execute_query_async(db_id=db_id, query=sql)
        total_rows = len(res)
        res_trunc = res[:10]

    except Exception as e:
        raise LLMInputError(f"Failed to excecute SQL: ({type(e)}) {e}")

    return "\n".join([f"Showing {len(res_trunc)} out of {total_rows} total rows", *map(repr, res_trunc)])


@dataclass
class SimpleTool:
    name: str
    fn: Callable[..., Any | Awaitable[Any]]
    schema: dict[str, Any]

    @classmethod
    def from_langchain_tool(cls, tool: StructuredTool) -> SimpleTool:
        fn = tool.coroutine if tool.coroutine is not None else tool.func
        assert fn is not None
        return cls(name=tool.name, fn=fn, schema=convert_to_openai_tool(tool))

    def to_vllm(self):
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionToolsParam

        return ChatCompletionToolsParam.model_validate(self.schema)

    def run(self, runtime: ToolRuntime, **kwargs: dict[str, Any]) -> str:
        if inspect.iscoroutinefunction(self.fn):
            return cast(str, asyncio.run(self.fn(**kwargs, runtime=runtime)))

        return cast(str, self.fn(**kwargs, runtime=runtime))

    async def run_async(self, runtime: ToolRuntime, **kwargs: dict[str, Any]) -> str:
        result = self.fn(**kwargs, runtime=runtime)

        if inspect.isawaitable(result):
            return await result

        return cast(str, result)


class Toolkit(BaseToolkit):
    def __init__(self, tools: list[BaseTool] | None = None):
        super().__init__()
        self._tools = [search, get_column_info, run_sql] if tools is None else tools

    @override
    def get_tools(self) -> list[BaseTool]:
        return self._tools

    def get_simple_tools(self) -> list[SimpleTool]:
        return [SimpleTool.from_langchain_tool(cast(StructuredTool, tool)) for tool in self.get_tools()]
