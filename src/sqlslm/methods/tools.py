from __future__ import annotations

import abc
import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Protocol, cast, override

import sqlglot
from langchain.tools import BaseTool
from langchain_core.tools import ArgsSchema, BaseToolkit
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, ConfigDict, Field, SkipValidation

from sqlslm.methods import envs
from sqlslm.methods.db_schema import canonicalize_identifier, get_detailed_column_info, quote_identifier
from sqlslm.optimize_sql import DIALECT, get_used_columns

from .state import CustomState

logger = logging.getLogger(__name__)

if TYPE_CHECKING:

    class BaseToolRuntime(Protocol):
        state: Any
        tool_call_id: str | None

    class ToolRuntime(BaseToolRuntime, Protocol):
        state: CustomState
        tool_call_id: str | None

else:
    from langchain.tools import ToolRuntime


class LLMInputError(ValueError):
    pass


class ToolCallback(Protocol):
    def __call__(self, tool_name: str, data: dict[str, Any], *, runtime: BaseToolRuntime) -> Any | Awaitable[Any]: ...


class AgentTool(BaseTool, metaclass=abc.ABCMeta):
    description: str = ""
    db_env: envs.DbEnvironment | None = None
    search_env: envs.SemanticSearchEnvironment | None = None
    tool_callbacks: Annotated[dict[str, ToolCallback], SkipValidation] = Field(default_factory=dict)

    async def run_callback(self, data: dict[str, Any], runtime: ToolRuntime):
        if (callback := self.tool_callbacks.get(self.name)) is not None:
            maybe_awaitable = callback(self.name, data, runtime=runtime)
            if inspect.isawaitable(maybe_awaitable):
                await maybe_awaitable


SEARCH_TOOL_DESCRIPTION = """\
Searches for columns containing relevant business logic based on the space-separated keywords. Results can be
optionally constrained to a specific table by providing the table name.

NOTE: This tool returns the FULL column definition, data type, and sample values. Once a column is returned by
this tool, consider it fully explored. Do not call `get_column_info` on it.

Use multiple keywords to increase precision. Users may refer to concepts with different keywords than present
in the schema, so broad keyword searches can be helpful to find relevant schema elements. However, avoid
overloading the search with too many keywords at once, as it may reduce precision.

Generally, keywords should be related to one another. Prefer multiple different tools calls for different
information needs rather than trying to get everything in one call with a long list of keywords.
"""


class BaseToolInput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)


class SearchToolInput(BaseToolInput):
    keywords: str = Field(..., description="Space-separated keywords to search for.")
    table: str | None = Field(None, description="Optional table name to constrain the search results.")
    runtime: ToolRuntime


class SearchTool(AgentTool):
    name: str = "search"
    description: str = SEARCH_TOOL_DESCRIPTION
    args_schema: ArgsSchema | None = SearchToolInput

    @override
    def _run(self, *args: Any, **kwargs: Any):
        raise NotImplementedError

    @override
    async def _arun(self, keywords: str, table: str | None = None, *, runtime: ToolRuntime) -> str:
        db_env = self.db_env
        if db_env is None:
            raise RuntimeError("Database environment not available.")

        search_env = self.search_env
        if search_env is None:
            raise RuntimeError("Search environment not available.")

        db_id = runtime.state["example"].db_id
        db_info = db_env.get_db_info(db_id)

        results = await search_env.search_async(query=keywords, target_db_id=db_id, target_table_name=table)

        callback_data: dict[str, Any] = {"keywords": keywords, "table": table, "results": []}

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

            callback_data["results"].append((canonicalize_identifier((tbl, col)), f"- {col_detail_info}"))
            out.append(f"- {col_detail_info}")

        await self.run_callback(callback_data, runtime=runtime)

        return "\n".join(out)


GET_COLUMN_INFO_DESCRIPTION = """\
Fetches column information from the database schema. Columns must be provided as a string "{table}.{column}".

CRITICAL RULE: Do NOT use this tool on columns you have already discovered using the `search` tool. The `search` tool
already returns 100% of the available information for a column. Only use `get_column_info` if you discovered a column
name via `run_sql` and need its description.
"""


class GetColumnInfoInput(BaseToolInput):
    columns: list[str] = Field(
        description="List of columns to fetch information for, in the format '{table}.{column}'."
    )
    runtime: ToolRuntime


class GetColumnInfoTool(AgentTool):
    name: str = "get_column_info"
    description: str = GET_COLUMN_INFO_DESCRIPTION
    args_schema: ArgsSchema | None = GetColumnInfoInput

    @override
    def _run(self, *args: Any, **kwargs: Any):
        raise NotImplementedError

    @override
    async def _arun(self, columns: list[str], *, runtime: ToolRuntime) -> str:
        if not isinstance(columns, list):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise LLMInputError("'columns' must be a list of strings in the format '{table}.{column}'.")  # pyright: ignore[reportUnreachable]

        db_env = self.db_env
        if db_env is None:
            raise RuntimeError("Database environment not available.")

        db_info = db_env.get_db_info(runtime.state["example"].db_id)

        out = []
        callback_data: dict[str, Any] = {"columns": columns, "results": []}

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
                callback_data["results"].append(None)
            else:
                col_fqn = quote_identifier(f"{tbl}.{col}")
                detail_info = get_detailed_column_info(col_info).lstrip("- ")
                detail_info = quote_identifier(tbl) + "." + detail_info
                out.append(f"- {detail_info}")
                callback_data["results"].append((col_fqn, f"- {detail_info}"))

        await self.run_callback(callback_data, runtime=runtime)

        return "\n".join(out)


RUN_SQL_DESCRIPTION = """\
Executes SQL on the database.
"""


class RunSQLInput(BaseToolInput):
    sql: str = Field(..., description="The SQL query to execute.")
    runtime: ToolRuntime


class RunSQLTool(AgentTool):
    name: str = "run_sql"
    description: str = RUN_SQL_DESCRIPTION
    args_schema: ArgsSchema | None = RunSQLInput

    @override
    def _run(self, *args: Any, **kwargs: Any):
        raise NotImplementedError

    @override
    async def _arun(self, sql: str, *, runtime: ToolRuntime) -> str:
        db_id = runtime.state["example"].db_id

        callback_data: dict[str, Any] = {
            "sql": sql,
            "db_id": db_id,
            "results": None,
            "error": None,
            "total": -1,
            "used_columns": None,
        }

        try:
            db_env = self.db_env
            if db_env is None:
                raise RuntimeError("Database environment not available.")

            db_meta = db_env.get_db_info(db_id)
            res = await db_env.execute_query_async(db_id=db_id, query=sql)
            try:
                expr = sqlglot.parse_one(sql, dialect=DIALECT)
                used_cols = get_used_columns(
                    expr, schema=db_meta.get_mapping_schema(DIALECT), exact_schema_map=db_meta.get_schema_case_mapping()
                )
                used_cols_fqns = [canonicalize_identifier(used_col) for used_col in used_cols]
                callback_data["used_columns"] = used_cols_fqns
            except Exception as e:
                logger.warning(f"Failed to parse SQL and extract used columns: ({type(e)}) {e}")
                pass

            total_rows = len(res)
            res_trunc = res[:10]

            callback_data.update({"results": res_trunc, "total": total_rows})

        except Exception as e:
            callback_data["error"] = f"({type(e)}) {e}"
            raise LLMInputError(f"Failed to excecute SQL: ({type(e)}) {e}")
        finally:
            await self.run_callback(callback_data, runtime=runtime)

        return "\n".join([f"Showing {len(res_trunc)} out of {total_rows} total rows", *map(repr, res_trunc)])


@dataclass
class SimpleTool:
    name: str
    fn: Callable[..., Any | Awaitable[Any]]
    schema: dict[str, Any]

    @classmethod
    def from_langchain_tool(cls, tool: BaseTool) -> SimpleTool:
        fn = tool._arun  # pyright: ignore[reportPrivateUsage]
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


class AgentToolkit(BaseToolkit):
    def __init__(
        self,
        tools: Sequence[type[AgentTool] | BaseTool] | None = None,
        *,
        db_env: envs.DbEnvironment | None = None,
        search_env: envs.SemanticSearchEnvironment | None = None,
        callbacks: dict[str, ToolCallback] | None = None,
    ):
        super().__init__()
        self._db_env = db_env
        self._search_env = search_env
        self._callbacks = callbacks or {}
        self._tools: list[BaseTool] = []

        if tools is None:
            tools = [SearchTool, GetColumnInfoTool, RunSQLTool]

        self.add_tools(*tools)

    def add_tools(self, *tools: type[AgentTool] | BaseTool):
        for tool in tools:
            if isinstance(tool, BaseTool):
                tool_instance = tool
            else:
                tool_instance = tool(
                    db_env=self._db_env,
                    search_env=self._search_env,
                    tool_callbacks=self._callbacks,
                )

            self._tools.append(tool_instance)

    @override
    def get_tools(self) -> list[BaseTool]:
        return self._tools

    def get_simple_tools(self) -> list[SimpleTool]:
        return [SimpleTool.from_langchain_tool(tool) for tool in self.get_tools()]
