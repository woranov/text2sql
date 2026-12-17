# tool definitions compatible with both langchain and vllm. largely manually implemented

from __future__ import annotations

import abc
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypedDict, override

from langchain.tools import BaseTool
from langchain_core.tools import ArgsSchema, BaseToolkit
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, ConfigDict, Field

from sqlslm.agent import envs
from sqlslm.agent.db_schema import canonicalize_identifier, get_detailed_column_info, quote_identifier
from sqlslm.models import InferenceExample


class CustomState(TypedDict):
    example: InferenceExample


if TYPE_CHECKING:

    class ToolRuntime(Protocol):
        state: CustomState
        tool_call_id: str | None

else:
    from langchain.tools import ToolRuntime


class LLMInputError(ValueError):
    pass


class AgentTool(BaseTool, metaclass=abc.ABCMeta):
    description: str = ""
    db_env: envs.DbEnvironment | None = None
    search_env: envs.SemanticSearchEnvironment | None = None
    response_format: Literal["content_and_artifact"] = "content_and_artifact"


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
    async def _arun(
        self, keywords: str, table: str | None = None, *, runtime: ToolRuntime
    ) -> tuple[str, list[tuple[str, str]]]:
        db_env = self.db_env
        if db_env is None:
            raise RuntimeError("Database environment not available.")

        search_env = self.search_env
        if search_env is None:
            raise RuntimeError("Search environment not available.")

        db_id = runtime.state["example"].db_id
        db_info = db_env.get_db_info(db_id)

        results = await search_env.search_async(query=keywords, target_db_id=db_id, target_table_name=table)

        found = []

        if not results:
            return "No relevant schema elements found.", found

        out = []

        for res in results:
            assert res is not None
            assert res["db_id"] == db_id
            tbl = res["table_name"]
            col = res["column_name"]
            col_info = db_info.tables[tbl].columns[col]
            col_detail_info = get_detailed_column_info(col_info).lstrip("- ")
            col_detail_info = quote_identifier(tbl) + "." + col_detail_info

            found.append((canonicalize_identifier((tbl, col)), f"- {col_detail_info}"))
            out.append(f"- {col_detail_info}")

        return "\n".join(out), found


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
    async def _arun(self, columns: list[str], *, runtime: ToolRuntime) -> tuple[str, list[tuple[str, str]]]:
        if not isinstance(columns, list):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise LLMInputError("'columns' must be a list of strings in the format '{table}.{column}'.")  # pyright: ignore[reportUnreachable]

        db_env = self.db_env
        if db_env is None:
            raise RuntimeError("Database environment not available.")

        db_info = db_env.get_db_info(runtime.state["example"].db_id)

        out = []
        found = []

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
                col_fqn = quote_identifier(f"{tbl}.{col}")
                detail_info = get_detailed_column_info(col_info).lstrip("- ")
                detail_info = quote_identifier(tbl) + "." + detail_info
                out.append(f"- {detail_info}")
                found.append((col_fqn, f"- {detail_info}"))

        return "\n".join(out), found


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
    async def _arun(self, sql: str, *, runtime: ToolRuntime) -> tuple[str, dict[str, Any]]:
        if self.db_env is None:
            raise RuntimeError("Database environment not available.")
        db_id = runtime.state["example"].db_id
        try:
            rows = await self.db_env.execute_query_async(db_id=db_id, query=sql)
        except Exception as exc:
            raise LLMInputError(f"Failed to execute SQL: ({type(exc)}) {exc}") from exc

        sample = rows[:10]
        text = "\n".join([f"Showing {len(sample)} out of {len(rows)} total rows", *map(repr, sample)])
        return text, {"results": sample, "total": len(rows)}


@dataclass
class SimpleTool:
    name: str
    fn: Callable[..., Awaitable[tuple[str, Any]]]
    schema: dict[str, Any]

    @classmethod
    def from_langchain_tool(cls, tool: BaseTool) -> SimpleTool:
        fn = tool._arun  # pyright: ignore[reportPrivateUsage]
        return cls(name=tool.name, fn=fn, schema=convert_to_openai_tool(tool))

    def to_vllm(self):
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionToolsParam

        return ChatCompletionToolsParam.model_validate(self.schema)

    async def run_async(self, runtime: ToolRuntime, **kwargs: Any) -> str:
        # vLLM receives the same text that LangChain exposes to the teacher.
        text, _ = await self.fn(**kwargs, runtime=runtime)
        return text


TOOL_TYPES: dict[str, type[AgentTool]] = {
    "search": SearchTool,
    "get_column_info": GetColumnInfoTool,
    "run_sql": RunSQLTool,
}


class AgentToolkit(BaseToolkit):
    def __init__(
        self,
        tools: Sequence[type[AgentTool] | BaseTool] | None = None,
        *,
        db_env: envs.DbEnvironment | None = None,
        search_env: envs.SemanticSearchEnvironment | None = None,
    ):
        super().__init__()
        if tools is None:
            tools = list(TOOL_TYPES.values())
        self._tools = [
            tool if isinstance(tool, BaseTool) else tool(db_env=db_env, search_env=search_env) for tool in tools
        ]

    @override
    def get_tools(self) -> list[BaseTool]:
        return self._tools

    def get_simple_tools(self) -> list[SimpleTool]:
        return [SimpleTool.from_langchain_tool(tool) for tool in self.get_tools()]
