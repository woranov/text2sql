import collections
from dataclasses import dataclass, field
from typing import Literal, Self, TypeVar

from langchain.tools import BaseTool

from sqlslm import models
from sqlslm.bird import datasets
from sqlslm.bird.db_metadata import load_or_create_db_metadata
from sqlslm.methods.envs import DbEnvironment, SemanticSearchEnvironment
from sqlslm.methods.state import BaseCustomState, CustomState
from sqlslm.methods.tools import AgentTool, AgentToolkit, GetColumnInfoTool, RunSQLTool, SearchTool

DEFAULT_LLM_MODEL = "qwen/qwen3.5-397b-a17b"


class Runtime:
    state: CustomState
    tool_call_id: str | None

    def __init__(self, state: CustomState, tool_call_id: str | None = None):
        self.state = state
        self.tool_call_id = tool_call_id


StateT = TypeVar("StateT", bound=BaseCustomState, covariant=True)


@dataclass(kw_only=True)
class ConfigArgs:
    tools: list[str] = field(default_factory=list)
    schema_detail: Literal["basic", "detailed"]
    enable_db_env_for: list[datasets.BirdDatabaseName] | None = field(default_factory=list)
    enable_search_env: bool = False
    max_turns: int = 10
    model: str = DEFAULT_LLM_MODEL


@dataclass(kw_only=True)
class Config:
    tools: AgentToolkit
    schema_detail: Literal["basic", "detailed"]
    include_evidence: bool = True
    db_env: DbEnvironment
    search_env: SemanticSearchEnvironment | None = None
    max_turns: int = 10
    model: str = DEFAULT_LLM_MODEL

    @classmethod
    def from_args(cls: type[Self], args: ConfigArgs) -> Self:
        name_to_db = collections.ChainMap(datasets.database_map, datasets.database_map_user)
        dbs: list[models.DatabaseInfos] = []
        for name in args.enable_db_env_for or []:
            if name not in name_to_db:
                raise ValueError(f"Unknown database name: {name}. Available databases: {list(name_to_db.keys())}")

            dbs.append(load_or_create_db_metadata(name_to_db[name]))

        if not dbs:
            raise ValueError("At least one database must be enabled for the database environment.")

        db_env = DbEnvironment(*dbs)
        search_env = SemanticSearchEnvironment() if args.enable_search_env else None

        tool_names = args.tools
        tools: list[BaseTool | type[AgentTool]] = []
        all_tools = {tool.name: tool for tool in (SearchTool, GetColumnInfoTool, RunSQLTool)}
        for tool_name in tool_names:
            if tool_name not in all_tools:
                raise ValueError(f"Unknown tool name: {tool_name}. Available tools: {list(all_tools.keys())}")
            tools.append(all_tools[tool_name])

        max_turns = args.max_turns

        return cls(
            tools=AgentToolkit(tools, search_env=search_env, db_env=db_env),
            schema_detail=args.schema_detail,
            db_env=db_env,
            search_env=search_env,
            max_turns=max_turns,
            model=args.model,
        )
