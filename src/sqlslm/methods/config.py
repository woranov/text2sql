import collections
from dataclasses import dataclass, field, replace
from typing import Literal, Self, TypeVar

from langchain.tools import BaseTool

from sqlslm import models
from sqlslm.bird import datasets
from sqlslm.bird.db_metadata import load_or_create_db_metadata
from sqlslm.methods.envs import DbEnvironment, SemanticSearchEnvironment
from sqlslm.methods.state import BaseCustomState, CustomState
from sqlslm.methods.tools import AgentTool, AgentToolkit, GetColumnInfoTool, RunSQLTool, SearchTool

DEFAULT_LLM_MODEL = "qwen/qwen3.5-397b-a17b"


@dataclass(frozen=True, slots=True)
class ModelSamplingDefaults:
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float
    repetition_penalty: float = 1.0


_QWEN_3_5_THINKING_GENERAL_DEFAULTS: dict[str, ModelSamplingDefaults] = {
    "qwen/qwen3.5-397b-a17b": ModelSamplingDefaults(0.6, 0.95, 20, 0.0, 0.0),
    "qwen/qwen3.5-122b-a10b": ModelSamplingDefaults(1.0, 0.95, 20, 0.0, 1.5),
    "qwen/qwen3.5-27b": ModelSamplingDefaults(1.0, 0.95, 20, 0.0, 1.5),
}
_QWEN_3_5_THINKING_PRECISE_DEFAULTS: dict[str, ModelSamplingDefaults] = {
    "qwen/qwen3.5-397b-a17b": ModelSamplingDefaults(0.6, 0.95, 20, 0.0, 0.0),
    "qwen/qwen3.5-122b-a10b": ModelSamplingDefaults(0.6, 0.95, 20, 0.0, 0.0),
    "qwen/qwen3.5-27b": ModelSamplingDefaults(0.6, 0.95, 20, 0.0, 0.0),
}
_DEFAULT_THINKING_SAMPLING = ModelSamplingDefaults(0.6, 0.95, 20, 0.0, 1.5)


def resolve_thinking_sampling_defaults(
    model: str,
    *,
    task: Literal["general", "precise"],
    presence_penalty: float | None = None,
) -> ModelSamplingDefaults:
    """Resolve Qwen 3.5 thinking defaults, with a synthesis-specific penalty override."""
    defaults_by_model = (
        _QWEN_3_5_THINKING_GENERAL_DEFAULTS if task == "general" else _QWEN_3_5_THINKING_PRECISE_DEFAULTS
    )
    defaults = defaults_by_model.get(model, _DEFAULT_THINKING_SAMPLING)
    return replace(defaults, presence_penalty=presence_penalty) if presence_penalty is not None else defaults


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
    include_evidence: bool = True
    max_turns: int = 10
    model: str = DEFAULT_LLM_MODEL
    sql_tool_timeout_sec: float | None = 60.0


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

        db_env = DbEnvironment(*dbs, sql_tool_timeout_sec=args.sql_tool_timeout_sec)
        search_env = SemanticSearchEnvironment(*dbs) if args.enable_search_env else None

        tool_names = args.tools
        tools: list[BaseTool | type[AgentTool]] = []
        # Pydantic 2.14 no longer exposes model field defaults as class
        # attributes, so do not discover tool names through ``Tool.name``.
        all_tools: dict[str, type[AgentTool]] = {
            "search": SearchTool,
            "get_column_info": GetColumnInfoTool,
            "run_sql": RunSQLTool,
        }
        for tool_name in tool_names:
            if tool_name not in all_tools:
                raise ValueError(f"Unknown tool name: {tool_name}. Available tools: {list(all_tools.keys())}")
            tools.append(all_tools[tool_name])

        max_turns = args.max_turns

        return cls(
            tools=AgentToolkit(tools, search_env=search_env, db_env=db_env),
            schema_detail=args.schema_detail,
            include_evidence=args.include_evidence,
            db_env=db_env,
            search_env=search_env,
            max_turns=max_turns,
            model=args.model,
        )
