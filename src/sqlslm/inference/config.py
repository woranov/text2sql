"""Configuration for student inference."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Self

from sqlslm import models
from sqlslm.agent.envs import DbEnvironment, SemanticSearchEnvironment
from sqlslm.agent.prompts import USER_PROMPT
from sqlslm.agent.tools import TOOL_TYPES, AgentToolkit, CustomState
from sqlslm.bird.databases import DATABASES
from sqlslm.bird.db_metadata import load_or_create_db_metadata


@dataclass
class Runtime:
    state: CustomState
    tool_call_id: str | None = None


@dataclass(kw_only=True)
class ConfigArgs:
    user_prompt_template: str = field(default=USER_PROMPT, init=False)
    tools: list[str] = field(default_factory=list)
    schema_detail: Literal["basic", "detailed"]
    enable_db_env_for: list[models.BirdDatabaseName]
    enable_search_env: bool = False
    include_evidence: bool = True
    max_turns: int = 35
    model: str
    sql_tool_timeout_sec: float | None = 60.0


@dataclass(kw_only=True)
class Config:
    tools: AgentToolkit
    schema_detail: Literal["basic", "detailed"]
    include_evidence: bool = True
    db_env: DbEnvironment
    search_env: SemanticSearchEnvironment | None = None
    max_turns: int = 35

    @classmethod
    def from_args(cls: type[Self], args: ConfigArgs) -> Self:
        # Saved run configurations identify the split's database collection in a one-element list.
        (name,) = args.enable_db_env_for
        db_infos = load_or_create_db_metadata(DATABASES[name])
        db_env = DbEnvironment(db_infos, sql_tool_timeout_sec=args.sql_tool_timeout_sec)
        search_env = SemanticSearchEnvironment(db_infos) if args.enable_search_env else None

        tools = []
        for name in args.tools:
            if name not in TOOL_TYPES:
                raise ValueError(f"Unknown tool name: {name}. Available tools: {list(TOOL_TYPES)}")
            tools.append(TOOL_TYPES[name])

        return cls(
            tools=AgentToolkit(tools, search_env=search_env, db_env=db_env),
            schema_detail=args.schema_detail,
            include_evidence=args.include_evidence,
            db_env=db_env,
            search_env=search_env,
            max_turns=args.max_turns,
        )


def validate_resume(path: Path, requested: dict) -> None:
    """Check generation settings before appending chunks or replacing the saved config."""
    if not path.is_file():
        raise ValueError(f"Cannot resume existing chunks without {path}.")
    saved = json.loads(path.read_bytes())
    for key in ("dataset_name", "config_args"):
        if saved.get(key) != requested[key]:
            raise ValueError(f"Cannot resume with different {key} in {path}.")
    # Throughput settings may change between machines.
    for key in (
        "model",
        "lora_path",
        "system_prompt",
        "chat_template_kwargs",
        "sampling_params",
        "max_generation_time",
    ):
        if saved["inference_args"][key] != requested["inference_args"][key]:
            raise ValueError(f"Cannot resume with different {key} in {path}.")
