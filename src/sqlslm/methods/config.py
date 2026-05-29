from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from sqlslm import models
from sqlslm.methods.envs import DbEnvironment, SemanticSearchEnvironment
from sqlslm.methods.state import CustomState
from sqlslm.methods.tools import Toolkit


class Runtime:
    state: CustomState
    tool_call_id: str | None

    def __init__(self, state: CustomState, tool_call_id: str | None = None):
        self.state = state
        self.tool_call_id = tool_call_id


@dataclass(kw_only=True)
class Config:
    data: list | Path
    tools: Toolkit = field(default_factory=Toolkit)
    schema_detail: Literal["basic", "detailed"]
    db_env: DbEnvironment
    search_env: SemanticSearchEnvironment
    max_turns: int = 10

    def create_state(self, example: models.ExampleEntry) -> CustomState:
        return CustomState(
            example=example,
            messages=[],
            db_env=self.db_env,
            search_env=self.search_env,
        )
