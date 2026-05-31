from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypeVar

from sqlslm.methods.envs import DbEnvironment, SemanticSearchEnvironment
from sqlslm.methods.state import BaseCustomState, CustomState
from sqlslm.methods.tools import Toolkit


class Runtime:
    state: CustomState
    tool_call_id: str | None

    def __init__(self, state: CustomState, tool_call_id: str | None = None):
        self.state = state
        self.tool_call_id = tool_call_id


StateT = TypeVar("StateT", bound=BaseCustomState, covariant=True)


@dataclass(kw_only=True)
class Config:
    # TODO: `data` for batch inference should be defined in a different place, not here
    data: list | Path
    tools: Toolkit = field(default_factory=Toolkit)
    schema_detail: Literal["basic", "detailed"]
    db_env: DbEnvironment
    search_env: SemanticSearchEnvironment
    max_turns: int = 10
