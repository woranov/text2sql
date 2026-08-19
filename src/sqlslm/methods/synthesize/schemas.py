from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NotRequired

from langchain.agents import AgentState
from langchain.messages import AnyMessage
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from sqlslm import models
from sqlslm.methods.config import Config
from sqlslm.methods.envs import DbEnvironment, SemanticSearchEnvironment

from .decomposition import QueryPlan, UsedColumns, ValueComparisons


class BaseSynthesisState(AgentState):
    example: models.ExampleEntry
    db_info: models.DbInfo
    finished: bool
    query_plan: QueryPlan
    current_step: int


@dataclass(kw_only=True)
class MiddlewareContext:
    prefill_check: str | tuple[str, ...] | None = None
    prefill_content: str | None = None
    config: Config


class ExecutedQuery(TypedDict, extra_items=Any):
    sql: str
    results: NotRequired[list[tuple[Any, ...]] | None]
    total: int


class TrajectoryScoreData(BaseModel):
    required_columns: UsedColumns
    required_comparisons: ValueComparisons
    extra_columns: list[str]
    missing_columns: list[str]
    seen_values: dict[str, set[str]]
    missing_comparisons: ValueComparisons


class TrajectoryScore(BaseModel):
    total_score: float
    alignment_score: float
    soundness_score: float
    efficiency_score: float
    resilience_score: float
    feedback: list[str]
    data: TrajectoryScoreData


class SqlScore(BaseModel):
    total_score: float
    execution_success: bool
    strict_equivalence: bool
    lenient_equivalence: bool  # BIRD-bench style
    feedback: list[str]


class LinkingTrace(BaseModel):
    question_id: str
    composition_step: str
    messages: list[AnyMessage]
    finished: bool
    error: str | None = None
    seen_columns: set[tuple[str, str]]
    saved_columns: list[str]
    used_in_sql_columns: set[str]
    column_exploration_count: int
    queries_executed: list[ExecutedQuery]
    grading: TrajectoryScore | None = None


class SqlTrace(BaseModel):
    question_id: str
    composition_step: str
    messages: list[AnyMessage]
    queries_executed: list[ExecutedQuery]
    final_sql: str
    final_sql_alias: str
    final_sql_result: models.QueryResult
    grading: SqlScore | None = None


class StepResult(BaseModel):
    step_idx: int
    linking_trace: LinkingTrace
    sql_trace: SqlTrace | None = None


class StepResults(BaseModel):
    question_id: str
    query_plan: QueryPlan
    enable_schema_tools: bool = True
    enable_run_sql: bool = True
    step_results: list[StepResult]
    includes_evidence: bool | None = None


class GeneratedSql(TypedDict):
    sql: str
    alias: str


class ResultsSummary(BaseModel):
    question_id: str
    query_plan: QueryPlan
    last_linking_reasoning: str | None = None
    last_sql_reasoning: str | None = None
    seen_columns: set[tuple[str, str]] = Field(default_factory=set)
    saved_columns: list[str] = Field(default_factory=list)
    queries_executed: list[ExecutedQuery] = Field(default_factory=list)
    per_step_submitted_sqls: list[GeneratedSql] = Field(default_factory=list)

    @property
    def column_infos(self) -> dict[str, str]:
        return dict(self.seen_columns)

    @property
    def saved_columns_with_info(self) -> list[tuple[str, str]]:
        return [(col, self.column_infos[col]) for col in self.saved_columns]

    @property
    def other_seen_columns_with_info(self) -> list[tuple[str, str]]:
        return [(col, info) for col, info in self.seen_columns if col not in self.saved_columns]


@dataclass
class Environment:
    db_env: DbEnvironment
    search_env: SemanticSearchEnvironment
    exs_by_id: dict[str, models.ExampleEntry]
    query_plans_by_id: dict[str, QueryPlan]
    synthesis_dir: Path

    def get_ex(self, question_id: str | None) -> models.ExampleEntry:
        if question_id:
            return self.exs_by_id[question_id]
        return random.choice(list(self.exs_by_id.values()))


type LoadResultsFn = Callable[[str, Path], StepResults | None]
