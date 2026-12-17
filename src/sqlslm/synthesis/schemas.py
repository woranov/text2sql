# shared schemas for synthesis pipeline

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain.agents import AgentState
from langchain.messages import AnyMessage
from pydantic import BaseModel
from typing_extensions import TypedDict

from sqlslm import models
from sqlslm.agent.conditions import Condition
from sqlslm.agent.envs import DbEnvironment, SemanticSearchEnvironment

from .decomposition import QueryPlan
from .sql_analysis import UsedColumns, ValueComparisons
from .transcript import turns


class ExecutedQuery(TypedDict):
    sql: str
    results: list[tuple[Any, ...]] | None
    error: str | None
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


class StageTrace(BaseModel):
    """The full LangChain transcript and the working conversation used for retries."""

    question_id: str
    composition_step: str
    raw_messages: list[AnyMessage]
    messages: list[AnyMessage]

    @property
    def queries_executed(self) -> list[ExecutedQuery]:
        queries = []
        for reply, observations in turns(self.raw_messages):
            calls = {call["id"]: call for call in reply.tool_calls}
            for tool in observations:
                if tool.name == "run_sql":
                    data = tool.artifact or {}
                    queries.append(
                        ExecutedQuery(
                            sql=calls[tool.tool_call_id]["args"]["sql"],
                            results=[tuple(row) for row in data["results"]] if data else None,
                            total=data.get("total", -1),
                            error=tool.text if tool.status == "error" else None,
                        )
                    )
        return queries


class LinkingTrace(StageTrace):
    seen_columns: set[tuple[str, str]]
    saved_columns: list[str]
    grading: TrajectoryScore | None = None


class SqlTrace(StageTrace):
    final_sql: str
    final_sql_result: models.QueryResult
    grading: SqlScore | None = None


class StepResult(BaseModel):
    step_idx: int
    linking_trace: LinkingTrace
    sql_trace: SqlTrace | None = None


class StepResults(BaseModel):
    question_id: str
    query_plan: QueryPlan
    condition: Condition
    step_results: list[StepResult]
    includes_evidence: bool


class TeacherState(AgentState):
    example: models.TrainingExample


@dataclass
class Environment:
    db_env: DbEnvironment
    search_env: SemanticSearchEnvironment | None
    exs_by_id: dict[str, models.TrainingExample]
    query_plans_by_id: dict[str, QueryPlan]
    synthesis_dir: Path
