"""Shared teacher prompts, stage context and trace storage."""

import json
import logging
from pathlib import Path
from typing import Any

from jinja2 import Environment as JinjaEnvironment
from jinja2 import FileSystemLoader, StrictUndefined

from sqlslm import models
from sqlslm.agent.conditions import Condition
from sqlslm.agent.db_schema import render_schema
from sqlslm.agent.envs import DbEnvironment, SemanticSearchEnvironment
from sqlslm.bird import databases, datasets, db_metadata
from sqlslm.config import config

from .decomposition import load_plans
from .schemas import Environment, StepResults
from .semantic_contracts import include_evidence

logger = logging.getLogger(__name__)
DEFAULT_SYNTHESIS_PATH = config.DATA_ROOT / "synthesis"
templates = JinjaEnvironment(
    loader=FileSystemLoader(Path(__file__).with_name("templates")),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)


def new_results(env: Environment, question_id: str, condition: Condition) -> StepResults:
    plan = env.query_plans_by_id[question_id]
    return StepResults(
        question_id=question_id,
        query_plan=plan,
        condition=condition,
        includes_evidence=bool(plan.evidence) and include_evidence(question_id, condition.run_sql),
        step_results=[],
    )


def render_context(results: StepResults) -> str:
    """Carry forward completed work and the current linking observations."""
    selected = []
    inspected = {}
    queries = []
    completed = []
    for step in results.step_results:
        link = step.linking_trace
        selected.extend(link.saved_columns)
        inspected.update(link.seen_columns)
        queries.extend(link.queries_executed)
        if step.sql_trace:
            queries.extend(step.sql_trace.queries_executed)
            objective = results.query_plan.steps[step.step_idx].fixed_step_initial_thought
            completed.append(f"* {objective}\n```sql\n{step.sql_trace.final_sql}\n```")

    sections = []
    if selected:
        columns = [inspected.pop(col, f"- {col}") for col in dict.fromkeys(selected)]
        sections.append("Selected columns:\n" + "\n".join(columns))
    if inspected:
        sections.append("Other inspected columns:\n" + "\n".join(sorted(inspected.values())))
    if queries:
        lines = ["Previous queries and their results or errors:"]
        for query in queries:
            lines.append(f"```sql\n{query['sql']}\n```")
            if query["error"]:
                lines.append(query["error"])
            else:
                rows = query["results"] or []
                lines.extend(map(repr, rows))
                lines.append(f"({len(rows)} out of {query['total']} total rows)")
        sections.append("\n".join(lines))
    if completed:
        sections.append("Completed objectives:\n" + "\n".join(completed))
    return "\n\n".join(sections)


def user_prompt(results: StepResults, db_info: models.DbInfo, step: int) -> str:
    plan = results.query_plan
    return (
        templates.get_template("question.jinja")
        .render(
            schema=render_schema(db_info, results.condition.schema_detail),
            plan=plan,
            evidence=plan.evidence if results.includes_evidence else None,
            objective=plan.steps[step].fixed_step_initial_thought if len(plan.steps) > 1 else None,
            context=render_context(results),
        )
        .strip()
    )


def setup_environment(
    synthesis_dir: Path = DEFAULT_SYNTHESIS_PATH,
    *,
    plans_file: Path | None = None,
    enable_schema_tools: bool = True,
    db_infos: models.DatabaseInfos | None = None,
) -> Environment:
    examples = datasets.load_training_examples()
    plans = load_plans(plans_file or synthesis_dir / "plans.jsonl", examples)
    plans_by_id = {qid: plan for qid, plan in plans.items() if len(plan.steps) <= 4}
    if db_infos is None:
        db_infos = db_metadata.load_or_create_db_metadata(databases.TRAIN)
    return Environment(
        db_env=DbEnvironment(db_infos),
        search_env=SemanticSearchEnvironment(db_infos) if enable_schema_tools else None,
        exs_by_id={ex.question_id: ex for ex in examples if ex.question_id in plans_by_id},
        query_plans_by_id=plans_by_id,
        synthesis_dir=synthesis_dir,
    )


def trace_path(question_id: str, synthesis_dir: Path) -> Path:
    return synthesis_dir / f"trace_{question_id.replace('/', '_')}.json"


def load_results(question_id: str, synthesis_dir: Path, condition: Condition | None = None) -> StepResults | None:
    p = trace_path(question_id, synthesis_dir)
    if not p.exists():
        return None
    results = StepResults.model_validate_json(p.read_text())
    if condition is not None and results.condition != condition:
        raise ValueError(f"Expected {condition}, found {results.condition} in {p}.")
    return results


def persist_results(results: StepResults, synthesis_dir: Path, file_name_suffix: str = "") -> Path:
    p = trace_path(results.question_id, synthesis_dir)
    p = p.with_name(p.stem + file_name_suffix + p.suffix)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(results.model_dump_json())
    logger.info("Persisted results to %s", p)
    return p


def load_outcomes(path: Path) -> dict[str, dict[str, Any]]:
    """The last entry for a question is its current outcome, including during a batch."""
    outcomes_by_question_id: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not (line := line.strip()):
                continue

            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(question_id := row.get("question_id"), str):
                raise ValueError(f"Invalid outcome entry at {path}:{line_number}: missing string question_id.")

            outcomes_by_question_id[question_id] = row

    return outcomes_by_question_id
