"""Link the next objective to schema columns and grade the selection."""

import argparse
import asyncio
from contextlib import nullcontext

from langchain.messages import ToolMessage
from langchain.tools import BaseTool, tool

from sqlslm.agent.conditions import Condition, add_condition_flags
from sqlslm.agent.db_schema import canonicalize_identifier
from sqlslm.agent.tools import AgentTool, AgentToolkit, GetColumnInfoTool, RunSQLTool, SearchTool

from .decomposition import QueryPlan
from .grading import grade_step
from .schemas import Environment, LinkingTrace, StepResult, StepResults
from .semantic_contracts import question_custom_rules, semantic_rule_sets_for_question
from .shared import (
    DEFAULT_SYNTHESIS_PATH,
    load_results,
    new_results,
    persist_results,
    setup_environment,
    templates,
    user_prompt,
)
from .teacher import DEFAULT_TEACHER, run_teacher


def _objective_prefill(plan: QueryPlan, step_idx: int) -> str:
    """Build the stable, plan-derived protocol header for one linking stage."""
    total_steps = len(plan.steps)
    step = plan.steps[step_idx]
    objective = f"Objective {step_idx + 1}/{total_steps}: {step.fixed_step_initial_thought}"

    if step_idx > 0:
        return f"<reasoning>\n{objective}"
    if total_steps == 1:
        return f"<reasoning>\nGoal: {plan.fixed_prose}\n\n{objective}"
    return f"<reasoning>\nGoal: {plan.question}\n\nPlan:\n{plan.fixed_prose}\n\n{objective}"


@tool(return_direct=True)
def note_columns(columns: list[str]) -> str:
    """Submit the complete set of columns needed for the current objective."""
    return "Schema validation complete."


def system_prompt(results: StepResults, prefix: str) -> str:
    return templates.get_template("schema_linking.jinja").render(
        plan=results.query_plan,
        multi_step=len(results.query_plan.steps) > 1,
        later_step=bool(results.step_results),
        prefix=prefix,
        condition=results.condition,
        rules=semantic_rule_sets_for_question(results.question_id),
        extra_rules=question_custom_rules(results.question_id, "schema_linking"),
    )


async def link_next(env: Environment, results: StepResults, model: str = DEFAULT_TEACHER) -> None:
    plan = results.query_plan
    index = len(results.step_results)
    if index and results.step_results[-1].sql_trace is None:
        raise ValueError("Generate SQL for the linked objective before starting the next one.")
    if index >= len(plan.steps):
        raise ValueError(f"All objectives are complete for {results.question_id}.")

    tools: list[type[AgentTool] | BaseTool] = [note_columns]
    if results.condition.schema_tools:
        tools.extend(
            [
                SearchTool,
                GetColumnInfoTool(
                    db_env=env.db_env,
                    description="Fetch metadata for known table.column identifiers that search has not described yet.",
                ),
            ]
        )
    if results.condition.run_sql:
        tools.append(RunSQLTool)
    toolkit = AgentToolkit(tools, db_env=env.db_env, search_env=env.search_env)
    example = env.exs_by_id[results.question_id]
    db_info = env.db_env.get_db_info(example.db_id)
    prefix = _objective_prefill(plan, index)
    working, raw, submitted = await run_teacher(
        example=example,
        step=index,
        model=model,
        tools=toolkit.get_tools(),
        prefix=prefix,
        synthesis_dir=env.synthesis_dir,
        presence_penalty=0.5,
        system_prompt=system_prompt(results, prefix),
        user_prompt=user_prompt(results, db_info, index),
    )

    seen = set(results.step_results[-1].linking_trace.seen_columns) if index else set()
    for message in raw:
        if isinstance(message, ToolMessage) and message.name in {"search", "get_column_info"}:
            seen.update((name, detail) for name, detail in message.artifact or [])
    trace = LinkingTrace(
        question_id=example.question_id,
        composition_step=plan.steps[index].name,
        messages=working,
        raw_messages=raw,
        seen_columns=seen,
        saved_columns=[canonicalize_identifier(col) for col in submitted["columns"]],
    )
    step = StepResult(step_idx=index, linking_trace=trace)
    trace.grading = grade_step(
        step_result=step,
        required_columns=plan.steps[index].required_columns,
        required_comparisons=plan.steps[index].get_new_required_comparisons(plan.get_composition_map()),
        db_meta=db_info,
        condition=results.condition,
    )
    results.step_results.append(step)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-q", "--question-id", "--question_id", required=True, help="Training question ID, e.g. bird-train-merged/2."
    )
    parser.add_argument(
        "-s", "--step", type=int, help="Restart at this zero-based objective. Defaults to the next one."
    )
    parser.add_argument("--no-persist", action="store_true")
    parser.add_argument("--model", default=DEFAULT_TEACHER)
    add_condition_flags(parser)
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    results = None
    if args.step != 0:
        results = load_results(args.question_id, DEFAULT_SYNTHESIS_PATH, args.condition)
    condition = results.condition if results else args.condition or Condition.ALL_TOOLS
    env = setup_environment(enable_schema_tools=condition.schema_tools)
    if results is None:
        results = new_results(env, args.question_id, condition)
    if args.step is not None:
        if not 0 <= args.step <= len(results.step_results):
            parser.error("Link and complete earlier objectives first.")
        del results.step_results[args.step :]
    with env.db_env, env.search_env or nullcontext():
        asyncio.run(link_next(env, results, args.model))
    print(results.step_results[-1].linking_trace.grading)
    if not args.no_persist:
        persist_results(results, env.synthesis_dir)


if __name__ == "__main__":
    main()
