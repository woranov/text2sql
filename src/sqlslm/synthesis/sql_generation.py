"""Generate SQL for the linked objective and compare it with the reference result."""

import argparse
import asyncio

from langchain.tools import tool

from sqlslm.agent.conditions import add_condition_flags
from sqlslm.agent.tools import AgentToolkit, RunSQLTool
from sqlslm.bird import db_utils

from .grading import grade_sql
from .schemas import Environment, SqlTrace, StepResults
from .semantic_contracts import question_custom_rules, semantic_rule_sets_for_question
from .shared import DEFAULT_SYNTHESIS_PATH, load_results, persist_results, setup_environment, templates, user_prompt
from .teacher import DEFAULT_TEACHER, run_teacher
from .transcript import reasoning, turns


@tool(return_direct=True)
def submit_sql(sql: str) -> str:
    """Submit the complete SQLite query for this objective."""
    return "SQL generation complete."


def system_prompt(results: StepResults, *, final: bool, reference_empty: bool) -> str:
    trace = results.step_results[-1].linking_trace
    linking_reasoning = next(
        reasoning(reply) for reply, _ in turns(trace.raw_messages) if reply.tool_calls[0]["name"] == "note_columns"
    )
    return templates.get_template("sql_generation.jinja").render(
        plan=results.query_plan,
        multi_step=len(results.query_plan.steps) > 1,
        final=final,
        reference_empty=reference_empty,
        condition=results.condition,
        linking_reasoning=linking_reasoning,
        rules=semantic_rule_sets_for_question(results.question_id),
        extra_rules=question_custom_rules(results.question_id, "sql_generation"),
    )


async def generate_sql(env: Environment, results: StepResults, model: str = DEFAULT_TEACHER) -> None:
    if not results.step_results or results.step_results[-1].sql_trace is not None:
        raise ValueError("Link the objective before generating SQL.")
    step = results.step_results[-1]
    plan = results.query_plan
    example = env.exs_by_id[results.question_id]
    final = step.step_idx == len(plan.steps) - 1
    toolkit = AgentToolkit([RunSQLTool, submit_sql] if results.condition.run_sql else [submit_sql], db_env=env.db_env)
    working, raw, submitted = await run_teacher(
        example=example,
        step=step.step_idx,
        model=model,
        tools=toolkit.get_tools(),
        require_review=final,
        synthesis_dir=env.synthesis_dir,
        presence_penalty=1.5,
        system_prompt=system_prompt(
            results, final=final, reference_empty=example.result.output_hash_ex == db_utils.EMPTY_RESULT_HASH
        ),
        user_prompt=user_prompt(results, env.db_env.get_db_info(example.db_id), step.step_idx),
    )

    objective = plan.steps[step.step_idx]
    with env.db_env.get_connection(db_id=example.db_id) as conn:
        actual = db_utils.execute_and_hash_sql(conn, sql=submitted["sql"], timeout_sec=60)
        reference = example.result if final else db_utils.execute_and_hash_sql(conn, sql=objective.sql)
    if not reference.success:
        raise ValueError(f"Reference SQL failed for {example.question_id}: {reference.err_msg}")

    trace = SqlTrace(
        question_id=example.question_id,
        composition_step=objective.name,
        messages=working,
        raw_messages=raw,
        final_sql=submitted["sql"],
        final_sql_result=actual,
    )
    trace.grading = grade_sql(trace, reference)
    step.sql_trace = trace


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-q", "--question-id", "--question_id", required=True, help="Training question ID used for schema linking."
    )
    parser.add_argument(
        "-s", "--step", type=int, help="Regenerate from this zero-based objective. Defaults to the last linked one."
    )
    parser.add_argument("--no-persist", action="store_true")
    parser.add_argument("--model", default=DEFAULT_TEACHER)
    add_condition_flags(parser)
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    results = load_results(args.question_id, DEFAULT_SYNTHESIS_PATH, args.condition)
    if not results or not results.step_results:
        parser.error("Run schema linking for this question first.")
    if args.step is not None:
        if not 0 <= args.step < len(results.step_results):
            parser.error("The requested objective has not been linked.")
        del results.step_results[args.step + 1 :]
    results.step_results[-1].sql_trace = None
    env = setup_environment(enable_schema_tools=False)
    with env.db_env:
        asyncio.run(generate_sql(env, results, args.model))
    print(results.step_results[-1].sql_trace.grading)
    if not args.no_persist:
        persist_results(results, env.synthesis_dir)


if __name__ == "__main__":
    main()
