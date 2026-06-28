from __future__ import annotations

import asyncio
import logging
import os
import random
import traceback
import uuid
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

import dotenv
import yaml
from jinja2.sandbox import SandboxedEnvironment
from langchain.agents import create_agent
from langchain.agents.middleware.types import ModelRequest, dynamic_prompt
from langchain.messages import (
    AnyMessage,
    ContentBlock,
    HumanMessage,
    ToolMessage,
)
from langchain.tools import tool
from langchain_core.messages import BaseMessage
from langchain_openrouter import ChatOpenRouter
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from sqlslm import db_utils, models
from sqlslm.bird import datasets, db_metadata, paths
from sqlslm.methods.config import Config
from sqlslm.methods.db_schema import get_basic_schema_info, get_detailed_schema_info
from sqlslm.methods.envs import DbEnvironment, SemanticSearchEnvironment
from sqlslm.methods.tools import AgentToolkit, RunSQLTool

from .decomposition import QueryPlan
from .shared import (
    RENDER_SQL_WITH_RESULTS_FN,
    RESULTS_SUMMARY_FN,
    BaseSynthesisState,
    ExecutedQuery,
    LinkingTrace,
    LiveCleanupMiddleware,
    MiddlewareContext,
    ResultsSummary,
    SqlFixMiddleware,
    SqlTrace,
    StepResult,
    StepResults,
    cleanup_trace,
    summarize_results,
)

dotenv.load_dotenv()

logger = logging.getLogger(__name__)


if TYPE_CHECKING:

    class ToolRuntime(Protocol):
        state: SqlGenerationState
        tool_call_id: str | None
else:
    from langchain.tools import ToolRuntime


# ruff: disable[E501]
SQL_GEN_SYSTEM_PROMPT = """\
You are an elite data engineer and SQL expert. Your objective is to deeply analyze the database schema, previously identified columns, and user intent to {% if is_multi_step %}generate an accurate, executable SQL query for the CURRENT STEP assigned to you{% else %}generate a complete, accurate, and highly optimized SQL query{% endif %}.

<instructions>
{% if is_multi_step %}
1. Strict Step Isolation (CRITICAL): You are employing query decomposition. Focus EXCLUSIVELY on generating the SQL required for the specific step you are currently working on. Do not attempt to solve the overall user question or anticipate subsequent steps unless they are explicitly part of your current state.
2. CTE / Subquery Formulation: If this step represents an intermediate calculation, draft it as a modular, executable query (e.g., a CTE) that can be tested and later combined.
{% else %}
1. Completeness: Ensure the generated query returns all requested information without missing or extraneous data. If asked about an entity without stating a specific attribute (like name or ID), return both if available.
2. Finality: This is a complete, standalone query — not a CTE or intermediate step. It must directly and fully answer the user's question in a single executable statement.
{% endif %}
3. Precision: Output **only** the exact information requested. The final SQL projection must contain only the explicitly requested columns, with no additional fields or metadata. Avoid unnecessary joins, subqueries, or aggregations unless they are essential to fulfill the request.
4. Schema Groundedness: Rely strictly on the schema metadata, selected columns, and the provided schema linking logic.
5. Accuracy: Ensure correct parentheses pairing, comma placement, and syntax specific to the requested Database Engine. Apply advanced operations (multi-table joins, window functions, date processing) efficiently where appropriate.
6. Aliasing: Always use explicit aliasing for expressions. E.g., never do a bare `SELECT COUNT(*)`. Always alias it as `SELECT COUNT(*) AS count` -- ideally with a semantic name -- or similar.
</instructions>

<reasoning_process>
Before invoking any tools, conduct your internal monologue inside <reasoning> tags. You must:
1. Understand Intent: Summarize the core objective for the {% if is_multi_step %}CURRENT STEP{% else %}entire question{% endif %}.
2. Review Linked Schema: Map the objective to the explicitly Selected Columns provided in the prompt. Pay close attention to the "Schema Linking Logic" provided by the previous analytical step—it dictates your join paths and aggregation rules.
3. Query Design: Outline the planned SQL structure (CTEs, SELECT, FROM, JOIN conditions, WHERE filters, GROUP BY/ORDER BY operations).
4. Logic & Syntax Check: Explicitly verify that your planned SQL meets all implicit constraints (e.g., handling duplicate rows in joins, correct aggregation granularity).
    * Exception: if the query has been executed before, you do not need to rerun it before proceeding.
</reasoning_process>

<sql_rules>
Apply the following rules carefully. Each rule addresses a class of SQL behavior that produces silently wrong results — no error, just incorrect output.

**1. NULL-Safe Filtering**
Comparisons against NULL always evaluate to UNKNOWN, which is treated as FALSE in WHERE/HAVING. This means `col <> 'value'` silently excludes rows where `col IS NULL`, even if the question implies those rows should be included.
- Whenever excluding a value, ask: "should NULL rows be included?" If yes: `(col <> 'value' OR col IS NULL)` or `COALESCE(col, sentinel) <> 'value'` where sentinel is a value not present in the column.
- This applies to all comparison operators: `<>`, `<`, `>`, `LIKE`, `NOT LIKE`, `NOT IN`.
- Never use `col = NULL` or `col <> NULL`. Always use `col IS NULL` / `col IS NOT NULL`.

**2. NOT IN With Nullable Subqueries**
`x NOT IN (SELECT col FROM ...)` returns zero rows if any row in the subquery has `col IS NULL`, due to three-valued logic. This is almost never the intended behavior.
- Prefer `NOT EXISTS (SELECT 1 FROM ... WHERE ...)` which handles NULLs correctly.
- Alternatively, filter the subquery: `x NOT IN (SELECT col FROM ... WHERE col IS NOT NULL)`.

**3. COUNT NULL Sensitivity**
- `COUNT(*)` counts all rows including those where columns are NULL.
- `COUNT(col)` silently excludes rows where `col IS NULL`.
Choose deliberately based on what the question is counting. When counting entities, prefer `COUNT(primary_key)` or `COUNT(*)` over `COUNT(nullable_col)`.

**4. Unweighted vs. Weighted Averages**
`AVG(pct_col)` computes the unweighted mean — each row contributes equally regardless of group size. This answers "what is the average rate across these entities?"
For questions about a collective population (e.g., "what fraction of all students are international?"), use a weighted mean: `SUM(pct_col * count_col) / SUM(count_col)`. These produce different results whenever group sizes vary. Carefully read the question to determine which is intended before defaulting to `AVG`.

**5. Extremum Queries and Ties**
`ORDER BY x DESC LIMIT 1` returns an arbitrary single row when multiple rows share the maximum value. If the question asks for all entities at the maximum (e.g., "which countries have the highest..."), use a subquery or CTE:
```sql
WHERE col = (SELECT MAX(col) FROM ...)
```
or a CTE joined back on the max value. Only use `LIMIT 1` when the question explicitly asks for a single result and ties are irrelevant.

**6. Integer Division**
In SQLite, dividing two integers performs integer division, silently truncating the result: `1 / 4 = 0`. For any ratio or percentage calculation, ensure at least one operand is a float: `CAST(numerator AS REAL) / denominator` or `numerator * 1.0 / denominator`.

**7. Join-Induced Row Duplication in Aggregations**
Joining before aggregating can multiply rows when the join is one-to-many, inflating `COUNT`, `SUM`, and `AVG` results. Before any aggregation over a joined result, verify the join cardinality. If duplication is possible, use `COUNT(DISTINCT primary_key)` or restructure the query to aggregate before joining.

**8. Filtering on Aggregated Values**
`WHERE` is evaluated before aggregation — you cannot filter on aggregate results in a WHERE clause. Use `HAVING` for post-aggregation filters (e.g., `HAVING COUNT(*) > 5`). Applying aggregate conditions in WHERE silently returns wrong results or a syntax error.

**9. Never Hardcode Values Discovered During Exploration**
Values surfaced by exploratory queries (a MAX result, a category encoding, a date literal) must never appear as hardcoded literals in the final SQL. Reference the previously executed queries from context as subqueries or CTEs instead.

BAD: `WHERE retain_percentile = 99` ← hardcodes a value found at runtime
GOOD: `WHERE retain_percentile = (SELECT MAX(retain_percentile) FROM institution_details WHERE state = 'Connecticut')`
The one exception is values stated explicitly in the original user question or evidence — those are part of the specification, not discovered at runtime.

**10. Establish Table Grain Before Aggregating**
Before writing any aggregation over a table, explicitly ask: what does one row in this table represent? If the schema linking notes indicate that categorical columns contain "all/total" sentinel values alongside specific breakdown codes, the table stores multiple granularity levels simultaneously. Summing across all rows double-counts — the total rows already contain the sum of their breakdowns. Filter to a single consistent grain first, then aggregate.

**11. Empty Results Signal Wrong Logic**
Every question in this dataset has a non-empty answer. If a tested query returns zero rows, do not submit and do not rationalize it as "the data doesn't exist" — it is a definitive signal that something is wrong: a filter value doesn't match the actual stored encoding, a JOIN condition is incorrect, the wrong column was chosen for filtering, or a date format assumption was mistaken. Re-examine each filter, cross-check against the schema linking reasoning, and fix the query before submitting.

**Critical instruction for trace synthesis:** Apply these rules as internalized SQL expertise. Never reference them by rule number or name in your reasoning or review. Your output should reflect the underlying logic (e.g., "joining these tables before aggregating will duplicate rows, so I must use COUNT(DISTINCT id)" or "this column allows NULL, so a negative filter must account for that with OR col IS NULL") not the rule taxonomy ("Rule 4 applies here"). A well-trained engineer does not cite a style guide — they reason from first principles.
</sql_rules>

<tools_usage>
You have access to tools to test and validate your SQL before finalizing it. DO NOT stop until you are certain the query executes without syntax errors and returns logically sound data.

- `run_sql`: Execute your drafted SQL to verify syntax, check sample values, or validate join paths. You MUST test complex queries or intermediate CTEs here to catch errors organically.
- `search` & `get_column_info`: Use these selectively if you discover a gap in your schema knowledge during query drafting.
- `submit_sql`: Use this internal tool ONLY when you have finalized and tested the SQL query. Calling this tool signals the completion of your current task. Before submitting, ensure the exact query was executed before with `run_sql`.
</tools_usage>

{% if summary and summary.seen_columns -%}
<context>
{{ render_results_summary(summary) }}
</context>
{% endif -%}

<output_format>
Your responses must STRICTLY follow this loop structure. Do not skip the reasoning step on any turn.
- Use your own <think> tags for meta-understanding and instruction following only. All other reasoning must be exposed in <reasoning>.

<reasoning>
[Your step-by-step logic, query design, or error-correction reasoning]
</reasoning>
<tool_call>
[Your tool call here, usually run_sql to test a draft]
</tool_call>
<observation>
[The system will return the result or error here]
</observation>

When your query is flawless and tested, your final reasoning block must look like this:
<reasoning>
[Summary of the SQL logic, explaining the chosen joins, aggregations, and filters]
[Confirmation that the query ran successfully and addresses the prompt]
{% if not is_multi_step or current_step == plan.steps|length - 1 -%}
Before submitting the final SQL query to the user you **must explicitly** verify logic in a block.
- The expected columns are always evident from the user question. You must never add extra columns or metadata to the output.
- For yes/no answers, strings of "YES"/"NO" are usually expected.
The revies block must be leading with `Review`:
Review:
1. The user expects exact output columns ... This is obvious from ... in the question. [The SQL only selects only these columns / I need to adjust the SELECT clause to include ... and only ...]
2. Logically, the user questions aims to ... This is obvious from ... in the question. [The SQL correctly implements this logic / I need to adjust the WHERE/HAVING clause to include ...] [If the question asks for the most/least/highest/lowest entity, explicitly state whether ties are possible and whether the query handles them correctly.]
3. All the used columns and joins are valid. This is obvious from ... in the schema linking reasoning. [The SQL uses only these columns and joins ... / I need to adjust the joins to include ...]
4. I followed SQL best practices and avoided pitfalls: [paraphrasing internalized SQL best-practices; I did ...; Doing ... was not necessary because ...]
{% endif %}
<submit>Let me submit the final SQL query.</submit>
</reasoning>
<tool_call>
[Call submit_sql]
</tool_call>
</output_format>

{%- if hint %}
<context_hint>
{{ hint }}
</context_hint>
**CRITICAL RULE FOR HINT:** Internalize the <context_hint> entirely as your own organic intuition. Rationalize its contents naturally step-by-step in your <reasoning> as if you authored the query design yourself.
{% endif %}

{% if prefill_content -%}
<first_message>
As you are resuming work, and message must look seamless, you MUST begin your first message with EXACTLY:
```
{{ prefill_content }}
```
</first_message>
{% endif -%}
"""

SQL_GEN_USER_PROMPT = """\
Database Engine: {{ dialect }}

Database Schema:
{{ schema }}

{% if plan.steps |length == 1 -%}
Reference Question:
{{ question }}
{% if evidence -%}
{{ evidence }}
{% endif -%}
{% endif -%}

{% if plan.steps |length > 1 -%}

You are currently generating SQL for:
<current_step>
{{ plan.steps[current_step].step_initial_thought }}
</current_step>
Or, phrased as a question: {{ plan.steps[current_step].step_as_user_question }}

{% if current_step == plan.steps|length - 1 -%}
This is the final step in the decomposition plan. Your SQL must **precisely** answer the original user question:
{{ question }}

Ensure that your SQL is complete, accurate, and optimized. It must return all requested information without missing or extraneous data.
Re-read all instructions in the system prompt carefully.
{% endif -%}
{% endif -%}
Draft and test (if not run before) the SQL. Think step by step.
"""
# ruff: enable[E501]


env = SandboxedEnvironment()
env.globals["render_results_summary"] = RESULTS_SUMMARY_FN
env.globals["render_sql_with_results"] = RENDER_SQL_WITH_RESULTS_FN

SYSTEM_PROMPT_TEMPLATE = env.from_string(SQL_GEN_SYSTEM_PROMPT)
USER_PROMPT_TEMPLATE = env.from_string(SQL_GEN_USER_PROMPT)


class SqlGenerationState(BaseSynthesisState):
    final_sql: str | None
    final_sql_alias: str | None
    # saved_columns: list[str]
    # seen_columns: set[tuple[str, str]]
    # schema_linking_reasoning: str
    with_hint: bool
    queries_executed: list[ExecutedQuery]
    summary: ResultsSummary | None


type AgentT = CompiledStateGraph[SqlGenerationState, Any, SqlGenerationState, SqlGenerationState]


@tool
def submit_sql(sql: str, alias: str, *, runtime: ToolRuntime) -> Command[None]:
    """
    Submits the final, complete, and verified SQL query.

    CRITICAL USAGE RULE:
    Only execute this tool after drafting and testing the query. Immediately prior to calling
    this tool, your <reasoning> block MUST end with this exact string on its own line:
    <submit>Let me submit the final SQL query.</submit>

    Args:
        sql (str): The final SQL query to submit.
        alias (str): The alias of the query (e.g., how you would alias it as a CTE or subquery).
    """
    tool_calling_message = runtime.state["messages"][-1]

    errors = []
    # Enforce the strict formatting tag constraint
    if "<submit>Let me submit the final SQL query.</submit>" not in tool_calling_message.text.strip():
        errors.append("Error: `submit_sql` called without the correct <submit> tag in reasoning.")

    if (
        runtime.state["current_step"] == len(runtime.state["query_plan"].steps) - 1
        and "Review:\n1." not in tool_calling_message.text.strip()
    ):
        errors.append("Error: `submit_sql` called without the correct `Review:` section in reasoning.")

    if errors:
        return Command(
            update={
                "messages": [ToolMessage(content="\n".join(errors), tool_call_id=runtime.tool_call_id, status="error")]
            }
        )

    return Command(
        update={
            "final_sql": sql,
            "final_sql_alias": alias,
            "finished": True,
            "messages": [ToolMessage(content="SQL Generation complete.", tool_call_id=runtime.tool_call_id)],
        }
    )


def format_example(*, config: Config, state: SqlGenerationState) -> str:
    db_env = config.db_env
    db_info = db_env.get_db_info(state["example"].db_id)
    fmt_schema = get_basic_schema_info if config.schema_detail == "basic" else get_detailed_schema_info
    schema_context = fmt_schema(db_info)

    return USER_PROMPT_TEMPLATE.render(
        dialect="SQLite",
        schema=schema_context,
        question=state["example"].question,
        evidence=state["example"].evidence if config.include_evidence else None,
        plan=state["query_plan"],
        current_step=state["current_step"],
        summary=state["summary"],
    )


@cache
def print_system_prompt(prompt: str):
    print(prompt)


def create_system_prompt(state: SqlGenerationState, prefill_content: str | None = None) -> str:
    prompt = SYSTEM_PROMPT_TEMPLATE.render(
        is_multi_step=len(state["query_plan"].steps) > 1,
        prefill_content=prefill_content,
        summary=state["summary"],
        plan=state["query_plan"],
        current_step=state["current_step"],
    )
    print_system_prompt(prompt)
    return prompt


@dynamic_prompt
def system_prompt_middleware(request: ModelRequest[MiddlewareContext]) -> str:
    state = cast(SqlGenerationState, request.state)
    prompt = create_system_prompt(state, prefill_content=request.runtime.context.prefill_content)
    return prompt


llm = ChatOpenRouter(
    # model="qwen/qwen3.5-9b",e
    # model="qwen/qwen3.5-27b",
    model="qwen/qwen3.5-397b-a17b",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),  # pyright: ignore[reportArgumentType]
    temperature=0.7,
    top_p=0.8,
    presence_penalty=1.5,
    model_kwargs=dict(
        repetition_penalty=1.0,
        top_k=20,
    ),
    openrouter_provider={"require_parameters": True},
    reasoning={"enabled": True, "effort": "medium", "exclude": False},
)


def create_sql_agent(config: Config) -> AgentT:
    return cast(
        AgentT,
        create_agent(  # pyright: ignore[reportCallIssue]
            model=llm,
            tools=config.tools.get_tools(),
            state_schema=SqlGenerationState,
            context_schema=MiddlewareContext,
            middleware=[  # pyright: ignore[reportArgumentType]
                system_prompt_middleware,
                LiveCleanupMiddleware[SqlGenerationState](),
                SqlFixMiddleware[SqlGenerationState](
                    db_env=config.db_env,
                    qualify_columns=False,
                ),
            ],
        ),
    )


async def run_sql_generation(
    agent: AgentT,
    example: models.ExampleEntry,
    query_plan: QueryPlan,
    linking_trace: LinkingTrace,
    current_step: int | None = None,
    summary: ResultsSummary | None = None,
    *,
    config: Config,
) -> StepResult:
    db_meta = config.db_env.get_db_info(example.db_id)

    if current_step is None and summary and summary.per_step_submitted_sqls:
        current_step = len(summary.per_step_submitted_sqls) - 1
    else:
        current_step = current_step or 0

    state = SqlGenerationState(
        example=example,
        messages=[],
        db_info=db_meta,
        query_plan=query_plan,
        current_step=current_step,
        with_hint=False,
        # saved_columns=linking_trace.saved_columns,
        # seen_columns=linking_trace.seen_columns,
        queries_executed=[],
        finished=False,
        final_sql=None,
        final_sql_alias=None,
        # schema_linking_reasoning=linking_trace.final_reasoning,
        summary=summary,
    )

    middleware_context = MiddlewareContext(
        prefill_check=f"<reasoning>\n{linking_trace.final_reasoning}",
        prefill_content=(
            f"<reasoning>\n{linking_trace.final_reasoning}\n\n[continued reasoning and tool call]\n</reasoning>"
        ),
    )

    seeded_messages: list[AnyMessage] = [
        HumanMessage(id=uuid.uuid4().hex, content=format_example(config=config, state=state))
    ]

    state["messages"].extend(seeded_messages)

    for m in seeded_messages:
        m.pretty_print()

    current_state = state
    finished = False

    while not finished:
        async for chunk_type, chunk in agent.astream(
            current_state, context=middleware_context, stream_mode=["updates", "values"]
        ):
            if chunk_type == "values":
                current_state = cast(SqlGenerationState, chunk)
                continue

            if finished:
                break

            for _, node_output in cast(dict[str, SqlGenerationState], chunk).items():
                if not node_output:
                    continue

                messages = cast(list[BaseMessage], node_output.get("messages", []))

                for m in messages:
                    if m.type == "remove":
                        continue

                    m.pretty_print()
                    for block in cast(list[ContentBlock], getattr(m, "content_blocks", [])):
                        if block["type"] == "reasoning" and (reasoning := block.get("reasoning")):
                            print(f"--- REASONING ---\n{reasoning}\n--- END REASONING ---")

                if node_output.get("finished", False):
                    # break out next iteration to update current state
                    finished = True

    print("SQL Generation finished. Final state:")
    print(current_state["final_sql"])

    assert current_state["final_sql"] is not None
    assert current_state["final_sql_alias"] is not None

    try:
        result = await config.db_env.execute_query_async(
            db_id=example.db_id, query=current_state["final_sql"], timeout_sec=120.0
        )
        result_hash = db_utils.query_output_hash_bird_ex(result)
    except Exception as e:
        logger.error(f"Error executing final SQL: {e}")
        traceback.print_exc()
        result = []
        result_hash = None

    sql_trace = SqlTrace(
        question_id=str(current_state["example"].question_id),
        composition_step=current_state["query_plan"].steps[current_state["current_step"]].name,
        messages=cleanup_trace(current_state["messages"]),
        queries_executed=current_state["queries_executed"],
        final_sql=current_state["final_sql"],
        final_sql_alias=current_state["final_sql_alias"],
        final_sql_result=result,
        final_sql_result_hash=result_hash,
    )
    return StepResult(step_idx=current_step, linking_trace=linking_trace, sql_trace=sql_trace)


async def run_sql_tool_callback(tool_name: str, data: dict[str, Any], *, runtime: ToolRuntime):  # pyright: ignore[reportUnusedParameter]
    # callback_data: dict[str, Any] = {"sql": sql, "db_id": db_id, "results": None, "error": None, "total": -1}

    # XXX: probably not safe with parallel tool calls
    runtime.state["queries_executed"].append(
        {
            "sql": data["sql"],
            "db_id": data["db_id"],
            "results": data.get("results"),
            "total": data.get("total", -1),
            "error": data.get("error"),
        }
    )


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run SQL Generation Agent")
    parser.add_argument(
        "--question_id",
        "-q",
        type=str,
        help="Specific question ID to run (e.g., 'bird-train-merged/1910'). If omitted, a random one is chosen.",
        default=None,
    )
    parser.add_argument(
        "--step",
        "-s",
        type=int,
        help="Specific step index to run. If omitted, the last step is chosen.",
        default=None,
    )
    args = parser.parse_args()

    db_env = DbEnvironment(db_metadata.load_or_create_db_metadata(datasets.BIRD_DB_TRAIN))
    search_env = SemanticSearchEnvironment()
    toolkit = AgentToolkit(
        tools=[RunSQLTool, submit_sql],
        search_env=search_env,
        db_env=db_env,
        callbacks={"run_sql": run_sql_tool_callback},
    )

    config = Config(
        schema_detail="basic",
        include_evidence=False,
        tools=toolkit,
        db_env=db_env,
        search_env=search_env,
    )
    agent = create_sql_agent(config)

    synthesis_dir = Path("./synthesis")
    query_plans = [
        QueryPlan.model_validate_json(line)
        for line in (synthesis_dir / "plans_merged_train-polished-train.jsonl").read_text().splitlines()
    ]
    query_plans_by_id = {plan.question_id: plan for plan in query_plans}
    exs = [
        ex
        for line in paths.DEFAULT_MERGED_POLISHED_TRAIN_PATH.read_text().splitlines()
        if "revisql" in (ex := models.ExampleEntry.model_validate_json(line)).original_question_id
        if ex.current_sql.sql is not None
        if ex.question_id in query_plans_by_id
        # if "WITH " in ex.current_sql.sql
    ]
    exs_by_id = {ex.question_id: ex for ex in exs}

    ex = exs_by_id[args.question_id] if args.question_id else random.choice(exs)

    query_plan = query_plans_by_id[ex.question_id]
    results_path = synthesis_dir / f"trace_{ex.question_id.replace('/', '_')}.json"

    step = args.step if args.step is not None else len(query_plan.steps) - 1

    # Enforce existing trace requirement
    if results_path.exists():
        results = StepResults.model_validate_json(results_path.read_text())
        summary = summarize_results(results, up_to=step)
        # check if we're regenerating current step's sql generation
        if len(summary.per_step_submitted_sqls) > step:
            summary.per_step_submitted_sqls.pop()  # prevent leaking if rerun
    else:
        raise FileNotFoundError(f"Cannot generate SQL. No prior schema linking trace found at {results_path}")

    current_step_result = results.step_results[-1]
    step = current_step_result.step_idx

    print(f"Question id: {ex.question_id}")
    print(f"Gold SQL: {ex.current_sql.sql}")
    print(f"Evidence: {ex.evidence}")

    updated_step_result = asyncio.run(
        run_sql_generation(
            agent,
            ex,
            query_plan=query_plan,
            linking_trace=current_step_result.linking_trace,
            current_step=step,
            summary=summary,
            config=config,
        )
    )

    # Overwrite the latest step to include the newly generated sql_trace
    results.step_results[-1] = updated_step_result

    results_path.write_text(results.model_dump_json())

    with results_path.with_suffix(".yaml").open("w") as f:
        yaml.safe_dump(results.model_dump(), f, sort_keys=False)
        logger.info(f"Wrote updated results to {results_path} and {results_path.with_suffix('.yaml')}")


if __name__ == "__main__":
    main()
