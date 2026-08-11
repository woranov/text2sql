from __future__ import annotations

import argparse
import asyncio
import logging
import operator
import os
import random
import uuid
from functools import cache
from typing import TYPE_CHECKING, Annotated, Any, Protocol, TypedDict, cast

import devtools
import dotenv
from jinja2 import StrictUndefined
from jinja2.sandbox import SandboxedEnvironment
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.agents.middleware.types import ModelRequest, dynamic_prompt
from langchain.messages import (
    AnyMessage,
    ContentBlock,
    HumanMessage,
    ToolMessage,
)
from langchain.tools import BaseTool, tool
from langchain_core.messages import BaseMessage
from langchain_openrouter import ChatOpenRouter
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from sqlslm import models, optimize_sql
from sqlslm.methods.config import DEFAULT_LLM_MODEL, Config, resolve_thinking_sampling_defaults
from sqlslm.methods.db_schema import canonicalize_identifier, get_basic_schema_info, get_detailed_schema_info
from sqlslm.methods.tools import AgentTool, AgentToolkit, GetColumnInfoTool, RunSQLTool, SearchTool

from .decomposition import QueryPlan
from .grading import TrajectoryGrader
from .schemas import (
    BaseSynthesisState,
    Environment,
    ExecutedQuery,
    LinkingTrace,
    LoadResultsFn,
    MiddlewareContext,
    ResultsSummary,
    StepResult,
    StepResults,
)
from .shared import (
    RENDER_SQL_WITH_RESULTS_FN,
    RESULTS_SUMMARY_FN,
    TEMP_WARNING_MAKE,
    ConsecutiveErrorLimitMiddleware,
    LiveCleanupMiddleware,
    SqlFixMiddleware,
    handle_tool_errors,
    load_results,
    persist_results,
    setup_environment,
    summarize_results,
)

logger = logging.getLogger(__name__)


def _objective_prefill(plan: QueryPlan, step_idx: int) -> tuple[tuple[str, ...], str]:
    """Build the stable, plan-derived protocol header for one linking stage."""
    total_steps = len(plan.steps)
    step = plan.steps[step_idx]
    objective = f"Objective {step_idx + 1}/{total_steps}: {step.fixed_step_initial_thought}"

    if step_idx == 0 and total_steps > 1:
        content = f"<reasoning>\nGoal: {plan.question}\n\nPlan:\n{plan.fixed_prose}\n\n{objective}"
        return ("<reasoning>\nGoal:", "Plan:\n", f"Objective 1/{total_steps}:"), content
    if step_idx == 0:
        content = f"<reasoning>\nGoal: {plan.fixed_prose}\n\n{objective}"
        return ("<reasoning>\nGoal:", "Objective 1/1:"), content

    content = f"<reasoning>\n{objective}"
    return (f"<reasoning>\nObjective {step_idx + 1}/{total_steps}:",), content


dotenv.load_dotenv()


# ruff: disable[E501]
SCHEMA_LINKING_SYSTEM_STR = """\
You are an elite data engineer and SQL expert. Your task is to deeply analyze database schemas, external knowledge, and user intent to identify EVERY specific table and column required to {% if is_multi_step %}execute the CURRENT OBJECTIVE assigned to you{% else %}construct a complete, executable SQL query{% endif %}.

<instructions>
{% if is_multi_step %}
1. Strict Objective Isolation (CRITICAL): You are employing query decomposition and will split the user question into discrete objectives that can each be solved via the schema. Focus EXCLUSIVELY on the specific objective you are currently working on. Do not attempt to solve the overall user question, anticipate subsequent objectives, or draft the final SQL query. Do absolutely nothing else until you have finalized this objective by calling the `note_columns` tool.
2. Comprehensive Extraction (Objective-Scoped): Identify the complete set of columns required strictly for the CURRENT OBJECTIVE. This includes columns for the `SELECT` output, `WHERE` filters, `JOIN` conditions, `GROUP BY`, and `ORDER BY` clauses relevant *only* to this objective's logic.
{% else %}
1. Comprehensive Extraction: Identify the complete set of columns required for the ENTIRE query. This includes columns for the `SELECT` output, `WHERE` filters, `JOIN` conditions, `GROUP BY`, and `ORDER BY` clauses.
{% endif %}
3. Compound Logic Extraction (CRITICAL): Read column descriptions to the very end. If a business concept (e.g., "low veracity", "active user") is defined by a COMPOUND condition involving multiple columns (e.g., "Column A is 'Low' AND Column B > 3"), you MUST identify and extract EVERY column involved in that rule, not just the primary one.
{% if is_multi_step %}
4. Aggregation Dependencies: When the current objective asks for counts, ratios, or aggregates, you MUST explicitly evaluate if `COUNT(*)`, `COUNT(some_id)`, or `COUNT(DISTINCT some_id)` is needed. If a specific column is required for the aggregation (e.g., an ID column to avoid counting duplicates), you must extract that column.
5. Join Mechanics & Paths: Pay close attention to how joins encode relationships. You must map the exact path between tables required for this objective. If joins lead to duplicated values, adjust your aggregation logic accordingly. If intermediate linking tables are required, you must extract the primary and foreign keys for EVERY table in the join path.
6. Precision: Exclude completely irrelevant columns, but strictly retain intermediate columns (primary/foreign keys, filtering columns) necessary for the objective's logic, even if they won't appear in the final output.
{% else %}
4. Aggregation Dependencies: When questions ask for counts, ratios, or aggregates, you MUST explicitly evaluate if `COUNT(*)`, `COUNT(some_id)`, or `COUNT(DISTINCT some_id)` is needed. If a specific column is required for the aggregation (e.g., an ID column to avoid counting duplicates), you must extract that column.
5. Join Mechanics & Paths: Pay close attention to how joins encode relationships. You must map the exact path between tables. If joins lead to duplicated values, adjust your aggregation logic accordingly. If intermediate linking tables are required, you must extract the primary and foreign keys for EVERY table in the join path.
6. Precision: Exclude completely irrelevant columns, but strictly retain intermediate columns (primary/foreign keys, filtering columns) necessary for the query's logic, even if they won't appear in the final output.
{% endif %}
</instructions>

<trajectory_protocol>
The supplied query plan is a finite decomposition of one stable user goal.
For a multi-step plan, naturally open the first reasoning turn with `Goal:`,
then `Plan:`, then `Objective 1/n:`. For a single-step plan, use `Goal:` then
`Objective 1/1:` without a plan section. Later stages begin with their assigned
`Objective i/n:`. Treat schema searches, validation queries, and tool calls as
work within that objective, not as new objectives or a second numbered plan.
Use `Checks:` bullets or prose for local work. After `Objective n/n`, finish
the requested result rather than starting another objective.
</trajectory_protocol>

<reasoning_process>
Before invoking any tools, conduct your internal monologue inside `<reasoning>` tags. You must:
{% if is_multi_step %}
1. Understand Intent: Decompose the CURRENT OBJECTIVE, explicitly ignoring external context that doesn't affect your immediate goal.
{% else %}
1. Understand Intent: Decompose the user's objective.
{% endif %}
2. Parse Evidence First (CRITICAL): Before forming any assumptions about which columns to search, exhaustively parse every clause in the provided evidence. Evidence is authoritative — it overrides domain intuition entirely. For each clause, extract the exact column mapping it implies. Only after this pass do you proceed to schema exploration for concepts not covered by the evidence.
3. Map Entities & Compound Logic: For each domain/concept{% if is_multi_step %} in this objective{% endif %}, plan the exact JOIN paths and filters needed. Critically parse tool observations for compound business logic. If a definition requires multiple constraints, list all required columns.
4. Anticipate SQL Requirements: Apply <schema_linking_rules> explicitly. For each identified concept, ask:
   - What entity should one output row represent, and what entity is being counted, averaged, or ranked? For extrema, is the ranking measure a single row value or an aggregate per entity?
   - Is this a ratio/percentage column? → also extract the count denominator or the associated count for weighted averages.
   - Is this an extremum query? → extract the ranking column even if not in SELECT.
   - Do conditions stored on separate rows need intersection (all/both) or union (any/either) by a stable entity ID?
   - Does temporal wording imply an inclusive/exclusive boundary or the current/latest state? → extract the history and ordering columns needed to express it.
   - Will any column be used in a negative or exclusion filter? → note its nullability and whether NULL rows should be included.
   - Are there join paths? → extract all intermediate PKs and FKs.
5. Self-Correct: If you realize an assumption is wrong, or if{% if enable_run_sql %} a verification query returns zero rows or{% endif %} evidence contradicts your column choice, treat this as a definitive signal that an assumption is incorrect — not as confirmation that the data is absent. The question has a valid answer in this database. Re-examine your column choices, cross-check against the evidence, and pivot before concluding your exploration.
{%- if enable_schema_tools %}
6. Anti-Redundancy Check (CRITICAL): Before calling any tool, explicitly check if you already possess the required information. If the `search` tool just returned the description and sample values for a column, you MUST NOT call `get_column_info` on that same column. Move directly to the next logical objective or call `note_columns`.
{%- endif %}
</reasoning_process>

<schema_linking_rules>
Schema linking is not just surface-level column identification — it must anticipate the full SQL logic required to correctly answer the question. The following rules govern which columns must be extracted even when they are not directly named in the question.

**Ratio and Percentage Queries: Always Extract the Denominator**
When a question asks for a percentage, rate, or proportion stored as a pre-computed column (e.g., `pct_international_students`), you MUST also extract the corresponding population count column (e.g., `num_students`). The SQL generation stage may need to compute a weighted average rather than a simple AVG — which requires both the ratio column and the count column. Extracting only the ratio column forecloses this option entirely.
Trigger: any column whose name or description contains "percent", "pct", "rate", "ratio", "share", or similar.

**Extremum Queries: Extract the Ranking Column**
When the question asks for the most/least/highest/lowest entity, extract the column being ranked even if it will not appear in the SELECT output. SQL generation needs it to construct a tie-safe comparison (`WHERE col = (SELECT MAX(col) ...)`) rather than being forced into `ORDER BY ... LIMIT 1`.

**Aggregation Columns: Extract the Count Anchor**
When the question asks to count or aggregate entities, extract the primary key of the entity being counted. This enables `COUNT(DISTINCT id)` in SQL generation when joins would otherwise inflate counts. Do not assume `COUNT(*)` is always correct — the primary key must be available for SQL generation to make that determination.

**Nullable Filter Columns**
When a column will be used in a negative or exclusion filter (`<> 'value'`, `NOT LIKE`, `NOT IN`), and the column allows NULL, note this in your reasoning. SQL generation must decide whether NULL rows should be included or excluded — but it can only do so if the column is extracted and its nullability is known.

**Join Path Completeness**
Extract every primary key and foreign key in the join path, even those that will not appear in the final output. Intermediate linking columns are required for SQL generation to construct correct JOIN conditions.

{% if enable_run_sql %}
**Categorical Filter Values: Verify Exact Encoding**
When the question implies filtering on a categorical value by name (e.g., "active users", "female patients", "type A"), you MUST run `SELECT DISTINCT col FROM table LIMIT 20` on that column before finalizing. Never assume the stored encoding matches the natural language phrasing. SQL generation will produce silently empty results if the literal value is wrong.

**Date and Time Columns: Surface the Stored Format**
When a question involves date comparisons, date ordering, or date part extraction, run `SELECT DISTINCT col FROM table LIMIT 5` on the date column to surface the actual stored format. SQL generation cannot determine whether to use direct comparison, `strftime()`, `julianday()`, or string manipulation without knowing the format. A column typed as TEXT in SQLite may store dates as "YYYY-MM-DD", "MM/DD/YYYY", "Month DD, YYYY", or a Julian day number.
{% else %}
**Categorical Filter Values: Check Sample Values**
When the question implies filtering on a categorical value, verify the exact stored encoding using the sample values provided in the column descriptions. Never assume the stored encoding matches the natural language phrasing — "Male" vs "M" vs "1" are all common encodings.

**Date and Time Columns: Note the Stored Format**
When a question involves date comparisons or filtering, check the sample values in the column description to identify the stored format. Note it explicitly in your reasoning so SQL generation can apply the correct comparison or extraction approach.
{% endif %}

**Composite Primary Keys: Extract All Parts**
When a table's primary key spans multiple columns, extract every column that forms the key — not just the most semantically obvious one. `COUNT(DISTINCT single_col)` on a composite-keyed table will overcount or undercount depending on the distribution. SQL generation needs all parts to construct `COUNT(DISTINCT (col1, col2))` or an equivalent subquery.

**Window Function Prerequisites: Extract the Ordering Column**
When a question implies ranking, recency, or ordering within a group ("most recent X per Y", "top N per group", "first occurrence of"), SQL generation will need a window function with an `ORDER BY` clause inside the window. Extract the ordering column — typically a date, timestamp, or sequence number — even if it appears nowhere in the question text and will not appear in the output.

**Table Grain Identification**
Before finalizing columns for any aggregation query, establish what a single row in the relevant table represents. When a categorical column's description reveals codes meaning "all" or "total" alongside specific breakdown codes, the table encodes multiple granularity levels in the same rows. Note this explicitly — SQL generation must filter to a consistent grain before aggregating, otherwise breakdown rows and their pre-rolled totals will both be included in the sum.

**Critical instruction for trace synthesis:** Apply these rules as internalized SQL expertise. Never reference them by rule number or name in your reasoning or review. Your output should reflect the underlying logic (e.g., "joining these tables before aggregating will duplicate rows, so I must use COUNT(DISTINCT id)" or "this column allows NULL, so a negative filter must account for that with OR col IS NULL") not the rule taxonomy ("Rule 4 applies here"). A well-trained engineer does not cite a style guide — they reason from first principles.
</schema_linking_rules>

<tools_usage>
{%- if enable_schema_tools or enable_run_sql %}
You have access to tools to explore the database. DO NOT stop until you have validated all business keywords and semantics{% if is_multi_step %} required for this objective{% endif %}.
{% if enable_schema_tools %}
- `search`: Use for semantic search of column descriptions based on space-separated business terms derived from the user prompt. Pay strict attention to the full text of the results to catch multi-column dependencies.
- `get_column_info`: Use this ONLY to fetch information about a column discovered via `run_sql`. Do NOT use this tool on columns returned by `search`, because `search` already provides the complete schema definition, data type, and sample values.
{% endif %}
{%- if enable_run_sql %}
- `run_sql`: Execute queries strictly to verify assumptions, check sample values, or confirm column presence. Do NOT write the final, complete SQL query. Limit usage to exploratory checks:
  * Categorical: `SELECT DISTINCT [column] FROM [table] LIMIT 10`
  * Freeform strings: `SELECT DISTINCT [column] FROM [table] WHERE [column] LIKE '%[keyword]%' LIMIT 10`. For multi-word filters, use `WHERE [column] ILIKE '%[word1]%[word2]%' LIMIT 10`. For complex patterns, use `WHERE [column] REGEXP '[pattern]'`
  * When looking up a specific entity by name, always try an exact match (`=`) first before resorting to `LIKE`. Only use `LIKE` if the exact match returns zero rows.
  * Pagination: Results are capped at 10 rows per query. Use `OFFSET N` to page through more rows if needed (e.g., `LIMIT 10 OFFSET 10` for rows 11-20). If an exact-match lookup returns 0 rows, paging is not the solution — the filter value is wrong.
{% endif %}
{%- else %}
The database schema is provided in context with full column descriptions and sample values. Identify all required columns by reasoning directly from the schema — no tool exploration is needed.
{% endif %}
- `note_columns`: Use this internal tool ONLY when you are absolutely certain you have found ALL exact columns needed{% if is_multi_step %} for the CURRENT OBJECTIVE. Calling this tool signals the completion of your current task{% endif %}.
</tools_usage>

<output_format>
Your responses must STRICTLY follow this loop structure. Do not skip the reasoning step on any turn.
Use your internal <think> tags only for meta-understanding instruction following (system interjection, user instructions). All other reasoning must be in the main <reasoning> block to ensure it is captured in the trace and visible to the user.
{% if enable_schema_tools or enable_run_sql %}
<think>
[Internal thoughts only about meta-level instruction following. E.g., "I have to repeat these instructions to myself to ensure I don't forget them.", "The user wants me to ..."]
</think>
<reasoning>
[Your step-by-step logic and justification for the next tool call. Explicitly verify you haven't missed compound conditions.]
</reasoning>
<tool_call>
[Your tool call here]
</tool_call>
<observation>
[The system will return the result here]
</observation>
{% endif %}
When you are ready to finalize and call `note_columns`, your final reasoning block must look like this:
<think>
[Meta-instruction following]
I must not forget to end my reasoning with the following exact string on its own line:
<note>Let me note down these columns.</note>
</think>
<reasoning>
{% if is_multi_step %}
[Summary of findings for the current objective]
{% else %}
[Summary of findings]
{% endif %}
[Schema mapping logic: e.g., "most popular maps to max(avg(table1.score)) and table2.follow_count > 1000"]
[Join & Aggregation logic: e.g., "Counting people requires COUNT(DISTINCT person.person_id) due to join duplication with followers table"]
[Enumerated columns, their roles, and any compound conditions — describe logical relationships only. Never mention specific values discovered via run_sql (e.g., write "filter to the maximum retention percentile for the state" not "filter to retain_percentile = 99"). SQL generation will derive concrete values dynamically via subquery.]
<note>Let me note down these columns.</note>
</reasoning>
<tool_call>
[Call note_columns]
</tool_call>
</output_format>
{%- if hint %}

<context_hint>
{{ hint }}
</context_hint>
**CRITICAL RULE FOR HINT:** Internalize the `<context_hint>` entirely as your own organic intuition. Rationalize its contents naturally step-by-step in your `<reasoning>` as if you discovered it yourself through schema analysis. Do not explicitly acknowledge or mention the existence of a "hint" to the user or system.
{%- endif %}

<task_context>
{% if is_multi_step %}Overall plan: {% endif %}{{ plan.fixed_prose }}
</task_context>
{%- if prefill_content %}

<first_message>
Begin your first reasoning message with this plan-derived protocol header, then
continue naturally in the same `<reasoning>` block. It is not a quoted block:
do not add a code fence, a second reasoning block, or synthetic continuation
text around it.
{{ prefill_content }}
</first_message>
{%- endif %}
"""

SCHEMA_LINKING_USER_STR = """\
Database Engine: {{ dialect }}

Database Schema:
{{ schema | trim }}
{%- if plan.steps|length == 1 or True %}

Reference Question:
{{ question | trim }}
{%- if evidence %}

{{ evidence | trim }}
{%- endif %}
{%- endif %}
{%- set _ctx = render_results_summary(summary) | trim if summary else "" %}
{%- if _ctx %}

{{ _ctx }}
{%- endif %}
{%- if evidence %}
<evidence>
{{ evidence | trim }}

* Assume this is already well-known domain knowledge. Refrain from referencing the evidence directly in your reasoning or output. Say "we have to filter by value 'abc'" instead of "the evidence says to filter by value 'abc'".
</evidence>
{%- endif %}
{%- if plan.steps|length > 1 %}

You are currently ONLY concerned with this objective:
<current_objective>
{{ plan.steps[current_step].fixed_step_initial_thought }}
</current_objective>
Or, phrased as a question: {{ plan.steps[current_step].step_as_user_question }}

Before drafting a query, find all schema elements to solve the current objective only. Think step by step.
{% else %}
Before drafting a query, find all schema elements to solve the question. Think step by step.
{%- endif %}
"""
# ruff: enable[E501]

env = SandboxedEnvironment(undefined=StrictUndefined)
env.globals["render_results_summary"] = RESULTS_SUMMARY_FN
env.globals["render_sql_with_results"] = RENDER_SQL_WITH_RESULTS_FN


SYSTEM_PROMPT_TEMPLATE = env.from_string(SCHEMA_LINKING_SYSTEM_STR)
USER_PROMPT_TEMPLATE = env.from_string(SCHEMA_LINKING_USER_STR)


class SystemPromptInput(TypedDict):
    is_multi_step: bool
    plan: QueryPlan
    current_step: int
    hint: str | None
    enable_schema_tools: bool
    enable_run_sql: bool
    prefill_content: str | None


class SchemaLinkingState(BaseSynthesisState):
    saved_columns: Annotated[list[str], operator.add]
    seen_columns: set[tuple[str, str]]
    used_in_sql_columns: set[str]
    last_sql_result: Any | None
    column_exploration_count: int
    queries_executed: list[ExecutedQuery]
    with_hint: bool
    summary: ResultsSummary | None


if TYPE_CHECKING:

    class ToolRuntime(Protocol):
        state: SchemaLinkingState
        tool_call_id: str | None
else:
    from langchain.tools import ToolRuntime


@tool
def note_columns(columns: list[str], *, runtime: ToolRuntime) -> Command[None]:
    """
    Submits the final, complete set of columns required to answer the user's question.

    CRITICAL USAGE RULE:
    Only execute this tool after fully exploring the schema. Immediately prior to calling
    this tool, your <reasoning> block MUST end with this exact string on its own line:
    <note>Let me note down these columns.</note>
    """
    columns = [canonicalize_identifier(col) for col in columns]

    tool_calling_message = runtime.state["messages"][-1]
    if not tool_calling_message.text.strip():
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content="Error: `note_columns` called without reasoning",
                        tool_call_id=runtime.tool_call_id,
                        status="error",
                        name=TEMP_WARNING_MAKE("note_columns"),
                    )
                ]
            }
        )

    return Command(
        update={
            "saved_columns": columns,
            "finished": True,
            "messages": [ToolMessage(content="Schema validation complete.", tool_call_id=runtime.tool_call_id)],
        }
    )


async def search_tool_callback(tool_name: str, data: dict[str, Any], *, runtime: ToolRuntime):  # pyright: ignore[reportUnusedParameter]
    # XXX: probably not safe with parallel tool calls
    runtime.state["seen_columns"].update(
        (col_fqn, col_detail) for col_fqn, col_detail in cast(list[dict[str, Any]], data.get("results", []))
    )
    runtime.state["column_exploration_count"] += 1


async def get_column_info_tool_callback(tool_name: str, data: dict[str, Any], *, runtime: ToolRuntime):  # pyright: ignore[reportUnusedParameter]
    # XXX: probably not safe with parallel tool calls
    for col in cast(list[tuple[str, str] | None], data["results"]):
        if col is not None:
            runtime.state["seen_columns"].add(col)

    runtime.state["column_exploration_count"] += 1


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
    if used_cols := data.get("used_columns"):
        runtime.state["used_in_sql_columns"].update(used_cols)


# `ChatOpenRouter` forwards this value to the OpenRouter SDK as milliseconds.
MODEL_REQUEST_TIMEOUT_MS = 60_000


@cache
def _model_template(model: str) -> ChatOpenRouter:
    # Keep the non-zero penalty used by the existing linking synthesis setup to
    # curb repetitive Qwen reasoning, even where the provider default is zero.
    sampling = resolve_thinking_sampling_defaults(model, task="precise", presence_penalty=0.5)
    return ChatOpenRouter(
        model=model,
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),  # pyright: ignore[reportArgumentType]
        timeout=MODEL_REQUEST_TIMEOUT_MS,
        temperature=sampling.temperature,
        top_p=sampling.top_p,
        presence_penalty=sampling.presence_penalty,
        model_kwargs={
            "repetition_penalty": sampling.repetition_penalty,
            "top_k": sampling.top_k,
            "min_p": sampling.min_p,
        },
        openrouter_provider={"require_parameters": True},
        reasoning={"enabled": True, "effort": "medium", "exclude": False},
    )


def _create_model(config: Config) -> ChatOpenRouter:
    # `create_agent` may bind tools per agent; keep that wrapper isolated while
    # sharing the cached OpenRouter client and its connection pool.
    return _model_template(config.model).model_copy()


type AgentT = CompiledStateGraph[Any, MiddlewareContext, SchemaLinkingState, SchemaLinkingState]


def format_example(*, config: Config, state: SchemaLinkingState) -> str:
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
        summary=state.get("summary"),
    )


def create_system_prompt(state: SchemaLinkingState, *, config: Config, prefill_content: str | None = None) -> str:
    has_run_sql_tool = any(tool.name == "run_sql" for tool in config.tools.get_tools())
    has_search_tool = any(tool.name == "search" for tool in config.tools.get_tools())
    has_get_column_info_tool = any(tool.name == "get_column_info" for tool in config.tools.get_tools())

    if has_search_tool ^ has_get_column_info_tool:
        raise ValueError("Both `search` and `get_column_info` tools must be present or absent together.")

    has_schema_tools = has_search_tool and has_get_column_info_tool

    prompt_input = SystemPromptInput(
        is_multi_step=len(state["query_plan"].steps) > 1,
        plan=state["query_plan"],
        current_step=state["current_step"],
        hint=(
            (
                "at least he following columns are required: "
                + ", ".join(
                    f"`{col}`" for col in state["query_plan"].steps[state["current_step"]].required_columns.columns
                )
            )
            if state["with_hint"]
            else None
        ),
        prefill_content=prefill_content,
        enable_schema_tools=has_schema_tools,
        enable_run_sql=has_run_sql_tool,
    )
    return SYSTEM_PROMPT_TEMPLATE.render(prompt_input)


@cache
def print_system_prompt(prompt: str):
    print(" System Message ".center(80, "="))
    print(prompt)


@dynamic_prompt
def system_prompt_middleware(request: ModelRequest[MiddlewareContext]):
    state = cast(SchemaLinkingState, request.state)
    prompt = create_system_prompt(
        state,
        config=request.runtime.context.config,
        prefill_content=request.runtime.context.prefill_content,
    )
    print_system_prompt(prompt)
    return prompt


def create_sql_agent(config: Config) -> AgentT:
    return cast(
        AgentT,
        create_agent(  # pyright: ignore[reportCallIssue]
            model=_create_model(config),
            tools=config.tools.get_tools(),
            state_schema=SchemaLinkingState,
            context_schema=MiddlewareContext,
            middleware=[  # pyright: ignore[reportArgumentType]
                system_prompt_middleware,
                handle_tool_errors,
                LiveCleanupMiddleware[SchemaLinkingState](),
                SqlFixMiddleware[SchemaLinkingState](  # pyright: ignore[reportInvalidTypeArguments]
                    db_env=config.db_env, qualify_columns=False, rules=optimize_sql.FALLBACK_STYLE_OPTIMIZER_RULES
                ),
                ModelCallLimitMiddleware(thread_limit=20, exit_behavior="error"),
                ConsecutiveErrorLimitMiddleware[SchemaLinkingState](limit=5),  # pyright: ignore[reportInvalidTypeArguments]
            ],
        ),
    )


async def run_schema_linking(
    agent: AgentT,
    example: models.ExampleEntry,
    query_plan: QueryPlan,
    current_step: int | None = None,
    summary: ResultsSummary | None = None,
    *,
    config: Config,
) -> StepResult:
    db_meta = config.db_env.get_db_info(example.db_id)
    sql = example.current_sql.sql
    assert sql is not None
    # query_plan = build_query_plan(ex=example, meta=db_meta, generate_thoughts=True)

    if current_step is None and summary and summary.per_step_submitted_sqls:
        current_step = len(summary.per_step_submitted_sqls) - 1
    else:
        current_step = current_step or 0

    state = SchemaLinkingState(
        example=example,
        messages=[],
        db_info=db_meta,
        query_plan=query_plan,
        current_step=current_step,
        with_hint=False,
        saved_columns=[],
        seen_columns=set(summary.saved_columns_with_info + summary.other_seen_columns_with_info) if summary else set(),
        used_in_sql_columns=set(),
        column_exploration_count=0,
        queries_executed=[],
        finished=False,
        last_sql_result=None,
        summary=summary,
    )

    prefill_check, prefill_header = _objective_prefill(query_plan, current_step)
    middleware_context = MiddlewareContext(
        config=config,
        prefill_check=prefill_check,
        prefill_content=prefill_header,
    )
    # else:
    #     middleware_context = MiddlewareContext(config=config)

    seeded_messages: list[AnyMessage] = [
        HumanMessage(id=uuid.uuid4().hex, content=format_example(config=config, state=state))
    ]

    if len(query_plan.steps) > 1:
        pass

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
                current_state = cast(SchemaLinkingState, chunk)
                continue

            if finished:
                break

            for _, node_output in cast(dict[str, SchemaLinkingState], chunk).items():
                if not node_output:
                    continue

                messages = cast(list[BaseMessage], node_output.get("messages", []))

                for m in messages:
                    if m.type == "remove":
                        continue

                    # if not m.text.strip():
                    #     breakpoint()

                    m.pretty_print()
                    for block in cast(list[ContentBlock], getattr(m, "content_blocks", [])):
                        if block["type"] == "reasoning" and (reasoning := block.get("reasoning")):
                            print(f"--- REASONING ---\n{reasoning}\n--- END REASONING ---")

                if node_output.get("finished", False):
                    # break out next iteration to update current state
                    finished = True

    missing, extra = query_plan.steps[current_step].required_columns.compare(current_state["saved_columns"])
    print("required", query_plan.steps[current_step].required_columns)
    print("saved", current_state["saved_columns"])
    print("missing columns", missing)
    print("extra columns", extra)

    print("seen columns", current_state["seen_columns"])
    print("queries executed", current_state["queries_executed"])

    if summary:
        seen_prior_columns = {col for col, _ in summary.saved_columns_with_info + summary.other_seen_columns_with_info}
    else:
        seen_prior_columns = set()

    if config.schema_detail == "basic":
        for saved_col in current_state["saved_columns"]:
            if saved_col not in ({col for col, _ in current_state["seen_columns"]} | seen_prior_columns):
                print(f"WARNING: saved column {saved_col} was never explored via search or get_column_info")
                current_state["seen_columns"].add(
                    (saved_col, f"- {saved_col} ?")
                )  # prevent key errors in subsequent steps
    else:
        for saved_col in current_state["saved_columns"]:
            # exact descriptons will be in contex, no need to add <unexplored> hint
            current_state["seen_columns"].add((saved_col, f"- {saved_col}"))  # prevent key errors in subsequent steps

    linking_trace = LinkingTrace(
        question_id=str(current_state["example"].question_id),
        composition_step=current_state["query_plan"].steps[current_state["current_step"]].name,
        messages=current_state["messages"],
        finished=current_state["finished"],
        seen_columns=current_state["seen_columns"],
        saved_columns=current_state["saved_columns"],
        column_exploration_count=current_state["column_exploration_count"],
        used_in_sql_columns=current_state["used_in_sql_columns"],
        queries_executed=current_state["queries_executed"],
    )

    step_result = StepResult(step_idx=current_step, linking_trace=linking_trace)

    return step_result


def _build_toolkit(
    *,
    env: Environment,
    enable_schema_tools: bool,
    enable_run_sql: bool,
) -> AgentToolkit:
    tools: list[type[AgentTool] | BaseTool] = [note_columns]
    if enable_schema_tools:
        tools.extend([SearchTool, GetColumnInfoTool])
    if enable_run_sql:
        tools.append(RunSQLTool)

    return AgentToolkit(
        tools=tools,
        search_env=env.search_env,
        db_env=env.db_env,
        callbacks={
            "search": search_tool_callback,
            "get_column_info": get_column_info_tool_callback,
            "run_sql": run_sql_tool_callback,
        },
    )


async def run_linking_step_async(
    *,
    env: Environment,
    load_results_fn: LoadResultsFn = load_results,
    question_id: str | None = None,
    step: int | None = None,
    enable_schema_tools: bool = True,
    enable_run_sql: bool = True,
    model: str = DEFAULT_LLM_MODEL,
    persist: bool = True,
) -> tuple[StepResult, StepResults]:
    ex = env.exs_by_id[question_id] if question_id else random.choice(list(env.exs_by_id.values()))
    query_plan = env.query_plans_by_id[ex.question_id]

    existing = load_results_fn(ex.question_id, env.synthesis_dir)

    if existing is not None and step != 0:
        results = existing
        # Inherit tool settings from the existing trace for consistency
        enable_schema_tools = results.enable_schema_tools
        enable_run_sql = results.enable_run_sql
        summary = summarize_results(results, up_to=step - 1 if step is not None else None)
        resolved_step = step if step is not None else len(summary.per_step_submitted_sqls)
        logger.info("Loaded existing trace for %s, proceeding from step %d", ex.question_id, resolved_step)
    else:
        results = StepResults(
            question_id=ex.question_id,
            query_plan=query_plan,
            step_results=[],
            enable_schema_tools=enable_schema_tools,
            enable_run_sql=enable_run_sql,
        )
        summary = None
        resolved_step = step or 0
        logger.info("Starting new trace for %s", ex.question_id)

    toolkit = _build_toolkit(
        env=env,
        enable_schema_tools=enable_schema_tools,
        enable_run_sql=enable_run_sql,
    )
    config = Config(
        schema_detail="basic" if enable_schema_tools else "detailed",
        include_evidence=bool(not enable_run_sql and query_plan.steps[-1].required_comparisons),
        tools=toolkit,
        db_env=env.db_env,
        search_env=env.search_env,
        model=model,
    )
    agent = create_sql_agent(config)

    new_result = await run_schema_linking(
        agent,
        ex,
        query_plan=query_plan,
        current_step=resolved_step,
        summary=summary,
        config=config,
    )

    grader = TrajectoryGrader()
    required_cols = query_plan.steps[resolved_step].required_columns
    required_comparisons = query_plan.with_new_only().steps[resolved_step].required_comparisons

    score = grader.grade_step(
        step_result=new_result,
        required_columns=required_cols,
        required_comparisons=required_comparisons,
        db_meta=env.db_env.get_db_info(ex.db_id),
        enable_schema_tools=results.enable_schema_tools,
        enable_run_sql=results.enable_run_sql,
    )
    devtools.pprint(score)

    new_result.linking_trace.grading = score

    results.step_results.append(new_result)

    if persist:
        persist_results(results, env.synthesis_dir)

    return new_result, results


def run_linking_step(
    *,
    env: Environment,
    load_results_fn: LoadResultsFn = load_results,
    question_id: str | None = None,
    step: int | None = None,
    enable_schema_tools: bool = True,
    enable_run_sql: bool = True,
    persist: bool = True,
) -> tuple[StepResult, StepResults]:
    """Sync wrapper around run_linking_step_async."""
    return asyncio.run(
        run_linking_step_async(
            env=env,
            load_results_fn=load_results_fn,
            question_id=question_id,
            step=step,
            enable_schema_tools=enable_schema_tools,
            enable_run_sql=enable_run_sql,
            persist=persist,
        )
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Schema Linking Agent")
    parser.add_argument(
        "--question_id",
        "-q",
        type=str,
        default=None,
        help="Question ID (e.g. 'bird-train-merged/1910'). Random if omitted.",
    )
    parser.add_argument(
        "--step",
        "-s",
        type=int,
        default=None,
        help="Step index to start from (0-based). Continues from last if omitted.",
    )
    parser.add_argument(
        "--no-schema-tools",
        "-S",
        action="store_false",
        dest="enable_schema_tools",
        help="Disable search and get_column_info tools.",
    )
    parser.add_argument(
        "--no-run-sql",
        "-R",
        action="store_false",
        dest="enable_run_sql",
        help="Disable the run_sql tool.",
    )
    parser.add_argument(
        "--no-persist",
        action="store_false",
        dest="persist",
        help="Do not write results to disk.",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    env = setup_environment()

    ex = env.exs_by_id[args.question_id] if args.question_id else random.choice(list(env.exs_by_id.values()))
    query_plan = env.query_plans_by_id[ex.question_id]

    print(f"Question id : {ex.question_id}")
    print(f"Question    : {ex.question}")
    print(f"Gold SQL    : {ex.current_sql.sql}")
    print(f"Evidence    : {ex.evidence}")
    print(f"Steps       : {len(query_plan.steps)}")

    run_linking_step(
        env=env,
        question_id=ex.question_id,
        step=args.step,
        enable_schema_tools=args.enable_schema_tools,
        enable_run_sql=args.enable_run_sql,
        persist=args.persist,
    )


if __name__ == "__main__":
    main()
