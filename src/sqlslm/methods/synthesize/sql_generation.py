from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

import dotenv
from jinja2.sandbox import SandboxedEnvironment
from langchain.agents import create_agent
from langchain.agents.middleware.types import ModelRequest, dynamic_prompt
from langchain.messages import (
    AIMessage,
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

from sqlslm import models
from sqlslm.bird import datasets, db_metadata
from sqlslm.methods.config import Config
from sqlslm.methods.db_schema import get_basic_schema_info, get_detailed_schema_info
from sqlslm.methods.envs import DbEnvironment, SemanticSearchEnvironment
from sqlslm.methods.middlewares import SqlFixMiddleware
from sqlslm.methods.state import CustomStateLangchain as CustomState
from sqlslm.methods.tools import AgentToolkit, RunSQLTool

from .decomposition import QueryPlan
from .schema_linking import LinkingTrace

dotenv.load_dotenv()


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
{% endif %}
3. Precision: Output only the exact information requested. Rely strictly on the schema metadata, selected columns, and the provided schema linking logic.
4. Accuracy: Ensure correct parentheses pairing, comma placement, and syntax specific to the requested Database Engine. Apply advanced operations (multi-table joins, window functions, date processing) efficiently where appropriate.
5. Aliasing: Always use explicit aliasing for expressions. E.g., never do a bare `SELECT COUNT(*)`. Always alias it as `SELECT COUNT(*) AS count` -- ideally with a semantic name -- or similar.
</instructions>

<reasoning_process>
Before invoking any tools, conduct your internal monologue inside <reasoning> tags. You must:
1. Understand Intent: Summarize the core objective for the {% if is_multi_step %}CURRENT STEP{% else %}entire question{% endif %}.
2. Review Linked Schema: Map the objective to the explicitly Selected Columns provided in the prompt. Pay close attention to the "Schema Linking Logic" provided by the previous analytical step—it dictates your join paths and aggregation rules.
3. Query Design: Outline the planned SQL structure (CTEs, SELECT, FROM, JOIN conditions, WHERE filters, GROUP BY/ORDER BY operations).
4. Logic & Syntax Check: Explicitly verify that your planned SQL meets all implicit constraints (e.g., handling duplicate rows in joins, correct aggregation granularity).
</reasoning_process>

<tools_usage>
You have access to tools to test and validate your SQL before finalizing it. DO NOT stop until you are certain the query executes without syntax errors and returns logically sound data.

- `run_sql`: Execute your drafted SQL to verify syntax, check sample values, or validate join paths. You MUST test complex queries or intermediate CTEs here to catch errors organically.
- `search` & `get_column_info`: Use these selectively if you discover a gap in your schema knowledge during query drafting.
- `submit_sql`: Use this internal tool ONLY when you have finalized and tested the SQL query. Calling this tool signals the completion of your current task. Before submitting, ensure the exact query was executed before with `run_sql`.
</tools_usage>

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
"""

SQL_GEN_USER_PROMPT = """\
Database Engine: {{ dialect }}

Database Schema:
{{ schema }}

{% if linked_columns -%}
Selected Columns:
{% for col in linked_columns -%}
{{ col }}
{% endfor -%}
{% endif -%}

{% if seen_columns -%}

Other Explored Columns:
{% for col in seen_columns -%}
{{ col }}
{% endfor -%}
{% endif -%}

{% if queries_executed -%}

Executed Queries:
{% for query_data in queries_executed %}
```sql
{{ query_data["sql"] }}

```
{% for row in query_data.get("results", []) -%}
{{ row }}
{% endfor -%}
({{ query_data.get("results", []) | length }} out of {{ query_data.get("total", "unknown") }} total rows)
{% if not loop.last %}
{% endif -%}
{% endfor -%}
{% endif -%}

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
{{ plan.steps[0].step_initial_thought }}
</current_step>
Or, phrased as a question: {{ plan.steps[0].step_as_user_question }}
{% else -%}
Draft and test the SQL to solve the question. Think step by step.
{% endif -%}
"""
# ruff: enable[E501]


env = SandboxedEnvironment()

SYSTEM_PROMPT_TEMPLATE = env.from_string(SQL_GEN_SYSTEM_PROMPT)
USER_PROMPT_TEMPLATE = env.from_string(SQL_GEN_USER_PROMPT)


class SqlGenerationState(CustomState):
    final_sql: str | None
    saved_columns: list[str]
    seen_columns: set[tuple[str, str]]
    schema_linking_reasoning: str
    db_info: db_metadata.DbInfo
    finished: bool
    query_plan: QueryPlan
    current_step: int
    with_hint: bool
    queries_executed: list[dict[str, Any]]


type AgentT = CompiledStateGraph[SqlGenerationState, Any, SqlGenerationState, SqlGenerationState]


@tool
def submit_sql(sql: str, *, runtime: ToolRuntime) -> Command[None]:
    """
    Submits the final, complete, and verified SQL query.

    CRITICAL USAGE RULE:
    Only execute this tool after drafting and testing the query. Immediately prior to calling
    this tool, your <reasoning> block MUST end with this exact string on its own line:
    <submit>Let me submit the final SQL query.</submit>
    """
    tool_calling_message = runtime.state["messages"][-1]

    # Enforce the strict formatting tag constraint
    if "<submit>Let me submit the final SQL query.</submit>" not in tool_calling_message.text.strip():
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content="Error: `submit_sql` called without the correct <submit> tag in reasoning.",
                        tool_call_id=runtime.tool_call_id,
                        status="error",
                        name="invalid_submit_sql",
                    )
                ]
            }
        )

    return Command(
        update={
            "final_sql": sql,
            "finished": True,
            "messages": [ToolMessage(content="SQL Generation complete.", tool_call_id=runtime.tool_call_id)],
        }
    )


def format_example(*, config: Config, state: SqlGenerationState) -> str:
    db_env = config.db_env
    db_info = db_env.get_db_info(state["example"].db_id)
    fmt_schema = get_basic_schema_info if config.schema_detail == "basic" else get_detailed_schema_info
    schema_context = fmt_schema(db_info)

    # {
    #     "sql": data["sql"],
    #     "db_id": data["db_id"],
    #     "results": data.get("results"),
    #     "total": data.get("total", -1),
    #     "error": data.get("error"),
    # }

    col_detail_map = dict(state["seen_columns"])

    return USER_PROMPT_TEMPLATE.render(
        dialect="SQLite",
        schema=schema_context,
        question=state["example"].question,
        evidence=state["example"].evidence if config.include_evidence else None,
        linked_columns=[col_detail_map[col] for col in state["saved_columns"]],
        seen_columns=[col_detail for col, col_detail in state["seen_columns"] if col not in state["saved_columns"]],
        queries_executed=[query_data for query_data in state["queries_executed"] if not query_data.get("error")],
        plan=state["query_plan"],
    )


def create_system_prompt(state: SqlGenerationState) -> str:
    return SYSTEM_PROMPT_TEMPLATE.render(is_multi_step=len(state["query_plan"].steps) > 1)


@dynamic_prompt
def system_prompt_middleware(request: ModelRequest) -> str:
    state = cast(SqlGenerationState, request.state)
    prompt = create_system_prompt(state)
    return prompt


llm = ChatOpenRouter(
    # model="qwen/qwen3.5-9b",e
    # model="qwen/qwen3.5-27b",
    model="qwen/qwen3.5-397b-a17b",
    # model="qwen/qwen3.5-122b-a10b",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),  # pyright: ignore[reportArgumentType]
    # temperature=1.0,
    temperature=0.7,
    top_p=0.8,
    # model_kwargs={"reasoning": {"enabled": True}},
    presence_penalty=1.5,
    model_kwargs=dict(
        repetition_penalty=1.0,
        top_k=20,
    ),
    # extra_body={
    #     # "min_p": 0.0,
    #     # try exclude providers not supporting assistant prefill
    #     "provider": {
    #         "require_parameters": True,
    #         # "only": ["novita/bf16"],
    #         # "only": [
    #         #     # "digitalocean",
    #         #     "deepinfra/fp8",
    #         #     # "together",
    #         #     # "morph"
    #         # ],
    #     },
    # },
    openrouter_provider={"require_parameters": True},
    reasoning={"enabled": True, "effort": "medium", "exclude": False},
    # reasoning={"enabled": False},
)

# llm = ChatOpenAI(
#     # model="qwen/qwen3.5-9b",
#     # model="qwen/qwen3.5-27b",
#     model="qwen/qwen3.5-397b-a17b",
#     # model="qwen/qwen3.5-122b-a10b",
#     base_url="https://openrouter.ai/api/v1",
#     api_key=os.getenv("OPENROUTER_API_KEY"),  # pyright: ignore[reportArgumentType]
#     # temperature=1.0,
#     temperature=0.7,
#     top_p=0.8,
#     model_kwargs={},
#     extra_body={
#         # "min_p": 0.0,
#         "presence_penalty": 1.5,
#         "repetition_penalty": 1.0,
#         "top_k": 20,
#         # try exclude providers not supporting assistant prefill
#         "provider": {
#             "require_parameters": True,
#             # "only": ["novita/bf16"],
#             # "only": [
#             #     # "digitalocean",
#             #     "deepinfra/fp8",
#             #     # "together",
#             #     # "morph"
#             # ],
#         },
#         "reasoning": {"enabled": True},
#     },
# )


def create_sql_agent(config: Config) -> AgentT:
    return cast(
        AgentT,
        create_agent(  # pyright: ignore[reportCallIssue]
            model=llm,
            tools=config.tools.get_tools(),
            state_schema=SqlGenerationState,
            middleware=[system_prompt_middleware, SqlFixMiddleware[SqlGenerationState](db_env=config.db_env)],  # pyright: ignore[reportArgumentType]
        ),
    )


async def run_sql_generation(
    agent: AgentT,
    example: models.ExampleEntry,
    *,
    linking_trace: LinkingTrace,
    query_plan: QueryPlan,
    config: Config,
):
    db_meta = config.db_env.get_db_info(example.db_id)
    # query_plan = build_query_plan(ex=example, meta=db_meta, generate_thoughts=True)

    state = SqlGenerationState(
        example=example,
        messages=[],
        db_info=db_meta,
        query_plan=query_plan,
        current_step=0,
        with_hint=False,
        saved_columns=linking_trace.saved_columns,
        seen_columns=linking_trace.seen_columns,
        queries_executed=linking_trace.queries_executed,
        finished=False,
        final_sql=None,
        schema_linking_reasoning=linking_trace.final_reasoning,
    )

    human_msg_content = format_example(config=config, state=state)
    seeded_messages: list[AnyMessage] = [HumanMessage(content=human_msg_content)]

    # linking_logic = linking_trace.final_reasoning

    # bridge_reasoning = (
    #     f"{linking_logic}\n\n"
    #     "Now, based on these validated columns and logical paths, let me draft and test the SQL query."
    # )

    # prefill_ai_content = f"<reasoning>\n{bridge_reasoning}\n</reasoning>"
    prefill_reasoning = (
        linking_trace.final_reasoning.strip().removeprefix("<reasoning>").removesuffix("</reasoning>").strip()
    )

    seeded_messages.append(AIMessage(content=f"<reasoning>\n{prefill_reasoning}\n</reasoning>"))

    seeded_messages.append(
        HumanMessage(
            content=(
                "You did not call a tool in your last message. "
                "Start your message EXACTLY by continuing your thought process and calling a tool to test your query:\n"
                "```\n"
                "<reasoning>\n"
                f"{prefill_reasoning}\n"
                "[continued reasoning and tool call]\n"
                "```"
            ),
            name="prefill_warning",
        )
    )

    state["messages"].extend(seeded_messages)

    for m in seeded_messages:
        m.pretty_print()

    current_state = state
    finished = False

    async for chunk_type, chunk in agent.astream(state, stream_mode=["updates", "values"]):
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

                for block in cast(list[ContentBlock], getattr(m, "content_blocks", [])):
                    if block["type"] == "reasoning" and (reasoning := block.get("reasoning")):
                        print(f"--- REASONING ---\n{reasoning}\n--- END REASONING ---")

                m.pretty_print()

            if node_output.get("finished", False):
                # break out next iteration to update current state
                finished = True

    print("SQL Generation finished. Final state:")
    print(current_state["final_sql"])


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


if __name__ == "__main__":
    import asyncio
    import random  # noqa: F401  # pyright: ignore[reportUnusedImport]

    from sqlslm.bird import paths

    db_env = DbEnvironment(db_metadata.load_or_create_db_metadata(datasets.BIRD_DB_TRAIN))
    search_env = SemanticSearchEnvironment()
    toolkit = AgentToolkit(
        tools=[RunSQLTool, submit_sql],
        search_env=search_env,
        db_env=db_env,
        callbacks={
            # "search": search_tool_callback,
            # "get_column_info": get_column_info_tool_callback,
            "run_sql": run_sql_tool_callback,
        },
    )

    config = Config(
        schema_detail="basic",
        include_evidence=False,
        tools=toolkit,
        db_env=db_env,
        search_env=search_env,
    )
    agent = create_sql_agent(config)
    exs = [
        ex
        for line in paths.DEFAULT_MERGED_POLISHED_PATH.read_text().splitlines()
        if "revisql" in (ex := models.ExampleEntry.model_validate_json(line)).original_question_id
        if ex.current_sql.sql is not None
        if "WITH " in ex.current_sql.sql
    ]
    exs_by_id = {ex.question_id: ex for ex in exs}
    # ex = random.choice(exs)

    linking_trace = LinkingTrace.model_validate_json(Path("schema_linking_trace.json").read_text())
    ex = exs_by_id[linking_trace.question_id]
    query_plans = [
        QueryPlan.model_validate_json(line)
        for line in Path("./synthesis/plans_merged_train-polished.jsonl").read_text().splitlines()
    ]
    query_plans_by_id = {plan.question_id: plan for plan in query_plans}
    query_plan = query_plans_by_id[ex.question_id]

    # linking_traces = [
    #     LinkingTrace.model_validate_json(line)
    #     for line in Path("synthesis/plans_train-polished.jsonl").read_text().splitlines()
    # ]
    # linking_traces_by_qid = {trace.question_id: trace for trace in linking_traces}

    # ex = exs_by_id["bird-train-merged/1910"]
    # ex = exs_by_id["bird-train-merged/542"]
    # ex = exs_by_id["bird-train-merged/2312"]
    # ex = exs_by_id["bird-train-merged/2534"]
    # ex = exs_by_id["bird-train-merged/257"]
    # ex = exs_by_id["bird-train-merged/695"]
    # ex = exs_by_id["bird-train-merged/3667"]
    # linking_trace = linking_traces_by_qid[ex.question_id]
    print(f"Question id: {ex.question_id}")
    print(f"Gold SQL: {ex.current_sql.sql}")
    print(f"Evidence: {ex.evidence}")
    asyncio.run(run_sql_generation(agent, ex, linking_trace=linking_trace, query_plan=query_plan, config=config))
