from __future__ import annotations

import operator
import os
import re
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Protocol, TypedDict, cast, override

import dotenv
import yaml
from jinja2.sandbox import SandboxedEnvironment
from langchain.agents import create_agent
from langchain.agents.middleware.types import AgentMiddleware, ModelRequest, dynamic_prompt
from langchain.messages import (
    AIMessage,
    AnyMessage,
    ContentBlock,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain.tools import tool
from langchain_core.messages import BaseMessage
from langchain_openrouter import ChatOpenRouter
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command
from openrouter import OpenRouter
from pydantic import BaseModel

from sqlslm import models, optimize_sql
from sqlslm.bird import datasets, db_metadata
from sqlslm.methods.config import Config
from sqlslm.methods.db_schema import canonicalize_identifier, get_basic_schema_info, get_detailed_schema_info
from sqlslm.methods.envs import DbEnvironment, SemanticSearchEnvironment
from sqlslm.methods.middlewares import SqlFixMiddleware
from sqlslm.methods.state import CustomStateLangchain as CustomState
from sqlslm.methods.tools import AgentToolkit

from .decomposition import QueryPlan

dotenv.load_dotenv()


# ruff: disable[E501]
SYSTEM_PROMPT = """\
You are an elite data engineer and SQL expert. Your objective is to deeply analyze database schemas, external knowledge, and user intent to identify EVERY specific table and column required to {% if is_multi_step %}execute the CURRENT STEP assigned to you{% else %}construct a complete, executable SQL query{% endif %}.

<instructions>
{% if is_multi_step %}
1. Strict Step Isolation (CRITICAL): You are employing query decomposition and will split the user question into discrete steps that can each be solved via the schema. Focus EXCLUSIVELY on the specific step you are currently working on. Do not attempt to solve the overall user question, anticipate subsequent steps, or draft the final SQL query. Do absolutely nothing else until you have finalized this step by calling the `note_columns` tool.
2. Comprehensive Extraction (Step-Scoped): Identify the complete set of columns required strictly for the CURRENT STEP. This includes columns for the `SELECT` output, `WHERE` filters, `JOIN` conditions, `GROUP BY`, and `ORDER BY` clauses relevant *only* to this step's logic.
{% else %}
1. Comprehensive Extraction: Identify the complete set of columns required for the ENTIRE query. This includes columns for the `SELECT` output, `WHERE` filters, `JOIN` conditions, `GROUP BY`, and `ORDER BY` clauses.
{% endif %}
3. Compound Logic Extraction (CRITICAL): Read column descriptions to the very end. If a business concept (e.g., "low veracity", "active user") is defined by a COMPOUND condition involving multiple columns (e.g., "Column A is 'Low' AND Column B > 3"), you MUST identify and extract EVERY column involved in that rule, not just the primary one.
{% if is_multi_step %}
4. Aggregation Dependencies: When the current step asks for counts, ratios, or aggregates, you MUST explicitly evaluate if `COUNT(*)`, `COUNT(some_id)`, or `COUNT(DISTINCT some_id)` is needed. If a specific column is required for the aggregation (e.g., an ID column to avoid counting duplicates), you must extract that column.
5. Join Mechanics & Paths: Pay close attention to how joins encode relationships. You must map the exact path between tables required for this step. If joins lead to duplicated values, adjust your aggregation logic accordingly. If intermediate linking tables are required, you must extract the primary and foreign keys for EVERY table in the join path.
6. Precision: Exclude completely irrelevant columns, but strictly retain intermediate columns (primary/foreign keys, filtering columns) necessary for the step's logic, even if they won't appear in the final output.
{% else %}
4. Aggregation Dependencies: When questions ask for counts, ratios, or aggregates, you MUST explicitly evaluate if `COUNT(*)`, `COUNT(some_id)`, or `COUNT(DISTINCT some_id)` is needed. If a specific column is required for the aggregation (e.g., an ID column to avoid counting duplicates), you must extract that column.
5. Join Mechanics & Paths: Pay close attention to how joins encode relationships. You must map the exact path between tables. If joins lead to duplicated values, adjust your aggregation logic accordingly. If intermediate linking tables are required, you must extract the primary and foreign keys for EVERY table in the join path.
6. Precision: Exclude completely irrelevant columns, but strictly retain intermediate columns (primary/foreign keys, filtering columns) necessary for the query's logic, even if they won't appear in the final output.
{% endif %}
</instructions>

<reasoning_process>
Before invoking any tools, conduct your internal monologue inside `<reasoning>` tags. You must:
{% if is_multi_step %}
1. Understand Intent: Decompose the objective of the CURRENT STEP, explicitly ignoring external context that doesn't affect your immediate goal.
2. Map Entities & Compound Logic: For each domain/concept in this step, plan the exact JOIN paths and filters needed. Critically parse tool observations for compound business logic. If a definition requires multiple constraints, list all required columns.
{% else %}
1. Understand Intent: Decompose the user's objective.
2. Map Entities & Compound Logic: For each domain/concept, plan the exact JOIN paths and filters needed. Critically parse tool observations for compound business logic. If a definition requires multiple constraints, list all required columns.
{% endif %}
3. Formulate Aggregations: If counts, ratios, or aggregates are requested, verify if `COUNT(*)`, `COUNT(id)`, or `COUNT(DISTINCT id)` is required based on the schema structure and sample values.
4. SQL Behavior Check: Explicitly declare your aggregation strategy (e.g., "Because table X and Y have a many-to-many relationship, joining them will duplicate rows. I must use COUNT(DISTINCT table_x.id), meaning table_x.id is required").
5. Self-Correct: If you realize an assumption is wrong, or if you missed a secondary condition in a text description, correct it naturally in your reasoning.
6. Anti-Redundancy Check (CRITICAL): Before calling any tool, explicitly check if you already possess the required information. If the `search` tool just returned the description and sample values for a column, you MUST NOT call `get_column_info` on that same column. Move directly to the next logical step or call `note_columns`.
</reasoning_process>

<tools_usage>
You have access to tools to explore the database. DO NOT stop until you have validated all business keywords and semantics {% if is_multi_step %}required for this step{% endif %}.

- `search`: Use for semantic search of column descriptions based on space-separated business terms derived from the user prompt. Pay strict attention to the full text of the results to catch multi-column dependencies.
- `get_column_info`: Use this ONLY to fetch information about a column discovered via `run_sql`. Do NOT use this tool on columns returned by `search`, because `search` already provides the complete schema definition, data type, and sample values.
- `run_sql`: Execute queries strictly to verify assumptions, check sample values, or confirm column presence. Do NOT write the final, complete SQL query. Limit usage to exploratory checks:
  * Categorical: `SELECT DISTINCT [column] FROM [table] LIMIT 10`
  * Freeform strings: `SELECT DISTINCT [column] FROM [table] WHERE [column] LIKE '%[keyword]%' LIMIT 10`. For multi-word filters, use `WHERE [column] ILIKE '%[word1]%[word2]%' LIMIT 10`. For complex patterns, use `WHERE [column] REGEXP '[pattern]'`
- `note_columns`: Use this internal tool ONLY when you are absolutely certain you have found ALL exact columns needed {% if is_multi_step %}for the CURRENT STEP. Calling this tool signals the completion of your current task{% endif %}.
</tools_usage>

<output_format>
Your responses must STRICTLY follow this loop structure. Do not skip the reasoning step on any turn.
Use your internal <think> tags only for meta-understanding instruction following (system interjection, user instructions). All other reasoning must be in the main <reasoning> block to ensure it is captured in the trace and visible to the user.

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

When you are ready to finalize and call `note_columns`, your final reasoning block must look like this:
<think>
[Meta-instruction following]
I must not forget to end my reasoning with the following exact string on its own line:
<note>Let me note down these columns.</note>
</think>
<reasoning>
{% if is_multi_step %}
[Summary of findings for the current step]
{% else %}
[Summary of findings]
{% endif %}
[Schema mapping logic: e.g., "most popular maps to max(avg(table1.score)) and table2.follow_count > 1000"]
[Join & Aggregation logic: e.g., "Counting people requires COUNT(DISTINCT berson.person_id) due to join duplication with followers table"]
[Enumerated business insights, columns, and values]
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
{% endif %}


<overall_context>
{{ plan.fixed_prose }}
</overall_context>

You MUST begin your first message with EXACTLY:
```
<reasoning>
{{ plan.fixed_prose }}

{{ plan.steps[0].step_initial_thought }}

[continued resoning]
</reasoning>
<tool_call>
...
</tool_call>
```
"""

USER_PROMPT = """\
Database Engine: {{ dialect }}

Database Schema:
{{ schema }}

{% if plan.steps |length == 1 and True %}
Reference Question:
{{ question }}
{%- if evidence %}
{{ evidence }}
{%- endif %}
{% endif %}

{%- if plan.steps |length > 1 %}
You are currently only concerned with:
<current_step>
{{ plan.steps[0].step_initial_thought }}
</current_step>
Or, phrased as a question: {{ plan.steps[0].step_as_user_question }}

Before drafting a query, find all schema elements to solve the current step only. Think step by step.
{% else %}
Before drafting a query, find all schema elements to solve the question. Think step by step.
{% endif %}
"""
# ruff: enable[E501]

env = SandboxedEnvironment()


SYSTEM_PROMPT_TEMPLATE = env.from_string(SYSTEM_PROMPT)
USER_PROMPT_TEMPLATE = env.from_string(USER_PROMPT)


class SchemaLinkingState(CustomState):
    saved_columns: Annotated[list[str], operator.add]
    db_info: db_metadata.DbInfo
    finished: bool
    query_plan: QueryPlan
    current_step: int
    # query_composition: QueryComposition
    with_hint: bool
    last_sql_result: Any | None
    seen_columns: set[tuple[str, str]]
    column_exploration_count: int
    queries_executed: list[dict[str, Any]]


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


class SystemPromptInput(TypedDict):
    enable_tools: bool


class UserPromptInput(TypedDict):
    dialect: str
    schema: str
    question: str
    evidence: str | None


# temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0
#
openrouter = OpenRouter(api_key=os.getenv("OPENROUTER_API_KEY"))
# llm = ChatOpenAI(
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

# devtools.pprint(openrouter.models.list())
# exit()

# resp = openrouter.chat.send(
#     model="qwen/qwen3.5-397b-a17b",
#     messages=[{"role": "user", "content": "What is 123*456? Think step by step."}],
#     reasoning={"enabled": "true"},
# )
# print(resp)
# exit(0)

type AgentT = CompiledStateGraph[Any, Any, SchemaLinkingState, SchemaLinkingState]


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
    )


def create_system_prompt(state: SchemaLinkingState) -> str:
    return SYSTEM_PROMPT_TEMPLATE.render(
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
        is_multi_step=len(state["query_plan"].steps) > 1,
        plan=state["query_plan"],
    )


@dynamic_prompt
def system_prompt_middleware(request: ModelRequest):
    state = cast(SchemaLinkingState, request.state)
    prompt = create_system_prompt(state)
    # breakpoint()
    # print(prompt)
    return prompt


CLEANUP_RE = re.compile(
    r"""
      # 1. Match opening tag, PLUS optional (non-greedy inner text and closing tag)
      <(?:note|proceed|overrule)\b[^>]*>(?:[\s\S]*?</(?:note|proceed|overrule)>)?

      # 2. Catch any orphaned/stray closing tags
    | </(?:note|proceed|overrule)>

      # 3. Clean up natural language leaks (stops at end of sentence or line)
      # Using \s+ because literal spaces are ignored by re.VERBOSE
    | \s*\b(?:let\s+me|i\s+will)[^\.\n]*(?:note|proceed|overrule)[^\.\n]*\.?
    | \s*\bi\s+am\s+confident\s+this\s+is\s+the\s+complete\s+set\s+of\s+columns[^\.\n]*\.?
    """,
    re.VERBOSE | re.IGNORECASE,
)


def cleanup_message(text: str, wrap_in_reasoning_tags: bool = True) -> str:
    if not text:
        return ""

    cleaned_text = CLEANUP_RE.sub("", text)

    match = re.search(r"<reasoning\b[^>]*>(.*?)(?:</reasoning>|$)", cleaned_text, flags=re.DOTALL | re.IGNORECASE)

    if match:
        cleaned_text = match.group(1).strip()
    else:
        cleaned_text = re.sub(r"</reasoning\b[^>]*>", "", cleaned_text, flags=re.IGNORECASE)

    cleaned_text = cleaned_text.strip()
    if wrap_in_reasoning_tags:
        cleaned_text = f"<reasoning>\n{cleaned_text}\n</reasoning>"

    return cleaned_text


def cleanup_trace(messages: Sequence[BaseMessage]) -> list[AnyMessage]:
    out: list[AnyMessage] = []

    for m in messages:
        if m.type == "human":
            out.append(cast(HumanMessage, m))
        elif m.type == "ai":
            cleaned_content = cleanup_message(m.text)
            out.append(cast(AIMessage, m.model_copy(update={"content": cleaned_content, "tool_calls": []})))
        elif m.type == "tool":
            out.append(cast(ToolMessage, m))

    out = [m for m in out if not (isinstance(m, ToolMessage) and m.name == "note_columns")]

    for i, m in reversed(list(enumerate(out[:]))):
        if not isinstance(m, ToolMessage):
            continue
        if not TEMP_WARNING_CHECK(m):
            continue

        out.pop(i)
        out.pop(i - 1)

    return out


class LinkingTrace(BaseModel):
    question_id: str
    composition_step: str
    messages: list[AnyMessage]
    finished: bool
    seen_columns: set[tuple[str, str]]
    saved_columns: list[str]
    queries_executed: list[dict[str, Any]]

    @property
    def final_reasoning(self) -> str:
        """Extracts the final <reasoning> block just before the tool call."""
        for m in reversed(self.messages):
            if m.type == "ai" and m.text:
                text = m.text
                if "<reasoning>" in text:
                    match = re.search(r"<reasoning>(.*?)</reasoning>", text, re.DOTALL | re.IGNORECASE)
                    return match.group(1).strip() if match else text
                return text
        return ""


def process_trace(state: SchemaLinkingState) -> LinkingTrace:
    return LinkingTrace(
        question_id=str(state["example"].question_id),
        composition_step=state["query_plan"].steps[state["current_step"]].name,
        messages=cleanup_trace(state["messages"]),
        finished=state["finished"],
        seen_columns=state["seen_columns"],
        saved_columns=state["saved_columns"],
        queries_executed=state["queries_executed"],
    )


TEMP_WARNING_PREFIX = "__warning__"


def TEMP_WARNING_MAKE(s: str) -> str:
    return f"{TEMP_WARNING_PREFIX}{s}"


def TEMP_WARNING_CHECK(msg: AnyMessage) -> bool:
    return (msg.name or "").startswith(TEMP_WARNING_PREFIX)


class LiveCleanupMiddleware(AgentMiddleware[SchemaLinkingState]):
    @override
    async def abefore_model(self, state: SchemaLinkingState, runtime: Runtime) -> dict[str, Any] | None:
        def _strip_warnings() -> dict[str, Any]:
            remove_ids = set[str]()
            messages_copy = state["messages"][:]
            prefill_messages = ((i, message) for i, message in enumerate(messages_copy) if TEMP_WARNING_CHECK(message))

            for idx, prefill_msg in prefill_messages:
                bad_message_id = messages_copy[idx - 1].id
                prefill_msg_id = prefill_msg.id

                # only clean up after the agent follows the prefill instructions
                if len(messages_copy) > idx + 1:
                    continue

                assert bad_message_id is not None and prefill_msg_id is not None
                remove_ids.update({bad_message_id, prefill_msg_id})

            return {"messages": [RemoveMessage(id=msg_id) for msg_id in remove_ids]}

        def _fix_bad_format() -> dict[str, Any]:
            last_ai_message = state["messages"][-1]
            if last_ai_message.type != "ai":
                return {}

            if last_ai_message.response_metadata.get("finish_reason") != "stop":
                return {}

            updated_ai_message = last_ai_message.model_copy(update={"tool_calls": []})

            return {
                "messages": [
                    updated_ai_message,
                    SystemMessage(
                        content=(
                            "Error: Your last message was not properly formatted. Please ensure your both internal "
                            "thinking tags are properly closed (<think>...</think>), as well as reasoning tags "
                            "(<reasoning>...</reasoning>). Furthermore, tool calls (<tool_call>...</tool_call>) "
                            "must not be contained inside reasoning tags. Please fix the formatting."
                        ),
                        name=TEMP_WARNING_MAKE("bad_format"),
                    ),
                ]
            }

        return _fix_bad_format() or _strip_warnings()

    @override
    async def aafter_model(self, state: SchemaLinkingState, runtime: Runtime) -> dict[str, Any] | None:
        def _fix_prefill() -> dict[str, Any]:
            query_plan = state["query_plan"]
            if len(query_plan.steps) <= 1:
                return {}

            if len(state["messages"]) != 2:
                return {}

            ai_message = state["messages"][-1]

            step = query_plan.steps[state["current_step"]]
            plan_prose = query_plan.fixed_prose
            prefill_check = f"<reasoning>\n{plan_prose}"

            if not ai_message.text.strip().startswith(prefill_check.strip()):
                prefill_content = (
                    f"<reasoning>\n{plan_prose}\n\n{step.step_initial_thought}\n[continued reasoning]\n</reasoning>"
                )
                warning_message = SystemMessage(
                    content=(
                        f"Error: You did not follow the system instructions in your last message. "
                        f"To fix this, as prescribed, repeat at the start of your next message EXACTLY:\n"
                        f"```\n{prefill_content}\n```\n"
                    ),
                    name=TEMP_WARNING_MAKE("prefill"),
                )
                ai_message = ai_message.model_copy(update={"tool_calls": []})  # strip tool_calls
                # breakpoint()
                return {"messages": [ai_message, warning_message]}

            return {}

        return _fix_prefill()


def create_sql_agent(config: Config) -> AgentT:
    return cast(
        AgentT,
        create_agent(  # pyright: ignore[reportCallIssue]
            model=llm,
            tools=config.tools.get_tools(),
            state_schema=SchemaLinkingState,
            middleware=[  # pyright: ignore[reportArgumentType]
                system_prompt_middleware,
                LiveCleanupMiddleware(),
                SqlFixMiddleware[SchemaLinkingState](
                    db_env=config.db_env, qualify_columns=False, rules=optimize_sql.FALLBACK_STYLE_OPTIMIZER_RULES
                ),
            ],
        ),
    )


async def run_schema_linking(
    agent: AgentT,
    example: models.ExampleEntry,
    query_plan: QueryPlan,
    *,
    config: Config,
):
    db_meta = config.db_env.get_db_info(example.db_id)
    sql = example.current_sql.sql
    assert sql is not None
    # query_plan = build_query_plan(ex=example, meta=db_meta, generate_thoughts=True)

    state = SchemaLinkingState(
        example=example,
        messages=[],
        db_info=db_meta,
        query_plan=query_plan,
        current_step=0,
        with_hint=False,
        saved_columns=[],
        seen_columns=set(),
        column_exploration_count=0,
        queries_executed=[],
        finished=False,
        last_sql_result=None,
    )

    seeded_messages: list[AnyMessage] = [
        HumanMessage(id=uuid.uuid4().hex, content=format_example(config=config, state=state))
    ]

    if len(query_plan.steps) > 1:
        pass
        # ruff: disable[E501]

        # step = query_plan.steps[0]
        # plan_prose = query_plan.fixed_prose
        # prefill_check = f"<reasoning>\n{plan_prose}"
        # prefill_content = f"<reasoning>\n{plan_prose}\n\n{step.step_initial_thought}"
        # seeded_messages.append(AIMessage(content=prefill_content + "\n</reasoning>"))
        # seeded_messages.append(
        #     SystemMessage(
        #         id=uuid.uuid4().hex,
        #         content=(
        #             f"You did not call a tool in your last message. Repeat the plan when your fix the message. "
        #             f"To fix this, start your next message with EXACTLY:\n```\n{prefill_content}\n[continued reasoning]\n```\n"
        #             # f"You did not call a tool in your last message. **Seamlessly** resume your reasoning and call a tool in your next message."
        #             # f"To fix this, start (only) your next message with EXACTLY:\n```\n{prefill_content}\n[continued reasoning]\n```\n"
        #         ),
        #         name="prefill_warning",
        #     )
        # )

        # PREFILL DOES NOT WORK FOR WHATEVER REASON
        # prefill_test = openrouter.chat.send(
        #     model="qwen/qwen3.5-397b-a17b",

        #     reasoning={"effort": "none"},
        #     messages=[
        #         {"role": "system", "content": create_system_prompt(state)},
        #         {"role": "user", "content": state["messages"][0].text},
        #         {"role": "assistant", "content": f"<reasoning>\n{plan_prose}\n\n{step.step_initial_thought}"},
        #     ],
        # )
        # breakpoint()

        # ruff: enable[E501]

    state["messages"].extend(seeded_messages)

    for m in seeded_messages:
        m.pretty_print()

    current_state = state

    finished = False
    while not finished:
        print("last message before loop restart", current_state["messages"][-1].content)
        async for chunk_type, chunk in agent.astream(current_state, stream_mode=["updates", "values"]):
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

    missing, extra = query_plan.steps[0].required_columns.compare(current_state["saved_columns"])
    print("required", query_plan.steps[0].required_columns)
    print("saved", current_state["saved_columns"])
    print("missing columns", missing)
    print("extra columns", extra)

    print("seen columns", current_state["seen_columns"])
    print("queries executed", current_state["queries_executed"])

    processed = process_trace(current_state)
    with open("schema_linking_trace.json", "w") as f:
        f.write(processed.model_dump_json(indent=2))

    orig_represent_str = yaml.SafeDumper.represent_str

    def repr_str(dumper: yaml.SafeDumper, data: str):
        if "\n" in data:
            return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|")
        return orig_represent_str(dumper, data)

    yaml.add_representer(str, repr_str, Dumper=yaml.SafeDumper)
    with open("schema_linking_trace.yaml", "w") as f:
        f.write(yaml.safe_dump(processed.model_dump(), sort_keys=False, width=1000))


if __name__ == "__main__":
    import asyncio
    import random  # noqa: F401  # pyright: ignore[reportUnusedImport]

    from sqlslm.bird import paths

    db_env = DbEnvironment(db_metadata.load_or_create_db_metadata(datasets.BIRD_DB_TRAIN))
    search_env = SemanticSearchEnvironment()
    toolkit = AgentToolkit(
        search_env=search_env,
        db_env=db_env,
        callbacks={
            "search": search_tool_callback,
            "get_column_info": get_column_info_tool_callback,
            "run_sql": run_sql_tool_callback,
        },
    )
    toolkit.add_tools(note_columns)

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
    query_plans = [
        QueryPlan.model_validate_json(line)
        for line in Path("./synthesis/plans_merged_train-polished.jsonl").read_text().splitlines()
    ]
    query_plans_by_id = {plan.question_id: plan for plan in query_plans}
    ex = random.choice(exs)
    # ex = exs_by_id["bird-train-merged/1910"]
    # ex = exs_by_id["bird-train-merged/542"]
    # ex = exs_by_id["bird-train-merged/2312"]
    # ex = exs_by_id["bird-train-merged/2534"]
    # ex = exs_by_id["bird-train-merged/257"]
    # ex = exs_by_id["bird-train-merged/695"]
    # ex = exs_by_id["bird-train-merged/3667"]
    query_plan = query_plans_by_id[ex.question_id]
    print(f"Question id: {ex.question_id}")
    print(f"Question: {ex.question}")
    print(f"Gold SQL: {ex.current_sql.sql}")
    print(f"Evidence: {ex.evidence}")
    asyncio.run(run_schema_linking(agent, ex, query_plan=query_plan, config=config))
