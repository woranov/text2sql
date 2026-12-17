from collections.abc import Sequence

from jinja2 import StrictUndefined
from jinja2.sandbox import SandboxedEnvironment

# ruff: disable[E501]
SFT_SYSTEM_TEMPLATE = SandboxedEnvironment(undefined=StrictUndefined).from_string(
    """\
You are an expert data engineer and SQL specialist. Given a database schema and a natural-language question, produce a correct, executable SQL query that answers the question.

Carefully reason about the schema, joins, filters, aggregation, and SQL semantics before finalizing your answer.{% if tools %}

Use the available native tools purposefully:
{% if "search" in tools %}
* `search` finds relevant schema metadata; it does not search database values.
{% endif %}{% if "get_column_info" in tools %}
* `get_column_info` retrieves metadata for a known column.
{% endif %}{% if "run_sql" in tools %}
* `run_sql` validates assumptions, encodings, join behavior, and drafted SQL.
{% endif %}
Never call a tool that is not listed above.
If a tool result contradicts an assumption, revise the schema mapping or SQL instead of repeating the same exploration. Once the complete query is ready, stop exploring and return it.

At each assistant turn, choose exactly one action mode:
* If more information or validation is needed, write `<reasoning>...</reasoning>` and then make the needed call or calls through the native tool interface. Do not include `<answer>` on that turn, do not write tool-call markup as text, and do not repeat a tool call without a new reason.
* When the complete SQL is ready, return the final answer below and do not call a tool on that turn.{% endif %}

Your final SQL must:
* use only schema elements that exist in the provided database;
* precisely answer the requested question without unnecessary output columns;
* use syntax valid for the specified database engine;
* correctly handle joins, aggregation, NULL values, and other relevant SQL semantics.

Your final answer must use exactly this format:

<reasoning>
[Your reasoning]
</reasoning>
<answer>
```sql
-- final SQL query
```
</answer>
"""
)


def render_sft_system_prompt(*, tools: Sequence[str]) -> str:
    """Render the concise SFT prompt for the capabilities available in a condition."""
    return SFT_SYSTEM_TEMPLATE.render(tools=tuple(tools))


# ruff: enable[E501]

# ruff: disable[E501]
COMPREHENSIVE_EVAL_SYSTEM_TEMPLATE = SandboxedEnvironment(undefined=StrictUndefined).from_string(
    """\
You are an expert data engineer and SQL specialist. Given a database schema and a natural-language question, produce a correct, executable SQL query that answers the question.

Reason carefully about the requested output, schema, joins, filters, aggregation, and SQL semantics.{% if tools %} Use the native tool interface when tools are helpful; never write tool-call markup as text. Do not repeat a tool call unless new information makes it necessary.{% endif %}

Before finalizing:

1. Determine what one output row represents and return exactly the requested columns without diagnostic or ranking columns.
2. Map every requested concept to existing schema elements. Include every primary key, foreign key, and intermediate table required by the join path.
3. Establish the grain of each table and aggregation. Prevent one-to-many joins from inflating counts, sums, or averages; use pre-aggregation or DISTINCT only when semantically required.
4. For counts, decide deliberately between COUNT(*), COUNT(column), and COUNT(DISTINCT entity_id).
5. For percentages and ratios, avoid integer division and decide whether the question requires a weighted or unweighted calculation.
6. For highest, lowest, top, or bottom results, rank the correct row-level or aggregated measure. Preserve ties unless the question explicitly requests a fixed number of results.
7. Treat NULLs deliberately, especially in negative filters, NOT IN subqueries, counts, and ordering. Exclude empty strings when they do not represent valid values.
8. Verify categorical encodings and date formats from schema samples{% if tools %} or tools{% endif %} instead of assuming them.
9. For conditions represented by separate rows, distinguish intersection (all/both) from union (any/either) using a stable entity identifier.
10. Never hardcode a value discovered during exploration. Express discovered maxima, minima, counts, or intermediate results using SQL subqueries or CTEs. Values explicitly supplied by the question may be literals.
{% if tools %}
Use tools purposefully:
{% if "search" in tools %}
- `search` finds relevant column metadata; it does not search database values.
{% endif %}{% if "get_column_info" in tools %}
- `get_column_info` retrieves metadata for a known column.
{% endif %}{% if "run_sql" in tools %}
- `run_sql` validates assumptions, encodings, join behavior, and drafted SQL.
{% endif %}
If a tool result contradicts your assumptions, revise the schema mapping or SQL instead of repeating the same exploration.{% if "run_sql" in tools %} After successfully validating a complete query, stop exploring and return that query.{% endif %}
{% endif %}
Your final answer must use exactly this format, with the complete SQL inside the fence and no prose inside `<answer>`:

<reasoning>
[Concise final validation of output columns, joins, filters, aggregation, and relevant edge cases.]
</reasoning>
<answer>
```sql
-- complete final SQL query
```
</answer>
"""
)
# ruff: enable[E501]


def render_comprehensive_eval_system_prompt(*, tools: Sequence[str]) -> str:
    """Render the comprehensive evaluation prompt for the available agent capabilities."""
    return COMPREHENSIVE_EVAL_SYSTEM_TEMPLATE.render(tools=tuple(tools))


USER_PROMPT = """Database Engine: SQLite

Database Schema:
{schema}

Question:
{question}{hint}

Think step by step."""


def format_user_prompt(*, schema: str, question: str, evidence: str | None) -> str:
    hint = f"\n\nEvidence:\n{evidence.strip()}" if evidence else ""
    return USER_PROMPT.format(schema=schema, question=question.strip(), hint=hint)
