from __future__ import annotations

import argparse
import asyncio
import logging
import os
import uuid
from functools import cache
from typing import TYPE_CHECKING, Any, Protocol, TypedDict, cast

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
from langchain.tools import tool
from langchain_core.messages import BaseMessage
from langchain_openrouter import ChatOpenRouter
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from sqlslm import db_utils, models
from sqlslm.methods.config import DEFAULT_LLM_MODEL, Config, resolve_thinking_sampling_defaults
from sqlslm.methods.db_schema import get_basic_schema_info, get_detailed_schema_info
from sqlslm.methods.synthesize.grading import SqlGrader
from sqlslm.methods.tools import AgentToolkit, RunSQLTool

from .decomposition import QueryPlan
from .schemas import (
    BaseSynthesisState,
    Environment,
    ExecutedQuery,
    LinkingTrace,
    LoadResultsFn,
    MiddlewareContext,
    ResultsSummary,
    SqlTrace,
    StepResult,
    StepResults,
)
from .semantic_contracts import (
    SemanticRuleSet,
    patch_plans,
    question_custom_rules,
    semantic_rule_sets_for_question,
    synthesis_evidence_for_question,
)
from .shared import (
    RENDER_SQL_WITH_RESULTS_FN,
    RESULTS_SUMMARY_FN,
    ConsecutiveErrorLimitMiddleware,
    LiveCleanupMiddleware,
    SqlFixMiddleware,
    handle_tool_errors,
    load_results,
    persist_results,
    setup_environment,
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
SQL_GEN_SYSTEM_STR = """\
You are an elite data engineer and SQL expert. Your task is to deeply analyze the database schema, previously identified columns, and user intent to {% if is_multi_step %}generate an accurate, executable SQL query for the CURRENT OBJECTIVE assigned to you{% else %}generate a complete, accurate, and highly optimized SQL query{% endif %}.

<instructions>
{% if is_multi_step %}
1. Strict Objective Isolation (CRITICAL): You are employing query decomposition. Focus EXCLUSIVELY on generating the SQL required for the specific objective you are currently working on. Do not solve subsequent objectives. However, an intermediate query must preserve the semantic population required by the overall decomposition plan. If the current objective produces a per-entity metric that will later be averaged, ranked, compared, or counted, construct the intermediate result over the full entity population required by that later operation, including zero-match entities unless the question explicitly excludes them.
2. CTE / Subquery Formulation: If this objective represents an intermediate calculation, draft it as a modular, executable query (e.g., a CTE) that can be tested and later combined. Its rows must have the correct grain AND population for downstream objectives; a locally correct aggregate that silently drops entities needed by a later average/ranking is not a valid intermediate result.
{% else %}
1. Completeness: Ensure the generated query returns all requested information without missing or extraneous data. If asked about an entity without stating a specific attribute (like name or ID), return both if available.
2. Finality: This is a complete, standalone query — not a CTE or intermediate objective. It must directly and fully answer the user's question in a single executable statement.
{% endif %}
3. Precision: Output **only** the exact information requested. The final SQL projection must contain only the explicitly requested columns, with no additional fields or metadata. Preserve the order in which requested outputs are stated by the user unless the question explicitly specifies a different ordering or the requested structure clearly requires otherwise. For example, if the user asks for "scene, act, and title", project `scene`, then `act`, then `title`. Avoid unnecessary joins, subqueries, or aggregations unless they are essential to fulfill the request.
4. Schema Groundedness: Rely strictly on the schema metadata, selected columns, and the provided schema linking logic.
5. Accuracy: Ensure correct parentheses pairing, comma placement, and syntax specific to the requested Database Engine. Apply advanced operations (multi-table joins, window functions, date processing) efficiently where appropriate.
6. Aliasing: Always use explicit aliasing for expressions. E.g., never do a bare `SELECT COUNT(*)`. Always alias it as `SELECT COUNT(*) AS count` -- ideally with a semantic name -- or similar. While you should prefer CTEs for intermediate calculations, if you use subqueries, ensure they are always properly aliased -- do not use anonymous subqueries.
</instructions>

<trajectory_protocol>
The query plan is a finite decomposition of one stable user goal. The assigned `Objective i/n:` is the only top-level objective for this stage. Keep schema checks, query design, execution, and corrections within it; do not introduce a new objective or a second numbered plan. Use prose or `Checks:` bullets for local work. When working on `Objective n/n`, produce the final SQL answer once it has been validated.
</trajectory_protocol>

<reasoning_process>
Before invoking any tools, conduct your internal monologue inside <reasoning> tags. You must:
1. Understand Intent: Summarize the core objective for the {% if is_multi_step %}CURRENT OBJECTIVE{% else %}entire question{% endif %}.
2. Review Linked Schema: Map the objective to the explicitly Selected Columns provided in the prompt. Pay close attention to the schema linking reasoning — it dictates your join paths, entity population, and aggregation requirements.
   - Treat every Selected Column as a prevalidated dependency. The final SQL must use each one unless a diagnostic query proves the linking conclusion wrong and you explain that contradiction. Before submission, mechanically compare the SQL against this list.
   - For later decomposition objectives, preserve the preceding objective's established computation and result grain. Extend or consume that intermediate result; do not replace a grouped or deduplicated calculation with raw source rows.
{% if semantic_rule_sets %}
   Before drafting SQL, perform these checks in your reasoning:
{% if "defined_metric" in semantic_rule_sets %}
   - Write the numeric conversion from the requested unit to the stored unit, then use that converted threshold.
{% endif %}
{% if "grain_metric" in semantic_rule_sets %}
   - Name the final grouping identity and aggregate all source rows belonging to it before testing an aggregate condition.
{% endif %}
{% if "evidence_predicate" in semantic_rule_sets %}
   - Copy each evidence predicate's column, comparison operator, boundary, and wildcard placement unchanged.
{% endif %}
{% if "join_value" in semantic_rule_sets %}
   - When candidate fields represent the same requested concept, use the field whose relation owns the value at the required result grain; do not substitute another without comparing them.
{% endif %}
{% endif %}
3. Query Design: Outline the planned SQL structure (CTEs, SELECT, FROM, JOIN conditions, WHERE filters, GROUP BY/ORDER BY operations).
4. Logic & Syntax Check: Verify separately:
   - what one output row represents;
   - what entities can appear in the result;
   - what rows contribute to each metric;
   - whether zero-match entities must be preserved;
   - whether joins change the measurement grain or duplicate entities.

   Also verify AND/OR semantics for conditions stored on separate rows, temporal boundaries or latest-state logic, and whether relationship absence requires `NOT EXISTS` rather than testing a related value for zero/NULL.
5. Semantic Validation: Successful execution and plausible-looking rows do not prove correctness. Before submitting, compare the executed query against the original requested outputs and independently verify the entity population, aggregation input rows, counted entity or metric expression, numerator/denominator populations, join multiplicity, and maximum/tie behavior that apply to this question. If exploration corrected an earlier interpretation, state the correction explicitly.
{%- if enable_run_sql %}
   * Exception: if the exact query has already been executed, you do not need to rerun it before proceeding.
{%- endif %}
</reasoning_process>

<sql_rules>
Apply the following rules carefully. Each rule addresses a class of SQL behavior that produces silently wrong results — no error, just incorrect output.

**NULL-Safe Filtering**
Comparisons against NULL always evaluate to UNKNOWN, which is treated as FALSE in WHERE/HAVING. This means `col <> 'value'` silently excludes rows where `col IS NULL`, even if the question implies those rows should be included.
- Whenever excluding a value, ask: "should NULL rows be included?" If yes: `(col <> 'value' OR col IS NULL)` or `COALESCE(col, sentinel) <> 'value'` where sentinel is a value not present in the column.
- This applies to all comparison operators: `<>`, `<`, `>`, `LIKE`, `NOT LIKE`, `NOT IN`.
- Never use `col = NULL` or `col <> NULL`. Always use `col IS NULL` / `col IS NOT NULL`.

{%- if enable_run_sql %}
**Empty Strings Safety**
- If relevant (user asks for entities represented as free-form strings like titles, names, or codes), check for empty strings in addition to NULLs. Empty strings are often used as a sentinel for "no value" in real-world datasets.
- If relevant to the question explicitly check for presence of empty strings using `run_sql`. Base on context -- if they should be avoided, filter them out explicitly: `col <> ''` or `col IS NOT NULL AND col <> ''`.
{%- endif %}

{% if enable_run_sql %}
**Execution Feedback Is Diagnostic, Not Authoritative**
Use SQL execution to test assumptions, reveal row cardinality, inspect stored representations, and detect mistakes. A successful or non-empty result does NOT establish that the query has the intended semantics.
- After every exploratory execution, distinguish:
  1. facts learned about the database representation; from
  2. semantic constraints already established by the question, evidence, and schema.
- Do not weaken, broaden, narrow, or replace an established semantic predicate merely because a different predicate returns plausible rows.
- In particular:
  * do not replace a dynamic MIN/MAX/subquery with the concrete value observed;
  * do not replace a semantic contains predicate with equality to one observed composite value;
  * do not broaden equality/prefix predicates into LIKE '%...%' based only on nearby values;
  * do not abandon an evidence-specified column for another column merely because the alternative query executes successfully.
- Execution validates behavior of a candidate query; it does not redefine the question.
{% endif %}

**Requested Labels vs Stored Encodings**
Database values used to identify, filter, join, group, or rank entities do not automatically define the final output representation.
- When the user names a specific entity or category in natural language and the database stores that entity using an augmented or encoded label (for example, a name combined with an abbreviation, code, identifier, unit, prefix, or other metadata), use the stored value as needed for correct SQL semantics but return the user-requested representation unless the user asks for the stored label itself.
- Do not expose additional database-specific suffixes, codes, identifiers, or metadata merely because they are part of the column used to identify the entity.

**NOT IN With Nullable Subqueries**
`x NOT IN (SELECT col FROM ...)` returns zero rows if any row in the subquery has `col IS NULL`, due to three-valued logic. This is almost never the intended behavior.
- Prefer `NOT EXISTS (SELECT 1 FROM ... WHERE ...)` which handles NULLs correctly.
- Alternatively, filter the subquery: `x NOT IN (SELECT col FROM ... WHERE col IS NOT NULL)`.

**COUNT NULL Sensitivity**
- `COUNT(*)` counts all rows including those where columns are NULL.
- `COUNT(col)` silently excludes rows where `col IS NULL`.
Choose deliberately based on what the question is counting. When counting entities, prefer `COUNT(primary_key)` or `COUNT(*)` over `COUNT(nullable_col)`.

**NULL Placement in ORDER BY**
- `NULL` sorts as the lowest value in `ASC` (and highest in `DESC`) in SQLite/MySQL, but conventions differ by engine (e.g., Postgres does the opposite by default). When a question asks for extremes ("oldest," "highest," "first," "top N by X") over a column that can be NULL, either filter out NULLs explicitly with `WHERE col IS NOT NULL` before ordering, or use `ORDER BY col IS NULL, col ASC` / the engine's explicit `NULLS LAST` syntax to guarantee NULLs don't masquerade as extreme values.

**Unweighted vs. Weighted Averages**
`AVG(pct_col)` computes the unweighted mean — each row contributes equally regardless of group size. This answers "what is the average rate across these entities?"
For questions about a collective population (e.g., "what fraction of all students are international?"), use a weighted mean: `SUM(pct_col * count_col) / SUM(count_col)`. These produce different results whenever group sizes vary. Carefully read the question to determine which is intended before defaulting to `AVG`.

**Extremum Queries and Ties**
`ORDER BY x DESC LIMIT 1` returns an arbitrary single row when multiple rows share the maximum value. If the question asks for all entities at the maximum (e.g., "which countries have the highest..."), use a subquery or CTE:
```sql
WHERE col = (SELECT MAX(col) FROM ...) as subquery
```
or a CTE joined back on the max value. Only use `LIMIT 1` when the question explicitly asks for a single result and ties are irrelevant.

**Integer Division**
In SQLite, dividing two integers performs integer division, silently truncating the result: `1 / 4 = 0`. For any ratio or percentage calculation, ensure at least one operand is a float: `CAST(numerator AS REAL) / denominator` or `numerator * 1.0 / denominator`.

**Join-Induced Row Duplication in Aggregations**
Joining before aggregating can multiply rows when the join is one-to-many, inflating `COUNT`, `SUM`, and `AVG` results. Before any aggregation over a joined result, verify the join cardinality. If duplication is possible, use `COUNT(DISTINCT primary_key)` or restructure the query to aggregate before joining.

**Filtering on Aggregated Values**
`WHERE` is evaluated before aggregation — you cannot filter on aggregate results in a WHERE clause. Use `HAVING` for post-aggregation filters (e.g., `HAVING COUNT(*) > 5`). Applying aggregate conditions in WHERE silently returns wrong results or a syntax error.

**Never Hardcode Derived Results Discovered During Exploration**
Derived results surfaced by exploratory queries (an extremum, count, computed threshold, or data-dependent date) must never appear as hardcoded literals in the final SQL. Recompute them with subqueries or CTEs instead. A verified categorical encoding needed to translate a user concept (for example, a status code or indicator code) is a filter specification and may be used as a literal.

BAD: `WHERE retain_percentile = 99` ← hardcodes a value found at runtime
GOOD: `WHERE retain_percentile = (SELECT MAX(retain_percentile) FROM institution_details WHERE state = 'Connecticut')`
Values stated explicitly in the original user question or evidence are also part of the specification, not derived runtime results.

**Establish Table Grain Before Aggregating**
Before writing any aggregation over a table, explicitly ask: what does one row in this table represent? If the schema linking notes indicate that categorical columns contain "all/total" sentinel values alongside specific breakdown codes, the table stores multiple granularity levels simultaneously. Summing across all rows double-counts — the total rows already contain the sum of their breakdowns. Filter to a single consistent grain first, then aggregate.

{% if show_no_empty_result_rule -%}
**Empty Results Signal Wrong Logic**
Every question in this dataset has a non-empty answer. If a tested query returns zero rows, do not submit and do not rationalize it as "the data doesn't exist" — it is a definitive signal that something is wrong: a filter value doesn't match the actual stored encoding, a JOIN condition is incorrect, the wrong column was chosen for filtering, or a date format assumption was mistaken. Re-examine each filter, cross-check against the schema linking reasoning, and fix the query before submitting.
{%- else %}
**Empty Results May Be Valid**
For some questions, a zero-row result is valid. If a tested query returns zero rows, do not assume it is wrong — it may be the correct answer.
{%- endif %}

{%- if semantic_rule_sets -%}
{% if "grain_metric" in semantic_rule_sets %}
**Per-Entity Metrics and Entity Populations**
For every per-entity metric, establish separately:

1. the entity represented by one metric row;
2. the complete population of those entities required by the question;
3. the child/event rows that contribute to the metric.

Correct grain does not imply correct population. A query such as:

```sql
FROM child_rows
WHERE <matching condition>
GROUP BY child_rows.entity_fk
```

returns one row per entity having at least one surviving child row. It does not represent entities having zero matches.

If the question requires the complete entity population — for example "each", "every", or "all" entities — construct that population from the canonical entity relation and preserve its rows while measuring matching child/event rows. Place child-match predicates so they restrict the metric without unintentionally removing parent entities.

Choose the empty metric deliberately. `COUNT` can naturally produce 0 over an unmatched outer join; `AVG` or `SUM` may require explicit NULL handling such as `COALESCE` when the question defines the empty metric as zero.

The same requirement applies when a per-entity metric is later averaged, ranked, compared, or counted: construct one metric row for every entity belonging to that outer operation's population before applying the outer aggregate or comparison.

Only let matching child/event rows define the entity population when the question explicitly restricts the requested entities to those having such matches.
{% endif %}
{% if "query_scope" in semantic_rule_sets -%}
**Query Scope and Filter Restriction**
Do not add an unrequested category, subtype, or role filter merely because a similarly named schema column exists. Add such a restriction only when the question, evidence, or schema definition makes it part of the requested entity.
{% endif %}
{% if "join_value" in semantic_rule_sets -%}
**Join Value and Cardinality**
Verify every column belongs to the stated table, every join follows the full relationship path with known cardinality, and every categorical/date literal uses the exact supported encoding. Do not broaden a specific named value or exact category with partial matching, speculative variants, synonyms, or fuzzy matching; derive predicate specificity from the wording of the question. When one field stores a person's or entity's full name, compare that field with the complete requested name rather than OR-ing independent partial-name matches. Do not assume an undeclared-unique join key is unique: deduplicate the entity side before a one-to-many counting join so repeated metadata rows cannot multiply facts. If an entity table also contains aggregate, regional, or summary rows, apply a schema-defined classifier (such as checking that region/classification is non-empty) so only the authentic entity class requested by the question remains. Decide case semantics explicitly for textual identity. If the task lists written name variants but excludes the canonical person/entity name, use a normalized comparison so capitalization-only copies of the canonical name are excluded too.

When more than one join, duplicate representation of an output concept, or predicate is plausible, use focused diagnostic queries to compare their key multiplicity, matched population, and stored values before committing to one. For an apparent entity relation, inspect available type, region, class, level, or similar discriminators for aggregate/summary rows. Successful execution or plausible-looking rows alone are not semantic validation.
{% endif %}
{% if "compound_scope" in semantic_rule_sets -%}
**Compound Scope and Independent Calculations**
Audit each requested result independently: population, filters, measure, and output. Keep independently scoped calculations in separate CTEs or branches unless their shared scope has been proved; then combine only their results.
{% endif %}
{% if "negative_existence" in semantic_rule_sets -%}
**Negative Existence and NULL-Safe Anti-Joins**
Implement relationship absence as a NULL-safe anti-join or `NOT EXISTS`, not as a test that a related row has zero/NULL attributes. Preserve target entities with no child rows when the question includes them.
{% endif %}
{% if "evidence_predicate" in semantic_rule_sets -%}
**Evidence-Defined Predicate and Exact Comparison**
Compare every evidence-defined predicate with the SQL column, operator, and value. Preserve strict versus inclusive comparisons exactly; `>`, `>=`, and `=` are different specifications even when sample results look plausible. Copy explicit operator structure and wildcard placement exactly; preserve exact equality instead of broadening to speculative `LIKE` or fuzzy filters. When a literal pattern is already supplied, reproduce that pattern literally: do not add, remove, or expand wildcards after inspecting nearby values.
{% endif %}
{% if "discovered_value" in semantic_rule_sets -%}
**Discovered Value and Recomputed Thresholds**
Recompute database-derived extrema or thresholds inside the final SQL with a CTE/subquery. Never hardcode a derived result learned from an exploratory query.
{% endif %}
{% if "defined_metric" in semantic_rule_sets -%}
**Defined Metrics, Units, and Scaling**
Write the requested metric as a formula before writing SQL. Verify the numerator, denominator, aggregation grain, operand units, and scale factor independently. If non-conflicting supporting evidence defines the formula, transcribe its operators, operands, and aggregation grain exactly; do not add an available discount, weight, adjustment, or other plausible term that the definition does not contain. Do not silently replace a total with an average, a per-unit value with a total, or a ratio with a percentage. Prefer recomputing the stated definition from its components over a similarly named field whose semantics do not exactly match.

If the formula or unit is not explicit, derive it from schema descriptions, related fields, and representative values. Test competing interpretations against observed ranges and dimensional consistency, then explain why the chosen interpretation matches the question. Convert every threshold into the stored operand's unit before comparing it: `stored_threshold = requested_fraction * stored_denominator`. Percentages and per-N rates have different numeric scales even when they describe the same phenomenon. Write out this conversion numerically in the review. Do not accept a formula solely because its SQL executes.
{% endif %}
{% if "entity_identity" in semantic_rule_sets -%}
**Entity Identity in Counts**
When counting entities from a table that may contain multiple records per entity, count distinct entity identities rather than physical rows.
- Do not assume the table's row primary key identifies the entity named in the question. Determine which column represents that entity and whether it repeats across records.
- If the canonical entity identifier is nullable, `COUNT(DISTINCT id)` omits unidentified entities. When the available schema provides a reasonable fallback identity for those rows, construct an identity that prefers the canonical identifier and falls back only when it is absent. Conversely, do not use `COUNT(*)` when multiple rows can represent the same entity.
{% endif %}
{% endif %}
{% if extra_rules %}
**Extra Semantic Rules**
{% for rule in extra_rules %}
- {{ rule }}
{% endfor %}
{% endif %}
**TEXT Equality Case Check**
Before finalizing ANY equality predicate involving TEXT, explicitly determine whether casing is semantically meaningful.
- For human-readable names, labels, descriptions, categories, and other semantic text, casing is non-semantic by default. Therefore use case-normalized equality:
    LOWER(column) = LOWER('value')
    LOWER(left_column) = LOWER(right_column)
- Use plain case-sensitive `=` for TEXT only when the schema, question, or evidence establishes that case itself is meaningful, or when both operands are identifiers whose exact stored representation is part of their semantics.
- This check is mandatory for every TEXT equality in WHERE and JOIN conditions. Do not substitute LIKE, substring, prefix, or fuzzy matching for equality.

{%- if not is_multi_step or current_step == plan.steps|length - 1 %}
**Requested Output Closure**
Project only fields needed to represent the concepts explicitly requested by the question.
- A schema column being related to a requested concept does not make it a requested output. Helper identifiers, suffixes, prefixes, codes, join keys, ranking fields, and filtering attributes must remain internal unless the question or evidence explicitly requires them.
{%- endif %}
**Critical instruction for trace synthesis:** Apply these rules as internalized SQL expertise. Never reference them by rule number, name, source, or system instruction in your reasoning or review. Your output should reflect the underlying logic (e.g., "joining these tables before aggregating will duplicate rows, so I must use COUNT(DISTINCT id)" or "this column allows NULL, so a negative filter must account for that with OR col IS NULL") and any correction should read as your own reflection based on the question, schema, or observed data. A well-trained engineer does not cite a style guide — they reason from first principles.
</sql_rules>

<tools_usage>
{%- if enable_run_sql or enable_schema_tools %}
You have access to tools to {% if enable_run_sql %}test and validate your SQL before finalizing it{% else %}fill gaps in schema knowledge during query drafting{% endif %}. DO NOT stop until you are certain the query {% if enable_run_sql %}executes without syntax errors and returns logically sound data{% else %}is logically correct{% endif %}.
{% if enable_run_sql %}
- `run_sql`: Execute your drafted SQL to verify syntax, check sample values, or validate join paths. You MUST test complex queries or intermediate CTEs here to catch errors organically.
{% endif %}
{%- if enable_schema_tools %}
- `search`: Performs semantic search over **column metadata** — names, types, and descriptions. It returns information *about* columns, not data values stored inside them. Do NOT use it to find specific values in the database (e.g., what indicator names exist, what category codes are used, what country names are stored) — it cannot do this and will return irrelevant columns instead.
- `get_column_info`: Use this ONLY to fetch metadata about a column discovered via `run_sql`. Do NOT use this tool on columns returned by `search`, because `search` already provides the complete schema definition, data type, and sample values.
{% endif %}
{%- else %}
The schema and linked columns are fully specified in context. Draft the query directly from the provided information.
{% endif %}
- `submit_sql`: Use this internal tool ONLY when you have finalized{% if enable_run_sql %} and tested{% endif %} the SQL query. Calling this tool signals the completion of your current task.{% if enable_run_sql %} Before submitting, ensure the exact query was executed with `run_sql`.{% endif %}
</tools_usage>
{%- if summary and summary.seen_columns %}

<context>
{{ render_results_summary(summary) | trim }}
</context>
{%- endif %}
{%- if summary and summary.last_linking_reasoning %}

<schema_linking_reasoning>
The following is the reasoning already completed during schema linking for this objective.
Treat schema-linking conclusions as prior evidence about the schema and intended semantics. Preserve its established population, grain, join path, projection sources, value encodings, formulas, and units unless a focused diagnostic query produces concrete contradictory evidence. If you deviate, explain the observed contradiction first. Do not restart schema interpretation from scratch or silently simplify the linked logic merely because a shorter query executes.

{{ summary.last_linking_reasoning | trim }}
</schema_linking_reasoning>
{%- endif %}

{% if not is_multi_step or current_step == plan.steps|length - 1 %}
<review_block>
Before submitting the final SQL query to the user you **must explicitly** verify logic in a block.
- The expected columns are always evident from the user question. You must never add extra columns or metadata to the output.
- For yes/no answers, strings of "YES"/"NO" are usually expected.
The review block must lead with `Review`:

Review:
1. The question asks for "[quote every requested output in the order stated by the user]", so each output row represents [entity] and contains exactly [requested outputs]. Verify both the projection structure and the values presented to the user: internal database encodings used for filtering, joins, grouping, or ranking must not introduce extra codes, identifiers, suffixes, or metadata that the user did not request.
   - For every projected column, point to the exact requested output concept that requires it. If a projected column has no independently requested role, remove it.
2. The question wants [to find / count / list X]. The SQL operates at [row/entity/group] grain and [correctly implements this / needs adjustment because ...]. [For extremum queries: is the ranked measure per row or aggregated per entity, and are ties handled correctly?]
3. The columns and joins used — [list them] — are all grounded in the schema linking analysis. [Everything checks out / I need to fix ... because ...]
   - TEXT equality audit if applicable: enumerate every textual `=` predicate in the query. For each one, confirm either that it uses case-normalized equality or that case-sensitive identity is explicitly justified.
4. SQL pitfalls checked: [what was applied and why; what was not needed and why not] Include all relevent sql_rules.{% if semantic_rule_sets %} Pay special attention to:{% endif %}
{% if "grain_metric" in semantic_rule_sets %}
   - Identify the requested entity population and the table/relation that supplies it.
   - State whether entities with zero matching child/event rows are present immediately before the final per-entity aggregate, comparison, ranking, or outer aggregate.
   - Confirm that the metric is computed from the intended child/event rows without using those rows to accidentally redefine the entity population.
   - Remember that one row per surviving `entity_id` proves the grain, not the completeness of the population.
{% endif %}
{% if "output_ranking" in semantic_rule_sets %}
   - Confirm the output identity is schema-declared unique/primary-keyed or is collapsed with the required aggregate before ranking, and that the final projection contains only requested fields.
{% endif %}
{% if "query_scope" in semantic_rule_sets %}
   - Confirm every category, subtype, and role predicate is explicitly required; remove speculative narrowing filters.
{% endif %}
{% if "join_value" in semantic_rule_sets %}
   - Confirm every selected/filter column's owning table, full join path, cardinality, exact stored literal, and required case semantics.
{% endif %}
{% if "compound_scope" in semantic_rule_sets %}
   - Confirm each requested result has its own correct population, filters, measure, and output, without conditions leaking between independently scoped calculations.
{% endif %}
{% if "negative_existence" in semantic_rule_sets %}
   - Confirm relationship absence uses a NULL-safe anti-join or `NOT EXISTS` while preserving target entities without children.
{% endif %}
{% if "evidence_predicate" in semantic_rule_sets %}
   - Confirm the evidence-defined and final-SQL predicates use identical columns, values, and strict/inclusive operators.
{% endif %}
{% if "discovered_value" in semantic_rule_sets %}
   - Confirm every database-derived extremum or threshold is recomputed inside the final SQL rather than copied from an exploratory result.
{% endif %}
{% if "defined_metric" in semantic_rule_sets %}
   - Restate the metric formula and confirm its numerator, denominator, grain, units, and scale factor match the final SQL exactly.
{% endif %}
{% if "entity_identity" in semantic_rule_sets %}
   - Confirm that the counted unit is the entity named by the question rather than a physical table row.
   - Check whether the same entity can occur in multiple rows and whether its canonical identifier can be NULL.
   - Confirm that the chosen count neither duplicates repeated entities nor silently drops entities with missing canonical identifiers.
{% endif %}
</review_block>
{% endif %}

<output_format>
Your responses must STRICTLY follow this loop structure. Do not skip the reasoning step on any turn.
- Use your own <think> tags for meta-understanding and instruction following only. All other reasoning must be exposed in <reasoning>.
{% if enable_run_sql or enable_schema_tools %}
<reasoning>
[Your step-by-step logic, query design, or error-correction reasoning]
</reasoning>
<tool_call>
[Your tool call here, usually run_sql to test a draft]
</tool_call>
<observation>
[The system will return the result or error here]
</observation>
{% endif %}
When your query is {% if enable_run_sql %}flawless and tested{% else %}designed and verified{% endif %}, your final reasoning block must look like this:
<reasoning>
{% if not is_multi_step or current_step == plan.steps|length - 1 %}
[review block]
[refine/rethink query if necessary and append new sql block]
{% endif %}
[Summary of the SQL logic, explaining the chosen joins, aggregations, and filters]
{%- if enable_run_sql %}
[Confirmation that the query ran successfully and addresses the prompt]
{%- endif %}
{%- if current_step < plan.steps|length - 1 %}
```sql
-- the sql query
```
{%- endif %}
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
{%- endif %}
{%- if prefill_content %}

<first_message>
Begin with this plan-derived objective header, then continue naturally in the
same `<reasoning>` block. Do not wrap it in a code fence or reproduce synthetic
continuation text.
{{ prefill_content }}
</first_message>
{%- endif %}
"""

SQL_GEN_USER_STR = """\
Database Engine: {{ dialect }}

Database Schema:
{{ schema | trim }}
{%- if plan.steps|length == 1 %}

Reference Question:
{{ question | trim }}
{%- if evidence %}

{{ evidence | trim }}
{%- endif %}
{%- endif %}
{%- if plan.steps|length > 1 %}


Your generated plan:
{{ plan.fixed_prose }}

You are currently generating SQL for this objective:
<current_objective>
{{ plan.steps[current_step].fixed_step_initial_thought }}
</current_objective>
{# Or, phrased as a question: {{ plan.steps[current_step].step_as_user_question }} #}
{%- if current_step == plan.steps|length - 1 %}

This is the final objective in the decomposition plan. Your SQL must **precisely** answer the original user question:
{{ question | trim }}

Ensure that your SQL is complete, accurate, and optimized. It must return all requested information without missing or extraneous data.
Re-read all instructions in the system prompt carefully.
{%- endif %}
{%- endif %}

Draft{% if enable_run_sql %} and test (if not run before){% endif %} the SQL. Think step by step.
"""
# ruff: enable[E501]


env = SandboxedEnvironment(undefined=StrictUndefined)
env.globals["render_results_summary"] = RESULTS_SUMMARY_FN
env.globals["render_sql_with_results"] = RENDER_SQL_WITH_RESULTS_FN

SYSTEM_PROMPT_TEMPLATE = env.from_string(SQL_GEN_SYSTEM_STR)
USER_PROMPT_TEMPLATE = env.from_string(SQL_GEN_USER_STR)


class SystemPromptInput(TypedDict):
    is_multi_step: bool
    plan: QueryPlan
    current_step: int
    hint: str | None
    summary: ResultsSummary | None
    enable_schema_tools: bool
    enable_run_sql: bool
    prefill_content: str | None
    show_no_empty_result_rule: bool
    semantic_rule_sets: frozenset[SemanticRuleSet]
    extra_rules: list[str]


class UserPromptInput(TypedDict):
    dialect: str
    schema: str
    question: str
    evidence: str | None
    plan: QueryPlan
    current_step: int
    enable_run_sql: bool


class SqlGenerationState(BaseSynthesisState):
    final_sql: str | None
    final_sql_alias: str | None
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
        # and "Review:\n1." not in tool_calling_message.text.strip()
        and "Review:" not in tool_calling_message.text.strip()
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

    # print(state["current_step"] == len(state["query_plan"].steps) - 1)
    # breakpoint()

    user_prompt_input = UserPromptInput(
        dialect="SQLite",
        schema=schema_context,
        question=state["example"].question,
        evidence=(
            synthesis_evidence_for_question(state["example"].question_id, state["example"].evidence)
            if config.include_evidence and state["example"].evidence
            else None
        ),
        plan=state["query_plan"],
        current_step=state["current_step"],
        enable_run_sql=any(tool.name == "run_sql" for tool in config.tools.get_tools()),
    )

    return USER_PROMPT_TEMPLATE.render(user_prompt_input)


@cache
def print_system_prompt(prompt: str):
    print(" System Message ".center(80, "="))
    print(prompt)


def create_system_prompt(state: SqlGenerationState, *, config: Config, prefill_content: str | None = None) -> str:
    has_run_sql_tool = any(tool.name == "run_sql" for tool in config.tools.get_tools())
    has_search_tool = any(tool.name == "search" for tool in config.tools.get_tools())
    has_get_column_info_tool = any(tool.name == "get_column_info" for tool in config.tools.get_tools())

    if has_search_tool ^ has_get_column_info_tool:
        raise ValueError("Both `search` and `get_column_info` tools must be present or absent together.")

    has_schema_tools = has_search_tool and has_get_column_info_tool

    result_may_be_empty = state["example"].current_sql.result.output_hash_ex == db_utils.EMPTY_RESULT_HASH

    semantic_rule_sets = semantic_rule_sets_for_question(state["example"].question_id)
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
        summary=state["summary"],
        prefill_content=prefill_content,
        enable_schema_tools=has_schema_tools,
        enable_run_sql=has_run_sql_tool,
        show_no_empty_result_rule=not result_may_be_empty,
        semantic_rule_sets=semantic_rule_sets,
        extra_rules=question_custom_rules(state["query_plan"].question_id, phase="sql_generation"),
    )
    prompt = SYSTEM_PROMPT_TEMPLATE.render(prompt_input)

    print_system_prompt(prompt)

    return prompt


@dynamic_prompt
def system_prompt_middleware(request: ModelRequest[MiddlewareContext]) -> str:
    state = cast(SqlGenerationState, request.state)
    prompt = create_system_prompt(
        state, config=request.runtime.context.config, prefill_content=request.runtime.context.prefill_content
    )
    return prompt


# `ChatOpenRouter` forwards this value to the OpenRouter SDK as milliseconds.
MODEL_REQUEST_TIMEOUT_MS = 60_000


@cache
def _model_template(model: str) -> ChatOpenRouter:
    # SQL construction uses the precise-thinking defaults. Preserve the existing
    # non-zero penalty to discourage overly repetitive Qwen reasoning.
    sampling = resolve_thinking_sampling_defaults(model, task="precise", presence_penalty=1.5)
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


def create_sql_agent(config: Config) -> AgentT:
    return cast(
        AgentT,
        create_agent(  # pyright: ignore[reportCallIssue]
            model=_create_model(config),
            tools=config.tools.get_tools(),
            state_schema=SqlGenerationState,
            context_schema=MiddlewareContext,
            middleware=[  # pyright: ignore[reportArgumentType]
                system_prompt_middleware,
                handle_tool_errors,
                LiveCleanupMiddleware[SqlGenerationState](),
                SqlFixMiddleware[SqlGenerationState](  # pyright: ignore[reportInvalidTypeArguments]
                    db_env=config.db_env,
                    qualify_columns=False,
                ),
                ModelCallLimitMiddleware(thread_limit=20, exit_behavior="error"),
                ConsecutiveErrorLimitMiddleware[SqlGenerationState](limit=5),  # pyright: ignore[reportInvalidTypeArguments]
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
    query_plan = patch_plans(query_plan)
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

    assert summary is not None and summary.last_linking_reasoning is not None
    objective_marker = f"Objective {current_step + 1}/{len(query_plan.steps)}:"
    middleware_context = MiddlewareContext(
        config=config,
        prefill_check=(f"<reasoning>\n{objective_marker}",),
        prefill_content=f"<reasoning>\n{objective_marker}",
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

    with config.db_env.get_connection(db_id=example.db_id) as conn:
        result = db_utils.execute_and_hash_sql(conn, sql=current_state["final_sql"], timeout_sec=60).result

    sql_trace = SqlTrace(
        question_id=str(current_state["example"].question_id),
        composition_step=current_state["query_plan"].steps[current_state["current_step"]].name,
        messages=current_state["messages"],
        queries_executed=current_state["queries_executed"],
        final_sql=current_state["final_sql"],
        final_sql_alias=current_state["final_sql_alias"],
        final_sql_result=result,
        # final_sql_result_hash=result_hash,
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


async def run_sql_gen_step_async(
    *,
    env: Environment,
    load_results_fn: LoadResultsFn = load_results,
    question_id: str | None = None,
    step: int | None = None,
    model: str = DEFAULT_LLM_MODEL,
    persist: bool = True,
) -> tuple[StepResult, StepResults]:
    ex = env.get_ex(question_id)
    query_plan = env.query_plans_by_id[ex.question_id]

    results = load_results_fn(ex.question_id, env.synthesis_dir)
    if results is None:
        raise FileNotFoundError(
            f"Cannot generate SQL: no schema linking trace found for {ex.question_id}. Run schema linking first."
        )

    # Tool settings come from the trace, not from args
    enable_run_sql = results.enable_run_sql
    enable_schema_tools = results.enable_schema_tools

    include_evidence = results.includes_evidence

    # Resolve which step to generate SQL for
    current_step_result = results.step_results[-1]
    resolved_step = current_step_result.step_idx if step is None else step

    # Build summary of prior context up to this step
    summary = summarize_results(results, up_to=resolved_step)

    # If regenerating an already-completed step, drop its submitted SQL from
    # the summary so it doesn't leak into the prompt as prior context
    if len(summary.per_step_submitted_sqls) > resolved_step:
        summary.per_step_submitted_sqls.pop()

    tools = [RunSQLTool, submit_sql] if enable_run_sql else [submit_sql]

    toolkit = AgentToolkit(
        tools=tools,
        search_env=env.search_env,
        db_env=env.db_env,
        callbacks={"run_sql": run_sql_tool_callback},
    )
    config = Config(
        schema_detail="basic" if enable_schema_tools else "detailed",
        include_evidence=include_evidence,
        tools=toolkit,
        db_env=env.db_env,
        search_env=env.search_env,
        model=model,
    )
    agent = create_sql_agent(config)

    updated_step_result = await run_sql_generation(
        agent,
        ex,
        query_plan=query_plan,
        linking_trace=current_step_result.linking_trace,
        current_step=resolved_step,
        summary=summary,
        config=config,
    )
    if resolved_step != len(query_plan.steps) - 1:
        with config.db_env.get_connection(db_id=ex.db_id) as conn:
            gt_res = db_utils.execute_and_hash_sql(conn, sql=query_plan.steps[resolved_step].sql).result
    else:
        gt_res = ex.current_sql.result

    gt_success = cast(models.QueryResultSuccess, gt_res)

    assert updated_step_result.sql_trace is not None
    sql_grader = SqlGrader()
    sql_score = sql_grader.grade_sql(updated_step_result.sql_trace, gt_success)
    updated_step_result.sql_trace.grading = sql_score

    print(f"--- SQL Generation Score: {sql_score.total_score:.1f}/100 ---")
    for fb in sql_score.feedback:
        print(f" - {fb}")
    devtools.pprint(sql_score)

    # Overwrite the last step rather than append. SQL gen completes what schema linking started
    results.step_results[-1] = updated_step_result

    if persist:
        persist_results(results, env.synthesis_dir)

    return updated_step_result, results


def run_sql_gen_step(
    *,
    env: Environment,
    question_id: str | None = None,
    step: int | None = None,
    persist: bool = True,
) -> tuple[StepResult, StepResults]:
    return asyncio.run(
        run_sql_gen_step_async(
            env=env,
            question_id=question_id,
            step=step,
            persist=persist,
        )
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run SQL Generation Agent")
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
        help="Step index to generate SQL for. Defaults to last linked step.",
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

    ex = env.get_ex(args.question_id)
    query_plan = env.query_plans_by_id[ex.question_id]

    print(f"Question id : {ex.question_id}")
    print(f"Question    : {ex.question}")
    print(f"Gold SQL    : {ex.current_sql.sql}")
    print(f"Evidence    : {ex.evidence}")
    print(f"Steps       : {len(query_plan.steps)}")

    run_sql_gen_step(
        env=env,
        question_id=ex.question_id,
        step=args.step,
        persist=args.persist,
    )


if __name__ == "__main__":
    main()
