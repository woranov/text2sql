from __future__ import annotations

import itertools
import logging
import os
import re
from collections import defaultdict
from collections.abc import Collection, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple, Self, cast

import jinja2
import sqlglot.serde
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field, PlainSerializer, PlainValidator
from sqlglot import exp
from sqlglot.optimizer.scope import Scope, build_scope
from tqdm.auto import tqdm

from sqlslm import models
from sqlslm import optimize_sql as opt
from sqlslm.bird import datasets, db_metadata
from sqlslm.methods import db_schema

load_dotenv()

logger = logging.getLogger(__name__)


def trace_to_physical(column_node: exp.Column, current_scope: Scope):
    source = None
    if column_node.table:
        source = current_scope.sources.get(column_node.table)
        if not source:
            for k, v in current_scope.sources.items():
                if k.lower() == column_node.table.lower():
                    source = v
                    break
    elif len(current_scope.sources) == 1:
        source = next(iter(current_scope.sources.values()))

    if not source:
        return None

    if isinstance(source, exp.Table):
        return source, column_node.name

    if isinstance(source, Scope):  # pyright: ignore[reportUnnecessaryIsInstance]
        if not isinstance(source.expression, exp.Selectable):
            return None

        for select_expr in source.expression.selects:
            exposed_name = select_expr.alias_or_name
            if exposed_name and exposed_name.lower() == column_node.name.lower():
                inner_expr = select_expr.this if isinstance(select_expr, exp.Alias) else select_expr

                if isinstance(inner_expr, exp.Column):
                    return trace_to_physical(inner_expr, source)
                else:
                    return None

    return None


def build_node_fqn_map(expression: exp.Expr, schema_map: models.SchemaCaseMapping):
    root_scope = build_scope(expression)
    if not root_scope:
        return {}

    fqn_map = {}
    for scope in root_scope.traverse():
        for column in scope.columns:
            if not column.name:
                continue

            # Attempt to trace the lineage all the way to the physical layer
            physical_info = trace_to_physical(column, scope)

            if physical_info:
                physical_table, physical_col_name = physical_info

                base_key = physical_table.name.lower()
                col_key = physical_col_name.lower()

                # Map to exact schema casing
                if base_key in schema_map:
                    table_map = schema_map[base_key]
                    exact_table = table_map.get("__name__", physical_table.name)
                    exact_col = table_map.get(col_key, physical_col_name)

                    fqn_map[id(column)] = db_schema.canonicalize_identifier((exact_table, exact_col))

    return fqn_map


def build_equivalence_classes(relationships: list[models.Relationship]) -> dict[str, str]:
    """
    Uses Union-Find to build equivalence classes of columns based on FK relationships.
    Handles composite keys elegantly by zipping pairs together.
    """
    parent = {}

    def find(i: str) -> str:
        if parent.setdefault(i, i) != i:
            parent[i] = find(parent[i])
        return parent[i]

    def union(i: str, j: str):
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    for rel in relationships:
        from_cols = rel.from_cols
        to_cols = rel.to_cols

        # zip handles both 1-to-1 and composite tuples effortlessly
        for (f_table, f_col), (t_table, t_col) in zip(from_cols, to_cols):
            f_name = db_schema.canonicalize_identifier(f"{f_table}.{f_col}")
            t_name = db_schema.canonicalize_identifier(f"{t_table}.{t_col}")
            union(f_name, t_name)

    # Flatten the tree to a direct mapping of col -> root_class
    return {node: find(node) for node in parent}


class SchemaLinkComparisonResults(NamedTuple):
    missing: list[str]
    extra: list[str]


def evaluate_schema_links(
    required_cols: list[str], predicted_cols: list[str], eq_classes: dict[str, str]
) -> SchemaLinkComparisonResults:
    req_remaining = list[str]()
    pred_remaining = list(predicted_cols)

    def get_root(col: str) -> str:
        return eq_classes.get(col, col)

    # 1. Exact Match Elimination
    for r in required_cols:
        if r in pred_remaining:
            pred_remaining.remove(r)
        else:
            req_remaining.append(r)

    # 2. Build Bipartite Graph based on Equivalence Classes
    adj = {i: [] for i in range(len(req_remaining))}
    for i, req in enumerate(req_remaining):
        req_root = get_root(req)
        for j, pred in enumerate(pred_remaining):
            if get_root(pred) == req_root:
                adj[i].append(j)

    # 3. Maximum Bipartite Matching
    match = {}

    def dfs(u: int, visited: set[int]) -> bool:
        for v in adj[u]:
            if v not in visited:
                visited.add(v)
                if v not in match or dfs(match[v], visited):
                    match[v] = u
                    return True
        return False

    for i in range(len(req_remaining)):
        dfs(i, set())

    # 4. Resolve diffs
    matched_req_indices = set(match.values())
    matched_pred_indices = set(match.keys())

    missing = [req_remaining[i] for i in range(len(req_remaining)) if i not in matched_req_indices]
    raw_extra = [pred_remaining[j] for j in range(len(pred_remaining)) if j not in matched_pred_indices]

    # 5. Redundancy Forgiveness Pass
    # Allow extra columns if they are redundant join keys (share an equivalence root with ANY required column)
    required_roots = {get_root(r) for r in required_cols}
    extra = [col for col in raw_extra if get_root(col) not in required_roots]

    return SchemaLinkComparisonResults(missing=missing, extra=extra)


SqlExpr = Annotated[
    exp.Expr,
    PlainSerializer(sqlglot.serde.dump, when_used="json-unless-none"),
    PlainValidator(lambda v: sqlglot.serde.load(v) if isinstance(v, list) else v),
    Field(repr=False),
]


class UsedColumns(BaseModel):
    columns: list[str]
    equivalence_classes: dict[str, str] = Field(default_factory=dict, repr=False)

    def new_relative_to(self: Self, seen_columns: Collection[str]) -> Self:
        return self.model_copy(update={"columns": [col for col in self.columns if col not in seen_columns]})

    def compare(self, predicted: Collection[str]) -> tuple[list[str], list[str]]:
        return evaluate_schema_links(self.columns, list(predicted), self.equivalence_classes)


class Comparison(NamedTuple):
    left: str
    op: str
    right: str

    @property
    def columns(self) -> frozenset[str]:
        return frozenset({self.left, self.right})


class ValueComparisons(BaseModel):
    comparisons: list[Comparison]

    def new_relative_to(self: Self, seen_comparisons: Collection[Comparison]) -> Self:
        seen_without_op = {comp.columns for comp in seen_comparisons}
        return self.model_copy(
            update={"comparisons": [comp for comp in self.comparisons if comp.columns not in seen_without_op]}
        )

    def compare(self, seen: Mapping[str, Collection[str]]) -> list[Comparison]:
        missing: list[Comparison] = []

        def _cleanup(s: str) -> str:
            return s.strip("%'\"`").lower()

        for req in self.comparisons:
            req_val = _cleanup(req.right)
            pred_seen = seen.get(req.left, set())
            cleaned_preds = [_cleanup(p) for p in pred_seen]

            if not any(p_val in req_val or req_val in p_val for p_val in cleaned_preds):
                missing.append(req)

        return missing


class QueryComposition(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    type: Literal["final", "cte", "subquery"]
    uses: list[str] = Field(default_factory=list)
    sql: str
    step_initial_thought: str | None = None
    step_as_user_question: str | None = None
    projection: list[str] | None = None
    # sql_expr: SqlExpr
    required_columns: UsedColumns
    required_comparisons: ValueComparisons

    @property
    def fixed_step_initial_thought(self) -> str | None:
        if self.step_initial_thought is None:
            return None

        return re.sub(r"^\d+\.\s+", "", self.step_initial_thought.strip())

    def get_new_required_columns(self, step_map: dict[str, QueryComposition]) -> UsedColumns:
        seen_columns = set()
        seen_uses = set()
        pending_uses = self.uses[:]
        while pending_uses:
            parent_name = pending_uses.pop(0)
            if parent_name in seen_uses:
                continue

            seen_uses.add(parent_name)
            parent = step_map[parent_name]
            pending_uses += [parent_parent for parent_parent in parent.uses if parent_parent not in seen_uses]

            seen_columns |= {col for col in parent.required_columns.columns}

        return self.required_columns.new_relative_to(seen_columns)

    def get_new_required_comparisons(self, step_map: dict[str, QueryComposition]) -> ValueComparisons:
        seen_comparisons = set()
        seen_uses = set()
        pending_uses = self.uses[:]
        while pending_uses:
            parent_name = pending_uses.pop(0)
            if parent_name in seen_uses:
                continue

            seen_uses.add(parent_name)
            parent = step_map[parent_name]
            pending_uses += [parent_parent for parent_parent in parent.uses if parent_parent not in seen_uses]

            seen_comparisons |= {comp for comp in parent.required_comparisons.comparisons}

        return self.required_comparisons.new_relative_to(seen_comparisons)

    def with_new_only(self: Self, step_map: dict[str, QueryComposition]) -> Self:
        sql_expr = sqlglot.parse_one(self.sql, dialect=opt.DIALECT)
        sql = self.sql
        with_node = sql_expr.args.get("with_")
        if with_node:
            # keep only CTEs that AREN'T already their own separate step --
            # those are genuinely new content introduced at this step.
            keep = [cte for cte in with_node.expressions if cte.alias not in step_map]
            if keep:
                with_node.set("expressions", keep)
            else:
                sql_expr.set("with_", None)
            sql = sql_expr.sql(pretty=True, dialect=opt.DIALECT)

        return self.model_copy(
            update={
                "required_columns": self.get_new_required_columns(step_map),
                "required_comparisons": self.get_new_required_comparisons(step_map),
                "sql": sql,
                "sql_expr": sql_expr,
            }
        )

    # def with_new_only(self: Self, step_map: dict[str, QueryComposition]) -> Self:
    #     sql_expr = sqlglot.parse_one(self.sql, dialect=opt.DIALECT)
    #     sql = self.sql
    #     if sql_expr.args.get("with_", None):
    #         sql_expr.set("with_", None)
    #         sql = sql_expr.sql(pretty=True, dialect=opt.DIALECT)

    #     return self.model_copy(
    #         update={
    #             "required_columns": self.get_new_required_columns(step_map),
    #             "required_comparisons": self.get_new_required_comparisons(step_map),
    #             "sql": sql,
    #             "sql_expr": sql_expr,
    #         }
    #     )


class QueryPlan(BaseModel):
    question_id: str
    question: str
    evidence: str | None = None
    steps: list[QueryComposition]
    steps_plan_as_prose: str | None = None

    @property
    def fixed_prose(self) -> str | None:
        return _fix_steps_prose(self.steps_plan_as_prose) if self.steps_plan_as_prose else None

    def apply_generated_steps(self, generated_thoughts: DecomposedStepThoughts) -> Self:
        steps = [
            step.model_copy(
                update={
                    "step_initial_thought": generated_thoughts.steps_initial_thoughts[i],
                    "step_as_user_question": generated_thoughts.steps_as_user_questions[i],
                }
            )
            for i, step in enumerate(self.steps)
        ]
        return self.model_copy(
            update={"steps": steps, "steps_plan_as_prose": generated_thoughts.initial_steps_plan_as_prose}
        )

    def get_composition_map(self) -> dict[str, QueryComposition]:
        return {step.name: step for step in self.steps}

    def with_new_only(self: Self) -> Self:
        step_map = self.get_composition_map()
        return self.model_copy(update={"steps": [step.with_new_only(step_map) for step in self.steps]})


def extract_columns(
    node: exp.Expr,
    *,
    schema: sqlglot.MappingSchema,
    exact_schema_map: models.SchemaCaseMapping,
    virtual_tables: set[str],
) -> UsedColumns:
    used_columns = opt.get_used_columns(
        node,
        dialect=opt.DIALECT,
        schema=schema,
        exact_schema_map=exact_schema_map,
    )

    # Scrub out any columns that originate from a CTE or Subquery
    cols = []
    for tbl, col in used_columns:
        if tbl.lower() not in virtual_tables:
            cols.append(db_schema.canonicalize_identifier((tbl, col)))

    return UsedColumns(columns=sorted(list(set(cols))))


def extract_comparisons(
    node: exp.Expr,
    *,
    node_fqn_map: dict[int, str],
    scope_index: dict[int, Scope],
    virtual_tables: set[str],
    exact_schema_map: models.SchemaCaseMapping,
    only_string_literals: bool = True,
) -> ValueComparisons:
    # Added directional operators so we can safely flip them if literals appear on the left
    COMPARISON_OPS = (exp.EQ, exp.NEQ, exp.Like, exp.ILike, exp.LT, exp.GT, exp.LTE, exp.GTE)

    allow_any_literal = not only_string_literals

    def contains_string_literal(n: exp.Expr) -> bool:
        return bool(n) and (any(lit.is_string for lit in n.find_all(exp.Literal)) or allow_any_literal)

    def get_columns(n: exp.Expr) -> list[exp.Column]:
        return list(n.find_all(exp.Column)) if n else []

    raw_comparisons = set()

    for cond_node in node.find_all(*COMPARISON_OPS, exp.In):
        is_match = False
        cols = []
        literals = []
        op_str = ""

        if isinstance(cond_node, exp.EQ):
            op_str = "="
        elif isinstance(cond_node, exp.NEQ):
            op_str = "<>"
        elif isinstance(cond_node, exp.Like):
            op_str = "LIKE"
        elif isinstance(cond_node, exp.ILike):
            op_str = "ILIKE"
        elif isinstance(cond_node, exp.LT):
            op_str = "<"
        elif isinstance(cond_node, exp.GT):
            op_str = ">"
        elif isinstance(cond_node, exp.LTE):
            op_str = "<="
        elif isinstance(cond_node, exp.GTE):
            op_str = ">="
        elif isinstance(cond_node, exp.In):  # pyright: ignore[reportUnnecessaryIsInstance]
            op_str = "IN"

        if isinstance(cond_node, COMPARISON_OPS):
            c_left, c_right = cond_node.left, cond_node.right

            left_cols = get_columns(c_left)
            right_cols = get_columns(c_right)

            left_lits = [lit.this for lit in c_left.find_all(exp.Literal) if (lit.is_string or allow_any_literal)]
            right_lits = [lit.this for lit in c_right.find_all(exp.Literal) if (lit.is_string or allow_any_literal)]

            # Case A: Identifier Left, Literal Right (e.g., col = 'active')
            # The "and not" checks prevent extracting literals from column-to-column joins
            #   (e.g. col1 = CONCAT(col2, 'a'))
            if left_cols and right_lits and not right_cols:
                is_match = True
                cols = left_cols
                literals = right_lits

            # Case B: Literal Left, Identifier Right (e.g., 'active' = col)
            elif right_cols and left_lits and not left_cols:
                is_match = True
                cols = right_cols
                literals = left_lits

                # Enforce determinism: flip the operator since we are swapping the operands
                if op_str == "<":
                    op_str = ">"
                elif op_str == ">":
                    op_str = "<"
                elif op_str == "<=":
                    op_str = ">="
                elif op_str == ">=":
                    op_str = "<="

        # IN clauses are naturally deterministic (Identifier IN (Literals))
        elif (
            isinstance(cond_node, exp.In)  # pyright: ignore[reportUnnecessaryIsInstance]
            and get_columns(cond_node.this)
            and cond_node.expressions
            and any(contains_string_literal(e) for e in cond_node.expressions)
        ):
            is_match = True
            cols = get_columns(cond_node.this)
            literals = [
                lit.this
                for e in cond_node.expressions
                for lit in e.find_all(exp.Literal)
                if (lit.is_string or allow_any_literal)
            ]

        if is_match:
            for col in cols:
                # 1. Try to get the pre-calculated FQN by memory ID
                exact_fqn = node_fqn_map.get(id(col))

                if not exact_fqn:
                    scope = scope_index.get(id(col))
                    if scope:
                        physical_info = trace_to_physical(col, scope)
                        if physical_info:
                            physical_table, physical_col_name = physical_info
                            base_key = physical_table.name.lower()
                            col_key = physical_col_name.lower()

                            if base_key in exact_schema_map:
                                table_map = exact_schema_map[base_key]
                                exact_table = table_map.get("__name__", physical_table.name)
                                exact_col = table_map.get(col_key, physical_col_name)
                                exact_fqn = db_schema.canonicalize_identifier((exact_table, exact_col))

                if not exact_fqn:
                    t_name = col.table
                    c_name = col.name
                    exact_fqn = db_schema.canonicalize_identifier((t_name, c_name))

                for lit_val in literals:
                    raw_comparisons.add((exact_fqn, op_str, lit_val))

    filtered_comparisons = []

    # Sort prior to scrubbing for deterministic Pydantic list outputs
    for col, op, val in sorted(list(raw_comparisons)):
        parts = col.split(".")

        if len(parts) > 1 and parts[0].lower().strip('`"') in virtual_tables:
            continue

        filtered_comparisons.append(Comparison(left=col, op=op, right=val))

    return ValueComparisons(comparisons=filtered_comparisons)


def extract_comparisons_from_sql(sql: str | exp.Expr, meta: models.DbInfo) -> ValueComparisons:
    """
    Standalone helper to parse a SQL string and extract its comparisons.
    """
    expr = sqlglot.parse_one(sql, dialect=opt.DIALECT) if isinstance(sql, str) else sql
    exact_schema_map = meta.get_schema_case_mapping()

    virtual_tables = set()
    if expr.args.get("with_"):
        for cte in expr.args["with_"].expressions:
            virtual_tables.add(cte.alias.lower())

    for select_node in expr.find_all(exp.Select):
        if isinstance(select_node.parent, exp.Subquery) and select_node.parent.alias:
            virtual_tables.add(select_node.parent.alias.lower())

    block_fqn_map = build_node_fqn_map(expr, exact_schema_map)
    block_scope_index = build_scope_index(expr)

    return extract_comparisons(
        expr,
        node_fqn_map=block_fqn_map,
        scope_index=block_scope_index,
        virtual_tables=virtual_tables,
        exact_schema_map=exact_schema_map,
    )


def get_depth(node: exp.Expr) -> int:
    """Helper to calculate AST depth for bottom-up traversal."""
    depth = 0
    curr = node
    while curr:
        depth += 1
        curr = curr.parent
    return depth


def filter_equivalence_classes(equivalence_classes: dict[str, str], relevant_cols: Collection[str]) -> dict[str, str]:
    relevant_roots = {equivalence_classes.get(col, col) for col in relevant_cols}
    return {col: root for col, root in equivalence_classes.items() if root in relevant_roots}


def extract_projection(
    node: exp.Expr,
    *,
    node_fqn_map: dict[int, str],
    scope_index: dict[int, Scope],
    exact_schema_map: models.SchemaCaseMapping,
    virtual_tables: set[str],
    eq_classes: dict[str, str],
) -> list[str]:
    projection = []

    select_node = node if isinstance(node, exp.Select) else node.find(exp.Select)
    if not select_node:
        return projection

    for select_expr in select_node.selects:
        inner_expr = select_expr.this if isinstance(select_expr, exp.Alias) else select_expr

        if isinstance(inner_expr, exp.Column):
            exact_fqn = node_fqn_map.get(id(inner_expr))

            if not exact_fqn:
                scope = scope_index.get(id(inner_expr))
                if scope:
                    physical_info = trace_to_physical(inner_expr, scope)

                    if physical_info:
                        physical_table, physical_col_name = physical_info
                        base_key = physical_table.name.lower()
                        col_key = physical_col_name.lower()

                        if base_key in exact_schema_map:
                            table_map = exact_schema_map[base_key]
                            exact_table = table_map.get("__name__", physical_table.name)
                            exact_col = table_map.get(col_key, physical_col_name)
                            exact_fqn = db_schema.canonicalize_identifier((exact_table, exact_col))

            if not exact_fqn:
                t_name = inner_expr.table

                # NEW: Catch derived columns from CTEs/Subqueries that couldn't be traced
                if t_name and t_name.lower().strip('`"') in virtual_tables:
                    projection.append("__expression__")
                    continue

                c_name = inner_expr.name
                exact_fqn = db_schema.canonicalize_identifier((t_name, c_name))

            root_fqn = eq_classes.get(exact_fqn, exact_fqn)
            projection.append(root_fqn)
        else:
            projection.append("__expression__")

    return projection


def build_scope_index(root: exp.Expr) -> dict[int, Scope]:
    root_scope = build_scope(root)
    if not root_scope:
        return {}

    out = {}

    for scope in root_scope.traverse():
        for node in scope.expression.walk():
            out[id(node)] = scope

    return out


def _merge_trivial_steps(steps: list[QueryComposition]) -> list[QueryComposition]:
    """Fold steps that add no new required columns/comparisons into their
    sole consumer. Pure function over already-built steps -- no re-parsing."""
    step_map = {s.name: s for s in steps}
    consumers: dict[str, set[str]] = defaultdict(set)
    for s in steps:
        for u in s.uses:
            consumers[u].add(s.name)

    def is_trivial(s: QueryComposition) -> bool:
        if s.type == "final":
            return False
        if s.get_new_required_columns(step_map).columns:  # noqa: SIM103
            return False
        # _allow_ new comparisons, but merge them
        # if s.get_new_required_comparisons(step_map).comparisons:  # noqa: SIM103
        #     return False

        return True

    merged_into: dict[str, str] = {}
    for s in steps:
        if not is_trivial(s):
            continue
        targets = consumers.get(s.name, set())
        if len(targets) != 1:
            continue
        merged_into[s.name] = next(iter(targets))

    if not merged_into:
        return steps

    def resolve(name: str) -> str:
        seen = set()
        while name in merged_into and name not in seen:
            seen.add(name)
            name = merged_into[name]
        return name

    groups: dict[str, set[str]] = defaultdict(set)
    for s in steps:
        groups[resolve(s.name)].add(s.name)

    merged_steps: list[QueryComposition] = []
    for s in steps:
        if s.name in merged_into:
            continue

        # Aggregate uses and comparisons from all merged members
        agg_uses = set()
        agg_comparisons: list[Comparison] = list(s.required_comparisons.comparisons)

        for member in groups[s.name]:
            if member == s.name:
                continue

            for u in step_map[member].uses:
                agg_uses.add(resolve(u))

            agg_comparisons.extend(step_map[member].get_new_required_comparisons(step_map).comparisons)

        agg_uses.discard(s.name)

        merged_steps.append(
            s.model_copy(
                update={"uses": sorted(agg_uses), "required_comparisons": ValueComparisons(comparisons=agg_comparisons)}
            )
        )
    return merged_steps


def build_query_plan(
    ex: models.ExampleEntry,
    meta: models.DbInfo,
    generate_thoughts: bool = False,
    merge_trivial_steps: bool = False,
) -> QueryPlan:
    assert ex.current_sql.sql is not None

    expr = sqlglot.parse_one(ex.current_sql.sql, dialect=opt.DIALECT)
    schema = meta.get_mapping_schema(opt.DIALECT)
    exact_schema_map = meta.get_schema_case_mapping()

    equivalence_classes = build_equivalence_classes([rel for tbl in meta.tables.values() for rel in tbl.relationships])

    blocks = []
    subquery_counter = itertools.count(1)

    def get_subquery_alias(node: exp.Expr) -> str:
        if isinstance(node.parent, exp.Subquery) and node.parent.alias:
            return node.parent.alias
        return f"inline_{next(subquery_counter)}"

    def extract_and_append_subqueries(parent_node: exp.Expr):
        sqs = list[dict[str, Any]]()
        for select_node in parent_node.find_all(exp.Select):
            if select_node is parent_node:
                continue
            sqs.append({"node": select_node, "depth": get_depth(select_node)})

        sqs.sort(key=lambda x: x["depth"], reverse=True)

        for sq in sqs:
            blocks.append(
                {
                    "type": "subquery",
                    "name": get_subquery_alias(sq["node"]),
                    "node": sq["node"],
                    "analysis_node": sq["node"],
                }
            )

    full_expr = expr.copy()

    analysis_expr = expr.copy()
    analysis_expr.set("with_", None)

    if expr.args.get("with_"):
        for cte in expr.args["with_"].expressions:
            extract_and_append_subqueries(cte.this)
            blocks.append(
                {
                    "type": "cte",
                    "name": cte.alias,
                    "node": cte.this,
                    "analysis_node": cte.this,
                }
            )

    extract_and_append_subqueries(analysis_expr)

    virtual_tables = {b["name"].lower() for b in blocks}

    blocks.append(
        {
            "type": "final",
            "name": "final",
            "node": full_expr,
            "analysis_node": analysis_expr,
        }
    )

    known_ctes = {}
    known_subqueries = {}
    steps: list[QueryComposition] = []

    for b in blocks:
        b_type = b["type"]
        b_name = b["name"]
        b_node = b["node"]
        b_analysis_node = b["analysis_node"]
        uses = set()

        for table in b_analysis_node.find_all(exp.Table):
            t_name = table.name.lower()
            if t_name in known_ctes:
                uses.add(known_ctes[t_name])

        for child_select in b_analysis_node.find_all(exp.Select):
            if child_select is b_analysis_node:
                continue
            if id(child_select) in known_subqueries:
                uses.add(known_subqueries[id(child_select)])

        if b_type == "cte":
            known_ctes[b_name.lower()] = b_name
        elif b_type == "subquery":
            known_subqueries[id(b_node)] = b_name

        block_fqn_map = build_node_fqn_map(b_node, exact_schema_map)
        block_scope_index = build_scope_index(b_node)

        projection = extract_projection(
            b_node,
            node_fqn_map=block_fqn_map,
            scope_index=block_scope_index,
            exact_schema_map=exact_schema_map,
            virtual_tables=virtual_tables,
            eq_classes=equivalence_classes,
        )
        required_cols = extract_columns(
            b_node,
            schema=schema,
            exact_schema_map=exact_schema_map,
            virtual_tables=virtual_tables,
        )
        # required_cols.equivalence_classes = filter_equivalence_classes(equivalence_classes, required_cols.columns)
        required_cols.equivalence_classes = equivalence_classes

        required_comparisons = extract_comparisons(
            b_node,
            node_fqn_map=block_fqn_map,
            virtual_tables=virtual_tables,
            scope_index=block_scope_index,
            exact_schema_map=exact_schema_map,
            only_string_literals=True,
        )

        steps.append(
            QueryComposition(
                name=b_name,
                type=b_type,
                uses=sorted(list(uses)),
                sql=b_node.sql(pretty=True, dialect=opt.DIALECT),
                projection=projection,
                # sql_expr=b_node,
                required_columns=required_cols,
                required_comparisons=required_comparisons,
            )
        )

    steps[-1].sql = ex.current_sql.sql

    if merge_trivial_steps:
        steps = _merge_trivial_steps(steps)

    # plan = QueryPlan(
    #     question_id=ex.question_id,
    #     question=ex.question,
    #     evidence=getattr(ex, "evidence", None),
    #     steps=steps,
    # )

    # 1. Identify "simple" subqueries (those adding no new required columns)
    # We map their names to their dependencies so we can forward them to their parents.
    # pruned_steps_map: dict[str, list[str]] = {}
    # for step in steps:
    #     if step.type == "subquery" and len(step.required_columns.columns) == 0:
    #         pruned_steps_map[step.name] = step.uses

    # # Helper function to recursively resolve transitive dependencies.
    # # (e.g., if a pruned step depends on another pruned step)
    # def resolve_dependencies(uses: list[str]) -> set[str]:
    #     resolved = set()
    #     for u in uses:
    #         if u in pruned_steps_map:
    #             # If the dependency is pruned, forward its underlying dependencies
    #             resolved.update(resolve_dependencies(pruned_steps_map[u]))
    #         else:
    #             # Otherwise, keep the actual dependency
    #             resolved.add(u)
    #     return resolved

    # # 2. Rebuild the final steps list without the trivial steps,
    # # and update the dependencies (uses) of the remaining steps.
    # final_steps: list[QueryComposition] = []
    # for step in steps:
    #     if step.name in pruned_steps_map:
    #         continue  # Skip adding this trivial step to the final plan

    #     # Update dependencies, bypassing any pruned steps
    #     new_uses = resolve_dependencies(step.uses)

    #     # Failsafe: prevent a step from referencing itself
    #     if step.name in new_uses:
    #         new_uses.remove(step.name)

    #     step.uses = sorted(list(new_uses))
    #     final_steps.append(step)

    # # Overwrite the original list with the pruned list
    # steps = final_steps

    # ---------------------------------------------------------

    plan = QueryPlan(
        question_id=ex.question_id,
        question=ex.question,
        evidence=getattr(ex, "evidence", None),
        steps=steps,  # Now contains the auto-merged steps
    )

    # steps[-1].sql = ex.current_sql.sql

    # if len(plan.steps) == 1:
    #     generate_thoughts = False

    if generate_thoughts:
        return generate_plan_thoughts(plan, meta)
        # print("generated thoughts applied to plan")
        # devtools.pprint(output)

    return plan


# ruff: disable[E501]
SYSTEM_PROMPT = """\
You are an expert SQL planner.

# Instructions
You will be provided with a database schema, a reference user question, and the individual SQL steps required to solve the question.
Your task is to analyze the structural flow of these SQL steps and decompose the overall question into three distinct outputs:

1.  **Initial Steps Plan as Prose**: A concise explanation of your overall strategy. Begin by explicitly stating your interpretation of the user's overall question. For multi-step plans, follow with a formatted, numbered list detailing the execution plan step-by-step. **CRITICAL: You must generate exactly ONE numbered item for EACH SQL step provided. Do not split a single SQL step into multiple logical steps. If there are 2 SQL steps, there must be exactly 2 numbered items.**
2.  **Steps Initial Thoughts**: A list of short, single-sentence reasoning thoughts for every individual step. Each thought should concisely describe the immediate next action for that step.
3.  **Steps as User Questions**: A list of plain-English sub-questions that correspond directly to what each specific SQL step is answering. Every question must be entirely self-sufficient.

# Single-Step vs. Multi-Step Format

When there is exactly **one SQL step**, the format is intentionally simpler:
- **Initial Steps Plan as Prose**: Write 1-2 sentences stating what the user wants and what needs to be done to answer it. **Do not write a numbered list** — the plan is just a brief framing of the overall intent.
- **Steps Initial Thoughts**: A single sentence framing the task as a schema and data exploration objective (e.g., "I need to find all relevant columns and relationships to answer this question.").
- **Steps as User Questions**: The original question, lightly rephrased if needed for clarity.

When there are **two or more SQL steps**, use the full numbered format for prose and thoughts as described above.

The goal of this distinction is consistency: both single-step and multi-step traces must open with a brief statement of user intent, followed by a step-level thought. Only multi-step traces include an enumerated breakdown.

# Strict Knowledge Boundary (NO REVERSE ENGINEERING)
Your planning prose and thoughts must simulate a **forward-thinking** process. You are planning the steps *before* executing queries or exploring the actual data.
You must **NEVER leak specific values, thresholds, or domain knowledge** that are only found inside the provided SQL queries (such as hardcoded numbers, specific string formats, or assumed business/medical definitions). Base your reasoning ONLY on the exact terminology provided in the Reference Question and, optionally, the schema table/column names.
* **BAD (Knowledge Leakage)**: "Identify patients with total cholesterol above 200 mg/dL (the threshold for high cholesterol)." *(This incorrectly leaks the > 200 filter found in the SQL).*
* **GOOD (Strictly Forward-Planning)**: "Identify patients who are recorded as having high total cholesterol." *(This relies purely on the user's phrasing).*
* **BAD (Data Type Leakage)**: "Convert the raw release date strings into a standardized numeric format to find the earliest." *(This incorrectly leaks the fact that dates are stored as strings needing conversion).*
* **GOOD (Strictly Forward-Planning)**: "Find the earliest release date."

# Semantic Focus (NO SQL JARGON)
When writing your "Initial Steps Plan as Prose" and "Steps Initial Thoughts", you must focus entirely on surface-level business semantics. **Do not** plan joins, group bys, order bys, or describe how the query will look. **Do not mention technical data manipulation, such as type casting, parsing strings, or standardizing formats.** Treat the data as if it is already perfectly clean and perfectly formatted for the user's question.
* **BAD (SQL Logic)**: "Join the customer table with the rental table, group by first and last name, then order by descending and limit to 1."
* **GOOD (Semantic Logic)**: "Count the total number of rentals for each customer, then find the specific customer with the highest number of rentals."

# Example Input (Multi-Step)

Database Engine: sqlite

Reference Question:
Provide the ingredients that are rationed in the recipe with the highest carbohydrate content.

Steps:
1. Step 'max_carb':
Create query:
```sql
SELECT MAX("Nutrition"."carbo") AS "max_carb" FROM "Nutrition" AS nutrition
```

2. Step 'recipes_with_max_carb' (uses previous step max_carb):
Create query:
```sql
SELECT "Nutrition"."recipe_id" AS recipe_id FROM "Nutrition" AS nutrition JOIN "max_carb" AS max_carb ON "max_carb"."max_carb" = "Nutrition"."carbo" GROUP BY "Nutrition"."recipe_id"
```

3. Step 'final' (uses previous step recipes_with_max_carb):
Create query:
```sql
SELECT "Ingredient"."name" AS name FROM "Quantity" AS quantity JOIN "Ingredient" AS ingredient ON "Ingredient"."ingredient_id" = "Quantity"."ingredient_id" LEFT JOIN "recipes_with_max_carb" AS recipes_with_max_carb ON "recipes_with_max_carb"."recipe_id" = "Quantity"."recipe_id" WHERE "Quantity"."max_qty" = "Quantity"."min_qty" AND NOT "recipes_with_max_carb"."recipe_id" IS NULL
```

# Example Expected Output (Multi-Step)

**Initial Steps Plan as Prose**:
The user wants to find the names of ingredients that are rationed specifically for the recipe that contains the highest amount of carbohydrates. On a high level, I need to:
1. Find the absolute highest carbohydrate value across all recipes.
2. Identify the specific recipe IDs that match this maximum carbohydrate value.
3. Look at the ingredients for those specific recipes and filter for the ones that are rationed.

**Steps Initial Thoughts**:
1. I need to calculate the maximum carbohydrate content from the Nutrition table.
2. Next, I need to join the maximum carbohydrate value back to the Nutrition table to isolate the specific recipes that have this maximum value.
3. Finally, I need to join these isolated recipes with the ingredients and quantities tables, filtering for ingredients where the maximum quantity equals the minimum quantity.

**Steps as User Questions**:
1. What is the highest carbohydrate content among all recipes?
2. Which recipes have the highest carbohydrate content?
3. What are the names of the ingredients that are rationed in the recipe with the highest carbohydrate content?

---

# Example Input (Single-Step)

Reference Question:
How many customers made more than 5 rentals?

Steps:
1. Step 'final': ...

# Example Expected Output (Single-Step)

**Initial Steps Plan as Prose**:
The user wants to count the number of customers who have made more than a certain number of rentals. I need to find all relevant schema elements and relationships to answer this question.

**Steps Initial Thoughts**:
1. I need to find all columns and relationships required to count customers by their rental activity.

**Steps as User Questions**:
1. How many customers made more than 5 rentals?
"""
# ruff: enable[E501]


USER_PROMPT = """\
Database Engine: {{ dialect }}

Database Schema:
{{ schema }}

Reference Question:
{{ question }}

Steps:
{% for step in steps %}
{{ loop.index }}. Step '{{ step.name }}'{% if step.uses %} (uses previous step {{ step.uses | join(", ") }}){% endif %}:
Create query:
```sql
{{ step.sql }}
```

{% endfor %}
"""

env = jinja2.Environment()

USER_PROMPT_TEMPLATE = env.from_string(USER_PROMPT)


def _fix_steps_prose(prose: str) -> str:
    # Find the beginning of the first enumerated item.
    if (enum_start_idx := prose.find(": 1.")) == -1:
        return prose

    prose = prose[:enum_start_idx] + ":\n1." + prose[enum_start_idx + 4 :]

    # Continue searching after "1."
    curr_idx = prose.find("\n1.", enum_start_idx) + len("\n1.")

    counter = itertools.count(start=2)

    while True:
        cnt = next(counter)

        # Find the next occurrence of "<whitespace><cnt>. "
        match = re.search(
            rf"(?<!\d)(?<=\s){cnt}\. ",
            prose[curr_idx:],
        )
        if match is None:
            break

        enum_start_idx = curr_idx + match.start()

        # If we've crossed a paragraph boundary, stop.
        if "\n\n" in prose[curr_idx:enum_start_idx]:
            break

        # Already on its own line.
        if enum_start_idx > 0 and prose[enum_start_idx - 1] == "\n":
            curr_idx = enum_start_idx + len(f"{cnt}. ")
            continue

        prose = prose[:enum_start_idx].rstrip() + "\n" + prose[enum_start_idx:]

        # Continue after the inserted item.
        curr_idx = enum_start_idx + 1 + len(f"{cnt}. ")

    return prose


class DecomposedStepThoughts(BaseModel):
    steps_initial_thoughts: list[str] = Field(
        description="Initial thoughts about each step. Length must match exactly the number of SQL steps provided."
    )
    initial_steps_plan_as_prose: str = Field(
        description=(
            "Paragraph of the overall plan followed by a numbered list. CRITICAL: The numbered list MUST have a 1-to-1 "
            "mapping with the input SQL steps. Do not add extra steps."
        )
    )
    steps_as_user_questions: list[str] = Field(
        description="User question for each step. Length must match exactly the number of SQL steps provided."
    )

    @property
    def fixed_prose(self) -> str:
        return _fix_steps_prose(self.initial_steps_plan_as_prose)


llm = ChatOpenAI(
    model="qwen/qwen3.5-122b-a10b",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),  # pyright: ignore[reportArgumentType]
    temperature=0.6,
    top_p=0.95,
    model_kwargs={},
    extra_body={
        # "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "top_k": 20,
        "provider": {"require_parameters": True},
        "reasoning": {"enabled": True},
    },
).with_structured_output(DecomposedStepThoughts, method="json_schema")


def generate_plan_thoughts(plan: QueryPlan, meta: models.DbInfo) -> QueryPlan:
    output = cast(
        DecomposedStepThoughts,
        llm.invoke(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": USER_PROMPT_TEMPLATE.render(
                        dialect=opt.DIALECT,
                        schema=db_schema.get_basic_schema_info(meta),
                        question=plan.question,
                        steps=plan.steps,
                    ),
                },
            ]
        ),
    )
    return plan.apply_generated_steps(output)


def decompose_one(
    ex: models.ExampleEntry,
    meta: models.DbInfo,
    base_plan: QueryPlan | None = None,
    force: bool = False,
    merge_trivial: bool = False,
    generate_thoughts: bool = True,
) -> QueryPlan:
    if force or base_plan is None:
        return build_query_plan(
            ex,
            meta,
            generate_thoughts=generate_thoughts,
            merge_trivial_steps=merge_trivial,
        )

    patch_revision = next(
        (revision for revision in reversed(ex.revisions) if revision.step_name == "manual_dataset_patch"),
        None,
    )

    # Completely untouched example: preserve the existing plan byte-for-byte
    # rather than rebuilding it with the current decomposition implementation.
    if patch_revision is None:
        return base_plan

    changed_fields = set((patch_revision.metadata or {}).get("changed_fields", []))

    # If SQL did not change, the structural decomposition remains valid.
    # Only synchronize the annotation-level fields.
    if "sql" not in changed_fields:
        steps = base_plan.steps

        # Single-step plans use the original question directly as their
        # step_as_user_question, so keep that synchronized as well.
        if "question" in changed_fields and len(steps) == 1:
            steps = [steps[0].model_copy(update={"step_as_user_question": ex.question})]

        return base_plan.model_copy(
            update={
                "question": ex.question,
                "evidence": ex.evidence,
                "steps": steps,
            }
        )

    # SQL was manually corrected: rebuild only this plan's deterministic
    # structural information from the corrected SQL.
    plan = build_query_plan(
        ex,
        meta,
        generate_thoughts=False,
        merge_trivial_steps=merge_trivial,
    )

    if base_plan.steps_plan_as_prose:
        old_shape = [(step.name, step.type) for step in base_plan.steps]
        new_shape = [(step.name, step.type) for step in plan.steps]

        if old_shape == new_shape:
            steps = [
                new_step.model_copy(
                    update={
                        "step_initial_thought": old_step.step_initial_thought,
                        "step_as_user_question": (
                            plan.question if len(plan.steps) == 1 else old_step.step_as_user_question
                        ),
                    }
                )
                for old_step, new_step in zip(
                    base_plan.steps,
                    plan.steps,
                    strict=True,
                )
            ]

            return plan.model_copy(
                update={
                    "steps": steps,
                    "steps_plan_as_prose": base_plan.steps_plan_as_prose,
                }
            )

        logger.info(
            "[%s] patched SQL changed decomposition %s -> %s; regenerating prose",
            ex.question_id,
            old_shape,
            new_shape,
        )

    if not generate_thoughts:
        return plan

    output = cast(
        DecomposedStepThoughts,
        llm.invoke(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": USER_PROMPT_TEMPLATE.render(
                        dialect=opt.DIALECT,
                        schema=db_schema.get_basic_schema_info(meta),
                        question=plan.question,
                        steps=plan.steps,
                    ),
                },
            ]
        ),
    )

    return plan.apply_generated_steps(output)


def decompose_all(
    examples: list[models.ExampleEntry],
    meta: models.DatabaseInfos,
    output_path: str | Path,
    force: bool = False,
    merge_trivial: bool = False,
    max_workers: int = 16,
) -> list[QueryPlan]:
    existing: list[QueryPlan] = []
    if Path(output_path).exists():
        with open(output_path, encoding="utf-8") as f:
            for line in f:
                existing.append(QueryPlan.model_validate_json(line))

    existing_by_id = {plan.question_id: plan for plan in existing}

    out: list[QueryPlan] = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []

        for ex in examples:
            existing_plan = existing_by_id.get(ex.question_id)
            meta_info = meta.databases[ex.db_id]
            futures.append(
                executor.submit(
                    decompose_one,
                    ex=ex,
                    meta=meta_info,
                    base_plan=existing_plan,
                    force=force,
                    merge_trivial=merge_trivial,
                )
            )

        for future in tqdm(as_completed(futures), total=len(futures), desc="Decomposing Examples"):
            try:
                out.append(future.result())
            except Exception as e:
                logger.exception(f"Error processing example: {e}")

    out = sorted(out, key=lambda p: int(p.question_id.split("/")[-1]))
    with open(output_path, "w", encoding="utf-8") as f:
        for plan in out:
            f.write(plan.model_dump_json() + "\n")

    return out


def main():
    import argparse

    parser = argparse.ArgumentParser()
    datasets.add_parser_dataset_arguments(parser)
    parser.add_argument("--output-path", "-o", type=Path, required=True)
    parser.add_argument("--merge-trivial", action="store_true")
    parser.add_argument("--force", "-f", action="store_true")

    args = parser.parse_args()

    dataset = cast(datasets.BirdDataset, args.dataset)
    db_meta = db_metadata.load_or_create_db_metadata(dataset.databases)
    examples = models.ExampleEntry.load_all(dataset.annotations_path)

    decompose_all(examples, db_meta, output_path=args.output_path, merge_trivial=args.merge_trivial, force=args.force)


if __name__ == "__main__":
    main()

# if __name__ == "__main__":
#     import random

#     import devtools

#     exs = [
#         ex
#         for line in paths.DEFAULT_MERGED_POLISHED_PATH.read_text(encoding="utf-8").splitlines()
#         if (ex := models.ExampleEntry.model_validate_json(line)).current_sql.sql is not None
#         if "WITH " in ex.current_sql.sql
#         if ex.current_sql.sql.count("SELECT") > 2
#         # if ex.question_id == "bird-train-merged/370"
#         # if ex.question_id == "bird-train-merged/7395"
#         # if ex.question_id == "bird-train-merged/1505"
#     ]

#     ex = random.choice(exs)

#     train_meta = db_metadata.load_or_create_db_metadata(datasets.BIRD_DB_TRAIN)
#     meta = train_meta.databases[ex.db_id]

#     plan = build_query_plan(ex, meta)
#     plan_with_merging = build_query_plan(ex, meta, merge_trivial_steps=True)
#     # devtools.pprint(plan)
#     devtools.pprint(plan.with_new_only())
#     devtools.pprint(plan_with_merging.with_new_only())

#     # prompt = USER_PROMPT_TEMPLATE.render(
#     #     dialect=opt.DIALECT,
#     #     schema=db_schema.get_basic_schema_info(meta),
#     #     question=plan.question,
#     #     steps=plan.steps,
#     # )

#     # output = cast(
#     #     DecomposedStepThoughts,
#     #     llm.invoke(
#     #         [
#     #             {"role": "system", "content": SYSTEM_PROMPT},
#     #             {"role": "user", "content": prompt},
#     #         ]
#     #     ),
#     # )
#     # devtools.pprint(output)

#     # plan = plan.apply_generated_steps(output)

#     # with open("test-dump-plan.json", "w", encoding="utf-8") as f:
#     #     f.write(plan.model_dump_json(indent=1))
