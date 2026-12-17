"""SQL column lineage and literal comparisons shared by planning and grading."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterator, Mapping
from typing import NamedTuple, Self

import sqlglot
from pydantic import BaseModel, Field
from sqlglot import exp
from sqlglot.dialects.sqlite import SQLite
from sqlglot.optimizer.qualify_columns import qualify_columns
from sqlglot.optimizer.qualify_tables import qualify_tables
from sqlglot.optimizer.scope import Scope, build_scope, traverse_scope

from sqlslm import models
from sqlslm.agent import db_schema

DIALECT = SQLite()


def get_used_columns(
    expression: exp.Expr, *, schema: sqlglot.MappingSchema, exact_schema_map: models.SchemaCaseMapping
) -> list[tuple[str, str]]:
    """Collect physical columns after qualifying names in place."""
    expression = qualify_tables(expression, dialect=DIALECT)
    expression = qualify_columns(expression, schema=schema, dialect=DIALECT, allow_partial_qualification=True)
    columns = set()
    for scope in traverse_scope(expression):
        # An alias shadows a physical table of the same name.
        sources = {}
        for alias, source in scope.sources.items():
            sources.setdefault(alias.lower(), source)
        for source in scope.sources.values():
            if isinstance(source, exp.Table):
                sources.setdefault(source.name.lower(), source)

        for column in scope.columns:
            source = sources.get(column.table.lower())
            if column.table and isinstance(source, exp.Table):
                table = exact_schema_map.get(source.name.lower(), {})
                columns.add((table.get("__name__", source.name), table.get(column.name.lower(), column.name)))
    return sorted(columns)


def _physical_name(column: exp.Column, scope: Scope, schema: models.SchemaCaseMapping) -> str | None:
    """Follow simple column aliases through subqueries, stopping at computed expressions."""
    if column.table:
        source = scope.sources.get(column.table)
        if source is None:
            source = next((src for alias, src in scope.sources.items() if alias.lower() == column.table.lower()), None)
    elif len(scope.sources) == 1:
        source = next(iter(scope.sources.values()))
    else:
        return None

    if isinstance(source, exp.Table):
        table = schema.get(source.name.lower())
        if table:
            return db_schema.canonicalize_identifier((table["__name__"], table.get(column.name.lower(), column.name)))
    elif isinstance(source, Scope) and isinstance(source.expression, exp.Selectable):
        for item in source.expression.selects:
            if item.alias_or_name and item.alias_or_name.lower() == column.name.lower():
                inner = item.unalias()
                return _physical_name(inner, source, schema) if isinstance(inner, exp.Column) else None
    return None


def column_lineage(node: exp.Expr, schema: models.SchemaCaseMapping) -> dict[int, str]:
    """Resolve column nodes before SQLGlot qualifies and rewrites the query in place."""
    root = build_scope(node)
    if not root:
        return {}
    names = {}
    for scope in root.traverse():
        for column in scope.columns:
            if column.name and (name := _physical_name(column, scope, schema)):
                names[id(column)] = name
    # SQLGlot may omit unqualified HAVING columns from scope.columns.
    for column in node.find_all(exp.Column):
        if id(column) not in names and (name := _physical_name(column, root, schema)):
            names[id(column)] = name
    return names


def build_equivalence_classes(meta: models.DbInfo) -> dict[str, str]:
    """Group corresponding foreign key columns, including each pair of a composite key."""
    parent: dict[str, str] = {}

    def find(col: str) -> str:
        if parent.setdefault(col, col) != col:
            parent[col] = find(parent[col])
        return parent[col]

    for table in meta.tables.values():
        for rel in table.relationships:
            for left, right in zip(rel.from_cols, rel.to_cols, strict=True):
                source = find(db_schema.canonicalize_identifier(left))
                target = find(db_schema.canonicalize_identifier(right))
                parent[source] = target
    return {name: find(name) for name in parent}


class UsedColumns(BaseModel):
    columns: list[str]
    equivalence_classes: dict[str, str] = Field(default_factory=dict, repr=False)

    def compare(self, predicted: Collection[str]) -> tuple[list[str], list[str]]:
        """Match exact names first, then use each equivalent join key at most once."""

        def root(col: str) -> str:
            return self.equivalence_classes.get(col, col)

        available = Counter(predicted)
        unmatched = []
        for col in self.columns:
            if available[col]:
                available[col] -= 1
            else:
                unmatched.append(col)

        remaining = Counter(root(col) for col in available.elements())
        missing = []
        for col in unmatched:
            key = root(col)
            if remaining[key]:
                remaining[key] -= 1
            else:
                missing.append(col)

        # Extra join keys in a required equivalence class incur no penalty.
        required = {root(col) for col in self.columns}
        return missing, [col for col in predicted if root(col) not in required]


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


def extract_columns(
    node: exp.Expr,
    *,
    schema: sqlglot.MappingSchema,
    exact_schema_map: models.SchemaCaseMapping,
    virtual_tables: set[str],
) -> UsedColumns:
    used_columns = get_used_columns(
        node,
        schema=schema,
        exact_schema_map=exact_schema_map,
    )

    columns = {
        db_schema.canonicalize_identifier((table, column))
        for table, column in used_columns
        if table.lower() not in virtual_tables
    }
    return UsedColumns(columns=sorted(columns))


_OPERATORS = {
    exp.EQ: "=",
    exp.NEQ: "<>",
    exp.Like: "LIKE",
    exp.ILike: "ILIKE",
    exp.LT: "<",
    exp.GT: ">",
    exp.LTE: "<=",
    exp.GTE: ">=",
}
_REVERSE = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}


def _literal_comparisons(node: exp.Expr) -> Iterator[tuple[exp.Column, str, str]]:
    for condition in node.find_all(*_OPERATORS, exp.In):
        if isinstance(condition, exp.In):
            columns = condition.this.find_all(exp.Column)
            values = condition.expressions
            op = "IN"
        else:
            left = list(condition.left.find_all(exp.Column))
            right = list(condition.right.find_all(exp.Column))
            if bool(left) == bool(right):
                continue  # Ignore joins and comparisons between constants.
            columns = left or right
            values = [condition.right if left else condition.left]
            op = _OPERATORS[type(condition)]
            if right:
                op = _REVERSE.get(op, op)
        literals = [lit.this for value in values for lit in value.find_all(exp.Literal) if lit.is_string]
        for column in columns:
            for literal in literals:
                yield column, op, literal


def extract_comparisons(node: exp.Expr, names: dict[int, str], virtual_tables: set[str]) -> ValueComparisons:
    comparisons = set()
    for column, op, literal in _literal_comparisons(node):
        name = names.get(id(column)) or db_schema.canonicalize_identifier((column.table, column.name))
        table, dot, _ = name.partition(".")
        if dot and table.lower().strip('`"') in virtual_tables:
            continue
        comparisons.add(Comparison(name, op, literal))
    return ValueComparisons(comparisons=sorted(comparisons))


def analyze_query(sql: str, meta: models.DbInfo) -> tuple[ValueComparisons, list[str | None]]:
    """Identify values tested in predicates and the physical columns returned by a teacher query."""
    expr = sqlglot.parse_one(sql, dialect=DIALECT)
    virtual = {cte.alias.lower() for cte in expr.args["with_"].expressions} if expr.args.get("with_") else set()
    virtual.update(
        node.parent.alias.lower()
        for node in expr.find_all(exp.Select)
        if isinstance(node.parent, exp.Subquery) and node.parent.alias
    )
    names = column_lineage(expr, meta.get_schema_case_mapping())
    comparisons = extract_comparisons(expr, names, virtual)
    roots = build_equivalence_classes(meta)
    select = expr if isinstance(expr, exp.Select) else expr.find(exp.Select)
    projection = []
    if select is None:
        return comparisons, []
    for item in select.selects:
        column = item.unalias()
        name = None
        if isinstance(column, exp.Column):
            name = names.get(id(column))
            if not name and column.table.lower().strip('`"') not in virtual:
                name = db_schema.canonicalize_identifier((column.table, column.name))
        projection.append(roots.get(name, name) if name else None)
    return comparisons, projection
