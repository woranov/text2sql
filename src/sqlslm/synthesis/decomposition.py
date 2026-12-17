# decomposing example entries based on SQL syntax, generating stepwise reasoning cues, subqueries, and overall plan.
# mostly implemented manually, robustness and SQL parsing/AST specifics by Gemini 3.1 Pro and Codex.

from __future__ import annotations

import itertools
import json
import os
import re
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from typing import Literal, Self, cast

import jinja2
import sqlglot
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from sqlglot import exp
from tqdm.auto import tqdm

from sqlslm import models
from sqlslm.agent import db_schema
from sqlslm.bird import databases, datasets, db_metadata
from sqlslm.config import config

from .sql_analysis import (
    DIALECT,
    UsedColumns,
    ValueComparisons,
    build_equivalence_classes,
    column_lineage,
    extract_columns,
    extract_comparisons,
)


class QueryComposition(BaseModel):
    name: str
    type: Literal["final", "cte", "subquery"]
    uses: list[str] = Field(default_factory=list)
    sql: str
    step_initial_thought: str | None = None
    required_columns: UsedColumns
    required_comparisons: ValueComparisons

    @property
    def fixed_step_initial_thought(self) -> str | None:
        if self.step_initial_thought is None:
            return None

        return re.sub(r"^\d+\.\s+", "", self.step_initial_thought.strip())

    def _dependencies(self, step_map: dict[str, QueryComposition]) -> Iterator[QueryComposition]:
        pending = list(self.uses)
        seen = set()
        while pending:
            name = pending.pop()
            if name not in seen:
                seen.add(name)
                parent = step_map[name]
                yield parent
                pending.extend(parent.uses)

    def adds_columns(self, step_map: dict[str, QueryComposition]) -> bool:
        seen = {col for step in self._dependencies(step_map) for col in step.required_columns.columns}
        return any(col not in seen for col in self.required_columns.columns)

    def get_new_required_comparisons(self, step_map: dict[str, QueryComposition]) -> ValueComparisons:
        seen = {comp for step in self._dependencies(step_map) for comp in step.required_comparisons.comparisons}
        return self.required_comparisons.new_relative_to(seen)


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
            step.model_copy(update={"step_initial_thought": thought})
            for step, thought in zip(self.steps, generated_thoughts.steps_initial_thoughts, strict=True)
        ]
        return self.model_copy(
            update={"steps": steps, "steps_plan_as_prose": generated_thoughts.initial_steps_plan_as_prose}
        )

    def get_composition_map(self) -> dict[str, QueryComposition]:
        return {step.name: step for step in self.steps}


def _merge_trivial_steps(steps: list[QueryComposition]) -> list[QueryComposition]:
    """Fold steps adding no new columns into their sole consumer, keeping comparisons."""
    step_map = {s.name: s for s in steps}
    consumers: dict[str, set[str]] = defaultdict(set)
    for step in steps:
        for dependency in step.uses:
            consumers[dependency].add(step.name)

    merged_into = {}
    for step in steps:
        targets = consumers[step.name]
        if step.type != "final" and len(targets) == 1 and not step.adds_columns(step_map):
            merged_into[step.name] = next(iter(targets))
    if not merged_into:
        return steps

    def resolve(name: str) -> str:
        seen = set()
        while name in merged_into and name not in seen:
            seen.add(name)
            name = merged_into[name]
        return name

    folded: dict[str, list[QueryComposition]] = defaultdict(list)
    for step in steps:
        if step.name in merged_into:
            folded[resolve(step.name)].append(step)

    result = []
    for step in steps:
        if step.name in merged_into:
            continue
        uses = {resolve(dep) for dep in step.uses}
        comparisons = list(step.required_comparisons.comparisons)
        for member in folded[step.name]:
            uses.update(resolve(dep) for dep in member.uses)
            comparisons.extend(member.get_new_required_comparisons(step_map).comparisons)
        uses.discard(step.name)
        result.append(
            step.model_copy(
                update={
                    "uses": sorted(uses),
                    "required_comparisons": ValueComparisons(comparisons=comparisons),
                }
            )
        )
    return result


def _query_blocks(expr: exp.Expr) -> Iterator[tuple[Literal["cte", "subquery", "final"], str, exp.Expr]]:
    """Visit nested SELECTs before their consumers, preserving SQL order at equal depth."""
    counter = itertools.count(1)

    def nested(node: exp.Expr) -> Iterator[tuple[Literal["subquery"], str, exp.Expr]]:
        children = (child for child in node.find_all(exp.Select) if child is not node)
        for child in sorted(children, key=lambda child: child.depth, reverse=True):
            alias = child.parent.alias if isinstance(child.parent, exp.Subquery) else ""
            yield "subquery", alias or f"inline_{next(counter)}", child

    if with_clause := expr.args.get("with_"):
        for cte in with_clause.expressions:
            yield from nested(cte.this)
            yield "cte", cte.alias, cte.this

    body = expr.copy()
    body.set("with_", None)
    yield from nested(body)
    yield "final", "final", body


def build_query_plan(
    ex: models.TrainingExample,
    meta: models.DbInfo,
) -> QueryPlan:
    expr = sqlglot.parse_one(ex.sql, dialect=DIALECT)
    schema = meta.get_mapping_schema(DIALECT)
    exact_schema_map = meta.get_schema_case_mapping()

    equivalence_classes = build_equivalence_classes(meta)

    # Qualification mutates each block. Keep the full final query separate from its dependency scan.
    full_query = expr.copy()
    blocks = list(_query_blocks(expr))
    virtual_tables = {name.lower() for kind, name, _ in blocks if kind != "final"}
    ctes: dict[str, str] = {}
    subqueries: dict[int, str] = {}
    steps = []
    for kind, name, body in blocks:
        uses = {ctes[t.name.lower()] for t in body.find_all(exp.Table) if t.name.lower() in ctes}
        uses.update(subqueries[id(child)] for child in body.find_all(exp.Select) if id(child) in subqueries)
        if kind == "cte":
            ctes[name.lower()] = name
        elif kind == "subquery":
            subqueries[id(body)] = name

        node = full_query if kind == "final" else body
        names = column_lineage(node, exact_schema_map)
        required_cols = extract_columns(
            node,
            schema=schema,
            exact_schema_map=exact_schema_map,
            virtual_tables=virtual_tables,
        )
        required_cols.equivalence_classes = equivalence_classes

        required_comparisons = extract_comparisons(node, names, virtual_tables)
        steps.append(
            QueryComposition(
                name=name,
                type=kind,
                uses=sorted(uses),
                sql=ex.sql if kind == "final" else node.sql(pretty=True, dialect=DIALECT),
                required_columns=required_cols,
                required_comparisons=required_comparisons,
            )
        )

    return QueryPlan(
        question_id=ex.question_id, question=ex.question, evidence=ex.evidence, steps=_merge_trivial_steps(steps)
    )


_templates = jinja2.Environment(
    loader=jinja2.FileSystemLoader(Path(__file__).with_name("templates")), undefined=jinja2.StrictUndefined
)


def _fix_steps_prose(prose: str) -> str:
    """Move a run of inline numbered objectives onto separate lines."""
    prefix, marker, rest = prose.partition(": 1.")
    if not marker:
        return prose

    lines = [prefix + ":", "1."]
    for number in itertools.count(2):
        match = re.search(rf"(?<=\s){number}\. ", rest)
        if not match or "\n\n" in rest[: match.start()]:
            break
        before = rest[: match.start()]
        lines[-1] += before[:-1] if before.endswith("\n") else before.rstrip()
        lines.append(match.group())
        rest = rest[match.end() :]
    return "\n".join(lines) + rest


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


@cache
def _planner():
    return ChatOpenAI(
        model="qwen/qwen3.5-122b-a10b",
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
        temperature=0.6,
        top_p=0.95,
        extra_body={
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
        _planner().invoke(
            [
                {"role": "system", "content": _templates.get_template("decomposition_system.jinja").render()},
                {
                    "role": "user",
                    "content": _templates.get_template("decomposition_user.jinja").render(
                        dialect=DIALECT,
                        schema=db_schema.get_basic_schema_info(meta),
                        question=plan.question,
                        steps=plan.steps,
                    ),
                },
            ]
        ),
    )
    return plan.apply_generated_steps(output)


def load_plans(path: Path, examples: list[models.TrainingExample]) -> dict[str, QueryPlan]:
    """Read the saved decomposition steps using the patched question text."""
    by_id = {ex.question_id: ex for ex in examples}
    plans = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            example = by_id[data["question_id"]]
            plan = QueryPlan(**data, question=example.question, evidence=example.evidence)
            if plan.steps[-1].sql != example.sql:
                raise ValueError(
                    f"Plan SQL differs from the reference for {example.question_id}. Regenerate with --force."
                )
            plans[example.question_id] = plan
    return plans


def decompose_all(
    examples: list[models.TrainingExample],
    meta: models.DatabaseInfos,
    output_path: Path,
    *,
    force: bool = False,
    max_workers: int = 16,
) -> None:
    """Reuse saved plans and generate only missing ones unless explicitly rebuilding."""
    existing = load_plans(output_path, examples) if output_path.exists() and not force else {}
    if list(existing) == [ex.question_id for ex in examples]:
        return

    def plan_for(example: models.TrainingExample) -> QueryPlan:
        if example.question_id in existing:
            return existing[example.question_id]
        db_info = meta.databases[example.db_id]
        return generate_plan_thoughts(build_query_plan(example, db_info), db_info)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".jsonl.tmp")
    with ThreadPoolExecutor(max_workers=max_workers) as executor, tmp.open("w", encoding="utf-8") as f:
        for plan in tqdm(executor.map(plan_for, examples), total=len(examples), desc="Decomposing examples"):
            f.write(plan.model_dump_json(exclude={"question", "evidence"}) + "\n")
    tmp.replace(output_path)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Decompose ReViSQL training queries into synthesis plans.")
    parser.add_argument("--output-path", "-o", type=Path, default=config.DATA_ROOT / "synthesis/plans.jsonl")
    parser.add_argument("--force", "-f", action="store_true", help="Regenerate existing plans.")
    args = parser.parse_args()
    examples = datasets.load_training_examples()
    db_meta = db_metadata.load_or_create_db_metadata(databases.TRAIN)
    decompose_all(examples, db_meta, args.output_path, force=args.force)


if __name__ == "__main__":
    main()
