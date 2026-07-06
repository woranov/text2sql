from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, cast

import sqlglot
from langchain.messages import HumanMessage, ToolMessage
from sqlglot import exp

from sqlslm import models, optimize_sql

from .decomposition import (
    UsedColumns,
    ValueComparisons,
    build_equivalence_classes,
    build_node_fqn_map,
    build_scope_index,
    extract_comparisons_from_sql,
    extract_projection,
)
from .schemas import SqlScore, SqlTrace, StepResult, TrajectoryScore, TrajectoryScoreData

logger = logging.getLogger(__name__)


class TrajectoryGrader:
    def __init__(
        self,
        base_score: float = 100.0,
        missing_col_penalty: float = 10.0,
        extra_col_penalty: float = 5.0,
        missing_comparison_penalty: float = 15.0,
        unexplored_col_penalty: float = 20.0,
        error_penalty: float = 5.0,
        allowed_extra_searches: int = 3,
        allowed_extra_sql_runs: int = 3,
        search_thrash_penalty: float = 2.0,
        sql_thrash_penalty: float = 3.0,
    ):
        self.base_score = base_score
        self.missing_col_penalty = missing_col_penalty
        self.extra_col_penalty = extra_col_penalty
        self.missing_comparison_penalty = missing_comparison_penalty
        self.unexplored_col_penalty = unexplored_col_penalty
        self.error_penalty = error_penalty
        self.allowed_extra_searches = allowed_extra_searches
        self.allowed_extra_sql_runs = allowed_extra_sql_runs
        self.search_thrash_penalty = search_thrash_penalty
        self.sql_thrash_penalty = sql_thrash_penalty

    def grade_step(
        self,
        step_result: StepResult,
        required_columns: UsedColumns,
        required_comparisons: ValueComparisons,
        db_meta: models.DbInfo,
        enable_schema_tools: bool,
        enable_run_sql: bool,
    ) -> TrajectoryScore:
        trace = step_result.linking_trace
        data = TrajectoryScoreData(
            required_columns=required_columns,
            required_comparisons=required_comparisons,
            extra_columns=[],
            missing_columns=[],
            seen_values={},
            missing_comparisons=ValueComparisons(comparisons=[]),
        )
        feedback = []

        # 1. Alignment (Columns & Comparisons)
        alignment_score = self.base_score

        # 1a. Column Alignment
        missing, extra = required_columns.compare(trace.saved_columns)
        if missing:
            data.missing_columns = missing
            deduction = min(len(missing) * self.missing_col_penalty, 30.0)
            alignment_score -= deduction
            feedback.append(f"Missing {len(missing)} planned columns: {', '.join(missing)} (-{deduction}).")

        if extra:
            data.extra_columns = extra
            deduction = min(len(extra) * self.extra_col_penalty, 20.0)
            alignment_score -= deduction
            feedback.append(f"Saved {len(extra)} extra columns: {', '.join(extra)} (-{deduction}).")

        if enable_run_sql and required_comparisons.comparisons:
            observed_values_by_cols = defaultdict[str, set[str]](set[str])
            for q in trace.queries_executed:
                try:
                    if q["error"]:
                        continue

                    sql_str = q["sql"]
                    comps = extract_comparisons_from_sql(sql_str, db_meta)
                    for c in comps.comparisons:
                        observed_values_by_cols[c.left].add(c.right)

                    expr = sqlglot.parse_one(sql_str, dialect=optimize_sql.DIALECT)
                    exact_schema_map = db_meta.get_schema_case_mapping()
                    equivalence_classes = build_equivalence_classes(
                        [rel for tbl in db_meta.tables.values() for rel in tbl.relationships]
                    )

                    virtual_tables = set()
                    if expr.args.get("with_"):
                        for cte in expr.args["with_"].expressions:
                            virtual_tables.add(cte.alias.lower())

                    for select_node in expr.find_all(exp.Select):
                        if isinstance(select_node.parent, exp.Subquery) and select_node.parent.alias:
                            virtual_tables.add(select_node.parent.alias.lower())

                    block_fqn_map = build_node_fqn_map(expr, exact_schema_map)
                    block_scope_index = build_scope_index(expr)
                    proj = extract_projection(
                        expr,
                        node_fqn_map=block_fqn_map,
                        scope_index=block_scope_index,
                        exact_schema_map=exact_schema_map,
                        virtual_tables=virtual_tables,
                        eq_classes=equivalence_classes,
                    )
                    for row in q.get("results") or []:
                        for col, val in zip(proj, row):
                            if col == "__expression__":
                                continue

                            observed_values_by_cols[col].add(str(val))

                except Exception:
                    continue

            missing_comps_count = 0
            missing_comps = required_comparisons.compare(observed_values_by_cols)
            data.missing_comparisons = ValueComparisons(comparisons=missing_comps)
            data.seen_values = observed_values_by_cols
            # data.extra_comparisons = ValueComparisons(comparisons=extra_comps)
            for req_c in missing_comps:
                missing_comps_count += 1
                feedback_str = (
                    f"Missing value comparison for: {req_c.left} {req_c.op} {req_c.right} "
                    f"(-{self.missing_comparison_penalty})."
                )
                feedback.append(feedback_str)

            if missing_comps_count > 0:
                deduction = min(missing_comps_count * self.missing_comparison_penalty, 30.0)
                alignment_score -= deduction

        # 2. Epistemic Soundness
        soundness_score = self.base_score
        saved_cols_set = set(trace.saved_columns)

        if enable_schema_tools:
            seen_col_names = {col for col, _ in trace.seen_columns}
            unexplored = saved_cols_set - seen_col_names

            truly_unexplored = unexplored - trace.used_in_sql_columns
            implicitly_verified = unexplored & trace.used_in_sql_columns

            if truly_unexplored:
                deduction = len(truly_unexplored) * self.unexplored_col_penalty
                soundness_score -= deduction

                feedback_str = (
                    f"CRITICAL: Saved {len(truly_unexplored)} columns without exploring "
                    f"or testing them: {', '.join(truly_unexplored)} (-{deduction})."
                )
                feedback.append(feedback_str)

            if implicitly_verified:
                feedback_str = (
                    f"Note: {len(implicitly_verified)} columns were saved without explicit schema search, "
                    f"but were successfully verified via SQL execution (Penalty waived)."
                )
                feedback.append(feedback_str)
        else:
            feedback.append("Note: Full schema provided in context; exploration soundness check bypassed.")

        # 3. Efficiency
        efficiency_score = self.base_score
        required_baseline = len(required_columns.columns)

        if enable_schema_tools:
            search_count = trace.column_exploration_count
            search_threshold = required_baseline + self.allowed_extra_searches

            if search_count > search_threshold:
                excess_searches = search_count - search_threshold
                deduction = min(excess_searches * self.search_thrash_penalty, 25.0)
                efficiency_score -= deduction

                feedback_str = (
                    f"Inefficient schema exploration: {search_count} tool calls for "
                    f"{required_baseline} required columns (-{deduction})."
                )
                feedback.append(feedback_str)

        if enable_run_sql:
            sql_count = len(trace.queries_executed)
            sql_threshold = required_baseline + self.allowed_extra_sql_runs

            if sql_count > sql_threshold:
                excess_sql = sql_count - sql_threshold
                deduction = min(excess_sql * self.sql_thrash_penalty, 25.0)
                efficiency_score -= deduction

                feedback_str = (
                    f"Inefficient query testing: {sql_count} SQL executions for "
                    f"{required_baseline} required columns (-{deduction})."
                )
                feedback.append(feedback_str)

        # 4. Resilience & Errors
        resilience_score = self.base_score
        error_count = self._count_tool_errors(trace.messages)

        if error_count > 0:
            deduction = error_count * self.error_penalty
            resilience_score -= deduction
            feedback.append(f"Agent triggered {error_count} tool errors (-{deduction}).")

        if not trace.finished:
            feedback.append("Agent failed to emit a finished state (-50).")
            alignment_score -= 50

        # Final Weighted Average
        total = (
            (alignment_score * 0.30) + (soundness_score * 0.50) + (efficiency_score * 0.10) + (resilience_score * 0.10)
        )

        return TrajectoryScore(
            total_score=max(0.0, total),
            alignment_score=max(0.0, alignment_score),
            soundness_score=max(0.0, soundness_score),
            efficiency_score=max(0.0, efficiency_score),
            resilience_score=max(0.0, resilience_score),
            feedback=feedback,
            data=data,
        )

    def _count_tool_errors(self, messages: list[Any]) -> int:
        errors = 0
        for msg in messages:
            if (
                isinstance(msg, ToolMessage)
                and getattr(msg, "status", None) == "error"
                or isinstance(msg, HumanMessage)
                and isinstance(msg.content, str)
                and "Error:" in msg.content
            ):
                errors += 1
        return errors


class SqlGrader:
    def __init__(self, strict_weight: float = 40.0, lenient_weight: float = 40.0, success_weight: float = 20.0):
        self.strict_weight = strict_weight
        self.lenient_weight = lenient_weight
        self.success_weight = success_weight

    def grade_sql(self, trace: SqlTrace, ground_truth: models.QueryResultSuccess) -> SqlScore:
        score = 0.0
        feedback = []

        # 1. Execution Success
        success = trace.final_sql_result.success
        if success:
            score += self.success_weight
        else:
            err = trace.final_sql_result.err_msg
            feedback.append(f"SQL Execution Failed: {err}")
            return SqlScore(
                total_score=score,
                execution_success=False,
                strict_equivalence=False,
                lenient_equivalence=False,
                feedback=feedback,
            )

        # 2. Strict vs Lenient Comparison
        # Cast to Success since we checked trace.final_sql_result.success
        res = cast(models.QueryResultSuccess, trace.final_sql_result)

        strict = res.output_hash == ground_truth.output_hash
        if strict:
            score += self.strict_weight

        lenient = res.output_hash_ex == ground_truth.output_hash_ex
        if lenient:
            score += self.lenient_weight
        else:
            feedback.append("Result is not functionally equivalent even with order/duplicates ignored.")

        return SqlScore(
            total_score=score,
            execution_success=True,
            strict_equivalence=strict,
            lenient_equivalence=lenient,
            feedback=feedback,
        )
