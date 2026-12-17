# Schema linking grading, score weighting and thresholds implemented manually.
# SQL parsing and extensions with Codex.


from __future__ import annotations

import logging
from collections import defaultdict

import sqlglot
from langchain.messages import ToolMessage

from sqlslm import models
from sqlslm.agent.conditions import Condition
from sqlslm.agent.db_schema import canonicalize_identifier

from .schemas import SqlScore, SqlTrace, StepResult, TrajectoryScore, TrajectoryScoreData
from .sql_analysis import DIALECT, UsedColumns, ValueComparisons, analyze_query, get_used_columns
from .transcript import RETRY

logger = logging.getLogger(__name__)


def grade_step(
    step_result: StepResult,
    required_columns: UsedColumns,
    required_comparisons: ValueComparisons,
    db_meta: models.DbInfo,
    condition: Condition,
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
    queries = trace.queries_executed
    feedback = []

    # 1. Alignment (Columns & Comparisons)
    alignment_score = 100.0

    # 1a. Column Alignment
    missing, extra = required_columns.compare(trace.saved_columns)
    if missing:
        data.missing_columns = missing
        deduction = min(len(missing) * 10.0, 30.0)
        alignment_score -= deduction
        feedback.append(f"Missing {len(missing)} planned columns: {', '.join(missing)} (-{deduction}).")

    if extra:
        data.extra_columns = extra
        deduction = min(len(extra) * 5.0, 20.0)
        alignment_score -= deduction
        feedback.append(f"Saved {len(extra)} extra columns: {', '.join(extra)} (-{deduction}).")

    if condition.run_sql and required_comparisons.comparisons:
        observed_values_by_cols = defaultdict[str, set[str]](set[str])
        for q in queries:
            try:
                if q["error"]:
                    continue

                comps, proj = analyze_query(q["sql"], db_meta)
                for c in comps.comparisons:
                    observed_values_by_cols[c.left].add(c.right)
                for row in q.get("results") or []:
                    for col, val in zip(proj, row):
                        if col is None:
                            continue

                        observed_values_by_cols[col].add(str(val))

            except Exception:
                continue

        missing_comps = required_comparisons.compare(observed_values_by_cols)
        data.missing_comparisons = ValueComparisons(comparisons=missing_comps)
        data.seen_values = observed_values_by_cols
        for req_c in missing_comps:
            feedback_str = f"Missing value comparison for: {req_c.left} {req_c.op} {req_c.right} (-15.0)."
            feedback.append(feedback_str)

        if missing_comps:
            deduction = min(len(missing_comps) * 15.0, 30.0)
            alignment_score -= deduction

    # 2. Epistemic Soundness
    soundness_score = 100.0
    saved_cols_set = set(trace.saved_columns)

    if condition.schema_tools:
        seen_col_names = {col for col, _ in trace.seen_columns}
        unexplored = saved_cols_set - seen_col_names

        tested = set()
        for query in queries:
            if not unexplored or query["error"]:
                continue
            try:
                columns = get_used_columns(
                    sqlglot.parse_one(query["sql"], dialect=DIALECT),
                    schema=db_meta.get_mapping_schema(DIALECT),
                    exact_schema_map=db_meta.get_schema_case_mapping(),
                )
                tested.update(canonicalize_identifier(col) for col in columns)
            except sqlglot.errors.SqlglotError as exc:
                logger.warning("Could not resolve the columns used in a query: %s", exc)
        truly_unexplored = unexplored - tested
        implicitly_verified = unexplored & tested

        if truly_unexplored:
            deduction = len(truly_unexplored) * 20.0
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
    efficiency_score = 100.0
    required_baseline = len(required_columns.columns)

    if condition.schema_tools:
        search_count = sum(
            isinstance(m, ToolMessage) and m.name in {"search", "get_column_info"} for m in trace.raw_messages
        )
        search_threshold = required_baseline + 3

        if search_count > search_threshold:
            excess_searches = search_count - search_threshold
            deduction = min(excess_searches * 2.0, 25.0)
            efficiency_score -= deduction

            feedback_str = (
                f"Inefficient schema exploration: {search_count} tool calls for "
                f"{required_baseline} required columns (-{deduction})."
            )
            feedback.append(feedback_str)

    if condition.run_sql:
        sql_count = len(queries)
        sql_threshold = required_baseline + 3

        if sql_count > sql_threshold:
            excess_sql = sql_count - sql_threshold
            deduction = min(excess_sql * 3.0, 25.0)
            efficiency_score -= deduction

            feedback_str = (
                f"Inefficient query testing: {sql_count} SQL executions for "
                f"{required_baseline} required columns (-{deduction})."
            )
            feedback.append(feedback_str)

    # 4. Resilience & Errors
    resilience_score = 100.0
    error_count = sum(
        (isinstance(m, ToolMessage) and m.status == "error") or m.name == RETRY for m in trace.raw_messages
    )

    if error_count > 0:
        deduction = error_count * 5.0
        resilience_score -= deduction
        feedback.append(f"Agent triggered {error_count} tool errors (-{deduction}).")

    # Final Weighted Average
    total = (alignment_score * 0.30) + (soundness_score * 0.50) + (efficiency_score * 0.10) + (resilience_score * 0.10)

    return TrajectoryScore(
        total_score=max(0.0, total),
        alignment_score=max(0.0, alignment_score),
        soundness_score=max(0.0, soundness_score),
        efficiency_score=max(0.0, efficiency_score),
        resilience_score=max(0.0, resilience_score),
        feedback=feedback,
        data=data,
    )


def grade_sql(trace: SqlTrace, ground_truth: models.QueryResultSuccess) -> SqlScore:
    result = trace.final_sql_result
    if not result.success:
        return SqlScore(
            total_score=0.0,
            execution_success=False,
            strict_equivalence=False,
            lenient_equivalence=False,
            feedback=[f"SQL Execution Failed: {result.err_msg}"],
        )

    strict = result.output_hash == ground_truth.output_hash
    lenient = result.output_hash_ex == ground_truth.output_hash_ex
    return SqlScore(
        total_score=20.0 + 40.0 * strict + 40.0 * lenient,
        execution_success=True,
        strict_equivalence=strict,
        lenient_equivalence=lenient,
        feedback=[] if lenient else ["Result is not functionally equivalent even with order/duplicates ignored."],
    )
