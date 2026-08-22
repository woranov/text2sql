from __future__ import annotations

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from sqlslm.methods.synthesize.decomposition import QueryPlan

type SemanticRuleSet = Literal[
    "compound_scope",
    "discovered_value",
    "defined_metric",
    "entity_identity",
    "evidence_predicate",
    "grain_metric",
    "join_value",
    "negative_existence",
    "output_ranking",
    "query_scope",
]


# These assignments are keyed directly by the canonical question IDs in
# ``data/refined/bird-train-merged-polished.train.jsonl``.  They are generic
# reasoning checks, not expected-answer feedback: a rule says *how* to reason
# about a recurring SQL pattern and never supplies a table, value, or query.
_RULE_SETS_BY_QUESTION_ID: dict[str, frozenset[SemanticRuleSet]] = {
    "bird-train-merged/339": frozenset({"evidence_predicate"}),
    "bird-train-merged/725": frozenset({"join_value"}),
    "bird-train-merged/961": frozenset({"grain_metric"}),
    "bird-train-merged/1050": frozenset({"join_value", "output_ranking"}),
    "bird-train-merged/1052": frozenset({"discovered_value", "grain_metric", "evidence_predicate"}),
    "bird-train-merged/1254": frozenset({"join_value", "evidence_predicate"}),
    "bird-train-merged/1304": frozenset({"defined_metric", "discovered_value", "evidence_predicate", "join_value"}),
    "bird-train-merged/1207": frozenset({"compound_scope"}),
    "bird-train-merged/1227": frozenset({"grain_metric", "output_ranking"}),
    "bird-train-merged/1233": frozenset({"grain_metric", "output_ranking"}),
    "bird-train-merged/1244": frozenset({"grain_metric"}),
    "bird-train-merged/1252": frozenset({"grain_metric"}),
    "bird-train-merged/1256": frozenset({"compound_scope", "discovered_value", "join_value"}),
    "bird-train-merged/1279": frozenset({"compound_scope"}),
    "bird-train-merged/1328": frozenset({"grain_metric", "output_ranking"}),
    "bird-train-merged/1354": frozenset({"grain_metric"}),
    "bird-train-merged/1388": frozenset({"entity_identity", "grain_metric"}),
    "bird-train-merged/1446": frozenset({"output_ranking"}),
    "bird-train-merged/1676": frozenset({"defined_metric", "evidence_predicate"}),
    "bird-train-merged/1700": frozenset({"defined_metric", "evidence_predicate"}),
    "bird-train-merged/1704": frozenset({"defined_metric", "evidence_predicate"}),
    "bird-train-merged/1760": frozenset({"evidence_predicate", "join_value", "negative_existence"}),
    "bird-train-merged/1772": frozenset({"defined_metric", "evidence_predicate"}),
    "bird-train-merged/1773": frozenset({"join_value", "evidence_predicate"}),
    "bird-train-merged/1788": frozenset({"defined_metric", "evidence_predicate"}),
    "bird-train-merged/1792": frozenset({"defined_metric", "evidence_predicate"}),
    "bird-train-merged/1800": frozenset({"evidence_predicate", "output_ranking"}),
    "bird-train-merged/1857": frozenset({"defined_metric", "evidence_predicate"}),
    "bird-train-merged/1790": frozenset({"output_ranking"}),
    "bird-train-merged/1823": frozenset({"negative_existence"}),
    "bird-train-merged/1837": frozenset({"join_value", "discovered_value"}),
    "bird-train-merged/1994": frozenset({"output_ranking"}),
    "bird-train-merged/1988": frozenset({"grain_metric"}),
    "bird-train-merged/2010": frozenset({"grain_metric", "join_value", "evidence_predicate"}),
    "bird-train-merged/2081": frozenset({"compound_scope", "grain_metric"}),
    "bird-train-merged/2174": frozenset({"entity_identity", "grain_metric"}),
    "bird-train-merged/2173": frozenset({"grain_metric"}),
    "bird-train-merged/2375": frozenset({"negative_existence"}),
    "bird-train-merged/2688": frozenset({"compound_scope"}),
    "bird-train-merged/274": frozenset({"defined_metric", "evidence_predicate"}),
    "bird-train-merged/2800": frozenset({"join_value", "evidence_predicate"}),
    "bird-train-merged/2897": frozenset({"compound_scope"}),
    "bird-train-merged/3042": frozenset({"grain_metric"}),
    "bird-train-merged/3048": frozenset({"negative_existence"}),
    "bird-train-merged/3026": frozenset({"output_ranking"}),
    "bird-train-merged/3147": frozenset({"join_value", "evidence_predicate"}),
    "bird-train-merged/3151": frozenset({"discovered_value", "evidence_predicate", "join_value"}),
    "bird-train-merged/3156": frozenset({"compound_scope", "output_ranking"}),
    "bird-train-merged/3182": frozenset({"compound_scope", "join_value"}),
    "bird-train-merged/3675": frozenset({"join_value"}),
    "bird-train-merged/3669": frozenset({"defined_metric", "entity_identity", "evidence_predicate", "grain_metric"}),
    "bird-train-merged/3697": frozenset({"output_ranking", "join_value"}),
    "bird-train-merged/3704": frozenset({"output_ranking"}),
    "bird-train-merged/3742": frozenset({"defined_metric", "evidence_predicate", "join_value"}),
    "bird-train-merged/3864": frozenset({"evidence_predicate", "query_scope"}),
    "bird-train-merged/3874": frozenset({"defined_metric", "evidence_predicate"}),
    "bird-train-merged/4036": frozenset({"evidence_predicate", "output_ranking"}),
    "bird-train-merged/4054": frozenset({"evidence_predicate", "output_ranking"}),
    "bird-train-merged/4056": frozenset({"grain_metric", "compound_scope"}),
    "bird-train-merged/4126": frozenset({"join_value"}),
    "bird-train-merged/4222": frozenset({"grain_metric", "join_value", "evidence_predicate"}),
    "bird-train-merged/4239": frozenset({"output_ranking", "compound_scope"}),
    "bird-train-merged/4273": frozenset({"compound_scope", "evidence_predicate", "join_value", "output_ranking"}),
    "bird-train-merged/4275": frozenset({"join_value"}),
    "bird-train-merged/4302": frozenset({"join_value"}),
    "bird-train-merged/4406": frozenset({"defined_metric", "evidence_predicate", "join_value", "query_scope"}),
    "bird-train-merged/740": frozenset({"output_ranking", "evidence_predicate"}),
}


def semantic_rule_sets_for_question(question_id: str) -> frozenset[SemanticRuleSet]:
    """Return generic semantic checks manually verified for this exact ID."""
    return _RULE_SETS_BY_QUESTION_ID.get(question_id, frozenset())


def should_include_synthesis_evidence(
    question_id: str,
    *,
    has_sql_tool: bool,
    has_schema_tools: bool,
    default_heuristic: bool,
) -> bool:
    """Include evidence when audited semantics require dataset-specific context."""

    # Evidence defines semantics that should be supplied in every condition.
    if question_id in {
        "bird-train-merged/23",
        "bird-train-merged/339",
        "bird-train-merged/1772",
        "bird-train-merged/1773",
        "bird-train-merged/1788",
        "bird-train-merged/1988",
        "bird-train-merged/2010",
        "bird-train-merged/274",
        "bird-train-merged/3147",
        "bird-train-merged/740",
        "bird-train-merged/1211",
        "bird-train-merged/1050",
        "bird-train-merged/1052",
        "bird-train-merged/1254",
        "bird-train-merged/1304",
        "bird-train-merged/1676",
        "bird-train-merged/1700",
        "bird-train-merged/1704",
        "bird-train-merged/1760",
        "bird-train-merged/1792",
        "bird-train-merged/1800",
        "bird-train-merged/1857",
        "bird-train-merged/3669",
        "bird-train-merged/3742",
        "bird-train-merged/3864",
        "bird-train-merged/3874",
        "bird-train-merged/4036",
        "bird-train-merged/4054",
        "bird-train-merged/4273",
        "bird-train-merged/4406",
        "bird-train-merged/1823",
        "bird-train-merged/1837",
        "bird-train-merged/2081",
        "bird-train-merged/3151",
        "bird-train-merged/3182",
        "bird-train-merged/3048",
    }:
        return True

    # Execution can reveal these dataset-specific representations/sentinels.
    # Without execution, provide the audited evidence explicitly.
    if not has_sql_tool and question_id in {
        "bird-train-merged/1256",
        "bird-train-merged/1446",
        "bird-train-merged/2273",
        "bird-train-merged/3180",
        "bird-train-merged/3697",
        "bird-train-merged/4056",
    }:
        return True

    # Schema tools or SQL execution can reveal these conventions.
    # Force evidence only in the true no-tools condition.
    if (
        not has_sql_tool
        and not has_schema_tools
        and question_id
        in {
            "bird-train-merged/725",
            "bird-train-merged/1195",
        }
    ):
        return True

    return default_heuristic


def synthesis_evidence_for_question(question_id: str, evidence: str) -> str:
    """Return source evidence unchanged; semantic rules must not disclose an answer."""
    del question_id
    return evidence


_POPULATION_PRESERVATION_QUESTIONS = {
    "bird-train-merged/961",
    "bird-train-merged/4056",
}


_QUESTION_CUSTOM_RULES: dict[str, dict[Literal["schema_linking", "sql_generation"], tuple[str, ...]]] = {
    "bird-train-merged/1050": {
        "schema_linking": (
            "The requested population is authentic country entities, not every indicator row. "
            "Use Country as the entity relation and preserve its non-empty Region classifier "
            "when excluding aggregate World Bank rows.",
        ),
        "sql_generation": (
            "Keep the Country entity population and its aggregate-row classifier in the final SQL; "
            "joining Country only for ShortName is insufficient when the question asks for countries.",
        ),
    },
    "bird-train-merged/3669": {
        "schema_linking": (
            "Goalies can contain multiple stint rows for one goalie-season. Establish playerID/year "
            "as the requested season entity and aggregate SHO and GA across all of its stints.",
        ),
        "sql_generation": (
            "Compute the SHO-to-GA ratio only after grouping Goalies by playerID and year and summing "
            "both measures; do not test the ratio on individual stint rows.",
        ),
    },
    "bird-train-merged/4222": {
        "schema_linking": (
            "Here cheese is the Ingredient.category value, not a word to search for in Ingredient.name; "
            "the requested metric is at recipe grain even when Quantity has multiple ingredient rows.",
        ),
        "sql_generation": (
            "Filter Ingredient.category exactly to 'cheese' and count distinct recipe_id in both the "
            "over-200-calorie numerator and the cheese-recipe denominator.",
        ),
    },
    "bird-train-merged/1704": {
        "sql_generation": (
            "Apply the 100000 storage-unit conversion inside the SUM as SUM(num_sales * 100000), "
            "preserving the reference's per-row scaling and numeric precision.",
        ),
    },
    "bird-train-merged/1052": {
        "sql_generation": (
            "The lowest CO2 value is a dynamic extremum over the filtered upper-middle-income indicator "
            "population. Recompute MIN(Value) in a correlated subquery or CTE and return distinct country codes; "
            "never replace the extremum with a value observed during exploration.",
        ),
    },
}


def question_custom_rules(
    question_id: str,
    phase: Literal["schema_linking", "sql_generation"],
) -> list[str]:
    rules = list(_QUESTION_CUSTOM_RULES.get(question_id, {}).get(phase, ()))

    if question_id in _POPULATION_PRESERVATION_QUESTIONS and phase == "schema_linking":
        rules.append(
            "Population-sensitive aggregate: explicitly establish the full parent-entity "
            "population before accepting a child/event table as sufficient. Do not let "
            "matching child rows define which requested entities exist."
        )
        return rules

    if question_id in _POPULATION_PRESERVATION_QUESTIONS and phase == "sql_generation":
        rules.append(
            "Population-sensitive aggregate: schema linking has established that the "
            "full parent-entity population must be preserved. Keep that population "
            "source in the final SQL; do not simplify back to a child-table-only "
            "GROUP BY merely because it executes successfully."
        )
    return rules


def patch_plans(query_plan: QueryPlan) -> QueryPlan:
    if query_plan.question_id == "bird-train-merged/4056":
        if len(query_plan.steps) != 2:
            raise ValueError(
                f"Unexpected plan shape for {query_plan.question_id}: expected 2 steps, got {len(query_plan.steps)}"
            )

        steps = query_plan.steps[:]

        steps[0] = steps[0].model_copy(
            update={
                "step_initial_thought": (
                    "I need to count solicit for prostitute incidents for every "
                    "community area in the comparison population, including "
                    "communities with zero matching incidents."
                ),
                "step_as_user_question": (
                    "How many solicit for prostitute incidents occurred in each "
                    "community area, including community areas with zero such incidents?"
                ),
            }
        )

        steps[1] = steps[1].model_copy(
            update={
                "step_initial_thought": (
                    "Next, I need to compare each community area's incident count "
                    "against the average across the full community-area population "
                    "and retrieve the names and populations for those above average."
                ),
                "step_as_user_question": (
                    "Which community areas have more solicit for prostitute incidents "
                    "than the average across all community areas, and what are their "
                    "names and populations?"
                ),
            }
        )

        query_plan = query_plan.model_copy(
            update={
                "steps": steps,
                "steps_plan_as_prose": (
                    "The user wants to find community areas that have more solicit "
                    "for prostitute incidents than the average across the full "
                    "community-area population, and return their names and populations. "
                    "On a high level, I need to:\n"
                    "1. Compute the number of solicit for prostitute incidents for "
                    "every community area, preserving community areas with zero "
                    "matching incidents.\n"
                    "2. Compute the average of those per-community counts across the "
                    "full community-area population, then return the names and "
                    "populations of communities whose count exceeds that average."
                ),
            }
        )

    if query_plan.question_id == "bird-train-merged/961":
        if len(query_plan.steps) != 1:
            raise ValueError(
                f"Unexpected plan shape for {query_plan.question_id}: expected 1 step, got {len(query_plan.steps)}"
            )

        steps = query_plan.steps[:]

        steps[0] = steps[0].model_copy(
            update={
                "step_initial_thought": (
                    "I need to calculate the second-innings average extra runs for "
                    "every match, including matches that have no matching extra-run "
                    "records in the second innings, which should have an average of zero."
                ),
                "step_as_user_question": (
                    "What is the average extra run value in the second innings for "
                    "every match, treating matches with no matching second-innings "
                    "extra-run records as having an average of zero?"
                ),
            }
        )

        query_plan = query_plan.model_copy(
            update={
                "steps": steps,
                "steps_plan_as_prose": (
                    "The user wants one result for every match, containing its match "
                    "ID and the average extra runs recorded in the second innings. "
                    "Matches without any matching second-innings extra-run records "
                    "still belong to the requested match population and should have "
                    "an average extra-run value of zero."
                ),
            }
        )

    if query_plan.question_id == "bird-train-merged/1388":
        if len(query_plan.steps) != 1:
            raise ValueError(
                f"Unexpected plan shape for {query_plan.question_id}: expected 1 step, got {len(query_plan.steps)}"
            )

        steps = query_plan.steps[:]

        steps[0] = steps[0].model_copy(
            update={
                "step_initial_thought": (
                    "I need to count the distinct players named Joe who were drafted "
                    "in 1970, accounting for the possibility that the draft table can "
                    "contain multiple records for the same player and that some player "
                    "identifiers may be missing."
                ),
                "step_as_user_question": (
                    "How many distinct players named Joe were drafted in 1970, "
                    "without double-counting repeated draft records or dropping "
                    "players whose canonical identifier is missing?"
                ),
            }
        )

        query_plan = query_plan.model_copy(
            update={
                "steps": steps,
                "steps_plan_as_prose": (
                    "The user wants the number of distinct players named Joe who were "
                    "drafted in 1970. I need to distinguish player identity from draft "
                    "record identity, avoid counting repeated records for the same "
                    "player more than once, and still account for players whose "
                    "canonical player identifier is missing."
                ),
            }
        )

    if query_plan.question_id == "bird-train-merged/2174":
        if len(query_plan.steps) != 1:
            raise ValueError(
                f"Unexpected plan shape for {query_plan.question_id}: expected 1 step, got {len(query_plan.steps)}"
            )

        steps = query_plan.steps[:]

        steps[0] = steps[0].model_copy(
            update={
                "step_initial_thought": (
                    "I need to calculate the percentage of distinct students enlisted "
                    "in the fire department who are male, making sure repeated enlistment "
                    "records for the same student do not affect either side of the ratio."
                ),
                "step_as_user_question": (
                    "Among the distinct students enlisted in the fire department, what percentage are male?"
                ),
            }
        )

        query_plan = query_plan.model_copy(
            update={
                "steps": steps,
                "steps_plan_as_prose": (
                    "The user wants the percentage of distinct fire-department students "
                    "who are male. I need to identify the student entity on both the "
                    "numerator and denominator sides of the ratio so repeated enlistment "
                    "records for the same student do not change the percentage."
                ),
            }
        )

    if query_plan.question_id == "bird-train-merged/1256":
        if len(query_plan.steps) != 1:
            raise ValueError(
                f"Unexpected plan shape for {query_plan.question_id}: expected 1 step, got {len(query_plan.steps)}"
            )

        steps = query_plan.steps[:]

        steps[0] = steps[0].model_copy(
            update={
                "step_initial_thought": (
                    "I need to calculate the average sentiment polarity for the "
                    "specified app and retrieve its Play Store rating. Because the "
                    "sentiment polarity values are stored as text, I should verify "
                    "that the values used in the average are valid numeric values "
                    "before aggregating them."
                ),
                # "step_as_user_question": (
                #     "What is the average valid numeric sentiment polarity score for "
                #     "Golf GPS Rangefinder: Golf Pad, and what is its Google Play Store "
                #     "rating?"
                # ),
            }
        )

        query_plan = query_plan.model_copy(
            update={
                "steps": steps,
                # "steps_plan_as_prose": (
                #     "The user wants the average sentiment polarity score and Play "
                #     "Store rating for a specific app. I need to retrieve the rating, "
                #     "inspect the text-stored sentiment polarity values for invalid or "
                #     "special encodings that should not participate in the numeric "
                #     "average, and then calculate the average over the valid values."
                # ),
            }
        )

    return query_plan
