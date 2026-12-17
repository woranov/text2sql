"""Extra teacher guidance for questions that needed clarification during synthesis."""

from typing import Literal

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
    "bird-train-merged/4222": frozenset({"grain_metric", "join_value", "evidence_predicate"}),
    "bird-train-merged/4239": frozenset({"output_ranking", "compound_scope"}),
    "bird-train-merged/4273": frozenset({"compound_scope", "evidence_predicate", "join_value", "output_ranking"}),
    "bird-train-merged/4406": frozenset({"defined_metric", "evidence_predicate", "join_value", "query_scope"}),
    "bird-train-merged/740": frozenset({"output_ranking", "evidence_predicate"}),
}


def semantic_rule_sets_for_question(question_id: str) -> frozenset[SemanticRuleSet]:
    """Return generic semantic checks manually verified for this exact ID."""
    return _RULE_SETS_BY_QUESTION_ID.get(question_id, frozenset())


# With SQL execution, supply evidence only for conventions the database alone cannot establish.
_EVIDENCE_WITH_SQL = {
    "bird-train-merged/23",
    "bird-train-merged/274",
    "bird-train-merged/339",
    "bird-train-merged/740",
    "bird-train-merged/1050",
    "bird-train-merged/1052",
    "bird-train-merged/1254",
    "bird-train-merged/1304",
    "bird-train-merged/1676",
    "bird-train-merged/1700",
    "bird-train-merged/1704",
    "bird-train-merged/1760",
    "bird-train-merged/1772",
    "bird-train-merged/1773",
    "bird-train-merged/1788",
    "bird-train-merged/1792",
    "bird-train-merged/1800",
    "bird-train-merged/1823",
    "bird-train-merged/1837",
    "bird-train-merged/1857",
    "bird-train-merged/1988",
    "bird-train-merged/2010",
    "bird-train-merged/2081",
    "bird-train-merged/3048",
    "bird-train-merged/3147",
    "bird-train-merged/3182",
    "bird-train-merged/3669",
    "bird-train-merged/3742",
    "bird-train-merged/3864",
    "bird-train-merged/3874",
    "bird-train-merged/4036",
    "bird-train-merged/4054",
    "bird-train-merged/4273",
    "bird-train-merged/4406",
}


def include_evidence(question_id: str, enable_run_sql: bool) -> bool:
    return not enable_run_sql or question_id in _EVIDENCE_WITH_SQL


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
