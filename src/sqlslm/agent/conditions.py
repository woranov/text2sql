"""Tool conditions shared by teacher synthesis, training and evaluation."""

import argparse
from enum import StrEnum
from typing import Literal


class Condition(StrEnum):
    ALL_TOOLS = "all-tools"
    SCHEMA_ONLY = "schema-only"
    SQL_ONLY = "sql-only"
    NO_TOOLS = "no-tools"

    @property
    def schema_tools(self) -> bool:
        return self in (Condition.ALL_TOOLS, Condition.SCHEMA_ONLY)

    @property
    def run_sql(self) -> bool:
        return self in (Condition.ALL_TOOLS, Condition.SQL_ONLY)

    @property
    def tools(self) -> tuple[str, ...]:
        schema = ("search", "get_column_info") if self.schema_tools else ()
        return (*schema, "run_sql") if self.run_sql else schema

    @property
    def schema_detail(self) -> Literal["basic", "detailed"]:
        return "basic" if self.schema_tools else "detailed"


def add_condition_flags(parser: argparse.ArgumentParser, *, required: bool = False) -> None:
    group = parser.add_mutually_exclusive_group(required=required)
    for condition in Condition:
        group.add_argument(f"--{condition}", dest="condition", action="store_const", const=condition)
