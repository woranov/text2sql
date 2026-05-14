import csv
import io
import json
from collections import defaultdict
from pathlib import Path

from sqlslm.models import DbComments, DbDescriptions

from .datasets import BirdDatabases


def parse_json_descriptions(descriptions_path: Path) -> DbDescriptions:
    result: dict[str, DbComments] = defaultdict(lambda: defaultdict(dict))  # db -> table -> column

    data = json.loads(descriptions_path.read_text())

    for key, description in data.items():
        db_id, table_name, column_name = key.split("|")
        result[db_id][table_name][column_name] = description

    return DbDescriptions(result)


def parse_csv_descriptions(databases_path: Path) -> DbDescriptions:
    result: dict[str, DbComments] = defaultdict(lambda: defaultdict(dict))

    for db_descs_path in databases_path.glob("*/database_description"):
        db_id = db_descs_path.parent.name

        for table_desc_path in db_descs_path.iterdir():
            table_name = table_desc_path.stem

            csv_content = table_desc_path.read_text(encoding="utf-8", errors="ignore")
            csv_content = csv_content.removeprefix("\ufeff")  # remove possible bom
            csv_content = csv_content.replace("\ufffd", "")  # possible artifact
            csv_reader = csv.DictReader(io.StringIO(csv_content))

            for row in csv_reader:
                description = row["column_description"]
                if value_description := row.get("value_description"):
                    description += "." if not description.endswith(".") else ""
                    description += " " + value_description

                result[db_id][table_name][row["original_column_name"]] = description

    return DbDescriptions(result)


def parse_descriptions(databases: BirdDatabases) -> DbDescriptions:
    if databases.descriptions_type == "json":
        return parse_json_descriptions(databases.descriptions_path)
    elif databases.descriptions_type == "csv":
        return parse_csv_descriptions(databases.descriptions_path)
    else:
        raise ValueError(f"Unsupported descriptions type: {databases.descriptions_type}")
