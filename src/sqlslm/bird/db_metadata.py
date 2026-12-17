# parsing and collecting database metadata via introspection and description files. Largely manually implemented.

import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path

from tqdm.auto import tqdm

from sqlslm.bird.db_utils import connect_readonly
from sqlslm.models import ColumnInfo, DatabaseInfos, DbDescriptions, DbInfo, Relationship, TableInfo

from .databases import DATABASES, BirdDatabases
from .db_descriptions import parse_descriptions

_ONE_TIME_ANALYSIS_COMPLETE_TAG_NAME = ".ANALYSIS_DID_RUN"


logger = logging.getLogger(__name__)


def ensure_table_analysis_ran(databases_path: Path):
    tag_file_location = databases_path / _ONE_TIME_ANALYSIS_COMPLETE_TAG_NAME
    if tag_file_location.exists():
        return

    logger.info("Running one-time ANALYZE on all databases in %s", databases_path)
    for db_path in databases_path.glob("**/*.sqlite"):
        with closing(sqlite3.connect(db_path)) as conn, conn:
            conn.execute("ANALYZE")
            conn.execute("PRAGMA optimize")

    tag_file_location.touch()


def get_visible(databases_path: Path) -> dict[str, dict[str, set[str]]]:
    data: dict[str, dict[str, set[str]]] = {}

    json_info_path = next(databases_path.parent.glob("*_tables.json"))
    info_data = json.loads(json_info_path.read_text())

    for db_info in info_data:
        db_tables = db_info["table_names_original"]
        data[db_info["db_id"]] = {table: set() for table in db_tables}

        for tbl_idx, col_name in db_info["column_names_original"]:
            data[db_info["db_id"]][db_info["table_names_original"][tbl_idx]].add(col_name)

    return data


def _create_db_info(db_path: Path, descriptions: DbDescriptions, visibility: dict[str, set[str]]) -> DbInfo:
    db_id = db_path.stem
    db_descriptions = descriptions.get_db_comments(db_id)

    with closing(connect_readonly(db_path)) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT name, sql
            FROM sqlite_master
            WHERE type='table' AND name NOT LIKE 'sqlite_%'
            """
        )
        tables = cursor.fetchall()

        table_infos: dict[str, TableInfo] = {}

        for table_name, ddl in tables:
            cursor.execute(f'PRAGMA table_info("{table_name}")')

            columns = {}
            pk_columns = []

            for _, col_name, col_type, col_notnull, _, col_pk in cursor.fetchall():
                # always include null first if present in a bigger sample
                cursor.execute(
                    f"""
                    SELECT "{col_name}"
                    FROM (
                        SELECT "{col_name}"
                        FROM "{table_name}"
                        LIMIT 10000
                    )
                    GROUP BY "{col_name}"
                    ORDER BY
                        "{col_name}" IS NOT NULL
                    LIMIT 10;
                    """
                )

                sample_values = [row[0] for row in cursor.fetchall()]

                columns[col_name] = ColumnInfo(
                    name=col_name,
                    dtype=col_type,
                    nullable=not col_notnull,
                    description=db_descriptions.get(table_name, {}).get(col_name, ""),
                    visible=col_name in visibility.get(table_name, set()),
                    sample_values=sample_values,
                )
                if col_pk > 0:
                    pk_columns.append(col_name)

            # pk_columns = tuple(col for _, col in sorted(pk_columns))

            table_infos[table_name] = TableInfo(
                name=table_name,
                visible=table_name in visibility,
                ddl=ddl,
                columns=columns,
                primary_key=tuple(pk_columns),
                relationships=[],  # filled in second pass
            )

        for table_name in table_infos:
            cursor.execute(f'PRAGMA foreign_key_list("{table_name}")')
            fk_rows = cursor.fetchall()

            # group by FK constraint id
            fk_groups: dict[int, list] = {}
            for row in fk_rows:
                fid = row[0]
                fk_groups.setdefault(fid, []).append(row)

            relationships = []

            for rows in fk_groups.values():
                to_table = rows[0][2]

                from_cols = []
                to_cols = []

                # resolve target columns (handle NULL case)
                if any(r[4] is None for r in rows):
                    pk_cols = table_infos[to_table].primary_key
                    if len(pk_cols) != len(rows):
                        raise ValueError(
                            f"FK mismatch: {table_name} -> {to_table} (cannot align columns with PK {pk_cols})"
                        )
                    resolved_to_cols = pk_cols
                else:
                    # order by seq to preserve column order
                    rows = sorted(rows, key=lambda r: r[1])
                    resolved_to_cols = [r[4] for r in rows]

                for r, to_col in zip(rows, resolved_to_cols):
                    from_cols.append((table_name, r[3]))
                    to_cols.append((to_table, to_col))

                relationships.append(
                    Relationship(
                        from_cols=from_cols,
                        to_cols=to_cols,
                    )
                )

            table_infos[table_name].relationships = relationships

        return DbInfo(db_id=db_id, tables=table_infos)


def load_or_create_db_metadata(databases: BirdDatabases, *, force: bool = False) -> DatabaseInfos:
    path = databases.meta_output_path
    if path.is_file() and not force:
        return DatabaseInfos.model_validate_json(path.read_bytes())

    db_paths = sorted(databases.databases_path.glob("*/*.sqlite"))
    if not db_paths:
        raise FileNotFoundError(f"No BIRD databases in {databases.databases_path}. Run ./download-bird.sh first.")
    descriptions = parse_descriptions(databases)
    visibility = get_visible(databases.databases_path)
    ensure_table_analysis_ran(databases.databases_path)
    metadata = DatabaseInfos(
        name=databases.name,
        databases={db.stem: _create_db_info(db, descriptions, visibility[db.stem]) for db in tqdm(db_paths)},
    )
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
    tmp.replace(path)
    return metadata


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build BIRD schema metadata.")
    parser.add_argument("--database", choices=DATABASES, required=True)
    parser.add_argument("--force", action="store_true", help="Rebuild existing metadata.")
    args = parser.parse_args()
    load_or_create_db_metadata(DATABASES[args.database], force=args.force)
