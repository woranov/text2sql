import json
import logging
import sqlite3
from pathlib import Path

from tqdm.auto import tqdm

from sqlslm import ROOT_DIR
from sqlslm.db_utils import connect_readonly
from sqlslm.models import ColumnInfo, DatabaseInfos, DbDescriptions, DbInfo, Relationship, TableInfo

from .datasets import BirdDatabases, add_parser_database_arguments
from .db_descriptions import parse_descriptions

_ONE_TIME_ANALYSIS_COMPLETE_TAG_NAME = ".ANALYSIS_DID_RUN"


logger = logging.getLogger(__name__)


def ensure_table_analysis_ran(databases_path: Path):
    tag_file_location = databases_path / _ONE_TIME_ANALYSIS_COMPLETE_TAG_NAME
    if tag_file_location.exists():
        return

    logger.info("Running one-time ANALYZE on all databases in %s", databases_path)
    for db_path in databases_path.glob("**/*.sqlite"):
        with sqlite3.connect(db_path) as conn:
            conn.execute("ANALYZE")
            conn.execute("PRAGMA optimize")

    tag_file_location.touch()


# NOTE: databases had tables that were not used:
#   https://github.com/AlibabaResearch/DAMO-ConvAI/issues/166
#   although apparently this is no longer the case, keeping this for robustness.
def get_visible(descriptions_path: Path) -> dict[str, dict[str, set[str]]]:
    data: dict[str, dict[str, set[str]]] = {}

    json_info_path = next(descriptions_path.parent.glob("*_tables.json"))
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

    with connect_readonly(db_path) as conn:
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

        # -------- First pass: columns + PKs --------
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

        # -------- Second pass: foreign keys --------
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


def _load_or_create_db_metadata(path: Path, databases: BirdDatabases, db_descriptions: DbDescriptions):
    ensure_table_analysis_ran(databases.databases_path)

    if path.exists():
        return DatabaseInfos.model_validate_json(path.read_text())

    visibility = get_visible(databases.databases_path)

    self = DatabaseInfos(
        name=databases.name,
        databases={
            db_path.stem: _create_db_info(
                db_path=db_path, descriptions=db_descriptions, visibility=visibility[db_path.stem]
            )
            for db_path in tqdm(list(databases.databases_path.glob("**/*.sqlite")))
        },
    )
    path.write_text(self.model_dump_json(indent=2))
    logger.debug("Saved database info to %s", path)

    return self


def load_or_create_db_metadata(databases: BirdDatabases, path: Path | None = None) -> DatabaseInfos:
    if path is None:
        repository_path = ROOT_DIR.parent.parent / "datasets" / f"{databases.name}-db-meta.json"
        path = repository_path if repository_path.is_file() else databases.meta_output_path

    if path.exists():
        return DatabaseInfos.model_validate_json(path.read_text())

    db_descriptions = parse_descriptions(databases)
    return _load_or_create_db_metadata(path, databases=databases, db_descriptions=db_descriptions)


if __name__ == "__main__":
    import argparse
    from contextlib import contextmanager

    @contextmanager
    def safe_write(target_path: Path):
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(".json.tmp")
        try:
            yield tmp_path
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        else:
            tmp_path.rename(target_path)

    parser = argparse.ArgumentParser()
    parser.add_argument("--force", "-f", action="store_true")
    add_parser_database_arguments(parser)

    args = parser.parse_args()

    databases: BirdDatabases = args.database
    out_path = databases.meta_output_path

    if out_path.exists() and not args.force:
        logger.info("Metadata file already exists: %s", out_path)
        exit(1)

    with safe_write(out_path) as tmp_path:
        load_or_create_db_metadata(databases, path=tmp_path)

    logger.info("Saved database info to %s", out_path)
