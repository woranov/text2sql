from sqlslm.bird import datasets
from sqlslm.models import ColumnInfo, DbInfo, TableInfo


def quote_identifier(identifier: str) -> str:
    if "." in identifier:
        return ".".join(quote_identifier(part) for part in identifier.split("."))

    elif " " in identifier and not (identifier.startswith('"`') and identifier.endswith('"`')):
        return f'"{identifier}"'

    return identifier


def repr_value(value: str | float | int | None, max_length: int = 50) -> str:
    out = value

    if out is None:
        return "NULL"

    if isinstance(out, str) and len(out) > max_length:
        out = out[: max_length - 5] + "[...]"

    out = repr(out)

    return out


def get_detailed_column_info(column_info: ColumnInfo, sample_count: int | None = 3) -> str:
    # less than 10 unique sample values and no nulls -> effectively no nulls
    effectively_no_nulls = len(column_info.sample_values) < 10 and None not in column_info.sample_values
    nullable_suff = ", nullable" if column_info.nullable and not effectively_no_nulls else ""
    dtype = f"[{column_info.dtype}{nullable_suff}]"
    samples_list = ", ".join(sorted(set(map(repr_value, column_info.sample_values)))[:sample_count])
    return f"- {quote_identifier(column_info.name)} {dtype} {column_info.description or ''} | Samples: {samples_list}"


def get_detailed_table_info(table_info: TableInfo, table_prefix: str = "## Table: ") -> str:
    column_descriptions = "\n".join(get_detailed_column_info(col_info) for col_info in table_info.columns.values())
    out = f"{table_prefix}{quote_identifier(table_info.name)}\n{column_descriptions}"
    pks = [quote_identifier(col_name) for col_name in table_info.columns if col_name in table_info.primary_key]
    fks = [
        "({from_cols}) -> ({to_cols})".format(
            from_cols=", ".join(map(lambda tpl: ".".join(map(quote_identifier, tpl)), rel.from_cols)),
            to_cols=", ".join(map(lambda tpl: ".".join(map(quote_identifier, tpl)), rel.to_cols)),
        )
        for rel in table_info.relationships
    ]
    if pks:
        out += f"\nPK: {', '.join(pks)}"
    if fks:
        out += f"\nFKs: {'; '.join(fks)}"

    return out


def get_detailed_schema_info(db_info: DbInfo):
    return "\n\n".join(get_detailed_table_info(table_info) for table_info in db_info.tables.values())


def get_basic_column_info(column_info: ColumnInfo, table_info: TableInfo) -> str:
    is_pk = column_info.name in table_info.primary_key
    is_fk = (table_info.name, column_info.name) in {left for rel in table_info.relationships for left in rel.from_cols}

    extra = []
    if is_pk:
        extra.append("PK")
    if is_fk:
        extra.append("FK")

    extra_s = f" [{', '.join(extra)}]" if extra else ""

    return f"{quote_identifier(column_info.name)}{extra_s}"


def get_basic_table_info(table_info: TableInfo) -> str:
    out = f"- {quote_identifier(table_info.name)}({
        ', '.join(get_basic_column_info(col_info, table_info) for col_info in table_info.columns.values())
    })"

    return out


def get_basic_schema_info(db_info: DbInfo):
    return "## Tables\n" + "\n".join(get_basic_table_info(table_info) for table_info in db_info.tables.values())


if __name__ == "__main__":
    from sqlslm.bird.db_metadata import load_or_create_db_metadata

    db_meta = load_or_create_db_metadata(datasets.BIRD_TRAIN_REVISQL)
    print(get_detailed_schema_info(db_meta.databases["works_cycles"]))

    print("\n\n" + "=" * 80 + "\n\n")
    print(get_basic_schema_info(db_meta.databases["works_cycles"]))
