import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from sqlslm.models import QueryResultFailure, QueryResultSuccess, SqlWithResultInfo

EMPTY_RESULT_HASH = hashlib.md5(b"[]").hexdigest()


def query_output_hash(output: list[tuple[Any, ...]], ignore_order: bool = True, ignore_duplicates: bool = False) -> str:
    output = [
        tuple(int(value) if isinstance(value, float) and value.is_integer() else value for value in row)
        for row in output
    ]
    if ignore_duplicates:
        output = list(set(output))
    if ignore_order:
        output = sorted(output, key=lambda x: str(x))

    serialized = json.dumps(output, separators=(",", ":"))
    return hashlib.md5(serialized.encode("utf-8")).hexdigest()


# hash that is compatible with bird-bench execution accuracy `set(gold_result) == set(predicted_result)`
def query_output_hash_bird_ex(output: list[tuple[Any, ...]]) -> str:
    return query_output_hash(output, ignore_order=True, ignore_duplicates=True)


def connect_readonly(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)


def execute_with_timeout(
    cursor: sqlite3.Cursor,
    connection: sqlite3.Connection,
    query: str,
    timeout_sec: float | None = 60.0,
) -> list[tuple[Any, ...]]:
    def interrupt_query():
        connection.interrupt()

    timer = None
    if timeout_sec is not None:
        timer = threading.Timer(timeout_sec, interrupt_query)
        timer.start()

    try:
        cursor.execute(query)
        return cursor.fetchall()
    except sqlite3.OperationalError as e:
        if "interrupted" in str(e):
            raise TimeoutError(f"Query execution exceeded {timeout_sec} seconds.") from e
        raise
    finally:
        if timer is not None:
            timer.cancel()


def execute_and_hash_sql(
    conn: sqlite3.Connection,
    sql: str,
    timeout_sec: float | None = None,
) -> SqlWithResultInfo[str]:
    """
    Executes a SQL query, returns the standard hashed result payload,
    and safely catches execution errors wrapping them in QueryResultFailure.
    """
    cursor = conn.cursor()
    try:
        if timeout_sec is not None:
            output = execute_with_timeout(cursor, conn, sql, timeout_sec=timeout_sec)
        else:
            cursor.execute(sql)
            output = cursor.fetchall()

        return SqlWithResultInfo(
            sql=sql,
            result=QueryResultSuccess(
                success=True,
                output_hash=query_output_hash(output),
                output_hash_ex=query_output_hash(output, ignore_duplicates=True),
            ),
        )
    except (sqlite3.Error, TimeoutError, Exception) as e:
        err_msg = f"{type(e).__name__}: {str(e)}"
        return SqlWithResultInfo(
            sql=sql,
            result=QueryResultFailure(err_msg=err_msg),
        )


def execute_and_verify(
    candidate_sql: str,
    original_sql_result: SqlWithResultInfo[Any],
    conn: sqlite3.Connection,
    timeout_sec: float | None = None,
) -> tuple[SqlWithResultInfo[str], bool]:
    candidate_res = execute_and_hash_sql(conn, candidate_sql, timeout_sec=timeout_sec)

    if not candidate_res.result.success:
        return candidate_res, False

    if not original_sql_result.result.success:
        return candidate_res, False

    return candidate_res, candidate_res.result.output_hash == original_sql_result.result.output_hash
