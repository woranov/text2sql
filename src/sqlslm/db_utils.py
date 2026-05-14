import hashlib
import json
import sqlite3
import threading
from pathlib import Path


def query_output_hash(output: list[tuple], ignore_order: bool = True, ignore_duplicates: bool = False) -> str:
    if ignore_duplicates:
        output = list(set(output))
    if ignore_order:
        output = sorted(output, key=lambda x: str(x))

    serialized = json.dumps(output, separators=(",", ":"))
    return hashlib.md5(serialized.encode("utf-8")).hexdigest()


# hash that is compatible with bird-bench execution accuracy `set(gold_result) == set(predicted_result)`
def query_output_hash_bird_ex(output: list[tuple]) -> str:
    return query_output_hash(output, ignore_order=True, ignore_duplicates=True)


def connect_readonly(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


def execute_with_timeout(
    cursor: sqlite3.Cursor,
    connection: sqlite3.Connection,
    query: str,
    timeout_sec: float = 60.0,
) -> list[tuple]:
    def interrupt_query():
        connection.interrupt()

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
        timer.cancel()
