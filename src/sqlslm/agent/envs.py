# threaded database connection pool and semantic search env for inference. largely manually implemented.

from __future__ import annotations

import asyncio
import queue
import sqlite3
import threading
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from sqlslm.bird.databases import DATABASES
from sqlslm.bird.db_utils import connect_readonly, execute_with_timeout
from sqlslm.models import DatabaseInfos, DbInfo

if TYPE_CHECKING:
    from sqlslm.agent.retrieval import ColumnPayload


class CrossDbPool:
    """Open read-only connections on demand, with at most 16 in use per database."""

    def __init__(self):
        self._pools: dict[Path, queue.LifoQueue[sqlite3.Connection | None]] = {}
        self._lock = threading.Lock()

    @contextmanager
    def connection(self, path: Path) -> Generator[sqlite3.Connection, None, None]:
        with self._lock:
            if path not in self._pools:
                pool = queue.LifoQueue[sqlite3.Connection | None]()
                for _ in range(16):
                    pool.put(None)  # An available slot with no connection yet.
                self._pools[path] = pool
            pool = self._pools[path]

        conn = pool.get()
        try:
            if conn is None:
                conn = connect_readonly(path)
                conn.execute("PRAGMA cache_size=-100000")
                conn.execute("PRAGMA mmap_size=2147483648")
            yield conn
        finally:
            pool.put(conn)

    def close(self):
        for pool in self._pools.values():
            while not pool.empty():
                conn = pool.get()
                if conn is not None:
                    conn.close()
        self._pools.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class DbEnvironment:
    def __init__(
        self,
        db_infos: DatabaseInfos,
        *,
        max_workers: int = 32,
        sql_tool_timeout_sec: float | None = 60.0,
    ):
        self.cross_db_pool = CrossDbPool()
        self.db_infos = db_infos
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="DbEnvWorker")
        self.sql_tool_timeout_sec = sql_tool_timeout_sec

    def get_db_info(self, db_id: str) -> DbInfo:
        return self.db_infos.databases[db_id]

    def get_db_path(self, db_id: str) -> Path:
        return DATABASES[self.db_infos.name].sqlite_path(db_id)

    def get_connection(self, db_id: str):
        return self.cross_db_pool.connection(self.get_db_path(db_id))

    def execute_query(self, db_id: str, query: str) -> list[tuple[Any, ...]]:
        with self.get_connection(db_id) as conn:
            return execute_with_timeout(conn.cursor(), conn, query, timeout_sec=self.sql_tool_timeout_sec)

    async def execute_query_async(self, db_id: str, query: str) -> list[tuple[Any, ...]]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.executor, self.execute_query, db_id, query)

    def close(self):
        self.executor.shutdown(wait=True)
        self.cross_db_pool.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class SemanticSearchEnvironment:
    def __init__(self, db_infos: DatabaseInfos, *, max_workers: int = 32):
        from sqlslm.agent.retrieval import get_client, ingest_all, query_models, retrieve_schema_elements

        self.client = get_client()
        query_models()
        ingest_all(self.client, db_infos)
        self.retrieve = retrieve_schema_elements
        self.database_name = db_infos.name
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="SearchEnvWorker")

    def search(self, query: str, target_db_id: str, target_table_name: str | None = None) -> list[ColumnPayload]:
        points = self.retrieve(
            client=self.client,
            query=query,
            target_db_id=target_db_id,
            target_database_name=self.database_name,
            target_table_name=target_table_name,
        )
        return [cast("ColumnPayload", point.payload) for point in points]  # pyright: ignore[reportInvalidCast]

    async def search_async(
        self, query: str, target_db_id: str, target_table_name: str | None = None
    ) -> list[ColumnPayload]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.executor, self.search, query, target_db_id, target_table_name)

    def close(self):
        self.executor.shutdown(wait=False)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
