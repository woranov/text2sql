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

from sqlslm.bird.datasets import database_map
from sqlslm.db_utils import connect_readonly, execute_with_timeout
from sqlslm.models import DatabaseInfos, DbInfo

if TYPE_CHECKING:
    from sqlslm.retrieval import ColumnPayload


class _UseConfiguredSqlTimeout:
    pass


_USE_CONFIGURED_SQL_TIMEOUT = _UseConfiguredSqlTimeout()


class DbPool:
    def __init__(self, max_connections: int, db_path: str):
        self.max_connections = max_connections
        self.db_path = db_path
        self.pool = queue.Queue[sqlite3.Connection](maxsize=max_connections)
        for _ in range(max_connections):
            self.pool.put(self._create_connection())

    def _create_connection(self):
        conn = connect_readonly(Path(self.db_path))
        # Set cache size to 100MB (negative value means KB)
        conn.execute("PRAGMA cache_size=-100000;")
        # Allow memory-mapping up to 2GB
        conn.execute("PRAGMA mmap_size=2147483648;")
        return conn

    def acquire(self) -> sqlite3.Connection:
        return self.pool.get()

    def release(self, conn: sqlite3.Connection):
        self.pool.put(conn)

    def close(self):
        while not self.pool.empty():
            conn = self.pool.get()
            conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __del__(self):
        self.close()

    def __repr__(self):
        return f"<DbPool db_path={self.db_path} max_connections={self.max_connections}>"


class CrossDbPool:
    def __init__(self):
        self._pools: dict[str, DbPool] = {}
        self._lock = threading.Lock()

    def _get_db_pool(self, db_path, max_connections=16):
        with self._lock:
            if db_path not in self._pools:
                self._pools[db_path] = DbPool(
                    max_connections=max_connections,
                    db_path=db_path,
                )
            return self._pools[db_path]

    def acquire(self, db_path: str) -> sqlite3.Connection:
        return self._get_db_pool(db_path).acquire()

    def release(self, db_path: str, conn: sqlite3.Connection):
        pool = self._get_db_pool(db_path)
        pool.release(conn)

    def close(self):
        for pool in self._pools.values():
            pool.close()

        self._pools.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __del__(self):
        self.close()

    def __repr__(self):
        return f"<CrossDbPool pools={list(self._pools.keys())}>"


class DbEnvironment:
    def __init__(
        self,
        *dataset_db_infos: DatabaseInfos,
        max_workers: int = 32,
        sql_tool_timeout_sec: float | None = 60.0,
    ):
        self.cross_db_pool = CrossDbPool()
        self.db_infos = {
            db_id: db_info for db_infos in dataset_db_infos for db_id, db_info in db_infos.databases.items()
        }
        self.db_id_to_collection = {db_id: db_infos for db_infos in dataset_db_infos for db_id in db_infos.databases}
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="DbEnvWorker")
        self.sql_tool_timeout_sec = sql_tool_timeout_sec

    def get_db_info(self, db_id: str) -> DbInfo:
        return self.db_infos[db_id]

    def get_db_path(self, db_id: str) -> Path:
        db_info = self.get_db_info(db_id)
        db_source = self.db_id_to_collection[db_id].name
        db = database_map[db_source]
        return db_info.get_path(base_path=db.databases_path)

    @contextmanager
    def get_connection(self, db_id: str) -> Generator[sqlite3.Connection, None, None]:
        db_path = self.get_db_path(db_id)
        conn = self.cross_db_pool.acquire(str(db_path))
        try:
            yield conn
        finally:
            self.cross_db_pool.release(str(db_path), conn)

    def execute_query(
        self,
        db_id: str,
        query: str,
        timeout_sec: float | None | _UseConfiguredSqlTimeout = _USE_CONFIGURED_SQL_TIMEOUT,
    ) -> list[tuple[Any, ...]]:
        if timeout_sec is _USE_CONFIGURED_SQL_TIMEOUT:
            timeout_sec = self.sql_tool_timeout_sec
        with self.get_connection(db_id) as conn:
            cursor = conn.cursor()
            return execute_with_timeout(cursor, conn, query, timeout_sec=cast(float | None, timeout_sec))

    async def execute_query_async(
        self,
        db_id: str,
        query: str,
        timeout_sec: float | None | _UseConfiguredSqlTimeout = _USE_CONFIGURED_SQL_TIMEOUT,
    ) -> list[tuple[Any, ...]]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.executor, self.execute_query, db_id, query, timeout_sec)

    def close(self):
        self.cross_db_pool.close()
        self.executor.shutdown(wait=False)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __del__(self):
        self.close()


class SemanticSearchEnvironment:
    def __init__(self, *database_infos: DatabaseInfos, max_workers: int = 32):
        from sqlslm.retrieval import client, ingest_all, retrieve_schema_elements

        for db_infos in database_infos:
            ingest_all(db_infos)

        self.client = client
        self.retriev_fn = retrieve_schema_elements
        self.db_id_to_database_name = {
            db_id: db_infos.name for db_infos in database_infos for db_id in db_infos.databases
        }

        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="SearchEnvWorker")

    def search(self, query: str, target_db_id: str, target_table_name: str | None = None) -> list[ColumnPayload]:
        points = self.retriev_fn(
            client=self.client,
            query=query,
            target_db_id=target_db_id,
            target_database_name=self.db_id_to_database_name[target_db_id],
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
