import contextlib
import logging
import os
import uuid
from typing import Any, TypedDict

import onnxruntime
from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from sqlslm.config import config
from sqlslm.models import DatabaseInfos

logger = logging.getLogger(__name__)

CUDA_AVAILABLE = (
    os.environ.get("EMBEDDINGS_USE_CUDA", "").lower() not in {"0", "false", "no"}
    and "CUDAExecutionProvider" in onnxruntime.get_available_providers()
)

BATCH_SIZE = 512 if CUDA_AVAILABLE else 64
PARALLEL = 4 if CUDA_AVAILABLE else 1


def _create_qdrant_client(qdrant_url: str) -> QdrantClient:
    """Create QdrantClient from URL/path. Supports file paths, file:// URIs, and http(s):// URLs."""
    if qdrant_url.startswith(("http://", "https://")):
        return QdrantClient(url=qdrant_url, api_key=os.getenv("QDRANT_API_KEY"))
    else:
        client = QdrantClient(path=qdrant_url)
        orig_close = client.close

        def _patched_close(*args: Any, **kwargs: Any):
            with contextlib.suppress(ImportError):
                return orig_close(*args, **kwargs)

        client.close = _patched_close
        return client


client = _create_qdrant_client(config.QDRANT_URI)
COLLECTION_NAME = "agent_schema_registry"


dense_model = TextEmbedding(model_name=config.EMBEDDING_DENSE_MODEL, cuda=CUDA_AVAILABLE)
sparse_model = SparseTextEmbedding(model_name=config.EMBEDDING_SPARSE_MODEL, cuda=CUDA_AVAILABLE)

if not client.collection_exists(COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": models.VectorParams(
                size=client.get_embedding_size(dense_model.model_name), distance=models.Distance.COSINE
            )
        },
        sparse_vectors_config={"sparse": models.SparseVectorParams()},
    )

collection = client.get_collection(COLLECTION_NAME)


# TODO: add sample values
class ColumnPayload(TypedDict):
    database_name: str
    db_id: str
    table_name: str
    column_name: str
    dtype: str
    is_primary_key: bool
    raw_text: str


def get_collection_payloads(
    client: QdrantClient, collection_name: str, batch_size: int = 10000
) -> dict[str, dict[str, Any]]:
    """Return stored payloads so ingestion can refresh stale schema points."""
    existing_payloads: dict[str, dict[str, Any]] = {}
    next_page_offset = None

    while True:
        records, next_page_offset = client.scroll(
            collection_name=collection_name,
            limit=batch_size,
            offset=next_page_offset,
            with_payload=True,
            with_vectors=False,
        )

        for record in records:
            existing_payloads[str(record.id)] = dict(record.payload or {})

        if next_page_offset is None:
            break

    return existing_payloads


def ingest_all(db_infos: DatabaseInfos):
    hybrid_documents = []
    metadata = []
    ids = []
    new = 0
    updated = 0
    skipped = 0

    existing_payloads = get_collection_payloads(client, COLLECTION_NAME)

    logger.info("Ingesting schema documents for %s...", db_infos.name)
    for db_info in db_infos.databases.values():
        db_id = db_info.db_id

        for table_name, table_info in db_info.tables.items():
            for col_name, col_info in table_info.columns.items():
                unique_str = f"{db_infos.name}::{db_id}::{table_name}::{col_name}"
                point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, unique_str))
                text_to_embed = (
                    f"Database: {db_id} | Table: {table_name} | Column: {col_name}\nDescription: {col_info.description}"
                )

                payload = ColumnPayload(
                    database_name=db_infos.name,
                    db_id=db_id,
                    table_name=table_name,
                    column_name=col_name,
                    dtype=col_info.dtype,
                    is_primary_key=col_name in table_info.primary_key,
                    raw_text=text_to_embed,
                )
                existing_payload = existing_payloads.get(point_id)
                if existing_payload is not None and all(
                    existing_payload.get(key) == value for key, value in payload.items()
                ):
                    skipped += 1
                    continue
                if existing_payload is None:
                    new += 1
                else:
                    updated += 1

                inference_options = {"cuda": CUDA_AVAILABLE}
                dense_doc = models.Document(
                    text=text_to_embed,
                    model=config.EMBEDDING_DENSE_MODEL,
                    options=inference_options,
                )
                sparse_doc = models.Document(
                    text=text_to_embed,
                    model=config.EMBEDDING_SPARSE_MODEL,
                    options=inference_options,
                )

                hybrid_documents.append({"dense": dense_doc, "sparse": sparse_doc})
                metadata.append(payload)
                ids.append(point_id)

    if ids:
        client.upload_collection(
            collection_name=COLLECTION_NAME,
            vectors=hybrid_documents,
            payload=metadata,
            ids=ids,
            batch_size=BATCH_SIZE,
            parallel=PARALLEL,
        )
    logger.info(
        "Schema ingestion complete for %s (new: %d, updated: %d, skipped: %d)",
        db_infos.name,
        new,
        updated,
        skipped,
    )


def retrieve_schema_elements(
    client: QdrantClient = client,
    *,
    query: str,
    target_db_id: str,
    target_database_name: str,
    target_table_name: str | None = None,
    collection_name: str = "agent_schema_registry",
    limit: int = 5,
) -> list[models.ScoredPoint]:

    dense_vector = list(dense_model.query_embed(query))[0].tolist()

    sparse_raw = list(sparse_model.query_embed(query))[0]
    sparse_vector = models.SparseVector(indices=sparse_raw.indices.tolist(), values=sparse_raw.values.tolist())

    prefetch_limit = limit * 2

    filter_conditions = [
        models.FieldCondition(key="db_id", match=models.MatchValue(value=target_db_id)),
        models.FieldCondition(key="database_name", match=models.MatchValue(value=target_database_name)),
    ]

    if target_table_name:
        filter_conditions.append(
            models.FieldCondition(key="table_name", match=models.MatchValue(value=target_table_name))
        )

    db_filter = models.Filter(must=filter_conditions)  # pyright: ignore[reportArgumentType]

    results = client.query_points(
        collection_name=collection_name,
        prefetch=[
            models.Prefetch(
                query=dense_vector,
                using="dense",
                limit=prefetch_limit,
                filter=db_filter,
            ),
            models.Prefetch(
                query=sparse_vector,
                using="sparse",
                limit=prefetch_limit,
                filter=db_filter,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        query_filter=db_filter,
        limit=limit,
    )

    return results.points
