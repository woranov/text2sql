import os

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from sqlslm.bird import db_metadata
from sqlslm.bird.datasets import BIRD_TRAIN_REVISQL
from sqlslm.config import config
from sqlslm.models import DatabaseInfos, DbInfo


def _create_qdrant_client(qdrant_url: str) -> QdrantClient:
    """Create QdrantClient from URL/path. Supports file paths, file:// URIs, and http(s):// URLs."""
    if qdrant_url.startswith(("http://", "https://")):
        return QdrantClient(url=qdrant_url, api_key=os.getenv("QDRANT_API_KEY"))  # pyright: ignore[reportArgumentType]
    else:
        return QdrantClient(path=qdrant_url)


client = _create_qdrant_client(config.QDRANT_URI)
COLLECTION_NAME = "agent_schema_registry"


dense_model = TextEmbedding(model_name=config.EMBEDDING_DENSE_MODEL)
sparse_model = SparseTextEmbedding(model_name=config.EMBEDDING_SPARSE_MODEL)

client.set_model(config.EMBEDDING_DENSE_MODEL)
client.set_sparse_model(config.EMBEDDING_SPARSE_MODEL)

needs_seeding = False

if not client.collection_exists(COLLECTION_NAME):
    needs_seeding = True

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
if collection.points_count == 0:
    needs_seeding = True


def ingest_schema(db_info: DbInfo):
    hybrid_documents = []
    metadata = []

    db_id = db_info.path.stem

    for table_name, table_info in db_info.tables.items():
        for col_name, col_info in table_info.columns.items():
            text_to_embed = (
                f"Database: {db_id} | Table: {table_name} | Column: {col_name}\nDescription: {col_info.description}"
            )

            payload = {
                "db_id": db_id,
                "table_name": table_name,
                "column_name": col_name,
                "dtype": col_info.dtype,
                "is_primary_key": col_name in table_info.primary_key,
                "raw_text": text_to_embed,
            }

            dense_doc = models.Document(text=text_to_embed, model=dense_model.model_name)
            sparse_doc = models.Document(text=text_to_embed, model=sparse_model.model_name)

            hybrid_documents.append({"dense": dense_doc, "sparse": sparse_doc})

            metadata.append(payload)

    print(f"Batch embedding and uploading {len(hybrid_documents)} columns...")

    client.upload_collection(
        collection_name=COLLECTION_NAME,
        vectors=hybrid_documents,
        payload=metadata,
        batch_size=64,
    )


def ingest_all(db_infos: DatabaseInfos):
    for db_info in db_infos.databases.values():
        ingest_schema(db_info)


def retrieve_schema_elements(
    client: QdrantClient = client,
    *,
    query: str,
    target_db_id: str,
    target_table_name: str | None = None,
    collection_name: str = "agent_schema_registry",
    limit: int = 5,
) -> list[models.ScoredPoint]:

    dense_vector = list(dense_model.query_embed(query))[0].tolist()

    sparse_raw = list(sparse_model.query_embed(query))[0]
    sparse_vector = models.SparseVector(indices=sparse_raw.indices.tolist(), values=sparse_raw.values.tolist())

    prefetch_limit = limit * 2

    filter_conditions = [models.FieldCondition(key="db_id", match=models.MatchValue(value=target_db_id))]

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


if needs_seeding:
    ingest_all(db_metadata.load_or_create_db_metadata(BIRD_TRAIN_REVISQL))
