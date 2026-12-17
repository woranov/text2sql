"""Project data paths and schema retrieval settings."""

from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings

from sqlslm import ROOT_DIR


class Config(BaseSettings):
    DATA_ROOT: Path = ROOT_DIR.parent.parent
    QDRANT_URI: str = Field(
        default_factory=lambda data: str(data["DATA_ROOT"] / "schema_descriptions_qdrant"),
        validation_alias=AliasChoices("QDRANT_URI", "QDRANT_URL", "QDRANT_PATH"),
    )
    EMBEDDING_DENSE_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_SPARSE_MODEL: str = "prithivida/Splade_PP_en_v1"


config = Config()
