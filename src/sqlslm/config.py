import os
import sys
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

IN_COLAB = "google.colab" in sys.modules
_ENV_DATA_ROOT = os.getenv("DATA_ROOT")
_ENV_QDRANT_URL = os.getenv("QDRANT_URL") or os.getenv("QDRANT_PATH")  # Support both env vars


def _get_data_root() -> Path:
    if _ENV_DATA_ROOT is not None:
        return Path(_ENV_DATA_ROOT)
    else:
        try:
            from google.colab import userdata  # pyright: ignore[reportMissingImports]
        except ImportError:
            from sqlslm import ROOT_DIR

            return ROOT_DIR.parent.parent
        else:
            try:
                return Path(userdata.get("DATA_ROOT"))
            except userdata.SecretNotFoundError:
                return Path("/content/drive/MyDrive/masters-thesis/repo-data")


def _get_qdrant_url() -> str:
    """Return Qdrant URL/path. Supports file paths, file:// URIs, and http(s):// URLs."""
    if _ENV_QDRANT_URL is not None:
        return _ENV_QDRANT_URL
    else:
        return str(_get_data_root() / "schema_descriptions_qdrant")


class Config(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", env_file=".env", env_file_encoding="utf-8")

    DATA_ROOT: Path = Field(default_factory=_get_data_root)
    QDRANT_URI: str = Field(default_factory=_get_qdrant_url)
    EMBEDDING_DENSE_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_SPARSE_MODEL: str = "prithivida/Splade_PP_en_v1"


config = Config()
