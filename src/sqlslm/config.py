import os
import sys
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
_ENV_DATA_ROOT = os.getenv("DATA_ROOT")

DATA_ROOT: Path

if _ENV_DATA_ROOT is not None:
    DATA_ROOT = Path(_ENV_DATA_ROOT)
else:
    try:
        from google.colab import userdata  # pyright: ignore[reportMissingImports]
    except ImportError:
        from sqlslm import ROOT_DIR

        DATA_ROOT = ROOT_DIR.parent.parent
    else:
        try:
            DATA_ROOT = Path(userdata.get("DATA_ROOT"))
        except userdata.SecretNotFoundError:
            DATA_ROOT = Path("/content/drive/MyDrive/masters-thesis/repo-data")
