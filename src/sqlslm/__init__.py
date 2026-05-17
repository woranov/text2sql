from pathlib import Path

from .logging import configure_logging

ROOT_DIR = Path(__file__).parent

configure_logging()
