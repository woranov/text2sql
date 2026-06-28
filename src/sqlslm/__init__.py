from pathlib import Path

from .logging import configure_logging
from .yaml_dump_patch import patch_yaml_dumper

ROOT_DIR = Path(__file__).parent

configure_logging()
patch_yaml_dumper()
