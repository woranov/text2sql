from pathlib import Path

from dotenv import load_dotenv

from .logging import configure_logging

ROOT_DIR = Path(__file__).parent

# Use the checkout's .env from notebooks too. Installed packages use the working directory.
env_file = ROOT_DIR.parent.parent / ".env"
load_dotenv(env_file if env_file.is_file() else Path.cwd() / ".env")
configure_logging()
