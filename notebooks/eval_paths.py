"""Paths shared by the inference and test results notebooks."""

from sqlslm.bird.datasets import EvalSplit
from sqlslm.config import config

SELECTED_STEPS = {"all-tools": 250, "schema-only": 350, "sql-only": 250, "no-tools": 350}


def evaluation_dir(condition: str, split: EvalSplit, adapter: str | None, prompt: str, candidates: int):
    directory = {
        EvalSplit.SELECTION: "internal-dev-200-audited",
        EvalSplit.VALIDATION: "internal-dev-500-audited",
        EvalSplit.TEST: "arcwise-dev-wschema",
    }[split]
    if adapter is None:
        folder = "base-model"
        stem = f"qwen3.5-9b-base-{condition}"
    else:
        folder = "v17-clean-canonical"
        step = adapter.removeprefix("checkpoint-").removesuffix("_adapter")
        stem = f"qwen3.5-9b-{condition}-{folder}-{step}"
    if prompt == "comprehensive":
        stem += "-comprehensive-prompt"
    name = f"{stem}-evidence-{candidates}-candidates"
    if split is EvalSplit.SELECTION:
        name += "-checkpoint-sweep"
    return config.DATA_ROOT.resolve() / "evals" / condition / folder / directory / name
