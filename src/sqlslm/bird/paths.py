from sqlslm.config import config

PROCESSED_DIR = config.DATA_ROOT / "data/processed"
REFINED_DIR = config.DATA_ROOT / "data/refined"
BATCHES_DIR = config.DATA_ROOT / "data/batches"

DEFAULT_FILTERED_PROCESSED_PATH = PROCESSED_DIR / "bird-train-filtered/processed.jsonl"
DEFAULT_REVISQL_PROCESSED_PATH = PROCESSED_DIR / "bird-train-revisql/processed.jsonl"
DEFAULT_MERGED_PROCESSED_PATH = PROCESSED_DIR / "bird-train-merged/processed.jsonl"

DEFAULT_MERGED_REFINED_PATH = REFINED_DIR / "bird-train-merged.jsonl"
DEFAULT_MERGED_POLISHED_PATH = REFINED_DIR / "bird-train-merged-polished.jsonl"
DEFAULT_MERGED_POLISHED_TRAIN_UNAUDITED_PATH = REFINED_DIR / "bird-train-merged-polished.train.jsonl"
DEFAULT_MERGED_POLISHED_TRAIN_PATH = REFINED_DIR / "bird-train-merged-polished.train.audited.jsonl"

DEFAULT_MERGED_REFINED_MISMATCHES_FILENAME = "result-mismatches.csv"
DEFAULT_MERGED_REFINED_MISMATCHES_MANUAL_LABELED_FILENAME = "result-mismatches-labeled.csv"
DEFAULT_MERGED_REFINED_MISMATCHES_MERGED_LABELS_FILENAME = "result-mismatches-labeled-merged.jsonl"


DEFAULT_MERGED_REFINED_BATCHES_DIR = BATCHES_DIR / "train-merged-refined"
DEFAULT_MERGED_LABEL_MISMATCHES_BATCHES_DIR = BATCHES_DIR / "label-mismatches"
