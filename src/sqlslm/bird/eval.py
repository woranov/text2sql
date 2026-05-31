import functools
import json
import logging
from collections import defaultdict
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from tqdm.auto import tqdm
from typing_extensions import TypedDict

from sqlslm.db_utils import connect_readonly, query_output_hash

from .datasets import BIRD_DEV_NEW, BirdDataset, add_parser_dataset_arguments

logger = logging.getLogger(__name__)

type Difficulty = Literal["simple", "moderate", "challenging"]


class HasResult(TypedDict):
    question_id: str
    output_hash_ex: str
    difficulty: Difficulty


class MaybeHasResult(TypedDict):
    question_id: str
    output_hash_ex: str | None


class GroundTruthEntry(TypedDict):
    question_id: str
    db_id: str
    question: str
    evidence: str
    SQL: str
    difficulty: Difficulty


class GroundTruthResult(GroundTruthEntry):
    output_hash: str
    output_hash_ex: str
    "more forgiving hash mimicing bird's EX metric"


class ExamplesDifficultiesCount(TypedDict):
    simple: int
    moderate: int
    challenging: int
    all: int


class ExMetrics(TypedDict):
    simple: float
    moderate: float
    challenging: float
    all: float
    counts: ExamplesDifficultiesCount


def process_ground_truth_entry(entry: GroundTruthEntry, databases_path: Path) -> GroundTruthResult:
    db_path = databases_path / entry["db_id"] / f"{entry['db_id']}.sqlite"

    with connect_readonly(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(entry["SQL"])
        result = cursor.fetchall()
        output_hash = query_output_hash(result)
        output_hash_ex = query_output_hash(result, ignore_duplicates=True)
        return {**entry, "output_hash": output_hash, "output_hash_ex": output_hash_ex}


def _process_ground_truth_it(
    dataset: BirdDataset,
    *,
    max_workers: int = 8,
    buffer_size: int = 250,
) -> Iterator[GroundTruthResult]:
    data: list[GroundTruthEntry] = json.loads(dataset.annotations_path.read_text(encoding="utf-8"))

    with (
        ThreadPoolExecutor(max_workers=max_workers) as executor,
        tqdm(total=len(data)) as pbar,
    ):
        for result in executor.map(
            functools.partial(
                process_ground_truth_entry,
                databases_path=dataset.databases.databases_path,
            ),
            data,
            buffersize=buffer_size,
        ):
            pbar.update(1)
            yield result


def process_ground_truth_all(dataset: BirdDataset, *, output_path: Path) -> list[GroundTruthResult]:
    results: list[GroundTruthResult] = []

    for entry in _process_ground_truth_it(dataset):
        results.append(entry)

    results = sorted(results, key=lambda x: x["question_id"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results


def load_ground_truth_results_for_dataset(dataset: BirdDataset) -> list[GroundTruthResult]:
    output_path = dataset.ground_truths_path
    if not output_path.exists():
        raise FileNotFoundError(f"Ground truth results file not found: {output_path}")
    return json.loads(output_path.read_text(encoding="utf-8"))


def compute_ex_metrics(
    ground_truth_results: Sequence[HasResult], predicted_results: Sequence[HasResult | MaybeHasResult]
) -> ExMetrics:
    ground_truth_result_sample = ground_truth_results[0]
    difficulty_map: dict[str, Difficulty]
    if "difficulty" not in ground_truth_result_sample:
        # bird-dev-arcwise doesn't have `difficulty` in its entries. get from original annotations file
        ref_dataset = BIRD_DEV_NEW
        ref_data: list[GroundTruthEntry] = json.loads(ref_dataset.annotations_path.read_text(encoding="utf-8"))
        difficulty_map = {entry["question_id"]: entry["difficulty"] for entry in ref_data}
    else:
        difficulty_map = {entry["question_id"]: entry["difficulty"] for entry in ground_truth_results}

    get_difficulty = difficulty_map.__getitem__
    by_difficulty = defaultdict[Difficulty, list[bool]](list[bool])
    all_results = []

    for gt_result, pred_result in zip(ground_truth_results, predicted_results):
        res = pred_result["output_hash_ex"] is not None and gt_result["output_hash_ex"] == pred_result["output_hash_ex"]
        by_difficulty[get_difficulty(gt_result["question_id"])].append(res)
        all_results.append(res)

    def compute_acc_perc(result_set: list[bool]):
        return 100.0 * (sum(result_set) / len(result_set) if result_set else 1)

    simple_acc = compute_acc_perc(by_difficulty["simple"])
    moderate_acc = compute_acc_perc(by_difficulty["moderate"])
    challenging_acc = compute_acc_perc(by_difficulty["challenging"])
    all_acc = compute_acc_perc(all_results)

    return {
        "simple": simple_acc,
        "moderate": moderate_acc,
        "challenging": challenging_acc,
        "all": all_acc,
        "counts": {
            "simple": len(by_difficulty["simple"]),
            "moderate": len(by_difficulty["moderate"]),
            "challenging": len(by_difficulty["challenging"]),
            "all": len(all_results),
        },
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    add_parser_dataset_arguments(parser)
    parser.add_argument("--force", "-f", action="store_true")

    args = parser.parse_args()
    dataset: BirdDataset = args.dataset
    output_path = dataset.ground_truths_path

    if output_path.exists() and not args.force:
        logger.info("Ground truth results file already exists: %s", output_path)
        exit(1)

    results = process_ground_truth_all(dataset=dataset, output_path=output_path)

    # sanity check
    metrics = compute_ex_metrics(results, results)
    print("sanity check:", metrics)
    exit(0)
