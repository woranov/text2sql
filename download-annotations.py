"""Download the source annotations for training, development and testing."""

import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

REVISION = "484f5205b1324fa14faf2d313289cfcad45c320e"
BASE_URL = f"https://raw.githubusercontent.com/uiuc-kang-lab/ReViSQL/{REVISION}/data"
FILTERED_URL = (
    "https://huggingface.co/datasets/birdsql/bird23-train-filtered/resolve/"
    "4068469807b255fcfc0816bdd520946fe460d256/data/train-00000-of-00001.jsonl"
)
SOURCES = Path(os.environ.get("DATA_ROOT", Path(__file__).resolve().parent)) / "datasets" / "sources"


def download(url: str, sha256: str) -> bytes:
    with urlopen(url, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"Unexpected contents for {url}")
    return data


def download_json(name: str, sha256: str) -> list[dict]:
    return json.loads(download(f"{BASE_URL}/{name}", sha256))


def save(name: str, rows: list[dict]) -> None:
    rows.sort(key=lambda row: int(row["question_id"]))
    path = SOURCES / name
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} questions to {path}")


def main() -> None:
    SOURCES.mkdir(parents=True, exist_ok=True)
    # The thesis partitions by database, independently of the upstream split.
    train = download_json(
        "bird-verified-train.json", "a3829a81a02299e3a0155afa1321e1a4cca58ba90645bb95a59e6b8a1de8b3ec"
    )
    val = download_json("bird-verified-val.json", "a2781fab072244928d4d4e452b626d7ee2133050353b0bba6c631159d99ed39e")
    save("revisql.json", train + val)
    # BIRD-Filtered has no question IDs. Preserve its original, zero-based line numbers.
    filtered = download(FILTERED_URL, "2ee64aa593e1adc59be7d5b9ce2395372a8ee27fdd94a3fb4d2fe09f3cd34bc8")
    (SOURCES / "bird_filtered.jsonl").write_bytes(filtered)
    print(f"Saved {len(filtered.splitlines())} BIRD-Filtered rows for internal development.")
    arcwise = download_json(
        "arcwise_plat_full.json", "d16716e3ef235819e4b71fdfa9c3d47935861ff9e8a36278e4f9f6f47cf1db0a"
    )
    save("arcwise_plat_full.json", arcwise)


if __name__ == "__main__":
    main()
