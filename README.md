<h1 align="center">Training Iterative Reasoning for LLM-Based Text-to-SQL Tasks</h1>

<p align="center"><small><a href="doc/thesis.pdf">Thesis (PDF)</a></small></p>

<hr>

Code, data splits, and evaluation notebooks for comparing four tool configurations (`all-tools`, `schema-only`, `sql-only`, `no-tools`) in iterative LLM-based text-to-SQL reasoning with `Qwen3.5-9B`.

## Main results

Execution accuracy (`EX%@7`, seven-candidate majority vote) on **Arcwise-Plat-Full** (498 questions) for the best-performing configuration (**SQL-only**, `Qwen3.5-9B`):

| Model | EX%@7 | vs. Base |
| --- | ---: | ---: |
| Base (default prompt) | 78.92% | — |
| Base (comprehensive prompt) | 80.72% | +1.81 pp |
| Fine-tuned (default prompt) | 84.14% | +5.22 pp |
| **Fine-tuned (comprehensive prompt)** | **86.14%** | **+7.23 pp** |
| ReViSQL-30B-A3B (5 candidates, published) | 86.21% | — |

## Setup

Requires Python 3.12. Run commands from the repository root:

```bash
uv sync --group local
source .venv/bin/activate
python download-annotations.py
./download-bird.sh -p dev_ -o databases/dev
./download-bird.sh -p train_ -o databases/train
```

Copy [.env.example](.env.example) to `.env` and set only the credentials you need (`OPENROUTER_API_KEY` for teacher synthesis, `OPENAI_API_KEY` for error classification, and optionally `WANDB_API_KEY` for training logs — pass `--report-to none` to disable).

- `download-annotations.py` downloads and SHA-256-verifies pinned releases of [ReViSQL and Arcwise-Plat-Full](https://github.com/uiuc-kang-lab/ReViSQL/tree/484f5205b1324fa14faf2d313289cfcad45c320e/data) and [BIRD-Filtered](https://huggingface.co/datasets/birdsql/bird23-train-filtered/tree/4068469807b255fcfc0816bdd520946fe460d256) into `datasets/sources/`. Loaders apply [dataset_patches.json](datasets/dataset_patches.json) in memory.
- `download-bird.sh` extracts BIRD SQLite databases into `databases/dev/dev_databases/` and `databases/train/train_databases/`. Training/development uses [BIRD-Filtered column descriptions](https://huggingface.co/datasets/birdsql/bird23-train-filtered/blob/main/train_column_meaning.json) ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)); testing uses [Arcwise schema descriptions](databases/dev/arcwise_schemas/README.md).
- Modules and notebooks resolve paths relative to `DATA_ROOT` (defaults to the repository root locally, or `/workspace` in the Runpod [Dockerfile](Dockerfile) image with Qdrant and Jupyter).

### Data splits

| Split | Questions | Source | Inference flag |
| --- | ---: | --- | --- |
| Training synthesis | 1,943 | ReViSQL | |
| Validation | 499 | 165 ReViSQL + 334 BIRD-Filtered | `--split validation` |
| Checkpoint selection | 200 | 66 ReViSQL + 134 BIRD-Filtered | `--split selection` |
| Test | 498 | Arcwise-Plat-Full | `--split test` (default) |

Twelve BIRD training databases are held out for internal development (validation and checkpoint selection). [splits.json](datasets/splits.json) defines split membership and exclusions; `datasets/results/` stores reference execution hashes.

## Project structure

| Path | Purpose |
| --- | --- |
| [src/sqlslm/bird/](src/sqlslm/bird/) | Question loaders, splits, SQLite access, schemas, and reference results |
| [src/sqlslm/agent/](src/sqlslm/agent/) | Tool conditions, prompts, schema rendering, retrieval, and tool execution |
| [src/sqlslm/synthesis/](src/sqlslm/synthesis/) | Teacher agents, query plans, grading, and corpus assembly |
| [src/sqlslm/training/](src/sqlslm/training/) | Tokenization, loss weighting, and LoRA fine-tuning |
| [src/sqlslm/inference/](src/sqlslm/inference/) | vLLM trajectory generation (base model or LoRA adapter) |
| [src/sqlslm/evaluation/](src/sqlslm/evaluation/) | Execution scoring, majority voting, and error classification |
| `datasets/` | Split definitions, patches, reference hashes, and downloaded sources |
| `databases/` | BIRD SQLite databases and schema metadata (`train/` and `dev/`) |
| `synthesis/` | Tracked `plans.jsonl` and local teacher traces / assembled corpora |
| `notebooks/` | Training, inference, and evaluation analysis notebooks |
| [doc/](doc/) | Anonymized LaTeX thesis source and compiled [thesis.pdf](doc/thesis.pdf) |

## Workflow

### 1. Teacher synthesis & training corpus

Each question goes through query decomposition (`synthesis/plans.jsonl`), schema linking, and SQL generation using one of `--all-tools`, `--schema-only`, `--sql-only`, or `--no-tools` (schema tools: `search`, `get_column_info`; SQL tool: `run_sql`):

```bash
python -m sqlslm.synthesis.batch --sql-only
python -m sqlslm.synthesis.assemble_dataset --sql-only
```

Assembled training corpora live at `synthesis/batch_outputs/<condition>/fine_tuning_traces.jsonl`:

- **all-tools:** `synthesis/batch_outputs/all-tools/fine_tuning_traces.jsonl`
- **sql-only:** `synthesis/batch_outputs/sql-only/fine_tuning_traces.jsonl`
- **schema-only:** `synthesis/batch_outputs/schema-only/fine_tuning_traces.jsonl`
- **no-tools:** `synthesis/batch_outputs/no-tools/fine_tuning_traces.jsonl`

### 2. Fine-tuning & evaluation

- **Fine-tuning:** [notebooks/train-sft.ipynb](notebooks/train-sft.ipynb) or `python -m sqlslm.training.train_sft` (assistant-only loss, 2× weight on the final assistant turn and `<reasoning>`/`<answer>` tags).
- **Inference:** [notebooks/run-eval.ipynb](notebooks/run-eval.ipynb) or `python -m sqlslm.inference.run_sft_eval` (`--system-prompt-preset sft|comprehensive`, `--num-candidates`).
- **Scoring & analysis:** `python -m sqlslm.evaluation.eval_trajectories <run-dir>`, `python -m sqlslm.evaluation.classify_errors`, [notebooks/internal-dev-evals.ipynb](notebooks/internal-dev-evals.ipynb), and [notebooks/full-eval.ipynb](notebooks/full-eval.ipynb).

## CLI reference

All entry points support `--help`.

| Command | Purpose |
| --- | --- |
| `python -m sqlslm.bird.db_metadata --database bird-train --force` | Rebuild training/dev database metadata |
| `python -m sqlslm.bird.db_metadata --database bird-dev-arcwise --force` | Rebuild test database metadata |
| `python -m sqlslm.bird.ground_truths --force` | Recompute Arcwise reference execution hashes |
| `python -m sqlslm.synthesis.decomposition` | Generate query decomposition plans |
| `python -m sqlslm.synthesis.schema_linking -q <id>` | Run schema linking for one question |
| `python -m sqlslm.synthesis.sql_generation -q <id>` | Run SQL generation for one question |
| `python -m sqlslm.synthesis.batch` | Generate and grade teacher trajectories in batches |
| `python -m sqlslm.synthesis.assemble_dataset` | Assemble accepted traces into a training JSONL |
| `python -m sqlslm.training.train_sft` | Fine-tune a Qwen3.5-9B LoRA adapter |
| `python -m sqlslm.inference.run_sft_eval` | Generate evaluation trajectories with vLLM |
| `python -m sqlslm.evaluation.eval_trajectories` | Score saved trajectories and compute majority votes |
| `python -m sqlslm.evaluation.classify_errors` | Classify incorrect predictions |
