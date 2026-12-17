#!/usr/bin/env bash
set -euo pipefail

# Create data directories if they don't exist
mkdir -p "${DATA_ROOT:-/workspace}" "${QDRANT_PATH:-/workspace/qdrant_storage}"
PROJECT_SOURCE_DIR=""

# Start embedded Qdrant server in the background
echo "Starting internal Qdrant server..."
(
    cd /opt/qdrant
    if [[ -n "${QDRANT_API_KEY:-}" ]]; then
        export QDRANT__SERVICE__API_KEY="$QDRANT_API_KEY"
    fi
    QDRANT__SERVICE__HOST="127.0.0.1" \
        QDRANT__STORAGE__STORAGE_PATH="${QDRANT_PATH:-/workspace/qdrant_storage}" \
        ./qdrant
) &

# Wait for Qdrant to spin up
sleep 1

if [[ -f /project/pyproject.toml ]]; then
    PROJECT_SOURCE_DIR=/project
    pip install --no-cache-dir "$PROJECT_SOURCE_DIR"
elif [[ -n "${PROJECT_GITHUB_REPO:-}" ]]; then
    repo="${PROJECT_GITHUB_REPO%.git}"
    PROJECT_SOURCE_DIR="/workspace/${repo##*/}"
    (
        # Keep optional private checkout credentials out of the saved remote URL.
        if [[ -n "${GITHUB_ACCESS_TOKEN:-}" ]]; then
            auth=$(printf 'x-access-token:%s' "$GITHUB_ACCESS_TOKEN" | base64 -w0)
            export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=http.https://github.com/.extraheader
            export GIT_CONFIG_VALUE_0="Authorization: Basic $auth"
        fi
        if [[ -d "$PROJECT_SOURCE_DIR/.git" ]]; then
            git -C "$PROJECT_SOURCE_DIR" pull --ff-only
        else
            git clone "https://github.com/$repo.git" "$PROJECT_SOURCE_DIR"
        fi
    )
    pip install --no-cache-dir -e "$PROJECT_SOURCE_DIR"
else
    echo "No project mounted or PROJECT_GITHUB_REPO set. Skipping package installation."
fi

# The image can use a project mount or an editable checkout with a separate data volume.
data_root="${DATA_ROOT:-/workspace}"
if [ -n "$PROJECT_SOURCE_DIR" ] && ! [ "$PROJECT_SOURCE_DIR" -ef "$data_root" ]; then
    mkdir -p "$data_root"/{datasets,databases/train,databases/dev,synthesis}
    cp -Rn "$PROJECT_SOURCE_DIR"/datasets/. "$data_root/datasets/"
    for split in train dev; do
        cp -n "$PROJECT_SOURCE_DIR/databases/$split/"*.json "$data_root/databases/$split/"
    done
    cp -Rn "$PROJECT_SOURCE_DIR/databases/dev/arcwise_schemas" "$data_root/databases/dev/"
    cp -n "$PROJECT_SOURCE_DIR/synthesis/plans.jsonl" "$data_root/synthesis/"
fi

if [[ -n "$PROJECT_SOURCE_DIR" && -f "$PROJECT_SOURCE_DIR/notebooks/train-sft.ipynb" ]]; then
    cp -n "$PROJECT_SOURCE_DIR/notebooks/train-sft.ipynb" "$data_root/train-sft.ipynb"
fi

export HF_HUB_ENABLE_HF_TRANSFER=1
if [[ -n "${HF_PRELOAD_MODEL:-}" ]]; then
    hf download "$HF_PRELOAD_MODEL"
fi
if [[ -n "${EMBEDDING_DENSE_MODEL:-}" ]]; then
    python -c 'import os; from fastembed import TextEmbedding; TextEmbedding(model_name=os.environ["EMBEDDING_DENSE_MODEL"])' || echo "WARNING: dense preload failed"
fi
if [[ -n "${EMBEDDING_SPARSE_MODEL:-}" ]]; then
    python -c 'import os; from fastembed import SparseTextEmbedding; SparseTextEmbedding(model_name=os.environ["EMBEDDING_SPARSE_MODEL"])' || echo "WARNING: sparse preload failed"
fi

# If a command was provided, execute it first (e.g. for local overrides)
if [ "$#" -gt 0 ]; then
    exec "$@"
fi

# Switch to the mounted workspace so interactive shells drop in the right place
cd "$data_root"

# If the base image provides /start.sh (Runpod base), delegate to it and let it own PID 1
if [ -x /start.sh ]; then
    echo "Found /start.sh (Runpod base image). Delegating to it..."
    exec /start.sh
fi

# Use Jupyter's generated token unless a token was provided.
if [[ -n "${JUPYTER_PASSWORD:-}" ]]; then
    export JUPYTER_TOKEN="$JUPYTER_PASSWORD"
fi
exec python3 -m jupyter lab --allow-root --no-browser --port=8888 --ip=0.0.0.0 --ServerApp.root_dir="$data_root"
