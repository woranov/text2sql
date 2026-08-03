#!/usr/bin/env bash
set -euo pipefail

# Create data directories if they don't exist
mkdir -p "${DATA_ROOT:-/workspace}" "${QDRANT_PATH:-/workspace/qdrant_storage}"
PROJECT_SOURCE_DIR=""

# Start embedded Qdrant server in the background
echo "Starting internal Qdrant server..."
(cd /opt/qdrant &&
    QDRANT__SERVICE__API_KEY=${QDRANT_API_KEY:-} \
        QDRANT__SERVICE__HOST="0.0.0.0" \
        QDRANT__STORAGE__STORAGE_PATH="${QDRANT_PATH:-/workspace/qdrant_storage}" \
        ./qdrant) &

# Wait for Qdrant to spin up
sleep 1

if [ -d "/project" ] && [ "$(ls -A /project 2>/dev/null)" ]; then
    echo "Local mount detected at /project. Installing package..."
    pip install --no-cache-dir /project
    rm -rf /project/build
    PROJECT_SOURCE_DIR="/project"
else
    echo "No local /project mount detected. Proceeding with GitHub checkout..."

    GITHUB_REPO="${PROJECT_GITHUB_REPO:-}"
    if [ -n "${GITHUB_ACCESS_TOKEN:-}" ] && [ -n "$GITHUB_REPO" ]; then
        REPO_NAME=$(basename "${GITHUB_REPO%.git}")
        TARGET_DIR="/workspace/$REPO_NAME"

        if [ ! -d "$TARGET_DIR" ]; then
            echo "Cloning $GITHUB_REPO into $TARGET_DIR..."
            git clone "https://${GITHUB_ACCESS_TOKEN}@github.com/${GITHUB_REPO}.git" "$TARGET_DIR" || echo "WARNING: git clone failed"
        else
            echo "Repository directory $TARGET_DIR already exists."
            echo "Updating existing repository..."
            cd "$TARGET_DIR" && git pull && cd - >/dev/null || echo "WARNING: git pull failed"
        fi

        if [ -d "$TARGET_DIR" ]; then
            echo "Copying dataset files from project repo to data root..."
            cp "$TARGET_DIR/datasets/*.json" "${DATA_ROOT:-/workspace}/datasets/" || echo "WARNING: copying dataset files failed"
            echo "Installing project from GitHub in editable mode..."
            pip install --no-cache-dir -e "$TARGET_DIR" || echo "WARNING: pip install project failed"
            PROJECT_SOURCE_DIR="$TARGET_DIR"
        fi
    else
        echo "Warning: No /project mounted and no GITHUB_ACCESS_TOKEN or PROJECT_GITHUB_REPO provided. Skipping installation."
    fi
fi

# Seed the notebook from the project version installed above. The workspace is
# persistent, so never overwrite a notebook the user may already have edited.
TRAINING_NOTEBOOK_TARGET="${DATA_ROOT:-/workspace}/train-sft.ipynb"
if [ -n "$PROJECT_SOURCE_DIR" ]; then
    TRAINING_NOTEBOOK_SOURCE="$PROJECT_SOURCE_DIR/notebooks/train-sft.ipynb"
    if [ -f "$TRAINING_NOTEBOOK_SOURCE" ] && [ ! -e "$TRAINING_NOTEBOOK_TARGET" ]; then
        cp "$TRAINING_NOTEBOOK_SOURCE" "$TRAINING_NOTEBOOK_TARGET"
        echo "Created training notebook at $TRAINING_NOTEBOOK_TARGET"
    elif [ ! -f "$TRAINING_NOTEBOOK_SOURCE" ]; then
        echo "WARNING: Training notebook not found at $TRAINING_NOTEBOOK_SOURCE"
    fi
fi

export HF_HUB_ENABLE_HF_TRANSFER=1

PRELOAD_MODEL="${HF_PRELOAD_MODEL:-}"
EMBEDDING_DENSE_MODEL="${EMBEDDING_DENSE_MODEL:-}"
EMBEDDING_SPARSE_MODEL="${EMBEDDING_SPARSE_MODEL:-}"

if [ -n "${PRELOAD_MODEL}" ]; then
    echo "Pre-downloading model: $PRELOAD_MODEL" || echo "WARNING: hf download failed"
    hf download "$PRELOAD_MODEL"
fi
if [ -n "${EMBEDDING_DENSE_MODEL}" ]; then
	python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='$EMBEDDING_DENSE_MODEL').embed(['preload test'])" || echo "WARNING: fastembed preload failed"
fi
if [ -n "${EMBEDDING_SPARSE_MODEL}" ]; then
	python -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding(model_name='$EMBEDDING_SPARSE_MODEL').embed(['preload test'])" || echo "WARNING: fastembed sparse preload failed"
fi

# If a command was provided, execute it first (e.g. for local overrides)
if [ "$#" -gt 0 ]; then
    exec "$@"
fi

# Switch to the mounted workspace so interactive shells drop in the right place
cd /workspace

# If the base image provides /start.sh (Runpod base), delegate to it and let it own PID 1
if [ -x /start.sh ]; then
    echo "Found /start.sh (Runpod base image). Delegating to it..."
    exec /start.sh
else
    # Fallback for images without /start.sh (like local docker runs)
    echo "No /start.sh found. Starting JupyterLab manually..."
    cd / &&
    nohup python3 -m jupyter lab --allow-root --no-browser --port=8888 --ip=* --FileContentsManager.delete_to_trash=False --ServerApp.terminado_settings='{"shell_command":["/bin/bash"]}' --IdentityProvider.token=${JUPYTER_PASSWORD:-} --ServerApp.allow_origin=* --ServerApp.preferred_dir=/workspace &> /jupyter.log &

    echo "Container idling in the background..."
    wait
fi
