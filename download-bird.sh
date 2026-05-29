#!/bin/bash

# ./download-bird.sh \
#   -u "https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip" \
#   -o "datasets/bird-bench/bird_train_original" \
#   -p "train_"

# ./download-bird.sh \
#   -u "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip" \
#   -o "datasets/bird-bench/bird_dev_20240627" \
#   -p "dev_"

# Exit immediately if a command exits with a non-zero status
set -e

# --- Default Values ---
URL="https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"
OUT_DIR="datasets/bird-bench/bird_dev_20240627"
PREFIX="dev_"
# ----------------------

# Function to display usage help
usage() {
    echo "Usage: $0 [-u url] [-o out_dir] [-p prefix]"
    echo "  -u : Download URL (default: $URL)"
    echo "  -o : Name of the final output directory (default: $OUT_DIR)"
    echo "  -p : Prefix for the nested database files, e.g., 'train_' or 'dev_' (default: $PREFIX)"
    exit 1
}

# Parse command line arguments
while getopts "u:o:p:h" opt; do
    case "${opt}" in
        u) URL="${OPTARG}" ;;
        o) OUT_DIR="${OPTARG}" ;;
        p) PREFIX="${OPTARG}" ;;
        h) usage ;;
        *) usage ;;
    esac
done

# Derive local zip name and dynamic nested paths
ZIP_FILE=$(basename "$URL")
TMP_DIR="tmp_extract"
NESTED_ZIP_NAME="${PREFIX}databases.zip"
TARGET_DB_DIR_NAME="${PREFIX}databases"

echo "Configuration Summary:"
echo "  URL:       $URL"
echo "  Output:    $OUT_DIR"
echo "  Prefix:    $PREFIX"
echo "----------------------------------------"

# 1. Check if the main zip or final directory already exists
if [ -d "$OUT_DIR" ]; then
    echo "Output directory '$OUT_DIR' already exists. Skipping main download and extraction."
else
    if [ -f "$ZIP_FILE" ]; then
        echo "Found local copy of $ZIP_FILE. Skipping download."
    else
        echo "Downloading $ZIP_FILE..."
        curl -L -O "$URL"
    fi

    echo "Creating temporary extraction directory..."
    mkdir -p "$TMP_DIR"

    echo "Extracting main zip file..."
    unzip -q "$ZIP_FILE" -d "$TMP_DIR"

    # Find the single top-level folder inside the zip
    INNER_FOLDER=$(find "$TMP_DIR" -maxdepth 1 -mindepth 1 -type d | head -n 1)

    if [ -z "$INNER_FOLDER" ]; then
        echo "Error: Could not find the expected top-level folder inside the zip."
        exit 1
    fi

    echo "Renaming and moving folder to '$OUT_DIR'..."
    mv "$INNER_FOLDER" "$OUT_DIR"

    # Clean up the temporary directory and downloaded zip
    rm -rf "$TMP_DIR"
    rm -f "$ZIP_FILE"
fi

# 2. Handle the nested database zip dynamically
NESTED_ZIP="$OUT_DIR/$NESTED_ZIP_NAME"
TARGET_DB_DIR="$OUT_DIR/$TARGET_DB_DIR_NAME"

# Check if the target database directory is already populated
if [ -d "$TARGET_DB_DIR" ] && [ "$(ls -A "$TARGET_DB_DIR" 2>/dev/null)" ]; then
    echo "Target database directory '$TARGET_DB_DIR' already exists and is not empty. Skipping nested extraction."
elif [ -f "$NESTED_ZIP" ]; then
    echo "Found nested $NESTED_ZIP_NAME. Extracting..."
    mkdir -p "$TARGET_DB_DIR"
    unzip -q "$NESTED_ZIP" -d "$TARGET_DB_DIR"

    # Check for the extra redundant folder layer inside (e.g., dev_databases/dev_databases/)
    REDUNDANT_INNER_DIR="$TARGET_DB_DIR/$TARGET_DB_DIR_NAME"
    if [ -d "$REDUNDANT_INNER_DIR" ]; then
        echo "Flattening double-folder structure inside $TARGET_DB_DIR..."

        # Move all contents of the inner folder up one level securely
        FLATTEN_TMP="${TARGET_DB_DIR}_flatten_tmp"
        mv "$REDUNDANT_INNER_DIR" "$FLATTEN_TMP"
        rm -rf "$TARGET_DB_DIR"
        mv "$FLATTEN_TMP" "$TARGET_DB_DIR"
    fi

    echo "Cleaning up nested zip file..."
    rm -f "$NESTED_ZIP"
else
    echo "Note: Neither $NESTED_ZIP_NAME nor an extracted '$TARGET_DB_DIR' folder was found."
fi

echo "Process complete! Checking '$OUT_DIR'..."
ls -F "$OUT_DIR"
