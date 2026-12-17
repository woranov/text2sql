#!/bin/bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: download-bird.sh [-p prefix] [-u url] [-o output_dir]

  -p  Dataset prefix: dev_ (default) or train_
  -u  Override the download URL
  -o  Override the output directory
  -h  Show this help

Examples:
  ./download-bird.sh -p dev_ -o databases/dev
  ./download-bird.sh -p train_ -o databases/train

Default output paths are relative to DATA_ROOT, if set, or to this script's
project directory. Only the database archive and table metadata are used.
EOF
}

prefix="dev_"
url=""
out_dir=""
while getopts ":p:u:o:h" opt; do
    case "$opt" in
        p) prefix="$OPTARG" ;;
        u) url="$OPTARG" ;;
        o) out_dir="$OPTARG" ;;
        h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
shift "$((OPTIND - 1))"
if [ "$#" -ne 0 ]; then
    usage >&2
    exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
data_root="${DATA_ROOT:-$script_dir}"
case "$prefix" in
    dev_)
        url="${url:-https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip}"
        out_dir="${out_dir:-$data_root/databases/dev}"
        ;;
    train_)
        url="${url:-https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip}"
        out_dir="${out_dir:-$data_root/databases/train}"
        ;;
    *)
        if [ -z "$url" ] || [ -z "$out_dir" ]; then
            echo "A custom prefix requires both -u and -o." >&2
            exit 2
        fi
        ;;
esac

nested_zip="$out_dir/${prefix}databases.zip"
database_dir="$out_dir/${prefix}databases"
tables_file="$out_dir/${prefix}tables.json"

databases_present() {
    [ -d "$database_dir" ] || return 1
    if [ -f "$tables_file" ]; then
        python3 - "$tables_file" "$database_dir" <<'PY'
import json
import sys
from pathlib import Path

tables_path, database_dir = map(Path, sys.argv[1:])
tables = json.loads(tables_path.read_text(encoding="utf-8"))
database_ids = {entry["db_id"] for entry in tables}
sys.exit(not database_ids or not all((database_dir / db / f"{db}.sqlite").is_file() for db in database_ids))
PY
    else
        [ -n "$(find "$database_dir" -type f -name '*.sqlite' -print -quit)" ]
    fi
}

if databases_present; then
    echo "Database files already exist in $database_dir; skipping download."
    exit 0
fi

mkdir -p -- "$out_dir"
if [ -f "$nested_zip" ]; then
    echo "Using existing archive: $nested_zip"
    unzip -nq "$nested_zip" -d "$out_dir"
else
    temp_dir="$(mktemp -d "${TMPDIR:-/tmp}/bird-download.XXXXXX")"
    trap 'rm -rf -- "$temp_dir"' EXIT
    archive="$temp_dir/bird.zip"
    echo "Downloading $url"
    curl --fail --location --output "$archive" "$url"
    unzip -q "$archive" -d "$temp_dir/unpacked"

    nested_archive="$(find "$temp_dir/unpacked" -type f -name "${prefix}databases.zip" ! -path '*/__MACOSX/*' -print -quit)"
    if [ -z "$nested_archive" ]; then
        echo "Archive does not contain ${prefix}databases.zip." >&2
        exit 1
    fi

    tables="$(dirname -- "$nested_archive")/${prefix}tables.json"
    if [ -f "$tables" ] && [ ! -e "$tables_file" ]; then
        cp -- "$tables" "$tables_file"
    fi
    unzip -nq "$nested_archive" -d "$out_dir"
fi

if ! databases_present; then
    echo "Expected SQLite databases are missing from $database_dir." >&2
    exit 1
fi
echo "Database files are available in $database_dir."
