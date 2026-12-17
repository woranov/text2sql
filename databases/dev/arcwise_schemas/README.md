# Arcwise dev schema descriptions

Based on [`data/schemas`](https://github.com/uiuc-kang-lab/text_to_sql_benchmarks/tree/fe766045c55b6875a43b30e9ac7683df5582f8cf/data/schemas)
at commit `fe766045c55b6875a43b30e9ac7683df5582f8cf`.
`manifest.json` records SHA-256 checksums for the 75 upstream CSVs.
The thesis copy differs only in whitespace in 16 files.

Used by `bird-dev-arcwise` with the original BIRD dev SQLite databases.
The separate metadata cache is `databases/dev/metadata.json`.
Run this command from the repository root to regenerate it.

```sh
python -m sqlslm.bird.db_metadata --database bird-dev-arcwise --force
```
