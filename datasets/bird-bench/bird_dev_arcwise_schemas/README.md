# Arcwise dev schema descriptions

Verbatim snapshot of [`data/schemas`](https://github.com/uiuc-kang-lab/text_to_sql_benchmarks/tree/fe766045c55b6875a43b30e9ac7683df5582f8cf/data/schemas)
at commit `fe766045c55b6875a43b30e9ac7683df5582f8cf`. `manifest.json` records SHA-256 checksums for all 75 source files.

Used by `BIRD_DB_DEV_ARCWISE` with the original BIRD dev SQLite databases.
The separate metadata cache is `datasets/bird-dev-arcwise-db-meta.json`.
Regenerate it from the repository root with:

```sh
python -m sqlslm.bird.db_metadata --database dev-arcwise --force
```

`BIRD_DEV_ARCWISE_FULL` uses this schema snapshot with `arcwise_plat_full.json`.
`BIRD_DEV_ARCWISE` remains the historical dataset using original BIRD descriptions
(`bird-dev`). The evaluation notebook keeps `arcwise-dev` for that version and
offers `arcwise-dev-full` for the corrected schemas (`bird-dev-arcwise`). The new
dataset name `bird-dev-arcwise-full` also separates processed outputs and
ground-truth caches from the historical dataset.
