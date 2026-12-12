# sqlpilot

Measurement pilot for a multilingual text-to-SQL model. It runs base Qwen3.5-4B on
MultiSpider dev (the `with_English_value` variant, built on Spider's SQLite databases) and reports
execution accuracy per language and seconds per question on a Kaggle T4.

The system prompt, user template and schema text match a public Qwen3.5 Spider benchmark, so the
English score can be checked against it (the benchmark reports 77.08 on the Spider dev set).
Scoring follows the execution check of Spider's test-suite-sql-eval, on the original database only.

Where the pilot still differs from the benchmark:

- The questions are MultiSpider's English file. It is identical to the benchmark's 1,034
  validation questions, with the same gold SQL and db_id.
- The schema text is read from each database's `sqlite_master`. It is identical to the
  benchmark's `schema_raw` for all 20 Spider dev databases, including `sqlite_sequence` where a
  database has one.
- Extraction cuts at the first statement end outside string literals and strips comments. The
  benchmark only collapses whitespace and strips a trailing semicolon, so a reply with two
  statements is scored on its first here and as a whole there.
- Generation is batched, left-padded FP16 greedy decoding. A batch that runs out of memory is split,
  which can change a greedy output a little, so reruns need not match exactly.

## Gate

```
uv run poe gate
```

Runs ruff, the format check, pyright strict, ty, vulture and pytest. Torch and transformers are not
local dependencies. They are installed inside the Kaggle notebook only.

## Run the pilot

Push, with a Kaggle API token in `KAGGLE_API_TOKEN` and your Kaggle user name:

```
uv run pilot-kaggle push --user YOUR_KAGGLE_USER
```

The kernel is private, uses a T4 GPU and has internet on. It downloads the model and the data, runs
every dev question in each language (en, de, fr, ja, zh) and writes `predictions.jsonl`. It saves after every
batch and resumes from that file if it is run again in the same session.

Pull the output once the run has finished:

```
uv run pilot-kaggle pull --user YOUR_KAGGLE_USER --out out
```

Summarise:

```
uv run pilot-summary out/predictions.jsonl
uv run pilot-summary out/predictions.jsonl --compare other/predictions.jsonl
```

This prints accuracy per language with a paired bootstrap 95% interval over question ids, the gap to
English, and the median seconds per question. Seconds are the batch time divided by the batch size, including any failed attempts before a split, and the median covers the same questions as accuracy. The last column counts questions scored wrong because they ran out of GPU memory even alone.
`--compare` adds an exact McNemar test per language against a second predictions file.

## Build the training data

`sqlpilot-data` builds the translated Spider train set. Every path is an argument and nothing calls the network.

```
uv run sqlpilot-data filter --spider SPIDER_DIR --out filtered.jsonl --test-set NAME=dev.json
uv run sqlpilot-data select --rows filtered.jsonl --out picked.jsonl --count 2500 --seed 0
uv run sqlpilot-data job --rows picked.jsonl --out job.jsonl
uv run sqlpilot-data join --rows picked.jsonl --translated translated.jsonl --out joined.jsonl
uv run sqlpilot-data export --spider SPIDER_DIR --rows picked.jsonl --joined joined.jsonl --out-dir export
```

`filter` needs at least one `--test-set NAME=PATH`, and each name may be used once. It fails if a train database is in any test set. It drops rows whose gold SQL errors, returns no row, returns only NULL or runs over 5 seconds, and prints the counts. `select` samples across database and Spider hardness. `job` writes the upload (`row_id`, `prompt`) and `job.params.json`. `join` reads translated rows with `row_id`, `language` and `prompt`. It drops a row that is empty, unchanged or in the wrong script for ja, zh or hi. It also drops a row that loses a gold SQL literal or a code-like identifier from the English question. It prints a table with kept, missing and dropped rows per language. `export` writes `train.jsonl` and an `audit-LANG.jsonl` of 100 rows per language.

## Licence

Code is MIT. MultiSpider is distributed under a Creative Commons licence (the dataset card says
`cc`). Spider is listed as cc-by-sa-4.0 on Hugging Face. Qwen3.5-4B is Apache-2.0.
