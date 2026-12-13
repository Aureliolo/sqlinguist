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
every dev question in each language and writes `predictions-NAME.jsonl`. NAME is `base`, or the name of the model folder. It saves after every
batch and resumes from that file if it is run again in the same session.

The default languages are en, de, fr, ja, zh, es, vi and pt. Portuguese comes from the Spider-pt dev file. Every language must line up with English by index, or the run stops.

One run scores one model. Give a fine-tuned model as a Kaggle dataset. A folder with `adapter_config.json` is a LoRA adapter on Qwen3.5-4B. Any other folder is a full model. Paths are the ones the kernel sees. The dataset is mounted under `/kaggle/input`, possibly as `/kaggle/input/datasets/OWNER/SLUG`. The run stops at once with a listing of `/kaggle/input` when a path is wrong:

```
uv run pilot-kaggle push --user YOUR_KAGGLE_USER --dataset YOU/tuned --model /kaggle/input/tuned/adapter
```

Add `--single-turn` for a model trained on `train-raw.jsonl`, so the eval sends the system text inside the user turn as in training.

`--languages en,de` sets the language list. `--extra it=/kaggle/input/ours/dev_it.json` adds a language from a dataset file in the Spider dev shape, and can be repeated. A Kaggle session stops after 12 hours. To continue a cut-off run, attach the partial file as a dataset and add `--resume /kaggle/input/partial/predictions-NAME.jsonl`. It must carry the same name, and finished questions are not repeated.

Pull the output once the run has finished:

```
uv run pilot-kaggle pull --user YOUR_KAGGLE_USER --out out
```

Summarise:

```
uv run pilot-summary out/predictions-base.jsonl
uv run pilot-summary --compare out/predictions-base.jsonl out/predictions-tuned.jsonl
```

This prints accuracy per language with a paired bootstrap 95% interval over question ids, the gap to
English, and the median seconds per question. Seconds are the batch time divided by the batch size, including any failed attempts before a split, and the median covers the same questions as accuracy. The last column counts questions scored wrong because they ran out of GPU memory even alone.
`--compare` gives per language the tuned minus base accuracy with a paired bootstrap 95% interval, the questions only one model got right and an exact McNemar p.

Add `--by-hardness DEV_JSON` to `--compare` for a table of base and tuned accuracy per language and Spider hardness level (easy, medium, hard, extra), with the question count and a paired bootstrap 95% interval of the difference. `DEV_JSON` is MultiSpider's English dev file. Download `https://huggingface.co/datasets/dreamerdeo/multispider/resolve/main/dataset/multispider/with_english_value/dev_en.json` (the `DATASET_URL` in `src/sqlpilot/pilot.py` plus that path). Its parsed `sql` gives the level. Questions are matched by index within a language.

```
uv run pilot-summary --compare out/predictions-base.jsonl out/predictions-tuned.jsonl --by-hardness dev_en.json
```

## Charts

The charts need matplotlib, which is in the `charts` dependency group (synced by default). One command writes `accuracy.png` (base and tuned per language on the questions both files answered, with 95% interval whiskers) and `hardness.png` (tuned minus base per hardness level for each language, with paired 95% interval whiskers). Languages given in `--machine-made` (default `it,hi`) are hatched, grouped after a gap and labelled machine-translated.

```
uv run pilot-charts out/predictions-base.jsonl out/predictions-tuned.jsonl --dev-json dev_en.json --out charts
```

## Demo page

One command writes `index.html`, a single static page with an overview and one view per language. Each language shows up to 8 questions the tuned model gets right and the base model wrong (shortest question first, ties by id) and 2 that both get wrong. Each view shows its own language's questions, found as `pilot-kaggle` finds them: under `--data` (default as in the pilot, downloaded if missing) or from `--extra LANG=PATH`, for example `--extra it=dev_it.json`. A language the web source lacks (`it`, `hi`) needs its `--extra`, or the command stops with a message naming it. A question id missing there shows the English text from `DEV_JSON`, marked "English text".

```
uv run pilot-demo out/predictions-base.jsonl out/predictions-tuned.jsonl --dev-json dev_en.json --out demo
```

## Short rerun

`--limit N` scores a seeded sample of N question indices. The same indices are used in every language and every run, so base and tuned stay paired. `pilot-kaggle push --limit N` forwards it.

## Build the training data

`sqlpilot-data` builds the translated Spider train set. Every path is an argument and nothing calls the network.

```
uv run sqlpilot-data filter --spider SPIDER_DIR --out filtered.jsonl --test-set NAME=dev.json
uv run sqlpilot-data select --rows filtered.jsonl --out picked.jsonl --count 2500 --seed 0
uv run sqlpilot-data job --rows picked.jsonl --out job.jsonl
uv run sqlpilot-data join --rows picked.jsonl --translated translated.jsonl --out joined.jsonl
uv run sqlpilot-data export --spider SPIDER_DIR --rows picked.jsonl --joined joined.jsonl --out-dir export
```

`filter` needs at least one `--test-set NAME=PATH`, and each name may be used once. It fails if a train database is in any test set. It drops rows whose gold SQL errors, returns no row, returns only NULL or runs over 5 seconds, and prints the counts. `select` samples across database and Spider hardness. `job` writes the upload (`row_id`, `prompt`) and `job.params.json`. Each gold SQL literal that is a whole word in the question becomes a placeholder `[V1]`, `[V2]`, longest literal first, so the service cannot translate it. Upload it with `row_id` as the completion column and `prompt` as the prompt column, in raw processing mode. `join` reads the Adaption translate download as it is (`original_completion` is the row id, `target_language_code` the language, `original_prompt` the translation) and skips its `original` rows. `join` rebuilds the placeholders from the rows file, drops a row that lost one or holds an unknown one (`placeholder_lost`), and puts each value back as the English question wrote it. It drops a row with a null prompt or language (`missing_value`), and a row that is empty, unchanged or in the wrong script for ja, zh or hi. It also drops a row that loses a gold SQL literal or a code-like identifier from the English question. It prints a table with kept, missing and dropped rows per language. `export` writes `train.jsonl` and an `audit-LANG.jsonl` of 100 rows per language. It also writes `train-raw.jsonl` for AutoScientist's raw upload: map `prompt` to prompt and `completion` to completion. The prompt is the system text, a blank line, then the user message the eval builds, and the completion is the gold SQL in a ```sql block. `--holdout-dbs N` moves the rows of N databases, chosen by a fixed seed, from both train files into `holdout-raw.jsonl`.

## Licence

Code is MIT. MultiSpider is distributed under a Creative Commons licence (the dataset card says
`cc`). Spider is listed as cc-by-sa-4.0 on Hugging Face. Qwen3.5-4B is Apache-2.0.

## Release the training set

```
uv run sqlpilot-data release --rows picked.jsonl --joined full-joined.jsonl --dev-en dev_en.json --dev-extra it=dev_it.json --dev-extra hi=dev_hi.json --out release
```

Writes `data/train.jsonl`, `data/dev_it.jsonl`, `data/dev_hi.jsonl` and a `README.md` dataset card for Hugging Face. Rows whose question is still English carry `english_fallback`. It stops when a dev database is also in the train rows or a `--dev-extra` code is not a known language, and it clears `release/data` before writing. The card does not claim the gold queries were run: that is the `filter` step.
