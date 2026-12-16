# Commands

Every command that rebuilds the data, runs the scores and writes the release texts.

Install with uv, then run the gate. It runs ruff, the format check, pyright strict, ty, vulture and pytest. Torch and transformers are not local dependencies. They are installed inside the Kaggle notebook only.

```
uv sync
uv run poe gate
```

## Build the training data

`sqlpilot-data` builds the training data. Every path is an argument and nothing calls the network. The model trains on the v2 file from `build`, which combines Spider, BIRD and SynSQL-2.5M. The older commands below (`filter` to `release`) build the translated Spider part and the dataset release.

```
uv run sqlpilot-data bird-select --train BIRD_TRAIN.json --databases BIRD_DB_DIR --dev BIRD_DEV.json --out bird-picked.jsonl
uv run sqlpilot-data bird-job --rows bird-picked.jsonl --out bird-job.jsonl
uv run sqlpilot-data bird-join --rows bird-picked.jsonl --translated bird-translated.jsonl --out bird-joined.jsonl
uv run sqlpilot-data build --spider SPIDER_DIR --spider-joined joined.jsonl --spider-english picked.jsonl --bird BIRD_TRAIN.json --bird-db BIRD_DB_DIR --synsql SYNSQL.json --synsql-db SYNSQL_DB_DIR --spider-dev dev.json --bird-dev BIRD_DEV.json --bird-translated bird-joined.jsonl --out-dir v2
```

- `bird-select` picks the hardest BIRD train questions that run, skipping dev databases.
- `bird-job` and `bird-join` translate those questions and check the translations like `job` and `join` do.
- `build` writes the v2 training file and its manifest, and refuses rows from any test database.

```
uv run sqlpilot-data filter --spider SPIDER_DIR --out filtered.jsonl --test-set NAME=dev.json
uv run sqlpilot-data select --rows filtered.jsonl --out picked.jsonl --count 2500 --seed 0
uv run sqlpilot-data job --rows picked.jsonl --out job.jsonl
uv run sqlpilot-data join --rows picked.jsonl --translated translated.jsonl --out joined.jsonl
uv run sqlpilot-data export --spider SPIDER_DIR --rows picked.jsonl --joined joined.jsonl --out-dir export
uv run sqlpilot-data release --rows picked.jsonl --joined joined.jsonl --dev-en dev_en.json --dev-extra it=dev_it.json --dev-extra hi=dev_hi.json --out release
uv run sqlpilot-data release-v2 --live release --training training.json --out release-v2
```

- `filter` needs at least one `--test-set NAME=PATH`, and each name may be used once. It fails if a train database is in any test set. It drops rows whose gold SQL errors, returns no row, returns only NULL or runs over 5 seconds, and prints the counts.
- `select` samples across database and Spider hardness.
- `job` writes the upload (`row_id`, `prompt`) and `job.params.json`. Each gold SQL literal that is a whole word in the question becomes a placeholder `[V1]`, `[V2]`, longest literal first, so the service cannot translate it. Upload it with `row_id` as the completion column and `prompt` as the prompt column, in raw processing mode.
- `join` reads the translation download as it is (`original_completion` is the row id, `target_language_code` the language, `original_prompt` the translation) and skips its `original` rows. It rebuilds the placeholders from the rows file and puts each value back as the English question wrote it. It drops a row that lost a placeholder or holds an unknown one, a row with a null prompt or language, and a row that is empty, unchanged or in the wrong script for ja, zh or hi. It also drops a row that loses a gold SQL literal or a code-like identifier from the English question. It prints a table with kept, missing and dropped rows per language.
- `export` writes `train.jsonl` and an `audit-LANG.jsonl` of 100 rows per language. It also writes `train-raw.jsonl` for a raw prompt and completion upload. The prompt is the system text, a blank line, then the user message the eval builds. The completion is the gold SQL in a ```sql block. `--holdout-dbs N` moves the rows of N databases, chosen by a fixed seed, from both train files into `holdout-raw.jsonl`.
- `release` writes `data/train.jsonl`, `data/dev_it.jsonl`, `data/dev_hi.jsonl` and a `README.md` dataset card for Hugging Face. Rows whose question is still English carry `english_fallback`. It stops when a dev database is also in the train rows or a `--dev-extra` code is not a known language, and it clears `release/data` before writing.
- `release-v2` copies a `release` folder and adds a `v2` config with the rows the model was trained on (source, language, db_id, licence, prompt, completion). It writes a card with the sources, licences and rows per language. It stops if a row comes from formula_1 or has a licence without a known id.

## Train

Training runs on Adaption's AutoScientist, outside this repo. Upload `train-raw.jsonl` in raw mode, mapping `prompt` to prompt and `completion` to completion. The model is a LoRA adapter on Qwen3.5-4B with rank 16, alpha 32, 1 epoch and learning rate 3e-4. Because the training prompt holds the system text in the user turn, evaluate it with `--single-turn`.

## Evaluate on Kaggle

Push needs a Kaggle API token in `KAGGLE_API_TOKEN` and your Kaggle user name. The kernel uses a T4 GPU and has internet on. It is private unless you add `--public`. It downloads the model and the data, runs every dev question in each language and writes `predictions-NAME.jsonl`. NAME is `base`, the name of the model folder, or the Hub id of a `--hub-model` with `/` written as `--`. It saves after every batch and resumes from that file if it is run again in the same session.

Run the base model:

```
uv run pilot-kaggle push --user YOUR_KAGGLE_USER
```

Run a tuned model. Give it as a Kaggle dataset. A folder with `adapter_config.json` is a LoRA adapter on Qwen3.5-4B. Any other folder is a full model. Paths are the ones the kernel sees, under `/kaggle/input`, possibly as `/kaggle/input/datasets/OWNER/SLUG`. The run stops at once with a listing of `/kaggle/input` when a path is wrong.

```
uv run pilot-kaggle push --user YOUR_KAGGLE_USER --dataset YOU/tuned --model /kaggle/input/tuned/adapter --single-turn --extra it=/kaggle/input/ours/dev_it.jsonl --extra hi=/kaggle/input/ours/dev_hi.jsonl
```

For a quick check, add `--limit N`. It scores a seeded sample of N question indices. The same indices are used in every language and every run, so base and tuned stay paired. Add `--public` to publish the kernel, for example a short public rerun that anyone can open:

```
uv run pilot-kaggle push --user YOUR_KAGGLE_USER --dataset YOU/tuned --model /kaggle/input/tuned/adapter --single-turn --limit 50 --public --slug sqlinguist-check
```

To score a causal LM from the Hugging Face Hub as it is, give its id. It needs no dataset:

```
uv run pilot-kaggle push --user YOUR_KAGGLE_USER --hub-model seeklhy/OmniSQL-7B
```

Other flags:

- `--languages en,de` sets the language list. The default is en, de, fr, ja, zh, es, vi and pt. Every language must line up with English by index, or the run stops.
- `--extra it=/kaggle/input/ours/dev_it.json` adds a language from a dataset file in the Spider dev shape, and can be repeated. Use it for it and hi. A file ending in `.jsonl` is read as JSON Lines, so the released `data/dev_it.jsonl` and `data/dev_hi.jsonl` from the dataset work as they are. Upload them as a Kaggle dataset first.
- `--prompt-version v1|v2` picks the system text and schema format. The default is v2. Pass `--prompt-version v1` to score a model trained on the v1 prompt,.
- `--slug SLUG` names the kernel.
- A Kaggle session stops after 12 hours. To continue a cut-off run, attach the partial file as a dataset and add `--resume /kaggle/input/partial/predictions-NAME.jsonl`. It must carry the same name, and finished questions are not repeated.

Pull the output once the run has finished:

```
uv run pilot-kaggle pull --user YOUR_KAGGLE_USER --out out
```

## BIRD dev

BIRD dev (1,534 English questions, 11 SQLite databases) runs through the same kernel. Upload the unpacked dev folder (`dev.json` and the databases) as a private Kaggle dataset, then run one model per command. The kernel finds each `DB/DB.sqlite` under the given path. The question evidence is the hint, and a prediction is correct when it returns the same set of rows as the gold query. Rows carry the language `bird`.

```
uv run pilot-kaggle push --user YOUR_KAGGLE_USER --dataset YOUR_KAGGLE_USER/bird-dev --bird /kaggle/input/bird-dev --hub-model seeklhy/OmniSQL-7B --slug bird-omnisql
```

Pull each run, then add `--bird LABEL=PATH` (repeatable) to `sqlpilot-card`. The labels `Qwen3.5-4B` and `SQLinguist-4B` are the two models in the BIRD row and the comparison table. BIRD rows never enter the Spider numbers.

## Scoring on a local GPU

The same `pilot.py` runs on a local NVIDIA GPU with at least 14 GB free. The `gpu` dependency group adds CUDA torch (Windows wheels come from the PyTorch index), the pinned transformers and peft, and accelerate. The normal gate never installs it.

```
uv sync --group gpu
export HF_HOME=CACHE_DIR USE_HUB_KERNELS=0 CC=PATH_TO_CL_EXE
uv run --group gpu python src/sqlpilot/pilot.py --data DATA --languages en --extra en=DATA/multispider/dev_en.json --single-turn --limit 64 --batch-size 32 --output out-local
uv run --group gpu python src/sqlpilot/pilot.py --bird BIRD_DEV --single-turn --limit 20 --batch-size 10 --output out-local
```

- `DATA` holds `spider/database` and `multispider/with_english_value`, as on Kaggle. A language file can be passed with `--extra` instead of downloaded.
- `HF_HOME` is where model weights are cached. `USE_HUB_KERNELS=0` stops transformers fetching hub kernels that need triton, which Windows lacks.
- `--dtype float16` is the default and gives the Kaggle predictions. `--dtype bfloat16` is for GPUs where that is wanted, and changes a few predictions.
- Qwen3.5 uses flash-linear-attention through triton. On Windows `CC` must be the full path of MSVC's `cl.exe` (Visual Studio Build Tools), since triton's bundled compiler cannot build against Python 3.15 and MinGW gcc fails on triton's `\\?\` paths. The first run compiles kernels and is slow. causal-conv1d has no Windows wheel and stays on its PyTorch fallback.
- Batch sizes that fit a 24 GB card: 32 for Spider (a request for 64 is halved) and 10 for BIRD. BIRD at 20 fails to allocate.

## Summarise, chart and publish

```
uv run pilot-summary out/predictions-base.jsonl
uv run pilot-summary --compare out/predictions-base.jsonl out/predictions-tuned.jsonl
uv run pilot-summary --compare out/predictions-base.jsonl out/predictions-tuned.jsonl --by-hardness dev_en.json
uv run pilot-demo out/predictions-base.jsonl out/predictions-tuned.jsonl --dev-json dev_en.json --extra it=dev_it.jsonl --extra hi=dev_hi.jsonl --out demo
uv run sqlpilot-card out/predictions-base.jsonl out/predictions-tuned.jsonl --dev-json dev_en.json --training training.json --hf-dataset HF_DATASET_ID --license LICENSE_ID --model-id MODEL_ID --dataset-card DATASET_README --out card
uv run sqlpilot-release-text out/predictions-base.jsonl out/predictions-tuned.jsonl --dev-json dev_en.json --training training.json --readme README.md --submission submission.md
```

- `pilot-summary` prints accuracy per language with a paired bootstrap 95% interval over question ids, the gap to English, and the median seconds per question. Seconds are the batch time divided by the batch size, including any failed attempts before a split. The last column counts questions scored wrong because they ran out of GPU memory even alone.
- `--compare` gives per language the tuned minus base accuracy with a paired bootstrap 95% interval, the questions only one model got right and an exact McNemar p.
- `--by-hardness` adds base and tuned accuracy per language and Spider hardness level (easy, medium, hard, extra). `dev_en.json` is MultiSpider's English dev file, `dataset/multispider/with_english_value/dev_en.json` in the `dreamerdeo/multispider` dataset on Hugging Face.
- `pilot-demo` writes one static `index.html`: a takeaway, an overview of the paired gain per language, and one view per language. Each view gives its counts (fixed, broken, both wrong) and a seeded random sample of examples: fixed and broken questions in about their real ratio, plus 2 that both get wrong. Duplicates and decoding glitches are left out. `--base-name`, `--tuned-name`, `--model-url`, `--code-url`, `--dataset-url` and `--notebook-url` name the models and add links. A language the web source lacks (it, hi) needs `--extra LANG=PATH`.
- `sqlpilot-card` writes the Hugging Face model card (`README.md`) with its two charts, `accuracy.png` and `hardness.png`. They need the `charts` dependency group, which is synced by default. Its `--training` file is a JSON dict with a `train_file` key (a JSONL of rows with `source`, `language` and `db_id`, relative to the JSON's folder), and the card is refused when the training rows share a database with dev. `--dataset-card` gives the data licence. `--previous` adds the first release, and `--bird LABEL=PATH` (repeatable) adds BIRD dev. `--bird-dev` adds BIRD dev's databases to the overlap check. `--base-gpu` and `--tuned-gpu` say where each model was decoded. `--code-url`, `--demo-url` and `--notebook-url` add links, and `--adapter-subfolder` adds the adapter-only snippet.
- `sqlpilot-release-text` writes the repository `README.md` and the submission draft from the same files. Copy `accuracy.png` from the card folder to `docs/accuracy.png`.

## How the harness differs from the benchmark

The system prompt, user template and schema text match a public Qwen3.5 Spider benchmark, so the English score can be checked against it. The benchmark reports 77.08 on the Spider dev set. Scoring follows the execution check of Spider's test-suite-sql-eval, on the original database only.

Where this harness still differs from the benchmark:

- The questions are MultiSpider's English file (the `with_English_value` variant, built on Spider's SQLite databases). It is identical to the benchmark's 1,034 validation questions, with the same gold SQL and db_id.
- The schema text is read from each database's `sqlite_master`. It is identical to the benchmark's `schema_raw` for all 20 Spider dev databases, including `sqlite_sequence` where a database has one.
- Extraction cuts at the first statement end outside string literals and strips comments. The benchmark only collapses whitespace and strips a trailing semicolon, so a reply with two statements is scored on its first here and as a whole there.
- Generation is batched, left-padded FP16 greedy decoding. A batch that runs out of memory is split, which can change a greedy output a little, so reruns need not match exactly.
