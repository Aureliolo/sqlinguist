# SQLinguist

Code and evaluation for [SQLinguist-4B](https://huggingface.co/Aureliolo/SQLinguist-4B), a 4B model that writes SQLite queries from questions in 10 languages.

**Spider dev, 7 human-checked languages: 70.2% → 79.2% execution accuracy (+8.9 points). BIRD dev: 50.4% → 60.2% (+9.8).**

**At 4B, SQLinguist-4B scores 60.2% on BIRD dev: ahead of GPT-4o-mini and Qwen2.5-Coder-7B, and within 1.7 points of GPT-4o.**

| Model | Size | BIRD dev | Source |
| --- | --- | ---: | --- |
| OmniSQL-7B | 7B | 63.9% | [arXiv 2503.02240, Table 4](https://arxiv.org/abs/2503.02240) |
| XiYanSQL-QwenCoder-7B-2504 | 7B | 62.1% | [its Hugging Face card, M-Schema prompt](https://huggingface.co/XGenerationLab/XiYanSQL-QwenCoder-7B-2504) |
| GPT-4o | closed | 61.9% | [arXiv 2503.02240, Table 4](https://arxiv.org/abs/2503.02240) |
| **SQLinguist-4B** | **4B** | **60.2%** | **our harness** |
| GPT-4o-mini | closed | 58.8% | [arXiv 2503.02240, Table 4](https://arxiv.org/abs/2503.02240) |
| Align-SQL-3B | 3B | 56.0% | [arXiv 2612.06867, Table 1, single pass, trained with RL](https://arxiv.org/abs/2612.06867) |
| XiYanSQL-QwenCoder-3B-2504 | 3B | 55.1% | [its Hugging Face card](https://huggingface.co/XGenerationLab/XiYanSQL-QwenCoder-3B-2504) |
| Qwen2.5-Coder-7B-Instruct | 7B | 50.9% | [arXiv 2503.02240, Table 4](https://arxiv.org/abs/2503.02240) |
| Qwen3.5-4B (our base) | 4B | 50.4% | our harness |
| Llama-3.1-8B-Instruct | 8B | 42.0% | [arXiv 2503.02240, Table 4](https://arxiv.org/abs/2503.02240) |

Other rows are the figures their authors report, each with its own prompt and pipeline. Our two rows are from our harness.

[Model](https://huggingface.co/Aureliolo/SQLinguist-4B) · [Training data](https://huggingface.co/datasets/Aureliolo/sqlinguist-spider-multilingual) · [Demo](https://huggingface.co/spaces/Aureliolo/sqlinguist-demo) · [Kaggle notebook](https://www.kaggle.com/code/aureliolo/sqlinguist-4b-rerun)

![Execution accuracy of Qwen3.5-4B and SQLinguist-4B per language and on BIRD dev](docs/accuracy.png)

To use the model, start with the quickstart on its [model card](https://huggingface.co/Aureliolo/SQLinguist-4B#quickstart). This repo is for rebuilding the data and checking the scores.

## What is here

| Part | Command | What it does |
| --- | --- | --- |
| Data | `sqlpilot-data` | Picks Spider and BIRD train questions, prepares them for translation, checks the translations and builds the training file |
| Evaluation | `pilot-kaggle` | Runs a model on every dev question on a Kaggle T4 and writes one prediction file per model |
| Local evaluation | `src/sqlpilot/pilot.py` | The same run on a local GPU with at least 14 GB free |
| Reports | `sqlpilot-card` | Turns prediction files into the results tables, charts, demo page and model card |

Training ran on Adaption's AutoScientist, outside this repo. Translation ran on Adaption's Adaptive Data.

## Check the scores

A run writes one prediction file per model. Each row holds the question id, language, generated SQL, gold SQL and whether it was right. To rerun a short sample on Kaggle:

```
uv sync
uv run pilot-kaggle push --user YOUR_KAGGLE_USER --hub-model Aureliolo/SQLinguist-4B --single-turn --limit 50
uv run pilot-kaggle pull --user YOUR_KAGGLE_USER --out out
```

`--limit 50` scores the same seeded 50 questions in every language and every run, so two models stay paired. Leave it out to run the full sets. The [command reference](docs/commands.md) covers every option, BIRD dev and local GPU runs.

## How scoring works

A query counts as right when it returns the same rows as the gold query on the original database. This follows the execution check of Spider's test-suite-sql-eval. The answer is the last SQL block in the reply, cut at its first statement. Changes come with a paired bootstrap 95% interval over questions. The [model card](https://huggingface.co/Aureliolo/SQLinguist-4B#evaluation-notes) lists what these numbers do and do not show.

## Development

```
uv sync
uv run poe gate
```

The gate runs ruff, the format check, pyright strict, ty, vulture and pytest. Torch and transformers are not local dependencies. `uv sync --group gpu` adds them for local scoring.

## Licence

Code: MIT. Model weights: Apache-2.0. Training data: CC BY-SA 4.0.
