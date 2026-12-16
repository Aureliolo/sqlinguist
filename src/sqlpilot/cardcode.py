"""The long text blocks of the release files, with @NAME@ placeholders.

Kept apart so the generators stay readable. The blocks are copied into the files
unwrapped, so long lines stay.
"""

QUICKSTART = r'''import re
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "@MODEL@"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype="float16", device_map="auto")

SYSTEM = """@SYSTEM@"""

schema = """CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, country TEXT)
-- singer_id: 1, 2, 3
-- name: 'Joe Sharp', 'Timbaland', 'Justin Brown'
-- country: 'Netherlands', 'United States', 'France'"""
question = "Wie viele Sänger kommen aus Frankreich?"

user = f"{SYSTEM}\n\nDatabase schema:\n{schema}\n\nHint: None\n\nQuestion: {question}"
text = tokenizer.apply_chat_template(
    [{"role": "user", "content": user}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False,
)
inputs = tokenizer(text, return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=512, do_sample=False)
answer = tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(re.findall(r"```sql\n(.*?)```", answer, re.DOTALL)[-1].strip())
'''

SCHEMA = r"""import sqlite3

def quote(name):
    return '"' + name.replace('"', '""') + '"'

def schema_of(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    tables = db.execute(
        "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL"
    ).fetchall()
    parts = []
    for table, sql in tables:
        lines = [sql.replace("\r\n", "\n")]
        for _, column, *_ in db.execute(f"PRAGMA table_info({quote(table)})"):
            values = db.execute(
                f"SELECT DISTINCT {quote(column)} FROM {quote(table)}"
                f" WHERE {quote(column)} IS NOT NULL LIMIT @VALUES@"
            ).fetchall()
            shown = ["<blob>" if isinstance(v, bytes)
                     else "'" + " ".join(v[:@CHARS@].split()) + "'" if isinstance(v, str)
                     else str(v) for (v,) in values]
            if shown:
                lines.append(f"-- {column}: {', '.join(shown)}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)
"""

ADAPTER = r"""from peft import PeftModel
from transformers import AutoModelForImageTextToText

base = AutoModelForImageTextToText.from_pretrained("@BASE@", dtype="auto")
model = PeftModel.from_pretrained(base, "@MODEL@", subfolder="@SUB@")
"""

README_TAIL = r"""Training ran on Adaption's AutoScientist, outside this repo. Translation ran on Adaption's Adaptive Data.

## Check the scores

A run writes one prediction file per model. Each row holds the question id, language, generated SQL, gold SQL and whether it was right. To rerun a short sample on Kaggle:

```
uv sync
uv run pilot-kaggle push --user YOUR_KAGGLE_USER --hub-model Aureliolo/SQLinguist-4B --single-turn --limit 50
uv run pilot-kaggle pull --user YOUR_KAGGLE_USER --out out
```

`--limit 50` scores the same seeded 50 questions in every language and every run, so two models stay paired. Leave it out to run the full sets. The [command reference](docs/commands.md) covers every option, BIRD dev and local GPU runs.

## How scoring works

A query counts as right when it returns the same rows as the gold query on the original database. This follows the execution check of Spider's test-suite-sql-eval. The answer is the last SQL block in the reply, cut at its first statement. Changes come with a paired bootstrap 95% interval over questions. The [model card](@MODEL@#evaluation-notes) lists what these numbers do and do not show.

## Development

```
uv sync
uv run poe gate
```

The gate runs ruff, the format check, pyright strict, ty, vulture and pytest. Torch and transformers are not local dependencies. `uv sync --group gpu` adds them for local scoring.

## Licence

Code: MIT. Model weights: Apache-2.0. Training data: CC BY-SA 4.0.
"""
