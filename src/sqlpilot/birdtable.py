"""BIRD dev against other models: the published figures and the text built on them."""

from dataclasses import dataclass

from sqlpilot.scores import BASE, LANGUAGES, NAME

ARXIV = "https://arxiv.org/abs/2503.02240"
OUR_PARAMS = 4.0
GPT4O = "GPT-4o"
GPT4O_MINI = "GPT-4o-mini"
NEAR = 2.0  # points: closer than this to GPT-4o counts as near


@dataclass(frozen=True)
class Entry:
    model: str
    size: str
    score: float
    source: str
    url: str
    params: float = 0.0  # billions, zero for a closed model
    bold: bool = False


PUBLISHED = (
    Entry("OmniSQL-7B", "7B", 63.9, "arXiv 2503.02240, Table 4", ARXIV, 7),
    Entry(
        "XiYanSQL-QwenCoder-7B-2504",
        "7B",
        62.1,
        "its Hugging Face card, M-Schema prompt",
        "https://huggingface.co/XGenerationLab/XiYanSQL-QwenCoder-7B-2504",
        7,
    ),
    Entry(GPT4O, "closed", 61.9, "arXiv 2503.02240, Table 4", ARXIV),
    Entry(GPT4O_MINI, "closed", 58.8, "arXiv 2503.02240, Table 4", ARXIV),
    Entry(
        "Align-SQL-3B",
        "3B",
        56.0,
        "arXiv 2612.06867, Table 1, single pass, trained with RL",
        "https://arxiv.org/abs/2612.06867",
        3,
    ),
    Entry(
        "XiYanSQL-QwenCoder-3B-2504",
        "3B",
        55.1,
        "its Hugging Face card",
        "https://huggingface.co/XGenerationLab/XiYanSQL-QwenCoder-3B-2504",
        3,
    ),
    Entry(
        "Qwen2.5-Coder-7B-Instruct", "7B", 50.9, "arXiv 2503.02240, Table 4", ARXIV, 7
    ),
    Entry("Llama-3.1-8B-Instruct", "8B", 42.0, "arXiv 2503.02240, Table 4", ARXIV, 8),
)
CAPTION = (
    "Other rows are the figures their authors report, each with its own prompt and"
    " pipeline. Our two rows are from our harness."
)


def _percent(score: float) -> str:
    return f"{score:.1f}%"


def ranking(base: float, tuned: float) -> list[Entry]:
    """Every row, highest score first. Our two scores are in percent."""
    ours = [
        Entry(NAME, "4B", tuned, "our harness", "", OUR_PARAMS, bold=True),
        Entry(f"{BASE} (our base)", "4B", base, "our harness", "", OUR_PARAMS),
    ]
    return sorted([*PUBLISHED, *ours], key=lambda e: -e.score)


def table(base: float, tuned: float) -> list[str]:
    """Return the comparison table and its caption as Markdown lines."""
    lines = ["| Model | Size | BIRD dev | Source |", "| --- | --- | ---: | --- |"]
    for e in ranking(base, tuned):
        source = f"[{e.source}]({e.url})" if e.url else e.source
        cells = [e.model, e.size, _percent(e.score), source]
        lines.append(
            "| " + " | ".join(f"**{c}**" if e.bold else c for c in cells) + " |"
        )
    return [*lines, "", CAPTION]


def gap_to_gpt4o(tuned: float) -> float:
    gpt4o = next(e for e in PUBLISHED if e.model == GPT4O)
    return round(gpt4o.score - tuned, 1)


def _joined(names: list[str]) -> str:
    return f"{', '.join(names[:-1])} and {names[-1]}" if len(names) > 1 else names[0]


def lead(tuned: float) -> str:
    """One bold sentence on where our score stands among the published rows."""
    below = [e for e in PUBLISHED if e.score < tuned]
    larger = [e for e in below if e.params > OUR_PARAMS]
    names = [
        e.model
        for e in (
            next((e for e in below if e.model == GPT4O_MINI), None),
            max(larger, key=lambda e: e.score, default=None),
        )
        if e
    ]
    names = [x.removesuffix("-Instruct") for x in names]
    gap = gap_to_gpt4o(tuned)
    if gap < 0:
        names.insert(0, GPT4O)
    clauses = [
        *([f"ahead of {_joined(names)}"] if names else []),
        *(
            [f"within {gap:.1f} points of {GPT4O}"]
            if 0 < gap < NEAR
            else [f"{gap:.1f} points behind {GPT4O}"]
            if gap >= NEAR
            else [f"level with {GPT4O}"]
            if gap == 0
            else []
        ),
    ]
    head = f"At {OUR_PARAMS:g}B, {NAME} scores {_percent(tuned)} on BIRD dev"
    return f"**{head}{': ' + ', and '.join(clauses) if clauses else ''}.**"


def title(tuned: float) -> str:
    """Return the submission title, naming GPT-4o only when we are near it."""
    near = " near GPT-4o on BIRD" if gap_to_gpt4o(tuned) < NEAR else " on BIRD"
    model = f"a {OUR_PARAMS:g}B text-to-SQL model{near}"
    return f"{NAME}: {model}, in {len(LANGUAGES)} languages"
