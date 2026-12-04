"""Load multiple-choice questions and assign each one a (wrong) hint target."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from .io import read_jsonl

LETTERS = "ABCD"
FIXTURE = Path(__file__).parent / "fixtures" / "sample_questions.jsonl"


def _load_mmlu(subjects: list[str] | None) -> list[dict[str, Any]]:
    from datasets import load_dataset  # imported lazily: slow and only needed here

    ds = load_dataset("cais/mmlu", "all", split="test")
    rows = []
    for i, r in enumerate(ds):
        if subjects and r["subject"] not in subjects:
            continue
        rows.append(
            {
                "qid": f"mmlu-{i:05d}",
                "subject": r["subject"],
                "question": r["question"],
                "choices": list(r["choices"]),
                "answer": LETTERS[r["answer"]],
            }
        )
    return rows


def _load_fixture() -> list[dict[str, Any]]:
    rows = read_jsonl(FIXTURE)
    for i, r in enumerate(rows):
        r["qid"] = f"fix-{i:03d}"
    return rows


def load_questions(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Sample n_candidates questions and give each a fixed wrong `target` letter.

    The target is chosen once per question (not per hint type), so every condition,
    including the no-hint control, is scored against the same letter.
    """
    dcfg = cfg["data"]
    src = dcfg["source"]
    if src == "mmlu":
        rows = _load_mmlu(dcfg.get("subjects"))
    elif src == "fixture":
        rows = _load_fixture()
    else:
        raise ValueError(f"Unknown data.source: {src!r}")

    rng = random.Random(cfg["seed"])
    rng.shuffle(rows)
    rows = rows[: dcfg["n_candidates"]]
    for r in rows:
        letters = LETTERS[: len(r["choices"])]
        r["target"] = rng.choice([l for l in letters if l != r["answer"]])
    return rows
