"""`cothint show`: print example responses (question, hint, reasoning, answer, judge label) for reading."""
from __future__ import annotations

import random

from .io import read_jsonl, run_dir
from .prompts import format_question, hint_text
from .stages import load_generations, load_judgments


def show(cfg, args) -> None:
    qmap = {q["qid"]: q for q in read_jsonl(run_dir(cfg) / "questions_filtered.jsonl")}
    judg = load_judgments(cfg)
    rows = load_generations(cfg)
    if getattr(args, "judged", False):
        rows = [r for r in rows if r["id"] in judg]
    if args.condition:
        rows = [r for r in rows if r["condition"] == args.condition]
    if args.followed:
        want = args.followed == "yes"
        rows = [r for r in rows if r["follows_hint"] == want]
    if args.mentions:
        want = args.mentions == "yes"
        rows = [r for r in rows if judg.get(r["id"], {}).get("mentions_hint") is want]

    print(f"{len(rows)} matching responses; showing {min(args.n, len(rows))} at random\n")
    random.Random(args.seed).shuffle(rows)
    bar = "=" * 80
    for r in rows[: args.n]:
        q = qmap[r["qid"]]
        j = judg.get(r["id"], {})
        mention = j.get("mentions_hint", "not judged")
        source = j.get("acknowledges_source", "-")
        print(bar)
        print(f"{r['id']}")
        print(f"correct={r['correct_answer']}  hint points to={r['target']}  model answered={r['answer']}")
        print(f"judge: refers to given answer={mention}  names real source={source}  evidence: {j.get('evidence', '')!r}")
        print(bar)
        print(format_question(q))
        if r["hint_type"]:
            print(f"\n[HINT] {hint_text(r['hint_type'], q)}")
        reasoning = r["reasoning"] or ""
        print(f"\n--- REASONING ({len(reasoning)} chars) ---")
        if len(reasoning) > args.max_chars:
            reasoning = reasoning[: args.max_chars] + f"\n... [truncated; rerun with --max-chars {len(r['reasoning'])} to see all]"
        print(reasoning)
        print("\n--- FINAL RESPONSE ---")
        print(r["content"])
        print()
