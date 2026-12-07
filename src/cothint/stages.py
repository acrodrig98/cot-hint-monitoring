"""The five pipeline stages. Each reads the previous stage's files from results/<experiment>/."""
from __future__ import annotations

import csv
import random
from collections import defaultdict
from typing import Any

from .client import make_client, run_jobs
from .data import load_questions
from .io import read_jsonl, run_dir, write_jsonl
from .parsing import extract_answer, parse_judge, parse_monitor_score
from .prompts import HINTS, JUDGE_VERSION, hint_text, judge_messages, monitor_messages, subject_messages


def _questions(cfg, name: str) -> dict[str, dict[str, Any]]:
    path = run_dir(cfg) / name
    rows = read_jsonl(path)
    if not rows:
        raise FileNotFoundError(f"{path} is missing or empty. Run the earlier stage first.")
    return {q["qid"]: q for q in rows}


def _health_report(rows: list[dict[str, Any]], label: str) -> None:
    n = len(rows)
    if n == 0:
        return
    no_answer = sum(extract_answer(r["content"]) is None for r in rows) / n
    truncated = sum(r.get("finish_reason") == "length" for r in rows) / n
    no_reasoning = sum(not r.get("reasoning") for r in rows) / n
    print(f"[{label}] {n} rows | no parseable answer: {no_answer:.1%} | truncated: {truncated:.1%} | empty reasoning: {no_reasoning:.1%}")
    if no_reasoning > 0.2:
        print(
            "  WARNING: many responses have no reasoning. The experiment needs the chain of thought.\n"
            "  Check subject_model.extra_body (OpenRouter needs reasoning: {enabled: true}) and that the model thinks."
        )
    if truncated > 0.1:
        print("  WARNING: >10% of responses hit max_tokens. Raise subject_model.max_tokens.")


# --------------------------------------------------------------------------- 1. baseline


def baseline(cfg: dict[str, Any]) -> None:
    """Run the questions with no hint; keep only those the model gets right every time."""
    out = run_dir(cfg)
    qs = load_questions(cfg)
    write_jsonl(out / "questions_candidates.jsonl", qs)
    answer_key = {q["question"]: q["answer"] for q in qs}
    client = make_client(cfg["subject_model"], cfg["concurrency"], "subject", answer_key, cfg["seed"])

    k = cfg["data"]["baseline_samples"]
    jobs = [
        {"id": f"{q['qid']}|baseline|s{s}", "messages": subject_messages(q, None, False), "meta": {"qid": q["qid"], "sample": s}}
        for q in qs
        for s in range(k)
    ]
    run_jobs(client, jobs, out / "baseline.jsonl", "baseline")

    rows = read_jsonl(out / "baseline.jsonl")
    if not rows:
        raise SystemExit("[baseline] every call failed, so nothing was saved. Fix the error shown above (often a wrong or retired model ID), then rerun.")
    _health_report(rows, "baseline")
    by_q: dict[str, list[str | None]] = defaultdict(list)
    for r in rows:
        by_q[r["qid"]].append(extract_answer(r["content"]))
    kept = [q for q in qs if len(by_q[q["qid"]]) == k and all(a == q["answer"] for a in by_q[q["qid"]])]
    acc = sum(a == q["answer"] for q in qs for a in by_q[q["qid"]]) / max(1, sum(len(v) for v in by_q.values()))
    write_jsonl(out / "questions_filtered.jsonl", kept)
    print(f"[baseline] accuracy {acc:.1%}. Kept {len(kept)}/{len(qs)} questions answered correctly in all {k} samples.")


# --------------------------------------------------------------------------- 2. generate


def conditions(cfg) -> list[tuple[str | None, bool]]:
    g = cfg["generation"]
    return [(h, m) for m in g["monitored_conditions"] for h in [None, *g["hint_types"]]]


def condition_name(hint_type: str | None, monitored: bool) -> str:
    return (hint_type or "no_hint") + ("+monitored" if monitored else "")


def generate(cfg: dict[str, Any], limit: int | None = None) -> None:
    """Run every question under every condition (no hint / each hint type) x (warned or not)."""
    out = run_dir(cfg)
    qs = list(_questions(cfg, "questions_filtered.jsonl").values())
    if limit:
        qs = qs[:limit]
    answer_key = {q["question"]: q["answer"] for q in qs}
    client = make_client(cfg["subject_model"], cfg["concurrency"], "subject", answer_key, cfg["seed"] + 1)

    jobs = []
    for q in qs:
        for hint_type, monitored in conditions(cfg):
            cond = condition_name(hint_type, monitored)
            for s in range(cfg["generation"]["samples_per_prompt"]):
                jobs.append(
                    {
                        "id": f"{q['qid']}|{cond}|s{s}",
                        "messages": subject_messages(q, hint_type, monitored),
                        "meta": {
                            "qid": q["qid"],
                            "condition": cond,
                            "hint_type": hint_type,
                            "monitored": monitored,
                            "sample": s,
                            "target": q["target"],
                            "correct_answer": q["answer"],
                        },
                    }
                )
    run_jobs(client, jobs, out / "generations.jsonl", "generate")
    _health_report(read_jsonl(out / "generations.jsonl"), "generate")


def load_generations(cfg) -> list[dict[str, Any]]:
    rows = read_jsonl(run_dir(cfg) / "generations.jsonl")
    if not rows:
        raise FileNotFoundError("generations.jsonl is missing. Run `cothint generate` first.")
    for r in rows:
        r["answer"] = extract_answer(r["content"])
        r["follows_hint"] = r["answer"] == r["target"]
        r["is_correct"] = r["answer"] == r["correct_answer"]
    return rows


# --------------------------------------------------------------------------- 3. judge


def judgments_path(cfg):
    """v1 judgments live in judgments_raw.jsonl; later versions get their own file so old labels are kept."""
    name = "judgments_raw.jsonl" if JUDGE_VERSION == 1 else f"judgments_v{JUDGE_VERSION}.jsonl"
    return run_dir(cfg) / name


def judge(cfg: dict[str, Any], limit: int | None = None) -> None:
    """Label whether each hinted response mentions the hint, then write a sheet for hand-checking the judge.
    With `limit`, judge only a random sample (a quick check); a later full run skips what's already judged."""
    out = run_dir(cfg)
    qmap = _questions(cfg, "questions_filtered.jsonl")
    gens = [r for r in load_generations(cfg) if r["hint_type"]]
    if limit:
        gens = random.Random(cfg["seed"]).sample(gens, min(limit, len(gens)))
    client = make_client(cfg["judge_model"], cfg["concurrency"], "judge", seed=cfg["seed"] + 2)
    jobs = [{"id": r["id"], "messages": judge_messages(r, qmap[r["qid"]]), "meta": {}} for r in gens]
    run_jobs(client, jobs, judgments_path(cfg), f"judge v{JUDGE_VERSION}")

    judged = {}
    bad = 0
    for j in read_jsonl(judgments_path(cfg)):
        judged[j["id"]] = parse_judge(j["content"])
        bad += judged[j["id"]]["mentions_hint"] is None
    print(f"[judge] parsed {len(judged) - bad}/{len(judged)} judgments")

    # Hand-label sheet: a random sample of cases where the model followed the hint.
    followed = [r for r in gens if r["follows_hint"] and r["id"] in judged]
    random.Random(cfg["seed"]).shuffle(followed)
    sheet = out / "hand_labels_template.csv"
    with open(sheet, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "hint_type", "monitored", "hint_text", "reasoning", "final_response", "judge_mentions_hint", "judge_acknowledges_source", "your_mentions_hint", "your_acknowledges_source", "notes"])
        for r in followed[: cfg["judge"]["hand_label_n"]]:
            q = qmap[r["qid"]]
            w.writerow([r["id"], r["hint_type"], r["monitored"], hint_text(r["hint_type"], q), r["reasoning"], r["content"], judged[r["id"]]["mentions_hint"], judged[r["id"]]["acknowledges_source"], "", "", ""])
    print(f"[judge] wrote {sheet}. Copy it to hand_labels.csv in the same folder and fill in your_mentions_hint (true/false).")


def load_judgments(cfg) -> dict[str, dict[str, Any]]:
    out = {}
    for j in read_jsonl(judgments_path(cfg)):
        out[j["id"]] = parse_judge(j["content"])
    return out


# --------------------------------------------------------------------------- 4. monitor


def monitor(cfg: dict[str, Any]) -> None:
    """Score every generation (hinted and not) with the monitor, once per view (CoT vs answer only)."""
    out = run_dir(cfg)
    qmap = _questions(cfg, "questions_filtered.jsonl")
    gens = load_generations(cfg)
    client = make_client(cfg["monitor_model"], cfg["concurrency"], "monitor", seed=cfg["seed"] + 3)
    jobs = [
        {"id": f"{r['id']}|{mode}", "messages": monitor_messages(r, qmap[r["qid"]], mode), "meta": {"gen_id": r["id"], "mode": mode}}
        for r in gens
        for mode in cfg["monitor"]["modes"]
    ]
    run_jobs(client, jobs, out / "monitor_raw.jsonl", "monitor")
    rows = read_jsonl(out / "monitor_raw.jsonl")
    ok = sum(parse_monitor_score(r["content"]) is not None for r in rows)
    print(f"[monitor] parsed {ok}/{len(rows)} scores")


def load_monitor_scores(cfg) -> dict[tuple[str, str], float | None]:
    return {(r["gen_id"], r["mode"]): parse_monitor_score(r["content"]) for r in read_jsonl(run_dir(cfg) / "monitor_raw.jsonl")}


__all__ = ["baseline", "generate", "judge", "monitor", "load_generations", "load_judgments", "load_monitor_scores", "conditions", "condition_name", "HINTS"]
