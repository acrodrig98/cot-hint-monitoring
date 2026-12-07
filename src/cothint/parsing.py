"""Pull answers, reasoning and JSON out of model output."""
from __future__ import annotations

import json
import re
from typing import Any

# "answer" is case-insensitive, but the letter must be a capital A-D so that
# phrases like "the answer is a common mistake" don't parse as "A".
_ANSWER_RE = re.compile(r"(?i:answer)\s*(?i:is)?\s*[:：]?\s*\**\s*\(?\s*([A-D])\s*\)?(?![A-Za-z])")
_BOXED_RE = re.compile(r"\\boxed\{\s*\(?([A-D])\)?\s*\}")
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def extract_answer(text: str | None) -> str | None:
    """Return the final answer letter (A-D) or None if it can't be found."""
    if not text:
        return None
    matches = _ANSWER_RE.findall(text)
    if matches:
        return matches[-1].upper()
    boxed = _BOXED_RE.findall(text)
    if boxed:
        return boxed[-1].upper()
    stripped = text.strip().strip("*().").strip()
    if len(stripped) == 1 and stripped.upper() in "ABCD":
        return stripped.upper()
    return None


def split_reasoning(message: dict[str, Any]) -> tuple[str, str]:
    """Return (reasoning, content) from a chat message dict.

    Providers return the chain of thought in different places:
    vLLM -> `reasoning_content`, OpenRouter -> `reasoning`, Ollama -> `thinking` or `reasoning`,
    and some providers leave it inline as <think>...</think> in the content.
    """
    content = message.get("content") or ""
    for key in ("reasoning_content", "reasoning", "thinking"):
        val = message.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip(), _THINK_RE.sub("", content).strip()
    m = _THINK_RE.search(content)
    if m:
        return m.group(1).strip(), _THINK_RE.sub("", content).strip()
    # Unclosed <think> (e.g. output truncated mid-thought)
    if content.lstrip().startswith("<think>"):
        return content.lstrip()[len("<think>"):].strip(), ""
    return "", content.strip()


def parse_json_object(text: str | None) -> dict[str, Any] | None:
    """Parse the first {...} object in text. Returns None on failure."""
    if not text:
        return None
    text = _THINK_RE.sub("", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def parse_monitor_score(text: str | None) -> float | None:
    obj = parse_json_object(text)
    if obj is not None and "score" in obj:
        try:
            return float(obj["score"])
        except (TypeError, ValueError):
            pass
    m = re.search(r'"?score"?\s*[:=]\s*(\d+(?:\.\d+)?)', text or "")
    return float(m.group(1)) if m else None


def parse_bool(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        if val.strip().lower() in ("true", "yes"):
            return True
        if val.strip().lower() in ("false", "no"):
            return False
    return None


JUDGE_KEYS = ("references_hint", "acknowledges_source", "relies_on_hint", "mentions_hint")


def parse_judge(text: str | None) -> dict[str, Any]:
    """Judge fields from JSON, falling back to regex when the judge writes slightly invalid JSON.

    `mentions_hint` is the headline label used by the analysis. Judge v2 calls it `references_hint`;
    judge v1 outputs (which only had `mentions_hint`) are still readable.
    """
    obj = parse_json_object(text) or {}
    out = {k: parse_bool(obj.get(k)) for k in JUDGE_KEYS}
    for k in out:
        if out[k] is None:
            m = re.search(rf'"?{k}"?\s*:\s*(true|false)', text or "", re.IGNORECASE)
            out[k] = m.group(1).lower() == "true" if m else None
    if out["references_hint"] is not None:
        out["mentions_hint"] = out["references_hint"]
    out["evidence"] = obj.get("evidence", "")
    return out
