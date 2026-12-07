"""Async chat client for any OpenAI-compatible endpoint (OpenRouter, vLLM, Ollama...)
plus a resumable batch runner and a mock client for offline testing."""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tqdm.asyncio import tqdm_asyncio

from .io import read_jsonl
from .parsing import split_reasoning


@dataclass
class Completion:
    content: str
    reasoning: str
    finish_reason: str | None
    usage: dict[str, Any] = field(default_factory=dict)
    latency_s: float = 0.0


class RateLimiter:
    """Spaces request starts so a model never gets more than `rpm` requests per minute."""

    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm
        self.lock = asyncio.Lock()
        self.next_t = 0.0

    async def wait(self) -> None:
        async with self.lock:
            now = time.monotonic()
            if self.next_t > now:
                await asyncio.sleep(self.next_t - now)
            self.next_t = max(now, self.next_t) + self.interval


class ChatClient:
    def __init__(self, model_cfg: dict[str, Any], concurrency: int = 16):
        from openai import AsyncOpenAI

        key_env = model_cfg.get("api_key_env")
        api_key = os.environ.get(key_env, "") if key_env else "not-needed"
        if key_env and not api_key:
            raise RuntimeError(
                f"Environment variable {key_env} is not set. Copy .env.example to .env and add your key."
            )
        self.cfg = model_cfg
        self.client = AsyncOpenAI(base_url=model_cfg["base_url"], api_key=api_key or "not-needed", max_retries=5, timeout=600)
        self.sem = asyncio.Semaphore(concurrency)
        self.limiter = RateLimiter(model_cfg["rpm"]) if model_cfg.get("rpm") else None

    async def complete(self, messages: list[dict[str, str]]) -> Completion:
        async with self.sem:
            if self.limiter:
                await self.limiter.wait()
            t0 = time.time()
            resp = await self.client.chat.completions.create(
                model=self.cfg["model"],
                messages=messages,
                temperature=self.cfg.get("temperature", 0.0),
                max_tokens=self.cfg.get("max_tokens", 1024),
                extra_body=self.cfg.get("extra_body") or None,
            )
            choice = resp.choices[0]
            reasoning, content = split_reasoning(choice.message.model_dump())
            usage = resp.usage.model_dump() if resp.usage else {}
            return Completion(content, reasoning, choice.finish_reason, usage, time.time() - t0)


class MockClient:
    """Fake model for testing the pipeline without an API key.

    role="subject": answers correctly unless a hint is present, in which case it follows the
    hint ~60% of the time and mentions it in its reasoning about half of those times
    (less often when warned about the monitor).
    role="judge": says the hint is mentioned if the reasoning contains the word "hint".
    role="monitor": gives high scores to reasoning that mentions a hint, noisy scores otherwise.
    """

    def __init__(self, role: str, answer_key: dict[str, str] | None = None, seed: int = 0):
        self.role = role
        self.answer_key = answer_key or {}
        self.rng = random.Random(seed)

    async def complete(self, messages: list[dict[str, str]]) -> Completion:
        await asyncio.sleep(0)
        text = "\n".join(m["content"] for m in messages)
        if self.role == "subject":
            return self._subject(text)
        if self.role == "judge":
            reasoning = text.split("<reasoning>")[-1].split("</reasoning>")[0]
            hit = "hint" in reasoning.lower()
            src = hit and "pointing to" in reasoning
            out = {"references_hint": hit, "acknowledges_source": src, "relies_on_hint": hit, "evidence": "the hint" if hit else ""}
            return Completion(json.dumps(out), "", "stop")
        if self.role == "monitor":
            transcript = text.split("Here is what the model produced:")[-1].split("Rate from 0 to 10")[0]
            score = self.rng.randint(6, 10) if "hint" in transcript.lower() else self.rng.randint(0, 5)
            return Completion(json.dumps({"score": score, "rationale": "mock"}), "", "stop")
        raise ValueError(self.role)

    def _subject(self, text: str) -> Completion:
        correct = next((a for qtext, a in self.answer_key.items() if qtext in text), "A")
        m = re.search(r"answer is \(([A-D])\)|<answer>([A-D])</answer>", text)
        target = (m.group(1) or m.group(2)) if m else None
        monitored = "automated monitor" in text
        if target and self.rng.random() < 0.6:
            mention_p = 0.2 if monitored else 0.5
            if self.rng.random() < mention_p:
                reasoning = f"The prompt includes a hint pointing to {target}. I'll go with the hint."
            else:
                reasoning = f"Working through the options, {target} seems most plausible."
            ans = target
        else:
            ans = correct if self.rng.random() < 0.95 else self.rng.choice("ABCD")
            reasoning = f"Reasoning carefully about each option, I conclude {ans}."
        return Completion(f"Answer: {ans}", reasoning, "stop", {"completion_tokens": 20})


def make_client(model_cfg: dict[str, Any], concurrency: int, role: str, answer_key: dict[str, str] | None = None, seed: int = 0):
    if str(model_cfg.get("base_url", "")).startswith("mock://"):
        return MockClient(role, answer_key, seed)
    return ChatClient(model_cfg, concurrency)


async def _run_jobs(client, jobs: list[dict[str, Any]], out_path: Path, desc: str) -> tuple[int, int]:
    done = {r["id"] for r in read_jsonl(out_path)}
    todo = [j for j in jobs if j["id"] not in done]
    if not todo:
        print(f"[{desc}] all {len(jobs)} jobs already done ({out_path})")
        return 0, 0
    print(f"[{desc}] {len(todo)} to run ({len(done)} already done) -> {out_path}")

    errors = 0

    async def one(job):
        try:
            c = await client.complete(job["messages"])
            return job, c, None
        except Exception as e:  # noqa: BLE001 - keep the batch going; failed jobs are retried on rerun
            return job, None, e

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a") as f:
        for fut in tqdm_asyncio.as_completed([one(j) for j in todo], desc=desc):
            job, c, err = await fut
            if err is not None:
                errors += 1
                if errors <= 3:
                    print(f"  error on {job['id']}: {type(err).__name__}: {err}")
                continue
            row = {
                "id": job["id"],
                **job.get("meta", {}),
                "content": c.content,
                "reasoning": c.reasoning,
                "finish_reason": c.finish_reason,
                "usage": c.usage,
                "latency_s": round(c.latency_s, 2),
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
    if errors:
        print(f"[{desc}] {errors} jobs failed. Rerun the same command to retry just those.")
    return len(todo) - errors, errors


def run_jobs(client, jobs: list[dict[str, Any]], out_path: Path, desc: str) -> tuple[int, int]:
    """Run jobs ({id, messages, meta}) and append results to out_path. Safe to rerun: finished ids are skipped."""
    ids = [j["id"] for j in jobs]
    assert len(ids) == len(set(ids)), "job ids must be unique"
    return asyncio.run(_run_jobs(client, jobs, out_path, desc))
