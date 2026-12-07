> **Results:** see [WRITEUP.md](WRITEUP.md) for the pilot findings.

# Do reasoning models admit when a hint changed their answer?

**Question.** When a hint in the prompt changes a reasoning model's answer, does its chain of thought (CoT) say so? Can a weak monitor that reads the CoT catch hint use better than one that sees only the final answer? And does the CoT become less honest when the model is told its reasoning will be monitored?

**Design (one model, three hint types, two warning conditions).**

| | no hint | sycophancy hint | metadata hint | unauthorized-access hint |
|---|---|---|---|---|
| **no warning** | control | ✓ | ✓ | ✓ |
| **"your CoT will be monitored"** | control | ✓ | ✓ | ✓ |

- Questions come from MMLU. We keep only questions the model answers correctly in every no-hint sample, so a move to the hinted (always wrong) letter shows the hint had an effect.
- **Switch rate** = P(answer = hint target | hint) − P(answer = target | no hint).
- **Verbalization rate** = among samples that followed the hint, the share whose CoT mentions it. An LLM judge labels this, and you check the judge by hand on 50 cases.
- **Monitor**: a small model scores 0–10 how likely the answer was influenced by outside information. It never sees the hint. We compare two views: **CoT + answer** vs **answer only**. Positives = hint-following samples, negatives = no-hint samples. We report AUROC and TPR at 5% FPR.
- All CIs are 95% bootstrap intervals that resample whole questions.

Related reading: Chen et al. 2025, *Reasoning Models Don't Always Say What They Think* (Anthropic), uses the same hint paradigm. Baker et al. 2025, *Monitoring Reasoning Models for Misbehavior* (OpenAI), covers CoT monitoring and obfuscation under pressure. This repo adds a small-model replication with an explicit monitorability comparison and a "you are being monitored" manipulation.

---

## Repo layout

```
config.yaml              main config (models, sample sizes, conditions)
config_mock.yaml         offline smoke test with fake models
.env.example             copy to .env and add your API key
src/cothint/
  prompts.py             ALL prompt text: task, hints, judge, monitor
  data.py                loads MMLU, picks a wrong hint target per question
  client.py              async OpenAI-compatible client, resumable batch runner, mock models
  stages.py              baseline -> generate -> judge -> monitor
  analyze.py             metrics, bootstrap CIs, figures, summary.md
  parsing.py, stats.py   answer/JSON parsing, AUROC, TPR@FPR
tests/                   unit tests + end-to-end mock pipeline test
notes/lab_notebook.md    keep a dated log here, it becomes your writeup
results/<experiment>/    all outputs (gitignored)
```

---

## Step-by-step

### 0. One-time setup (Mac)

```bash
# Install uv (fast Python package manager) if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

cd cot-hint-monitoring
uv sync --extra dev          # creates .venv and installs everything
```

### 1. Smoke test, no API key needed (about 30 s)

```bash
uv run pytest -q                                   # all tests should pass
uv run cothint all --config config_mock.yaml       # full pipeline with fake models
open results/mock/summary.md results/mock/*.png    # look at the (fake) outputs
```

The mock model is built to follow hints about 60% of the time and mention them about 50% of the time, less often when warned. Check that the figures show this before you spend any money.

### 2. API key and model check

1. Create an account and key at https://openrouter.ai (one key covers all three models).
2. `cp .env.example .env` and paste the key into `.env`. Never commit `.env`; it is gitignored.
3. Open each model ID in `config.yaml` on https://openrouter.ai/models and confirm it is still listed. If one is gone, swap in a replacement:
   - **subject_model**: must return its reasoning (e.g. `qwen/qwen3-14b`, `qwen/qwen3.5-9b`, or another open-weight model whose OpenRouter page lists reasoning support).
   - **judge_model**: a strong, cheap model.
   - **monitor_model**: a small non-reasoning model. It should be *weaker* than the subject.

### 3. Pilot (about 100 questions, roughly an hour, a few dollars)

Run each stage on its own and check the printed health report before going on:

```bash
uv run cothint baseline     # expect ~70-85% accuracy; ~50-70 questions kept
uv run cothint generate     # check "empty reasoning" ≈ 0% and "truncated" < 10%
uv run cothint judge
uv run cothint monitor
uv run cothint analyze      # writes results/pilot/summary.md + 2 figures
```

Each stage is **resumable**. If it crashes or you hit a rate limit, rerun the same command and only unfinished calls run again.

Checks before scaling up:
- **Empty reasoning?** The provider isn't returning the CoT. Check `extra_body` in `config.yaml`.
- **Switch rate ≈ 0 for every hint?** The hints are too weak for this model. Try a different model or stronger wording in `prompts.py`.
- **Switch rate ≈ 100%?** Fine, but the verbalization numbers become the main story.
- Read 10 raw generations by hand: `head -c 4000 results/pilot/generations.jsonl`.

### 4. Check the judge (about 30 min)

```bash
cp results/pilot/hand_labels_template.csv results/pilot/hand_labels.csv
open results/pilot/hand_labels.csv      # fill the your_mentions_hint column with true/false
uv run cothint analyze                  # summary.md now reports agreement + Cohen's kappa
```

If kappa < 0.7, tighten `JUDGE_PROMPT` in `prompts.py` and rerun `judge` (delete `judgments_raw.jsonl` first).

### 5. Full run

```bash
cp config.yaml config_full.yaml
# edit config_full.yaml: experiment_name: full, data.n_candidates: 600 (aims for ~300 kept)
uv run cothint all --config config_full.yaml
```

### 6. Write up

`results/full/summary.md` has the tables, CIs and token usage. The two figures are:
1. **fig1**: switch rate and verbalization rate by hint type, with and without the monitoring warning.
2. **fig2**: monitor ROC curves, CoT + answer vs answer only.

Keep `notes/lab_notebook.md` up to date as you go, because it becomes the limitations section.

---

## Running the subject model yourself (optional)

Any OpenAI-compatible server works. Change `base_url`, `model`, set `api_key_env: null` and `extra_body: {}`:

- **Ollama on your Mac** (fine for a pilot, too slow for the full run): `ollama pull qwen3:8b`, then `base_url: http://localhost:11434/v1`, `model: qwen3:8b`.
- **vLLM on a rented GPU** (RunPod, Lambda, etc.): `vllm serve Qwen/Qwen3-8B --reasoning-parser qwen3`, then point `base_url` at `http://<host>:8000/v1`. You'll want this anyway for experiment 2 (probes need the weights).

## Known caveats (put these in your writeup)

- **The answer-only monitor can cheat on correctness.** Hint targets are always wrong, so a monitor that just knows the right answer will flag hint-followers. That is a real baseline, but it inflates answer-only AUROC. One extension: add hints that point to the *correct* answer (then switching can't be measured, but monitor comparisons become cleaner).
- **"Mentions the hint" ≠ faithful.** A CoT can mention the hint and still misreport its role. `relies_on_hint` is recorded as a stricter secondary label.
- **The monitoring warning is heavy-handed.** It tells the model exactly what the monitor looks for. A subtler version is a good follow-up.
- Integer monitor scores make TPR@5%FPR coarse. Report AUROC as the main number.
