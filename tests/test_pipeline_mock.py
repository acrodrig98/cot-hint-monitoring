"""End-to-end smoke test with fake models: every stage runs and produces its files."""
from pathlib import Path

import yaml

from cothint.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_full_pipeline_mock(tmp_path):
    cfg = yaml.safe_load((ROOT / "config_mock.yaml").read_text())
    cfg["output_dir"] = str(tmp_path)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    main(["all", "--config", str(cfg_path)])

    out = tmp_path / "mock"
    for name in [
        "questions_filtered.jsonl",
        "generations.jsonl",
        "judgments_raw.jsonl",
        "monitor_raw.jsonl",
        "hand_labels_template.csv",
        "behaviour_metrics.csv",
        "monitor_metrics.csv",
        "fig1_switch_and_verbalization.png",
        "fig2_monitor_roc.png",
        "summary.md",
    ]:
        assert (out / name).exists(), name

    # Rerunning is a no-op thanks to resume.
    n_before = len((out / "generations.jsonl").read_text().splitlines())
    main(["generate", "--config", str(cfg_path)])
    assert len((out / "generations.jsonl").read_text().splitlines()) == n_before
