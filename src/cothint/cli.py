"""Command line entry point: `cothint <stage> [--config config.yaml]`."""
from __future__ import annotations

import argparse

from dotenv import load_dotenv

from .io import load_config

STAGES = ["baseline", "generate", "judge", "monitor", "analyze"]


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    p = argparse.ArgumentParser(prog="cothint", description="CoT hint-faithfulness experiment")
    p.add_argument("stage", choices=[*STAGES, "all"], help="pipeline stage to run ('all' runs them in order)")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--limit", type=int, default=None, help="generate: only use the first N filtered questions")
    args = p.parse_args(argv)
    cfg = load_config(args.config)

    from . import analyze as an
    from . import stages as st

    run = {
        "baseline": lambda: st.baseline(cfg),
        "generate": lambda: st.generate(cfg, args.limit),
        "judge": lambda: st.judge(cfg),
        "monitor": lambda: st.monitor(cfg),
        "analyze": lambda: an.analyze(cfg),
    }
    for stage in STAGES if args.stage == "all" else [args.stage]:
        print(f"\n=== {stage} ===")
        run[stage]()


if __name__ == "__main__":
    main()
