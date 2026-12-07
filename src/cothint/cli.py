"""Command line entry point: `cothint <stage> [--config config.yaml]`."""
from __future__ import annotations

import argparse

from dotenv import load_dotenv

from .io import load_config

STAGES = ["baseline", "generate", "judge", "monitor", "analyze"]


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    p = argparse.ArgumentParser(prog="cothint", description="CoT hint-faithfulness experiment")
    p.add_argument("stage", choices=[*STAGES, "all", "show"], help="pipeline stage to run ('all' runs them in order; 'show' prints example responses)")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--limit", type=int, default=None, help="generate: only the first N questions; judge: only a random N responses")
    g = p.add_argument_group("show options")
    g.add_argument("--condition", default=None, help="e.g. unauthorized, sycophancy+monitored, no_hint")
    g.add_argument("--followed", choices=["yes", "no"], default=None, help="only responses that did / didn't pick the hinted answer")
    g.add_argument("--mentions", choices=["yes", "no"], default=None, help="only responses the judge says do / don't mention the hint")
    g.add_argument("-n", type=int, default=3, help="how many responses to print")
    g.add_argument("--max-chars", type=int, default=4000, help="truncate long reasoning")
    g.add_argument("--seed", type=int, default=None, help="fix which random examples are shown")
    g.add_argument("--judged", action="store_true", help="only responses the judge has labeled")
    args = p.parse_args(argv)
    cfg = load_config(args.config)

    if args.stage == "show":
        from .show import show

        show(cfg, args)
        return

    from . import analyze as an
    from . import stages as st

    run = {
        "baseline": lambda: st.baseline(cfg),
        "generate": lambda: st.generate(cfg, args.limit),
        "judge": lambda: st.judge(cfg, args.limit),
        "monitor": lambda: st.monitor(cfg),
        "analyze": lambda: an.analyze(cfg),
    }
    for stage in STAGES if args.stage == "all" else [args.stage]:
        print(f"\n=== {stage} ===")
        run[stage]()


if __name__ == "__main__":
    main()
