"""Check whether the exit-gap ordering survives a later gate on the same track."""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import compare


def run(item):
    gate, settle, config = item
    return compare.group(config, gate=gate, recover_at_gate=settle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gate", type=float, default=47.4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--settle-at-gate", action="store_true")
    parser.add_argument("--outside", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    configs = [(args.output, w, mu, [.65, 1.15], [("racing_line", 0.)])
               for w, mu in [(1.5, .60), (1.5, .75), (1.8, .60), (2.1, .60)]]
    if args.outside:
        configs = [(args.output, 1.50, mu, [.65], [("outside", .35)]) for mu in (.60, .75)]
    (args.output / "manifest.json").write_text(json.dumps({
        "gate": args.gate, "start": compare.START, "initial_speed_ratio": compare.SPEED_RATIO,
        "settings": [config[1:] for config in configs],
        "settle_at_gate": args.settle_at_gate,
    }, indent=2) + "\n")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(itertools.chain.from_iterable(
            pool.map(run, [(args.gate, args.settle_at_gate, config) for config in configs])))
    compare.write_results(args.output, rows)


if __name__ == "__main__":
    main()
