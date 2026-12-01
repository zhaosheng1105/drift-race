"""Replicate two pilot lineups with new dry-surface and observation seeds."""

import argparse
from dataclasses import replace
from pathlib import Path

if __package__:
    from .defense import Case, run
else:
    from defense import Case, run


NOMINAL = (
    Case("outside", 1, 33.81, .91, 1700, .85, .93, .88, .91, 44.4, .04, .04),
    Case("cutback", -1, 33.83, .92, 1702, .85, .93, .88, .90, 44.4, .04, .04),
)
SEEDS = (5013, 5041, 5067, 5099)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = tuple(
        replace(case, name=f"rep_{case.name}_{seed}", seed=seed)
        for case in NOMINAL for seed in SEEDS
    )
    run(args.output, cases, "replication", defense_version=2)


if __name__ == "__main__":
    main()
