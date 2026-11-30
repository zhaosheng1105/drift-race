"""Re-score the published simulation trajectories using only NumPy."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "drift_window"
SCENES = ("wet", "wet_stronger", "wet_later", "dry")


def lead_clock(t, valid):
    resets = np.maximum.accumulate(np.where(valid, -1, np.arange(len(t)))) + 1
    return np.where(valid, t - t[np.minimum(resets, len(t) - 1)], 0.)


def main():
    directory = ROOT / "study_results" / "final"
    counts = {}
    with (directory / "episodes.csv").open() as stream:
        for row in csv.DictReader(stream):
            yes, total = counts.get(row["method"], (0, 0))
            counts[row["method"]] = yes + (row["success"].lower() == "true"), total + 1
    for name, (yes, total) in counts.items():
        print(f"Prescribed rival | {name:20} {yes}/{total}")
    assert counts["drift_race"] == (17, 24) and counts["open_nlp"] == (15, 24)
    assert counts["grip_nlp"] == (0, 24)
    for folder in ("closed_loop_results", "grip_ablation_results"):
        for scenario in SCENES:
            base = ROOT / folder
            meta = json.loads((base / f"{scenario}.json").read_text())
            with np.load(base / f"{scenario}.npz") as data:
                for arm, result in meta["arms"].items():
                    field = lambda key: data[f"{arm}_{key}"]
                    t = field("t")
                    gap = field("progress")[:, 0] - field("progress")[:, 1]
                    valid = (gap >= .52) & (field("full_clearance") > 0)
                    hold = lead_clock(t, valid)[-1]
                    clean = np.min(field("body_gap")) >= 0 and np.min(field("road")) >= 0
                    beta = np.rad2deg(field("ego")[:, 5])
                    success = bool(clean and field("progress")[-1, 0] >= 47.4
                                   and hold >= .4 - 1e-8 and abs(beta[-1]) <= 7.25)
                    assert success == result["retained_pass"], (scenario, arm)
                    if arm == "grip_envelope":
                        assert np.max(abs(beta)) <= 7.
                    print(f"{scenario:12} | {arm:14} retained={success!s:5}  "
                          f"gap={gap[-1]:+.3f} m  hold={hold:.3f} s")


if __name__ == "__main__":
    main()
