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


def first_pass(data, arm):
    t = data[f"{arm}_t"]
    stations = data[f"{arm}_stations"]
    valid = ((stations[:, 0] - stations[:, 1] >= .52)
             & (data[f"{arm}_clear_gap"] > 0.))
    safe = ((data[f"{arm}_body_gap"] >= 0.)
            & (data[f"{arm}_road_margin"] >= 0.))
    confirmed = np.flatnonzero((lead_clock(t, valid) >= .4 - 1e-8)
                               & np.logical_and.accumulate(safe))
    return t[confirmed[0]] if len(confirmed) else None


def check_preview():
    folder = ROOT / "study_results" / "perception"
    report = json.loads((folder / "surface_00.json").read_text())
    notice = report["notice_s"]
    with np.load(folder / "surface_00.npz") as data:
        i = np.searchsorted(data["informed_t"], notice)
        for field in ("t", "ego", "rival", "controls"):
            n = i if field == "controls" else i + 1
            np.testing.assert_array_equal(data["informed_" + field][:n], data["stale_" + field][:n])
        assert data["informed_t"][i] == notice
        for arm, target in (("informed", 2.417242), ("stale", 2.787843)):
            speed = np.interp(36.61, data[arm + "_stations"][:, 0], data[arm + "_ego"][:, 3])
            np.testing.assert_allclose(speed, target, atol=1e-6, rtol=0)
            assert report[arm]["seed"] == "drift_reference"
            print(f"Preview | {arm:10} {speed:.3f} m/s at 36.61 m")
        np.testing.assert_allclose(first_pass(data, "informed"), report["informed"]["pass_time"])
        assert first_pass(data, "stale") is None and data["stale_road_margin"][-1] < 0


def runs(t, mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(t[edges[:-1] == 1], t[edges[1:] == -1]))


def check_recovery():
    folder = ROOT / "study_results" / "recovery"
    counts = dict(feedback=0, immediate_grip=0, open=0)
    for case in json.loads((folder / "summary.json").read_text()):
        with np.load(folder / (case["id"] + ".npz")) as data:
            for arm, recorded in case["branches"].items():
                t = data[arm + "_t"]
                ego = data[arm + "_ego"]
                beta = np.abs(np.rad2deg(ego[:, 5]))
                yaw_ref = np.interp(t, data["ref_t"], data["ref_ego"][:, 4])
                drift = ((beta >= 8) & (np.abs(ego[:, 4]) >= .45)
                         & (data[arm + "_rear_utilization"] >= .82))
                intervals = runs(t, drift & (t >= case["shock_time"] - 1e-7))
                start, end = max(intervals, key=lambda ab: ab[1] - ab[0],
                                 default=(case["shock_time"], case["shock_time"]))
                np.testing.assert_allclose(end - start, recorded["drift_hold_s"])
                stable = ((beta <= 7) & (np.abs(ego[:, 4] - yaw_ref) <= .65)
                          & (np.abs(data[arm + "_velocity_heading_error"]) <= .22))
                onset = next((a for a, b in runs(t, stable & (t >= end)) if b - a >= .15), None)
                if onset is None:
                    assert recorded["recovery_s"] is None
                else:
                    np.testing.assert_allclose(onset, recorded["recovery_s"])
                    counts[arm] += 1
    assert counts == dict(feedback=4, immediate_grip=3, open=1)
    print("Recovery | four impulses |", counts)


def main():
    directory = ROOT / "study_results" / "final"
    counts = {}
    with (directory / "episodes.csv").open() as stream:
        for row in csv.DictReader(stream):
            yes, total = counts.get(row["method"], (0, 0))
            arm = row["method"]
            with np.load(directory / (row["id"] + ".npz")) as data:
                moment = first_pass(data, arm)
            assert (moment is not None) == (row["success"].lower() == "true"), (row["id"], arm)
            if moment is not None:
                np.testing.assert_allclose(moment, float(row["pass_time"]))
            counts[arm] = yes + (moment is not None), total + 1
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
    check_preview()
    check_recovery()
