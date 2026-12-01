"""Replay common racing-agent recovery after matched post-pass impulses."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from engine import DT, load_track, simulate, write_run

HERE = Path(__file__).resolve().parent
SOURCE = (
    ("attack_v2", "inner_outside_4229_full", 2),
    ("attack", "inner_inside_4021_full", 1),
)
BRANCHES = ("feedback", "immediate_grip", "open")
THRESHOLDS = dict(beta_deg=7., yaw_error_rad_s=.65, velocity_heading_error_rad=.22, hold_s=.15)


def load_job(source):
    folder, name, version = source
    saved = HERE / "results" / folder / name
    metadata = json.loads(saved.with_suffix(".json").read_text())
    with np.load(saved.with_suffix(".npz")) as archive:
        starts = (archive["q_ego"][0], archive["q_rival"][0])
    parameters = {key: metadata[key] for key in
                  ("role", "style", "surface", "arm", "seed", "ego_scale", "rival_scale")}
    parameters.update(gate=metadata["gate_station"], defense_version=version)
    return saved, starts, parameters, metadata


def intervals(t, mask):
    hits = np.flatnonzero(mask)
    groups = np.split(hits, np.flatnonzero(np.diff(hits) > 1) + 1)
    return [(float(t[group[0]]), float(t[group[-1]])) for group in groups if len(group)]


def rejoin(trace, reference, shock):
    t, ego = trace["t"], trace["ego"]
    beta = np.rad2deg(ego[:, 5])
    nominal_station = reference["q_ego"][:, 0]
    station = trace["q_ego"][:, 0]
    if (np.diff(nominal_station) <= 0.).any():
        raise ValueError("Reference trajectory must progress monotonically for station-matched errors")
    in_domain = (station >= nominal_station[0]) & (station <= nominal_station[-1])
    yaw_rate_error = ego[:, 4] - np.interp(station, nominal_station, reference["ego"][:, 4])
    heading = np.unwrap(ego[:, 2] + ego[:, 5])
    nominal_heading = np.unwrap(reference["ego"][:, 2] + reference["ego"][:, 5])
    heading_error = heading - np.interp(station, nominal_station, nominal_heading)
    heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))
    clean = (trace["body_gap"] >= 0.) & (trace["road"].min(axis=1) >= 0.)
    post = t >= shock - 1e-9
    drift = post & in_domain & clean & (abs(beta) >= 8.) & (abs(ego[:, 4]) >= .45) & (trace["rear"] >= .82)
    drifts = intervals(t, drift)
    longest = max(drifts, key=lambda span: span[1]-span[0], default=None)
    after_drift = longest[1] if longest else shock
    recovered = (post & in_domain & clean & (abs(beta) <= THRESHOLDS["beta_deg"])
                 & (abs(yaw_rate_error) <= THRESHOLDS["yaw_error_rad_s"])
                 & (abs(heading_error) <= THRESHOLDS["velocity_heading_error_rad"]))
    held = next((start for start, end in intervals(t, recovered & (t >= after_drift))
                 if end - start >= THRESHOLDS["hold_s"] - 1e-9), None)
    yaw_rate_error[~in_domain] = np.nan
    heading_error[~in_domain] = np.nan
    trace.update(recovery_yaw_error=yaw_rate_error, recovery_heading_error=heading_error,
                 recovery_conditions=recovered, recovery_drift=drift)
    return dict(recovery_start_s=held, recovery_latency_s=None if held is None else held-shock,
                recovery_confirmed_s=None if held is None else held+THRESHOLDS["hold_s"],
                firing_beta_deg=float(beta[post][0]), max_abs_post_beta_deg=float(abs(beta[post]).max()),
                final_beta_deg=float(beta[-1]), longest_post_drift_s=0. if longest is None else longest[1]-longest[0],
                post_drift_intervals=[span for span in drifts if span[1] > span[0]])


def check_prefix(reference, trace, tick, delta):
    for key in ("t", "ego", "rival", "q_ego", "q_rival", "ego_control", "rival_control", "choice"):
        np.testing.assert_allclose(trace[key][:tick], reference[key][:tick], rtol=0., atol=1e-10,
                                   err_msg=key + " pre-impulse prefix")
    for key in ("ego", "q_ego"):
        offset = np.zeros(trace[key].shape[1])
        offset[4:6] = delta
        np.testing.assert_allclose(trace[key][tick] - reference[key][tick], offset, atol=1e-10, rtol=0.,
                                   err_msg=key + " at impulse")
    for key in ("rival", "q_rival"):
        np.testing.assert_allclose(trace[key][tick], reference[key][tick], atol=1e-10, rtol=0.,
                                   err_msg=key + " at impulse")


def run(job):
    source, impulses, output = job
    saved, starts, config, source_metadata = load_job(source)
    folder, name, _ = source
    base = load_track()
    baseline, nominal = simulate(base, *starts, **config)
    if baseline["first_pass_s"] is None:
        raise ValueError(f"Current-source nominal replay {name} did not confirm a pass")
    with np.load(saved.with_suffix(".npz")) as recorded:
        n = min(len(recorded["t"]), len(nominal["t"]))
        nominal_diff = float(abs(recorded["ego"][:n] - nominal["ego"][:n]).max())
    tick = int(round((baseline["first_pass_s"] + .04) / DT))
    shock = tick * DT
    report = dict(source=str(saved.relative_to(HERE)), archived_first_pass_s=source_metadata["first_pass_s"],
                  nominal_first_pass_s=baseline["first_pass_s"], nominal_gate_retained=baseline["gate_lead"],
                  archived_nominal_ego_max_abs_difference=nominal_diff,
                  archived_nominal_sample_count_match=n == len(nominal["t"]) == round(source_metadata["time_s"]/DT)+1,
                  shock_s=shock, shock_station_m=float(nominal["q_ego"][tick, 0]), impulses=[])
    prefix = f"{folder}_{name}"
    write_run(output, prefix+"_nominal", baseline, nominal)
    for impulse in impulses:
        tag = impulse["id"]
        delta = (impulse["delta_yaw_rate"], float(np.deg2rad(impulse["delta_beta_deg"])))
        result = dict(impulse=tag, delta_yaw_rate_rad_s=delta[0], delta_beta_rad=delta[1], branches={})
        for branch in BRANCHES:
            replay = nominal["ego_control"] if branch == "open" else None
            m, trace = simulate(base, *starts, **config, perturb=(tick, *delta),
                                after_grip=branch == "immediate_grip", replay_inputs=replay)
            check_prefix(nominal, trace, tick, delta)
            available = min(len(trace["t"]), len(nominal["t"]))
            if replay is not None:
                np.testing.assert_allclose(trace["ego_control"][tick:available], replay[tick:available],
                                           rtol=0., atol=1e-10, err_msg="open replay commands")
            data = rejoin(trace, nominal, shock)
            m.update(data, recovery_branch=branch, shock_s=shock, impulse=tag,
                     open_replay_samples_after_nominal=max(0, len(trace["t"])-len(nominal["t"]))
                     if replay is not None else None)
            write_run(output, f"{prefix}_{tag}_{branch}", m, trace)
            result["branches"][branch] = {key: m[key] for key in
                                          ("status", "gate_lead", "rival_first_clear_s", "time_s",
                                           "finish_lead_m", "min_body_m", "min_road_m",
                                           "open_replay_samples_after_nominal", *data)}
        report["impulses"].append(result)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results" / "recovery_race")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    impulses = json.loads((HERE.parent / "study_results" / "recovery" / "summary.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        cases = list(workers.map(run, [(source, impulses, args.output) for source in SOURCE]))
    result = dict(phase="fixed development diagnostics", conditions=THRESHOLDS,
                  reference="unperturbed same agent interpolated at matched ego station",
                  profiles=cases)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    for case in cases:
        print(case["source"], case["shock_s"])
        for kick in case["impulses"]:
            print(kick["impulse"], {name: (row["status"], row["gate_lead"], row["recovery_latency_s"])
                                    for name, row in kick["branches"].items()})


if __name__ == "__main__":
    main()
