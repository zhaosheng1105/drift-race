"""Evaluate paired grip and drift passes against a 0.90-speed grip rival."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path

import casadi as ca
import numpy as np

from model import (BASE, CAR_LENGTH, CAR_WIDTH, GRIP, TRACK_FILE, Bend, CarParams,
                   rectangle_margin, road_margin, tire_forces)
from spatial import (DRIFT_THRESHOLD, GATE, PASS_GAP, PASS_HOLD, REPLAY_STEP, SPEED_RATIO,
                     START, MovingRival, SpatialOptimizer, fastest_reference, replay, slowed_reference)


def gate_result(bend, plan, mu, width, rival, grip, gate):
    trace = replay(bend, plan, mu)
    crosses = np.flatnonzero(trace["s"] >= gate)
    k = int(crosses[0]) if len(crosses) else len(trace["s"]) - 1
    time = trace["t"][:k + 1].copy()
    ego = trace["x"][:k + 1].copy()
    progress = trace["s"][:k + 1].copy()
    opponent = rival.actual_at(time)
    other_s = rival.progress_at(time)
    gap = progress - other_s
    body = rectangle_margin(ego, opponent)
    road = road_margin(bend, ego, width)
    param = CarParams(friction_coeff=mu)
    u = trace["u"][:k + 1] if k + 1 < len(trace["u"]) else np.vstack([trace["u"], trace["u"][-1]])[:k + 1]
    rear = np.asarray([tire_forces(x[:6], [c[0], x[6]], param)["utilization_rear"]
                       for x, c in zip(ego, u)])
    event = (abs(ego[:, 5]) >= DRIFT_THRESHOLD) & (abs(ego[:, 4]) >= .45) & (rear >= .82)
    indices = np.flatnonzero(event)
    intervals = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    longest = max(intervals, key=len)
    drift_duration = float(time[longest[-1]] - time[longest[0]]) if len(longest) else 0.
    held = 0.
    if gap[-1] >= PASS_GAP:
        was_behind = np.flatnonzero(gap < PASS_GAP)
        held = float(time[-1] - time[was_behind[-1] + 1]) if len(was_behind) else float(time[-1])
    rejected = [] if len(crosses) else ["missed_gate"]
    if np.min(body) < 0.:
        rejected.append("body_contact")
    if np.min(road) < 0.:
        rejected.append("road")
    if np.max(abs(ego[:, 6])) > .4102 or np.min(ego[:, 3]) <= .90:
        rejected.append("plant_bounds")
    if grip and np.max(abs(ego[:, 5])) > np.deg2rad(7.25):
        rejected.append("grip_cap")
    if abs(ego[-1, 5]) > np.deg2rad(7) or abs(
            (ego[-1, 2] + ego[-1, 5] - trace["yaw_ref"][k] + np.pi) % (2*np.pi) - np.pi) > .28:
        rejected.append("unrecovered_exit")
    if time[-1] > rival.max_time:
        rejected.append("rival_horizon")
    summary = dict(
        valid=not rejected, reject=",".join(rejected), pass_held=not rejected and held >= PASS_HOLD,
        time=float(time[-1]), gap=float(gap[-1]), peak_gap=float(np.max(gap)),
        exit_v=float(ego[-1, 3]), rival_exit_v=float(opponent[-1, 3]),
        lead_hold_s=held, drift_s=drift_duration, peak_beta_deg=float(np.rad2deg(max(abs(ego[:,5])))),
        min_body_margin=float(np.min(body)), min_road_margin=float(np.min(road)),
        rival_initial_speed=float(opponent[0, 3]), ego_initial_speed=float(ego[0, 3]),
        exit_beta_deg=float(np.rad2deg(ego[-1, 5])),
        drift_begin_s=float(progress[longest[0]]) if len(longest) else None,
        drift_end_s=float(progress[longest[-1]]) if len(longest) else None,
    )
    data = dict(t=time, ego=ego, rival=opponent, s_ego=progress, s_rival=other_s, body_gap=body,
                road_margin=road, rear_utilization=rear, controls=u)
    return summary, data


def initial_ego(reference, opponent):
    station, q, _ = reference
    initial = np.array([np.interp(START, station, value) for value in q[:6]])
    # The initial speed ratio is 0.90 even when the cars occupy different stations.
    target = opponent.actual_at(0.)[3] / SPEED_RATIO
    initial[3] *= target / initial[2]
    initial[2] = target
    initial[4] = np.clip(initial[4], -GRIP + .006, GRIP - .006)
    return initial


def solve_match(bend, reference, rival, width, mu, log_id, gate, recover_at_gate):
    attempts = []
    recovery_station = gate if recover_at_gate else None
    optimizer = SpatialOptimizer(bend, width, mu, START, gate + .10, rival=rival,
                                 recovery_station=recovery_station)
    state = initial_ego(reference, rival)

    def add(kind, name, limit, force, guess):
        status, plan = optimizer.solve(state, limit, force, guess)
        entry = dict(kind=kind, seed=name, solver=status)
        if plan is not None:
            entry["predicted_time"] = float(plan[1][6, -1])
        attempts.append((entry, plan))
        if os.getenv("DRIFT_TRACE_ATTEMPTS"):
            print(log_id, kind, name, status, entry.get("predicted_time"), flush=True)
        return plan

    grips = []
    for label, shift in (("inside", -.46), ("outside", .46), ("line", 0.)):
        guess = optimizer.guess(state, reference, shift)
        plan = add("grip", label, GRIP - .002, -1., guess)
        if plan is not None:
            grips.append((label, plan))
    grips.sort(key=lambda item: item[1][1][6, -1])
    if grips:
        label, winner = grips[0]
        add("open", "grip_" + label, .43, -1., optimizer.guess(state, winner))
    else:
        for label, shift in (("inside", -.46), ("outside", .46)):
            add("open", label, .43, -1., optimizer.guess(state, reference, shift))
    for label, shift in (("inside", -.46), ("outside", .46)):
        seed = next((p for side, p in grips if side == label), None)
        guess = optimizer.guess(state, seed) if seed is not None else optimizer.guess(
            state, reference, shift)
        forced = add("forced", label, .43, np.deg2rad(10.5), guess)
        if forced is not None:
            add("open", "forced_" + label, .43, -1., optimizer.guess(state, forced))

    winners = {}
    seen = []
    for row, plan in attempts:
        if plan is None:
            continue
        duplicate = next((same for same, other in seen if row["kind"] == same["kind"]
                          and np.max(np.abs(plan[1] - other[1])) < .002), None)
        if duplicate is not None:
            row["same_as"] = duplicate["seed"]
            continue
        seen.append((row, plan))
        outcome, data = gate_result(bend, plan, mu, width, rival, row["kind"] == "grip", gate)
        row.update(outcome)
        if not row["valid"]:
            continue
        modes = ["grip"] if row["peak_beta_deg"] <= 7.25 else ["open"]
        if row["drift_s"] >= .30:
            modes.append("drift")
        modes.append("allowed")
        for kind in modes:
            best = winners.get(kind)
            if best is None or (row["pass_held"], row["gap"]) > (best[0]["pass_held"], best[0]["gap"]):
                winners[kind] = (row.copy(), data)
    return [r for r, _ in attempts], winners


def group(config, *, gate=GATE, recover_at_gate=False):
    output, width, mu, gaps, shifts = config
    bend = Bend()
    reference, statuses = fastest_reference(bend, width, mu)
    ident = f"w{width:.2f}_mu{mu:.2f}"
    ref_trace = replay(bend, reference, mu)
    metadata = {
        "reference": {"min_margin": float(np.min(road_margin(bend, ref_trace["x"], width))),
                      "max_beta": float(np.rad2deg(max(abs(ref_trace["x"][:, 5])))),
                      "duration": float(ref_trace["t"][-1]), "solver_attempts": statuses},
    }
    rows = []
    for gap in gaps:
        for label, shift in shifts:
            case_id = f"{ident}_gap{gap:.2f}_{label}"
            row = dict(id=case_id, width=width, mu=mu, gap=gap, policy=label, **metadata)
            extra_margin = .025 if label == "inside_robust" else 0.
            status, trace = slowed_reference(bend, width, mu, reference, gap, shift, extra_margin)
            row["opponent"] = dict(solver=status)
            if trace is not None:
                beta = float(np.rad2deg(np.max(np.abs(trace["x"][:, 5]))))
                margin = float(np.min(road_margin(bend, trace["x"], width)))
                s, q, _ = reference
                ideal = SPEED_RATIO * np.interp(trace["s"], s, q[2])
                error = trace["x"][:, 3] - ideal
                row["opponent"].update(
                    max_beta_deg=beta, min_road_margin=margin,
                    speed_error_rms=float(np.sqrt(np.mean(error ** 2))),
                    speed_error_max=float(np.max(abs(error))),
                )
                if beta <= 7.25 and margin >= 0. and np.min(np.diff(trace["s"])) >= -1e-5:
                    opponent = MovingRival(trace, gap, label)
                    attempts, best = solve_match(bend, reference, opponent, width, mu, case_id,
                                                 gate, recover_at_gate)
                    row["attempts"] = attempts
                    row.update({key: result for key, (result, _) in best.items()})
                    if best:
                        np.savez_compressed(
                            output / (case_id + ".npz"),
                            **{f"{key}_{field}": value for key, (_, values) in best.items()
                               for field, value in values.items()})
            (output / (case_id + ".json")).write_text(json.dumps(row, indent=2) + "\n")
            rows.append(row)
            print(case_id, {key: (round(row[key]["gap"], 3), row[key]["pass_held"],
                                  round(row[key]["drift_s"], 2))
                            for key in ("grip", "drift", "open", "allowed") if key in row},
                  row["opponent"], flush=True)
    return rows


def write_results(output, rows):
    fields = ("valid", "gap", "pass_held", "time", "drift_s", "peak_beta_deg", "lead_hold_s",
              "exit_v", "rival_exit_v", "min_body_margin", "min_road_margin", "rival_initial_speed",
              "ego_initial_speed", "peak_gap")
    with (output / "results.csv").open("w", newline="") as handle:
        columns = ["id", "width", "mu", "gap", "policy"]
        groups = ("grip", "drift", "open", "allowed")
        writer = csv.DictWriter(handle, fieldnames=columns + [
            f"{key}_{field}" for key, field in itertools.product(groups, fields)])
        writer.writeheader()
        for row in rows:
            writer.writerow({**{field: row[field] for field in columns}, **{
                f"{key}_{field}": row.get(key, {}).get(field)
                for key, field in itertools.product(groups, fields)}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["one", "grid", "game", "inside"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.stage == "one":
        settings, gaps = [(1.8, .6)], [.85]
    elif args.stage == "grid":
        settings, gaps = list(itertools.product([1.5, 1.8, 2.1], [.50, .60, .75])), [.65, 1.15, 1.70]
    else:
        settings, gaps = [(1.5, .6), (1.8, .6), (2.1, .6)], [.65, 1.15, 1.70]
    shifts = [("racing_line", 0.)]
    if args.stage == "game":
        shifts += [("inside", -.35), ("outside", .35)]
    elif args.stage == "inside":
        shifts = [("inside_robust", -.35)]
    source_dir = Path(__file__).resolve().parent
    paths = [TRACK_FILE, BASE / "python_lmpc" / "vehicle_model.py",
             source_dir / "model.py", source_dir / "spatial.py", source_dir / "compare.py"]
    manifest = dict(stage=args.stage, widths_mu=settings, initial_gaps=gaps, rival_strategies=shifts,
                    start=START, gate=GATE, initial_speed_ratio=SPEED_RATIO, max_replay_dt=REPLAY_STEP,
                    pass_lead=PASS_GAP, pass_hold_s=PASS_HOLD, car_size=[CAR_LENGTH, CAR_WIDTH],
                    casadi=ca.__version__,
                    sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    configs = [(args.output, width, mu, gaps, shifts) for width, mu in settings]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(itertools.chain.from_iterable(pool.map(group, configs)))
    write_results(args.output, rows)



if __name__ == "__main__":
    main()
