"""Predict at a moving fork, then run the selected and counterfactual feedback policies."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import moving_forecast as model
from decision_study import GATE, RECOVERY_HOLD, RIVAL_SCALE
from engine import (CarParams, DT, HOLD, PASS_GAP, car_corners, execution_guard, from_world,
                    intervals, load_track, opponent, rectangle_margin, rk4, road_margin,
                    score, simulate, start_state, tire_forces, write_run)
from surface import SurfaceField

HERE = Path(__file__).resolve().parent
STATION = 42.
SEEDS = (8219, 8543, 8803, 9151)
DURATION = .12
ADVANTAGE = .05
FIELDS = ("gate", "stable_pass", "pass", "lead_m", "min_margin_m", "drift_s",
          "peak_beta_deg", "ordinary_score", "exit_bin")


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def support(rows, weights):
    weights = weights / weights.sum()
    # A failure to complete either car's run offsets a stable retained pass.
    clean, stable, passed = weights @ rows[:, :3]
    value = stable - (1. - clean)
    return float(value), float(clean), float(stable), float(passed)


def rank(rows, weights, ordinary):
    if ordinary:
        return (float(rows[:, 7].min()), float(np.average(rows[:, 7], weights=weights)))
    return (*support(rows, weights), float(np.average(rows[:, 7], weights=weights)))


def entry_policy(row, exits, weights, ordinary=False):
    # The same observed handoff is required to trigger the same exit.
    keys = row[0, :, 8].astype(int)
    np.testing.assert_array_equal(row[:, :, 8], np.broadcast_to(keys, row[:, :, 8].shape))
    scenarios = np.arange(len(keys))
    def best(mask):
        return int(max(exits, key=lambda j: rank(row[j, mask], weights[mask], ordinary)))
    fallback = best(scenarios)
    mapping = {str(k): best(np.flatnonzero(keys == k)) for k in set(keys) if k >= 0}
    selected = [mapping.get(str(k), fallback) for k in keys]
    return row[selected, scenarios], {"exits": mapping, "fallback": fallback}


def select(matrix, odds):
    outside = 1. / (1. + np.exp(-odds))
    weights = .5 * np.array([1.-outside, outside, 1.-outside, outside])
    likely = int(odds > 0.)
    guarded = np.array([model.is_guarded(opt) for opt in model.EXITS])
    if not guarded.any():
        raise ValueError("The bank must contain a guarded exit")
    groups = {"grip": [], "drift": [], "ordinary": []}
    for i, option in enumerate(model.ENTRIES):
        for label in ("ordinary", "grip" if model.is_guarded(option) else "drift"):
            exits = np.flatnonzero(guarded) if label == "grip" else range(len(guarded))
            rows, policy = entry_policy(matrix[i], exits, weights, label == "ordinary")
            value, clean, stable, passed = support(rows, weights)
            drift = float(rows[likely, 5])
            window = drift >= DURATION - 1e-8
            grip_valid = bool(rows[likely, 6] <= 7.25)
            policy.update(entry=i, predicted_value=value, clean_support=clean, stable_support=stable,
                          pass_support=passed, predicted_drift_s=drift, predicted_grip=grip_valid,
                          predicts_drift=window)
            r = rank(rows, weights, label == "ordinary")
            if label == "drift":
                # A short or absent slide remains in the raw archive as an unqualified alternative.
                r = (window, *r) if window else (False, drift, *r)
            elif label == "grip":
                r = (grip_valid, *r)
            groups[label].append((r, policy))
    plans = {key: max(items, key=lambda item: item[0])[1] for key, items in groups.items()}
    drift, grip = plans["drift"], plans["grip"]
    gain = drift["predicted_value"] - grip["predicted_value"]
    action = "drift" if drift["predicts_drift"] and gain > ADVANTAGE else "grip"
    return dict(action=action, advantage=float(gain), inside_probability=float(1.-outside),
                supports=weights.tolist(), plans=plans)


def current_hold(trace):
    lead = trace["q_ego"][:, 0] - trace["q_rival"][:, 0]
    good = (lead >= PASS_GAP) & (trace["full_clearance"] > 0)
    good &= (trace["body_gap"] >= 0) & (trace["road"].min(axis=1) >= 0)
    spans = intervals(trace["t"], good)
    return float(spans[-1][1] - spans[-1][0]) if spans and good[-1] else 0.


def physical_replay(data, prefix, maps, field, style, plan):
    bend, track, refs = data
    world = np.array([prefix["ego"][-1], prefix["rival"][-1]])
    q = np.array([prefix["q_ego"][-1], prefix["q_rival"][-1]])
    start = float(prefix["t"][-1])
    actual_block = float(prefix["rival_block"][-1])
    pars = [CarParams(), CarParams()]
    logs, bin_used, exit_index = [], -1, -1
    for k in range(401):
        elapsed = k * DT
        if k:
            q = from_world(bend, world, q[:, 0])
        x, y = q
        if elapsed >= model.HANDOFF - 1e-9 and bin_used < 0:
            bin_used = int(model.handoff_bin(x, y))
            exit_index = plan["exits"].get(str(bin_used), plan["fallback"])
        option = model.EXITS[exit_index] if bin_used >= 0 else model.ENTRIES[plan["entry"]]
        phase = elapsed - model.HANDOFF if bin_used >= 0 else elapsed
        u = model.command(x, y, phase, maps, track, refs, option)
        mus = field(q[:, 0], q[:, 1])
        v, next_block = opponent(y, x, actual_block, DT, track, refs, mus[1], 0, style, RIVAL_SCALE)
        v, _ = execution_guard(y, v, mus[1:], track)
        for par, mu in zip(pars, mus):
            par.friction_coeff = mu
        rear = tire_forces(world[0, :6], (u[0], world[0, 6]), pars[0])["utilization_rear"]
        road = road_margin(bend, world, 1.50)
        margin = rectangle_margin(world[:1], world[1:])[0]
        corners = np.vstack([car_corners(pose) for pose in world])
        ss = bend.project(corners, initial=np.repeat(q[:, 0], 4))[0].reshape(2, 4)
        clear = ss[0].min() - ss[1].max()
        logs.append((start+elapsed, *world.copy(), *q.copy(), u, v, mus, rear, margin, road, clear,
                     ss[1].min()-ss[0].max(), actual_block,
                     bool(elapsed >= model.HANDOFF - 1e-9 and model.has_recovered(x, refs))))
        if margin < 0.: status = "contact"
        elif road[0] < 0.: status = "ego_road"
        elif road[1] < 0.: status = "rival_road"
        elif x[0] >= GATE: status = "gate"
        elif k == 400: status = "timeout"
        else:
            for i, ctrl in enumerate((u, v)):
                world[i] = rk4(world[i], ctrl, DT, pars[i])
            actual_block = next_block
            continue
        break
    keys = ("t", "ego", "rival", "q_ego", "q_rival", "ego_control", "rival_control", "mu", "rear",
            "body_gap", "road", "full_clearance", "rival_clearance", "rival_block", "recovery_condition")
    tail = {key: np.asarray(col) for key, col in zip(keys, zip(*logs))}
    arr = {key: np.concatenate((prefix[key][:-1], tail[key])) for key in keys[:-1]}
    arr["recovery_condition"] = np.r_[np.zeros(len(prefix["t"])-1, bool), tail["recovery_condition"]]
    arr.update(truth_grid=prefix["truth_grid"], fork_s=np.array(start))
    m = score(arr, status, GATE)
    clean = (tail["body_gap"] >= 0.) & (tail["road"].min(axis=1) >= 0.)
    stable = intervals(tail["t"], tail["recovery_condition"] & clean)
    final_stable = stable[-1][1]-stable[-1][0] if stable and tail["recovery_condition"][-1] and clean[-1] else 0.
    drift = (abs(np.rad2deg(tail["ego"][:, 5])) >= 8.) & (abs(tail["ego"][:, 4]) >= .45) & (tail["rear"] >= .82) & clean
    spans = intervals(tail["t"], drift)
    sustained = [(float(a), float(b)) for a, b in spans if b-a >= DURATION-1e-8]
    m.update(fork_s=start, track="lkarting", handoff_bin=bin_used, exit_choice=exit_index,
             qualified_drift=bool(sustained), qualified_spans=sustained,
             drift_before_pass=bool(any(a <= m["first_pass_s"] for a, _ in sustained)) if m["first_pass_s"] is not None else False,
             clean_gate=status=="gate", final_stable_s=float(final_stable),
             stable_pass=bool(m["gate_lead"] and final_stable >= RECOVERY_HOLD-1e-8),
             post_fork_peak_beta_deg=float(abs(np.rad2deg(tail["ego"][:, 5])).max()))
    m["race_value"] = int(m["stable_pass"])-int(not m["clean_gate"])
    return m, arr


def run_case(root, data, seed, wet, style):
    bend, track, refs = data
    case = root / f"{wet}_{'inside' if style < 0 else 'outside'}_{seed}"
    case.mkdir()
    x, y = start_state(33., track, refs), start_state(33.70, track, refs, index=2)
    y[3] = .90 * x[3]
    meta, prefix = simulate(data, x, y, seed=seed, surface=wet, style=style, fork_station=STATION)
    row = {"case":case.name, "seed":seed, "wet":wet, "style":style, "approach":meta["status"]}
    if meta["status"] != "decision":
        write_run(case, "approach", meta, prefix)
        return row
    x, y = prefix["q_ego"][-1], prefix["q_rival"][-1]
    maps = np.stack([prefix["sensor_mean"][-1], prefix["sensor_lower"][-1]]).astype(float)
    odds = meta["decisions"][-1]["style_log_odds"]
    matrix = model.bank(x, y, prefix["modeled_blocks_at_stop"], maps, track, refs, current_hold(prefix))
    choice = select(matrix, odds)
    np.savez_compressed(case / "forecast.npz", matrix=matrix, maps=maps, x=x, y=y, odds=odds,
                        blocks=prefix["modeled_blocks_at_stop"], initial_hold=current_hold(prefix),
                        entries=model.ENTRIES, exits=model.EXITS, fields=FIELDS)
    dump(case / "decision.json", choice)
    field = SurfaceField(wet, seed)
    row.update(fork_s=float(prefix["t"][-1]), station=float(x[0]), fork_beta_deg=float(np.rad2deg(x[5])),
               action=choice["action"], advantage=choice["advantage"],
               offered_drift=choice["plans"]["drift"]["predicts_drift"],
               prior_pass=meta["first_pass_s"] is not None)
    outcomes = {}
    for arm, plan in choice["plans"].items():
        m, a = physical_replay(data, prefix, maps, field, style, plan)
        outcomes[arm] = m
        write_run(case, arm, m, a)
    dump(case / "outcomes.json", outcomes)
    for arm in ("drift", "grip", "ordinary", "selected"):
        m = outcomes[choice["action"] if arm == "selected" else arm]
        for field in ("qualified_drift", "drift_before_pass", "clean_gate", "gate_lead", "stable_pass",
                      "race_value", "status", "post_fork_peak_beta_deg"):
            row[arm+"_"+field] = m[field]
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    seeds = (301,) if args.pilot else SEEDS
    jobs = [(s, wet, style) for s in seeds for wet in ("inner", "outer") for style in (-1, 1)]
    dump(root / "design.json", dict(fork_station=STATION, handoff_s=model.HANDOFF, seeds=seeds,
         conditions=jobs, duration_s=DURATION, value_margin=ADVANTAGE, fields=FIELDS,
         sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                  (Path(__file__),Path(model.__file__),HERE/"engine.py",HERE/"decision_study.py")}))
    data = load_track()
    rows = []
    for seed, wet, style in jobs:
        row = run_case(root, data, seed, wet, style)
        rows.append(row)
        print(row["case"],row.get("action"),[(a,row.get(a+"_race_value"),row.get(a+"_qualified_drift")) for a in ("drift","grip")], flush=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (root/"cases.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

if __name__ == "__main__":
    main()
