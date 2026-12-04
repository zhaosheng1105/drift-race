"""Freeze and physically replay bounded entry/exit counterfactuals on lkarting."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from engine import (CarParams, DT, HOLD, PASS_GAP, car_corners, ego_control, execution_guard,
                    choose_option, fast_step, forecasts, from_world, grip_at, infer_opponent,
                    intervals, load_track, lookup, opponent, options_for, simulate,
                    rectangle_margin, rk4, road_margin, sat, score, start_state,
                    tire_forces, to_world, wall_margin, write_run)
from numba import njit
from surface import SurfaceField, SurfaceObserver

HERE = Path(__file__).resolve().parent
GATE = 47.4
RETURN_TICK = 210
REPLAN_TICKS = 28
HANDOFF_S = 1.40
RIVAL_SCALE = .84
STEP = .035
HORIZON = 6.30
RECOVERY_HOLD = .15
GRIP = np.deg2rad(7.)
STYLES = (-1, 1)
TEST_SEEDS = (6727, 7069, 7433, 7907)
TRANSFER_SEEDS = (9311, 9563)
SAFETY_MARGIN = .025
# Columns match the common entry controller: mode, lateral offset, speed, waiting.
ENTRIES = np.array([(m, off, speed, 0.) for m in (0., 1.)
                    for off in (-.38, -.18, 0., .20, .40, .62)
                    for speed in (.72, .86, 1., 1.055)]
                   + [(2., off, speed, 0.) for off in (-.24, 0., .35) for speed in (.78, .95)]
                   + [(4., off, speed, 0.) for off in (-.45, .45) for speed in (.8, .98)])
EXITS = np.array([(m, off, speed, 0.) for m, off, speed in [
    (1., -.25, .80), (1., 0., .86), (1., .25, .86), (1., -.25, 1.),
    (1., 0., 1.), (1., .25, 1.), (2., 0., .82), (3., 0., .86), (3., 0., 1.),
    (6., -.20, .90), (6., 0., .96), (6., .20, .90), (1., .37, .70), (1., -.37, .70),
]])
FAMILIES = {"drift": (0., 4.), "grip": (1.,), "wait": (2.,)}
ARMS = ("recovery_aware", "conventional", "forced_drift", "forced_grip", "forced_wait")


@njit(cache=True)
def key_for(x, y):
    """Quantize the public separation and proprioceptive sideslip at handoff."""
    gap = x[0] - y[0]
    gap_bin = 0 if gap < -.80 else (1 if gap < .60 else 2)
    slip_bin = 0 if x[5] < -GRIP else (2 if x[5] > GRIP else 1)
    lane_bin = 0 if y[1] < -.22 else 1
    return 2 * (3 * gap_bin + slip_bin) + lane_bin


@njit(cache=True)
def recovered(x, refs):
    ref = lookup(refs[1], x[0])
    heading = (x[2] + x[5] - ref[1] - ref[4] + np.pi) % (2. * np.pi) - np.pi
    return np.abs(x[5]) <= GRIP and np.abs(x[4] - ref[3]) <= .65 and np.abs(heading) <= .22


@njit(cache=True)
def ego_input(x, y, elapsed, mean, lower, track, refs, option):
    if option[0] == 6.:
        option = option.copy()
        option[0] = 0. if elapsed < .42 else 1.
    mu = grip_at(mean, x[0], x[1])
    u = ego_control(x, y, elapsed, mu, track, refs, option)
    if option[0] not in (0., 4.):
        u, _ = execution_guard(x, u, np.array([mu, grip_at(lower, x[0], x[1])]), track)
    return u


@njit(cache=True)
def forecast(x0, y0, track, refs, maps):
    # Each entry×exit is integrated under all four scenarios. Ranking consumes this cache.
    n_hyp = 2 * len(maps)
    metrics = np.empty((len(ENTRIES), len(EXITS), n_hyp, 9))
    for i in range(len(ENTRIES)):
        for j in range(len(EXITS)):
            for h in range(n_hyp):
                grid = maps[h // 2]
                style = -1 if h % 2 == 0 else 1
                x, y = x0.copy(), y0.copy()
                block, clearance_hold, recovered_hold = 0., 0., 0.
                did_recover = False
                key, margin, peak, elapsed = -1, 99., abs(x[5]), 0.
                for k in range(round(HORIZON / STEP)):
                    t = k * STEP
                    if t >= HANDOFF_S - 1e-9 and key == -1:
                        key = key_for(x, y)
                    post = key >= 0
                    opt = EXITS[j] if post else ENTRIES[i]
                    u = ego_input(x, y, t-HANDOFF_S if post else t, maps[0], maps[1], track, refs, opt)
                    mu = grip_at(grid, x[0], x[1])
                    my = grip_at(grid, y[0], y[1])
                    v, block = opponent(y, x, block, STEP, track, refs, my, 0, style, RIVAL_SCALE)
                    v, _ = execution_guard(y, v, np.array([my]), track)
                    x, y = fast_step(x, u, STEP, mu, track), fast_step(y, v, STEP, my, track)
                    peak = max(peak, abs(x[5]))
                    margin = min(margin, sat(x, y, track), wall_margin(x, track), wall_margin(y, track))
                    clearance_hold = clearance_hold + STEP if x[0] - y[0] >= .60 else 0.
                    recovered_hold = recovered_hold + STEP if post and recovered(x, refs) else 0.
                    did_recover = did_recover or recovered_hold >= RECOVERY_HOLD + STEP - 1e-9
                    elapsed = t + STEP
                    if margin < 0. or x[0] >= GATE:
                        break
                lead = x[0] - y[0]
                terminal = x[0] >= GATE and margin >= 0. and clearance_hold >= HOLD and abs(x[5]) <= np.deg2rad(7.25)
                nominal_rank = (.61*(x[0]-x0[0]) + .42*x[3]*np.cos(x[2]+x[5]) - .32*elapsed
                                - .96*abs(x[5]) + 1.65*min(max(lead, -3.), 3.) + 4.*terminal)
                if margin < 0.:
                    nominal_rank = -45. + 4.8*elapsed + 75.*margin
                else:
                    nominal_rank -= 33.*max(.025-margin, 0.)
                metrics[i, j, h] = np.array([nominal_rank, terminal and did_recover, terminal,
                                              did_recover, key, margin, lead, peak, elapsed])
    return metrics


FIELDS = ("score", "recover_and_retain", "retain", "recover", "handoff_bin", "margin",
          "finish_lead", "peak_beta_rad", "elapsed")


def policy_rank(rows, recovery_aware):
    scores = rows[:, 0]
    safe = bool((rows[:, 5] >= SAFETY_MARGIN).all())
    return (safe, int(rows[:, 1].sum()) if recovery_aware else 0, float(scores.min()), float(scores.mean()))


def policies(matrix):
    result = {}
    for arm in ARMS:
        aware = arm != "conventional"
        available = FAMILIES[arm.removeprefix("forced_")] if arm.startswith("forced_") else (0., 1., 2., 4.)
        candidates = []
        for i, row in enumerate(matrix):
            if ENTRIES[i, 0] not in available:
                continue
            keys = row[0, :, 4].astype(int)
            np.testing.assert_array_equal(row[:, :, 4], np.broadcast_to(keys, row[:, :, 4].shape))
            fallback = max(range(len(row)), key=lambda j: policy_rank(row[j], aware))
            exits = {}
            for key in set(keys):
                if key >= 0:
                    in_bin = keys == key
                    exits[int(key)] = max(range(len(row)), key=lambda j: policy_rank(row[j, in_bin], aware))
            indices = [exits.get(key, fallback) for key in keys]
            chosen = row[indices, np.arange(len(keys))]
            candidates.append((policy_rank(chosen, aware), dict(entry=i, exits=exits, fallback=fallback,
                               predicted=chosen.tolist())))
        rank, policy = max(candidates, key=lambda v: v[0])
        result[arm] = {**policy, "rank": rank}
    return result


def replay(data, x, y, field, style, maps, policy, continuation=False, handoff_s=HANDOFF_S):
    bend, track, refs = data
    q = np.array([x, y])
    world = np.array([to_world(bend, row) for row in q])
    initial = world.copy()
    params = [CarParams(), CarParams()]
    block = 0.
    handoff, exit_index = -1, -1
    rows = []
    if continuation:
        observer = SurfaceObserver(field, "observed", field.seed+17001, bend)
        observer.snapshot(x, y, 0)
        options = options_for(1.)
        odds, model_blocks = 0., np.zeros(2)
        last_rival, history = y.copy(), []
        rolling_maps, rolling_choice, chosen_at = maps.copy(), None, 0.
        assessed_options, forecast_calls = 0, 0
    for tick in range(round(HORIZON / DT) + 1):
        t = tick * DT
        if tick:
            previous = q
            q = from_world(bend, world, q[:, 0])
            if continuation:
                observer.update_contact(previous[0], q[0], u, DT, track)
        x, y = q
        rolling = continuation and tick >= RETURN_TICK
        if continuation and ((rolling and (tick-RETURN_TICK) % REPLAN_TICKS == 0)
                             or (not rolling and tick % REPLAN_TICKS == 0)):
            if history:
                odds = infer_opponent(np.array(history), last_rival, y, model_blocks, odds, DT,
                                      track, refs, rolling_maps[0], 0, RIVAL_SCALE)
            history, last_rival = [], y.copy()
            new_mean, new_lower, _ = observer.snapshot(x, y, tick)
            rolling_maps = np.stack([new_mean, new_lower])
            if rolling:
                preference = int(np.sign(odds)) if abs(odds) > .45 else 0
                predicted_block = model_blocks[int(preference > 0)] if preference else 0.
                scores, peaks, _ = forecasts(x, y, predicted_block, track, refs, options, rolling_maps,
                                             0, preference, RIVAL_SCALE, GATE, False)
                assessed_options += len(options) * len(rolling_maps)
                forecast_calls += 1
                selected, _ = choose_option(scores, peaks, rolling_choice, False)
                if selected != rolling_choice:
                    chosen_at, rolling_choice = t, selected
        if t >= handoff_s - 1e-9 and handoff == -1:
            if handoff_s < HANDOFF_S:
                gap = x[0] - y[0]
                gap_bin = 0 if gap < -.60 else (1 if gap < .60 else 2)
                slip_bin = 0 if x[5] < -GRIP else (2 if x[5] > GRIP else 1)
                handoff = 3 * gap_bin + slip_bin
            else:
                handoff = key_for(x, y)
            exit_index = policy["exits"].get(handoff, policy["fallback"])
        post = handoff >= 0
        option = EXITS[exit_index] if post else ENTRIES[policy["entry"]]
        if rolling:
            u = ego_control(x, y, t-chosen_at, grip_at(rolling_maps[0], x[0], x[1]),
                            track, refs, options[rolling_choice])
        else:
            u = ego_input(x, y, t-handoff_s if post else t, *maps, track, refs, option)
        if continuation:
            history.append(x.copy())
        mu = field(q[:, 0], q[:, 1])
        v, block = opponent(y, x, block, DT, track, refs, mu[1], 0, style, RIVAL_SCALE)
        v, _ = execution_guard(y, v, mu[1:], track)
        for par, val in zip(params, mu):
            par.friction_coeff = val
        rear = tire_forces(world[0, :6], [u[0], world[0, 6]], params[0])["utilization_rear"]
        body = rectangle_margin(world[:1], world[1:])[0]
        road = road_margin(bend, world, 1.50)
        corners = np.concatenate([car_corners(p) for p in world])
        ss = bend.project(corners, initial=np.repeat(q[:, 0], 4))[0].reshape(2, 4)
        clear = ss[0].min() - ss[1].max()
        rival_clear = ss[1].min() - ss[0].max()
        rows.append((t, *world.copy(), *q.copy(), u, v, mu, rear, body, road, clear, rival_clear,
                     post, exit_index, handoff, block, post and recovered(x, refs), rolling,
                     rolling_choice if rolling else -1))
        if body < 0.: status = "contact"
        elif road[0] < 0.: status = "ego_road"
        elif road[1] < 0.: status = "rival_road"
        elif x[0] >= GATE: status = "gate"
        elif tick == round(HORIZON / DT): status = "timeout"
        else:
            for k, ctrl in enumerate((u, v)):
                world[k] = rk4(world[k], ctrl, DT, params[k])
            continue
        break
    keys = ("t", "ego", "rival", "q_ego", "q_rival", "ego_control", "rival_control", "mu",
            "rear", "body_gap", "road", "full_clearance", "rival_clearance", "post_handoff",
            "exit_choice", "handoff_bin", "rival_block", "recovery_condition", "rolling", "rolling_choice")
    arrays = {key: np.asarray(col) for key, col in zip(keys, zip(*rows))}
    arrays.update(start_world=initial, truth_grid=field.grid)
    report = score(arrays, status, GATE)
    clean = (arrays["road"].min(axis=1) >= 0.) & (arrays["body_gap"] >= 0.)
    runs = intervals(arrays["t"], arrays["recovery_condition"] & clean)
    rejoined = next((float(s) for s, e in runs if e-s >= RECOVERY_HOLD-1e-9), None)
    report.update(entry=policy["entry"], exit_choice=exit_index, handoff_bin=handoff,
                  recovered_at_s=rejoined, recovered_and_retained=rejoined is not None and report["gate_lead"],
                  prehandoff_drift_s=max((min(e, handoff_s-DT)-s for s, e in report["drift_intervals"]
                                          if s < handoff_s), default=0.))
    report["measured_drift_before_handoff"] = report["prehandoff_drift_s"] >= .12-1e-9
    if continuation:
        report.update(rolling_forecast_calls=forecast_calls, rolling_hypothesis_rollouts=assessed_options)
    return report, arrays


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def run(data, output, wet, style, seed, track_name):
    bend, track, refs = data
    x, y = start_state(33., track, refs), start_state(33.70, track, refs, index=2)
    y[3] = .90 * x[3]
    # A simulated renderer uses the wet material; policy receives only the observation.
    field = SurfaceField(wet, seed)
    sensor = SurfaceObserver(field, "observed", seed+17001, bend)
    mean, lower, diagnosis = sensor.snapshot(x, y, 0)
    maps = np.stack([mean, lower])
    matrix = forecast(x, y, track, refs, maps)
    frozen = policies(matrix)
    case = output / f"{wet}_{'inside' if style < 0 else 'outside'}_{seed}"
    case.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(case / "predictions.npz", maps=maps, ego=x, rival=y, entries=ENTRIES,
                        exits=EXITS, metrics=matrix, fields=FIELDS, visible=sensor.visible,
                        occluded=sensor.blocked)
    dump(case / "freeze.json", dict(observation=diagnosis, plans=frozen, handoff_s=HANDOFF_S,
                                  hypotheses=["mean/inside", "mean/outside", "lower/inside", "lower/outside"],
                                  rollout_count=int(np.prod(matrix.shape[:3])),
                                  role="attack", track=track_name, safety_margin=SAFETY_MARGIN))
    outcomes = {"case": case.name, "surface": wet, "style": style, "seed": seed, "arms": {}}
    for arm, current in frozen.items():
        report, arrays = replay(data, x, y, field, style, maps, current)
        write_run(case, arm, report, arrays)
        outcomes["arms"][arm] = report
    dump(case / "outcomes.json", outcomes)
    return outcomes


def continue_from(data, source, target):
    cases = json.loads((source / "summary.json").read_text())
    target.mkdir(parents=True, exist_ok=False)
    outcomes = []
    for row in cases:
        name = row["case"]
        frozen = json.loads((source / name / "freeze.json").read_text())
        with np.load(source / name / "predictions.npz") as z:
            x, y, maps = (z[key] for key in ("ego", "rival", "maps"))
        field, style = SurfaceField(row["surface"], row["seed"]), row["style"]
        result = dict(case=name, return_to_mpc_s=RETURN_TICK*DT, arms={})
        directory = target / name
        for arm, plan in frozen["plans"].items():
            plan["exits"] = {int(k): v for k, v in plan["exits"].items()}
            report, arrays = replay(data, x, y, field, style, maps, plan, continuation=True,
                                    handoff_s=frozen["handoff_s"])
            with np.load(source / name / (arm + ".npz")) as original:
                n = min(RETURN_TICK, len(original["t"]), len(arrays["t"]))
                for key in ("t", "ego", "rival", "ego_control", "rival_control"):
                    np.testing.assert_array_equal(arrays[key][:n], original[key][:n], err_msg=name + " " + arm)
            write_run(directory, arm, report, arrays)
            result["arms"][arm] = report
        for label, arm in (("rolling_reference", "full"), ("rolling_grip_reference", "grip")):
            report, arrays = simulate(data, x, y, style=style, surface=row["surface"], seed=row["seed"],
                                      arm=arm, ego_scale=1., rival_scale=RIVAL_SCALE, gate=GATE)
            write_run(directory, label, report, arrays)
            result["arms"][label] = {k: v for k, v in report.items() if k != "decisions"}
        dump(directory / "outcomes.json", result)
        outcomes.append(result)
        dump(target / "summary.json", outcomes)
        print(name, {k: (v["status"], v["gate_lead"]) for k, v in result["arms"].items()}, flush=True)


def provenance_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_csv(root):
    books = {"fixed": [], "mpc": []}
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or not (directory / "summary.json").exists():
            continue
        continuation = directory.name.endswith("_mpc")
        source = directory.with_name(directory.name.removesuffix("_mpc"))
        book = books["mpc" if continuation else "fixed"]
        for row in json.loads((directory / "summary.json").read_text()):
            case = row["case"]
            frozen_json = source / case / "freeze.json"
            prediction_archive = source / case / "predictions.npz"
            frozen = json.loads(frozen_json.read_text())
            with np.load(prediction_archive) as matrix:
                initial_gap = matrix["rival"][0] - matrix["ego"][0]
                raw = matrix["metrics"]
                forecast_steps = int(np.rint(raw[..., FIELDS.index("elapsed")]/STEP).sum())
                valid_exits = (raw[..., FIELDS.index("recover_and_retain")] > .5).any(axis=2).sum(axis=1)
            prediction_hash = provenance_digest(prediction_archive)
            freeze_hash = provenance_digest(frozen_json)
            parent = json.loads((source / case / "outcomes.json").read_text())
            for arm, m in row["arms"].items():
                trajectory = directory / case / (arm + ".npz")
                metrics_json = trajectory.with_suffix(".json")
                record = json.loads(metrics_json.read_text())
                plan = frozen["plans"].get(arm)
                if plan is None:
                    entry_family = None
                    rolling_calls = len(record["decisions"])
                    rolling_rollouts = rolling_calls * record["candidate_count"] * 2
                else:
                    entry_family = next(name for name, modes in FAMILIES.items() if ENTRIES[plan["entry"], 0] in modes)
                    rolling_calls = m.get("rolling_forecast_calls", 0)
                    rolling_rollouts = m.get("rolling_hypothesis_rollouts", 0)
                drift_intervals = m["drift_intervals"]
                first_pass = m["first_pass_s"]
                drift_before_pass = max((min(e, first_pass)-s for s, e in drift_intervals if s < first_pass),
                                        default=0.) if first_pass is not None else None
                book.append(dict(
                    track=frozen["track"], phase=directory.name, case=case, wet_lane=parent["surface"],
                    actual_rival_style=parent["style"], seed=parent["seed"], arm=arm,
                    initial_gap_m=initial_gap, decision_s=0., handoff_s=frozen["handoff_s"],
                    return_to_mpc_s=row.get("return_to_mpc_s"), entry_family=entry_family,
                    entry_id=plan["entry"] if plan else None, exit_choice=m.get("exit_choice"),
                    handoff_bin=m.get("handoff_bin"), fallback_exit=plan["fallback"] if plan else None,
                    exit_policy=json.dumps(plan["exits"], separators=(",", ":")) if plan else None,
                    predicted_recover_and_retain_hypotheses=sum(p[1] for p in plan["predicted"]) if plan else None,
                    candidate_exits_with_any_supported_hypothesis=valid_exits[plan["entry"]] if plan else None,
                    predecision_candidate_rollouts=frozen["rollout_count"] if plan else None,
                    predecision_integrator_steps=forecast_steps if plan else None,
                    rolling_forecast_calls=rolling_calls, rolling_hypothesis_rollouts=rolling_rollouts,
                    status=m["status"], gate_retained=m["gate_lead"], first_pass_s=first_pass,
                    finish_station_lead_m=m["finish_lead_m"], recovered_at_s=m.get("recovered_at_s"),
                    recovered_and_retained=m.get("recovered_and_retained"),
                    drift_intervals_s=json.dumps(drift_intervals, separators=(",", ":")),
                    longest_drift_s=m["longest_drift_s"], longest_prehandoff_drift_s=m.get("prehandoff_drift_s"),
                    longest_prepass_drift_s=drift_before_pass, peak_beta_deg=m["peak_beta_deg"],
                    peak_rival_beta_deg=m["rival_peak_beta_deg"], min_body_m=m["min_body_m"],
                    min_road_m=m["min_road_m"], duration_s=m["time_s"],
                    predictions=str(prediction_archive.relative_to(root)) if plan else None,
                    predictions_sha256=prediction_hash if plan else None,
                    freeze=str(frozen_json.relative_to(root)) if plan else None,
                    freeze_sha256=freeze_hash if plan else None,
                    trajectory=str(trajectory.relative_to(root)), trajectory_sha256=provenance_digest(trajectory),
                    metrics=str(metrics_json.relative_to(root)), metrics_sha256=provenance_digest(metrics_json)))
    for name, rows in books.items():
        if rows:
            with (root / f"decision_{name}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    sources = [HERE / name for name in ("decision_study.py", "engine.py", "surface.py", "decision_track.py")]
    dump(root / "source_manifest.json", {p.name: provenance_digest(p) for p in sources if p.exists()})


def audit(root):
    summary = {}
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or not (directory / "summary.json").exists():
            continue
        rows = json.loads((directory / "summary.json").read_text())
        arms = rows[0]["arms"]
        count = {arm: Counter() for arm in arms}
        decisions = Counter()
        budget = Counter()
        paired = {arm: Counter() for arm in ("conventional", "best_grip_or_wait")}
        source = directory.with_name(directory.name.removesuffix("_mpc"))
        observations = {}
        for row in rows:
            case, outcomes = row["case"], row["arms"]
            frozen = json.loads((source / case / "freeze.json").read_text())
            plans = frozen["plans"]
            if "surface" in row:
                material_seed = row["surface"], row["seed"]
                if material_seed in observations:
                    assert observations[material_seed] == plans, (case, "style leaked into the decision")
                else:
                    observations[material_seed] = plans
            with np.load(source / case / "predictions.npz") as matrix:
                metrics = matrix["metrics"]
                budget["shared_rollouts"] += int(np.prod(metrics.shape[:3]))
                budget["shared_integrator_steps"] += int(np.rint(metrics[..., 8]/STEP).sum())
            a, b = plans["recovery_aware"], plans["conventional"]
            decisions["different_entry"] += a["entry"] != b["entry"]
            decisions["different_family"] += next(name for name, modes in FAMILIES.items() if ENTRIES[a["entry"], 0] in modes) != next(
                    name for name, modes in FAMILIES.items() if ENTRIES[b["entry"], 0] in modes)
            decisions["full_predictions_supported"] += a["rank"][1] == 4
            decisions["recovery_aware_all_clear"] += a["rank"][0] is True
            decisions["has_distinct_observable_exits"] += len(set(a["exits"].values())) > 1
            left = outcomes["recovery_aware"]["gate_lead"]
            for comp, right in (("conventional", outcomes["conventional"]["gate_lead"]),
                                ("best_grip_or_wait", any(outcomes[k]["gate_lead"] for k in ("forced_grip", "forced_wait")))):
                paired[comp]["wins" if left > right else "losses" if left < right else "ties"] += 1
            starts = None
            for arm, m in outcomes.items():
                c = count[arm]
                with np.load(directory / case / (arm + ".npz")) as trace:
                    if starts is not None:
                        np.testing.assert_array_equal(starts, trace["start_world"])
                    else:
                        starts = trace["start_world"]
                    rescored = score(trace, m["status"], GATE)
                    if "recovery_condition" in trace:
                        valid = trace["recovery_condition"] & (trace["road"].min(axis=1) >= 0.) & (trace["body_gap"] >= 0.)
                        start = next((s for s, e in intervals(trace["t"], valid) if e-s >= RECOVERY_HOLD-1e-9), None)
                        assert start == m["recovered_at_s"], (case, arm, "recovery dwell")
                assert m["gate_lead"] == rescored["gate_lead"], (case, arm)
                drift = rescored["longest_drift_s"] >= .12-1e-9
                pass_begin = rescored["first_pass_s"]
                drift_before_pass = bool(pass_begin is not None and any(
                    min(e, pass_begin)-s >= .12-1e-9 for s, e in rescored["drift_intervals"]))
                c[m["status"]] += 1
                c["retained"] += m["gate_lead"]
                c["recovered_and_retained"] += m.get("recovered_and_retained", False)
                c["sustained_drift"] += drift
                c["prepass_sustained_drift"] += drift_before_pass
                c["retained_and_drift"] += m["gate_lead"] and drift
                c["prehandoff_drift"] += m.get("measured_drift_before_handoff", False)
                c["novel_handoff_bin"] += m.get("handoff_bin", -1) >= 0 and str(
                    m["handoff_bin"]) not in plans.get(arm, {}).get("exits", {})
                c["rolling_hypothesis_rollouts"] += m.get("rolling_hypothesis_rollouts", 0)
        summary[directory.name] = dict(cases=len(rows), arms=count, comparisons=paired,
                                       choice_diagnostics=decisions, equal_budget=budget)
    print(json.dumps(summary, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results" / "decision")
    parser.add_argument("--phase", choices=("development", "evaluation"), default="development")
    parser.add_argument("--track", choices=("lkarting", "moscow"), default="lkarting")
    parser.add_argument("--continue-mpc", action="store_true", help="Replay frozen forks with a shared MPC tail")
    parser.add_argument("--audit", action="store_true", help="Re-score saved trajectories and summarize pairs")
    parser.add_argument("--export", action="store_true", help="Export row-level CSV tables with archive provenance")
    args = parser.parse_args()
    if args.export:
        return export_csv(args.output)
    if args.audit:
        return audit(args.output)
    phase_folder = args.phase if args.track == "lkarting" else args.track + "_" + args.phase
    root = args.output / phase_folder
    if not args.continue_mpc:
        root.mkdir(parents=True, exist_ok=False)
    if args.track == "moscow":
        from decision_track import load_holdout_track
        data, seeds = load_holdout_track(), TRANSFER_SEEDS
    else:
        data, seeds = load_track(), TEST_SEEDS
    if args.continue_mpc:
        return continue_from(data, root, root.with_name(root.name + "_mpc"))
    cases = [("inner", -1, 301)] if args.phase == "development" else [
        (wet, style, seed) for wet in ("inner", "outer") for style in STYLES for seed in seeds]
    result = []
    for wet, style, seed in cases:
        row = run(data, root, wet, style, seed, args.track)
        result.append(row)
        print(row["case"], {arm: (m["status"], m["gate_lead"], m["recovered_at_s"])
                            for arm, m in row["arms"].items()}, flush=True)
        dump(root / "summary.json", result)


if __name__ == "__main__":
    main()
