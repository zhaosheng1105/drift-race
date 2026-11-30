"""Replay the four archived full arms and test a 7-degree ego beta envelope."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

DRIFT_WINDOW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DRIFT_WINDOW))

from closed_loop_dynamics import (  # noqa: E402
    GATE, RIVAL_EXIT, build_tables, defensive_step, ego_control, option_bank,
    predict_rival_offset, rival_control,
)
from closed_loop_experiment import (  # noqa: E402
    ASSUMED_DEFENSE, ASSUMED_TAU, MODE_NAMES, PLAN_PERIOD, RIVAL_SCALE,
    SENSOR_PERIOD, STEP_PHYS, TIME_LIMIT, CapabilityBelief, Scenario,
    local_state, summarize, whole_vehicle_order,
)
from model import Bend, CarParams, rectangle_margin, road_margin, tire_forces  # noqa: E402
from planning import (  # noqa: E402
    BETA_LIMIT, GUARD_DT, GUARD_STEPS, GUARD_TARGET, choose_option,
    evaluate_envelope, execution_guard,
)
from race_benchmark import reproducible_rival, spawn_state  # noqa: E402
from race_rollout import NOMINAL_MU, WIDTH, rk4  # noqa: E402
from spatial import PASS_GAP, PASS_HOLD, fastest_reference  # noqa: E402

ARCHIVE = DRIFT_WINDOW / "closed_loop_results"
SCENES = ("wet", "wet_stronger", "wet_later", "dry")
TRACE_FIELDS = (
    "t", "ego", "rival", "ego_control", "rival_control", "progress", "body_gap",
    "road", "full_clearance", "mu", "estimate", "block", "option", "ego_lateral",
    "rival_lateral", "residual", "rear", "requested_control", "guard_trials",
)


def drive(bend, scenario, ego_initial, rival_initial, track, refs, restricted):
    options = option_bank()
    surface = scenario.surface()
    ego, rival = ego_initial.copy(), rival_initial.copy()
    ego_params, rival_params = CarParams(), CarParams()
    belief = CapabilityBelief(track)
    rng = np.random.default_rng(scenario.seed)
    noise = rng.standard_normal((int(TIME_LIMIT / STEP_PHYS) + 2, 3)) * [.004, .008, .0014]
    records, decisions, plan_times, guard_times = [], [], [], []
    hint_ego, hint_rival = None, None
    option_index, option_start = 0, 0.
    block, status = 0., "time_limit"
    holding, first_pass = None, None
    rival_done = False
    last_input = np.zeros(2)

    for tick in range(int(TIME_LIMIT / STEP_PHYS) + 1):
        t = tick * STEP_PHYS
        q0, q1 = local_state(bend, ego, hint_ego), local_state(bend, rival, hint_rival)
        hint_ego, hint_rival = q0[0], q1[0]
        belief.observe(t, q0, last_input, noise[tick])
        estimate = belief.limits()
        support = np.array(estimate[:2])

        if tick % round(PLAN_PERIOD / STEP_PHYS) == 0:
            start = time.perf_counter()
            scores, forecasts, peaks, steps = evaluate_envelope(
                q0, q1, block, track, refs, options, support,
                ASSUMED_DEFENSE, ASSUMED_TAU, RIVAL_SCALE,
            )
            previous = option_index if decisions else None
            choice, feasible = choose_option(scores, peaks, previous, restricted)
            if choice != previous:
                option_start = t
            option_index = choice
            plan_wall = time.perf_counter() - start
            if tick:
                plan_times.append(plan_wall)
            option = options[choice]
            predict_args = (q0, q1, block, track, refs, option, estimate[0],
                            ASSUMED_DEFENSE, ASSUMED_TAU, RIVAL_SCALE)
            decisions.append(dict(
                t=t, station=float(q0[0]), option_index=choice, mode=MODE_NAMES[int(option[0])],
                nudge=float(option[1]), speed_scale=float(option[2]), wait=float(option[3]),
                predicted_end_gap=float(forecasts[choice, 1]),
                predicted_min_gap=float(forecasts[choice, 2]), score=float(scores[choice]),
                estimate=estimate, informative_windows=belief.informative, actual_block=block,
                predict_reactive=float(predict_rival_offset(*predict_args, True)),
                predict_frozen=float(predict_rival_offset(*predict_args, False)),
                candidates_evaluated=len(options), candidates_within_limit=feasible,
                candidates_eligible=feasible if restricted and feasible else (
                    int(np.count_nonzero(peaks <= peaks.min() + 1e-9)) if restricted else len(options)
                ),
                no_feasible_fallback=restricted and feasible == 0,
                candidate_rollouts=len(options) * len(support), forecast_ego_steps=steps,
                selected_peak_beta_deg=float(np.rad2deg(peaks[choice])), plan_wall_s=plan_wall,
            ))

        requested = ego_control(q0, q1, t - option_start, estimate[0], track, refs, options[option_index])
        u0, guard_trials = requested, 0
        if restricted:
            start = time.perf_counter()
            u0, guard_trials = execution_guard(q0, requested, support, track)
            if tick:
                guard_times.append(time.perf_counter() - start)
        if not rival_done:
            block = defensive_step(q0, q1, block, STEP_PHYS, scenario.defense_gain, scenario.defense_tau)
        mu0, mu1 = float(surface(q0[0])), float(surface(q1[0]))
        u1 = rival_control(q1, block, track, refs[2], RIVAL_SCALE, mu1)
        body = float(rectangle_margin(ego[None, :], rival[None, :])[0])
        roads = road_margin(bend, np.vstack([ego, rival]), WIDTH)
        clear = whole_vehicle_order(bend, ego, rival, q0[0], q1[0])
        ego_params.friction_coeff, rival_params.friction_coeff = mu0, mu1
        rear = tire_forces(ego[:6], [u0[0], ego[6]], ego_params)["utilization_rear"]
        if body >= 0. and min(roads) >= 0. and clear > 0. and q0[0] - q1[0] >= PASS_GAP:
            if holding is None:
                holding = t
            if first_pass is None and t - holding >= PASS_HOLD - 1e-8:
                first_pass = t
        else:
            holding = None
        records.append((t, ego.copy(), rival.copy(), u0, u1, [q0[0], q1[0]], body, roads,
                        clear, [mu0, mu1], estimate, block, option_index, q0[1], q1[1],
                        belief.last_residual, rear, requested, guard_trials))
        if body < 0.:
            status = "contact"
            break
        if roads[0] < 0.:
            status = "ego_road"
            break
        if roads[1] < 0.:
            status = "rival_road"
            break
        if q0[0] >= GATE:
            status = "gate"
            break
        belief.samples[-1] = (belief.samples[-1][0], belief.samples[-1][1], u0.copy())
        ego = rk4(ego, u0, STEP_PHYS, ego_params)
        if not rival_done:
            rival = rk4(rival, u1, STEP_PHYS, rival_params)
        rival_done = rival_done or q1[0] >= RIVAL_EXIT
        last_input = u0

    trace = {field: np.asarray(axis) for field, axis in zip(TRACE_FIELDS, zip(*records))}
    result = summarize(trace, status, decisions, first_pass, np.max(abs(trace["block"])), plan_times or [0.])
    over = np.flatnonzero(abs(trace["ego"][:, 5]) > BETA_LIMIT)
    interventions = np.any(trace["ego_control"] != trace["requested_control"], axis=1)
    result.update(
        final_friction_estimate=belief.limits(), informative_windows=belief.informative,
        beta_over_limit_samples=len(over),
        beta_over_limit_time_s=float(np.sum(np.diff(trace["t"])[over[over < len(trace["t"]) - 1]])),
        beta_first_over_limit_s=float(trace["t"][over[0]]) if len(over) else None,
        beta_peak_excess_deg=max(0., result["max_abs_ego_beta_deg"] - np.rad2deg(BETA_LIMIT)),
        guard_intervention_ticks=int(np.count_nonzero(interventions)),
        guard_ego_steps=int(np.sum(trace["guard_trials"])) * 2 * GUARD_STEPS,
        median_guard_wall_s=float(np.median(guard_times)) if guard_times else 0.,
        total_guard_wall_s_excluding_first=float(sum(guard_times)),
        envelope_compliant_pass=bool(result["retained_pass"] and not len(over)),
    )
    return result, trace


def paired_run(config):
    output, name, models = config
    archived = json.loads((ARCHIVE / f"{name}.json").read_text())
    scenario = Scenario(**archived["scenario"])
    bend = Bend()
    base, _ = reproducible_rival(bend, models, 33., scenario.gap)
    if base is None:
        raise RuntimeError(f"Could not reproduce the initial opponent for {name}")
    _, ego, spawn = spawn_state(bend, models, 33., base, True)
    rival = base.actual_at(0.)
    track, refs = build_tables(bend, base)
    full, full_trace = drive(bend, scenario, ego, rival, track, refs, restricted=False)

    # Confirm the instrumented full arm reproduces the archived pairing before evaluating the restriction.
    with np.load(ARCHIVE / f"{name}.npz") as archive:
        for field in TRACE_FIELDS[:-2]:
            np.testing.assert_allclose(full_trace[field], archive[f"both_{field}"], rtol=0., atol=1e-10,
                                       err_msg=f"{name} unrestricted archive mismatch in {field}")
    assert full["status"] == archived["arms"]["both"]["status"]
    assert full["retained_pass"] == archived["arms"]["both"]["retained_pass"]

    grip, grip_trace = drive(bend, scenario, ego, rival, track, refs, restricted=True)
    for field in ("ego", "rival"):
        np.testing.assert_array_equal(full_trace[field][0], grip_trace[field][0])
    row = dict(scenario=archived["scenario"], spawn=spawn, full_archive_reproduced=True,
               arms={"both": full, "grip_envelope": grip})
    traces = {f"{arm}_{field}": val for arm, trace in (("both", full_trace), ("grip_envelope", grip_trace))
              for field, val in trace.items()}
    np.savez_compressed(output / f"{name}.npz", **traces)
    (output / f"{name}.json").write_text(json.dumps(row, indent=2) + "\n")
    print(name, {arm: (r["status"], r["retained_pass"], round(r["max_abs_ego_beta_deg"], 3))
                 for arm, r in row["arms"].items()}, flush=True)
    return row


def run(output, workers):
    output.mkdir(parents=True, exist_ok=False)
    models, _ = fastest_reference(Bend(), WIDTH, NOMINAL_MU)
    configs = [(output, name, models) for name in SCENES]
    if workers == 1:
        rows = [paired_run(config) for config in configs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(paired_run, configs))
    (output / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    sources = [Path(__file__), Path(__file__).with_name("planning.py"),
               DRIFT_WINDOW / "closed_loop_dynamics.py", DRIFT_WINDOW / "closed_loop_experiment.py"]
    manifest = dict(
        archived_arm="both", scenes=SCENES, workers=workers,
        goal_station_m=GATE, physics_step_s=STEP_PHYS, plan_period_s=PLAN_PERIOD,
        sensor_period_s=SENSOR_PERIOD, beta_limit_deg=float(np.rad2deg(BETA_LIMIT)),
        guard_target_deg=float(np.rad2deg(GUARD_TARGET)), guard_horizon_s=GUARD_STEPS * GUARD_DT,
        python=sys.version, numpy=np.__version__, platform=platform.platform(),
        code_sha256={str(path.resolve().relative_to(DRIFT_WINDOW)): hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in sources},
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(args.output, args.workers)
