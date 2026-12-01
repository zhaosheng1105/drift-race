"""Paired defense against a challenger qualified by matched solo runs."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .engine import load_track, simulate, simulate_solo, start_state, write_run
else:
    from engine import load_track, simulate, simulate_solo, start_state, write_run


@dataclass(frozen=True)
class Case:
    name: str
    style: int
    start: float
    gap: float
    seed: int
    ego_scale: float
    rival_scale: float
    ego_grid_scale: float
    rival_grid_scale: float
    gate: float = 47.4
    ego_offset: float = 0.
    rival_offset: float = 0.


ARMS = ("full", "grip")
BETA_LIMIT_DEG = 7.
DRIFT_PACE_GAP_M = 1.25
DRIFT_MIN_S = .12
GATE_ORDER_TOL_M = .02
PACE_TOL_S = .03

PILOT = tuple(
    Case(f"pilot_{label}_{int(gap*100)}", style, 33.8, gap, 970 + i, .87, .92, .88, .98)
    for i, (label, style, gap) in enumerate([
        ("outside", 1, .66), ("outside", 1, .89),
        ("cutback", -1, .66), ("cutback", -1, .89),
    ])
)
EVALUATION = (
    Case("eval_outside_92", 1, 33.835, .925, 2091, .848, .900, .880, .900, 44.4, .042, .042),
    Case("eval_outside_85", 1, 33.755, .855, 2094, .845, .915, .880, .895, 44.4, .047, .041),
    Case("eval_cutback_94", -1, 33.805, .945, 2098, .851, .903, .885, .902, 44.4, .045, .041),
    Case("eval_cutback_76", -1, 35.545, .765, 2102, .900, .902, .872, .843, 44.4, .078, .075),
    Case("eval_outside_90_extended", 1, 33.825, .905, 2117, .858, .917, .878, .895, 47.4, .035, .037),
    Case("eval_cutback_78_extended", -1, 38.635, .785, 2121, .830, .914, .826, .868, 47.4, .375, .411),
)


EVALUATION_V2 = (
    Case("v2_outside_91", 1, 33.814, .915, 4191, .849, .931, .879, .908, 44.4, .043, .039),
    Case("v2_cutback_92", -1, 33.828, .922, 4194, .854, .932, .881, .901, 44.4, .041, .042),
    Case("v2_outside_76", 1, 33.474, .762, 4197, .827, .931, .862, .889, 44.4, .118, .083),
    Case("v2_cutback_83", -1, 35.139, .834, 4202, .737, .922, .868, .866, 44.4, .278, .305),
    Case("v2_outside_77", 1, 34.427, .772, 4206, .783, .922, .851, .884, 44.4, .158, .186),
    Case("v2_outside_90_extended", 1, 33.789, .901, 4211, .845, .932, .877, .895, 47.4, .047, .040),
    Case("v2_cutback_84_extended", -1, 37.327, .849, 4215, .782, .930, .841, .857, 47.4, .321, .228),
    Case("v2_cutback_71_extended", -1, 41.287, .706, 4219, .785, .929, .833, .841, 47.4, .120, .208),
)


def first_crossing(t, station, gate):
    hits = np.flatnonzero(station >= gate)
    if not len(hits):
        return None
    i = hits[0]
    if i == 0:
        return float(t[0])
    return float(np.interp(gate, station[i - 1:i + 1], t[i - 1:i + 1]))


def episode_result(arrays, gate):
    t, ego, rival = (arrays[key] for key in ("t", "q_ego", "q_rival"))
    arrival = [first_crossing(t, q[:, 0], gate) for q in (ego, rival)]
    if arrival[0] is not None and (arrival[1] is None or arrival[0] < arrival[1]):
        leader = 0
    elif arrival[1] is not None and (arrival[0] is None or arrival[1] < arrival[0]):
        leader = 1
    else:
        leader = None
    gate_gap = None
    winner = None
    if leader is not None:
        gate_gap = float(np.interp(arrival[leader], t, ego[:, 0] - rival[:, 0]))
        if abs(gate_gap) >= GATE_ORDER_TOL_M:
            winner = ("ego", "rival")[leader]
    return dict(gate_winner=winner, ego_gate_s=arrival[0], rival_gate_s=arrival[1],
                gate_gap_m=gate_gap, ego_beta_peak_deg=float(np.rad2deg(abs(ego[:, 5]).max())),
                rival_beta_peak_deg=float(np.rad2deg(abs(rival[:, 5]).max())))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def qualifier(track_data, case, ego, rival, output, engine_args):
    _, track, refs = track_data
    actual_pose = engine_args.get("defense_version") == 2
    common = ego if actual_pose else start_state(
        case.start, track, refs, speed_scale=case.ego_grid_scale,
    )
    solo, traces, recorded = {}, {}, {}
    for lineup, q_ego, q_rival in (("equal_pose", common, common), ("race_grid", ego, rival)):
        solo[lineup] = {}
        for label, actor, arm, pose in (
            ("challenger", "rival", "grip", q_rival),
            ("ego_full", "ego", "full", q_ego),
            ("ego_grip", "ego", "grip", q_ego),
        ):
            if lineup == "race_grid" and actual_pose and actor == "ego":
                metrics, arrays = recorded[label]
            else:
                metrics, arrays = simulate_solo(
                    track_data, pose, actor, ego_scale=case.ego_scale,
                    rival_scale=case.rival_scale, gate=case.gate,
                    seed=case.seed, arm=arm, **engine_args,
                )
            if lineup == "equal_pose" and actor == "ego" and actual_pose:
                recorded[label] = (metrics, arrays)
            road = arrays["road"]
            if road.ndim == 2:
                road = road[:, 0]
            solo[lineup][label] = dict(
                status=metrics["status"],
                gate_s=first_crossing(arrays["t"], arrays["q_ego"][:, 0], case.gate),
                beta_peak_deg=float(np.rad2deg(abs(arrays["q_ego"][:, 5]).max())),
                min_road_m=float(np.min(road)),
            )
            data = dict(t=arrays["t"], state=arrays["q_ego"], road=road,
                        control=arrays["ego_control"])
            traces.update({f"{lineup}_{label}_{key}": values for key, values in data.items()})
    for lineup in solo.values():
        rival_run = lineup["challenger"]
        for label in ("ego_full", "ego_grip"):
            ego_run = lineup[label]
            pace = None
            if (ego_run["status"] == rival_run["status"] == "gate"
                    and rival_run["beta_peak_deg"] <= BETA_LIMIT_DEG
                    and (label == "ego_full" or ego_run["beta_peak_deg"] <= BETA_LIMIT_DEG)):
                pace = ego_run["gate_s"] - rival_run["gate_s"]
            lineup[f"challenger_advantage_vs_{label}_s"] = pace
    np.savez_compressed(output / f"defense_{case.name}_solo.npz", **traces)
    return solo


def policy_evidence(arrays, metrics):
    t, ego, rival, block = (arrays[key] for key in ("t", "q_ego", "q_rival", "rival_block"))
    lead = ego[:, 0] - rival[:, 0]
    overlap = (arrays["full_clearance"] <= 0.) & (arrays["rival_clearance"] <= 0.)
    switched = np.flatnonzero(block > 1.5)
    cutback = None
    if len(switched):
        i = switched[0]
        post = np.flatnonzero((t >= t[i] + .18) & (lead > .50))
        inner = float(np.min(rival[post, 1])) if len(post) else None
        cutback = dict(t_s=float(t[i]), station_m=float(rival[i, 0]),
                       gap_m=float(lead[i]), lateral_m=float(rival[i, 1]),
                       min_lateral_after_m=inner,
                       inside_excursion_m=None if inner is None else float(rival[i, 1] - inner))
    drift_gaps = [lead[(t >= begin) & (t <= end)]
                  for begin, end in metrics["drift_intervals"] if end - begin >= DRIFT_MIN_S]
    drift_gap = min((float(np.min(np.abs(gap))) for gap in drift_gaps if len(gap)), default=None)
    return dict(
        cutback=cutback,
        overlap_seconds=float(np.sum(np.diff(t) * overlap[:-1])),
        overlap_body_min_m=float(arrays["body_gap"][overlap].min()) if overlap.any() else None,
        challenge_outermost_m=float(rival[:, 1].max()),
        challenge_innermost_m=float(rival[:, 1].min()),
        smallest_ego_lead_m=float(np.min(lead)),
        closest_rival_during_drift_m=drift_gap,
    )


def compare(arms, solo):
    full, grip = (arms[arm] for arm in ARMS)
    pace = solo["equal_pose"]["challenger_advantage_vs_ego_grip_s"]
    full_pace = solo["equal_pose"]["challenger_advantage_vs_ego_full_s"]
    fast = pace is not None and pace > PACE_TOL_S
    fast_vs_full = full_pace is not None and full_pace > PACE_TOL_S
    clean_flip = (full["clean_gate"] and grip["clean_gate"]
                  and full["gate_winner"] == "ego" and grip["gate_winner"] == "rival")
    drift_hold = (fast and fast_vs_full and full["clean_gate"] and full["gate_winner"] == "ego"
                  and full["retained_position"] and full["longest_drift_s"] >= DRIFT_MIN_S
                  and full["closest_rival_during_drift_m"] is not None
                  and full["closest_rival_during_drift_m"] <= DRIFT_PACE_GAP_M
                  and full["rival_beta_peak_deg"] <= BETA_LIMIT_DEG)
    evidence = (drift_hold and clean_flip
                and grip["ego_beta_peak_deg"] <= BETA_LIMIT_DEG
                and grip["rival_beta_peak_deg"] <= BETA_LIMIT_DEG)
    return dict(challenger_qualified_vs_ego_grip=fast, challenger_qualified_vs_ego_full=fast_vs_full,
                clean_winner_flip=clean_flip, faster_challenger_clean_drift_hold=bool(drift_hold),
                matched_drift_win=bool(evidence))

def run(output, cases, phase, defense_version=1):
    output.mkdir(parents=True, exist_ok=False)
    engine_args = {"defense_version": defense_version} if defense_version != 1 else {}
    source_dir = Path(__file__).resolve().parent
    sources = ("defense.py", "defense_policy.py", "engine.py", "surface.py")
    if defense_version == 2:
        sources += ("defense_control_v2.py",)
    checksums = {name: hashlib.sha256((source_dir / name).read_bytes()).hexdigest()
                 for name in sources}
    write_json(output / "protocol.json", dict(
        phase=phase, defense_version=defense_version, cases=[asdict(case) for case in cases],
        matched_arms=ARMS, source_sha256=checksums,
        equal_pose_basis="ego_race_grid" if defense_version == 2 else "unshifted_grip_reference",
        minimum_pace_advantage_s=PACE_TOL_S, gate_order_tolerance_m=GATE_ORDER_TOL_M,
        beta_limit_deg=BETA_LIMIT_DEG, minimum_drift_duration_s=DRIFT_MIN_S,
        maximum_rival_gap_during_drift_m=DRIFT_PACE_GAP_M,
        require_retained_position=True,
    ))
    track_data = load_track()
    _, track, refs = track_data
    result = {}
    for case in cases:
        ego = start_state(case.start, track, refs, speed_scale=case.ego_grid_scale,
                          offset=case.ego_offset)
        rival = start_state(case.start - case.gap, track, refs, speed_scale=case.rival_grid_scale,
                            offset=case.rival_offset)
        arms = {}
        for arm in ARMS:
            metrics, arrays = simulate(
                track_data, ego, rival, role="defense", surface="dry", style=case.style,
                arm=arm, seed=case.seed, ego_scale=case.ego_scale,
                rival_scale=case.rival_scale, gate=case.gate, **engine_args,
            )
            metrics.update(episode_result(arrays, case.gate), **policy_evidence(arrays, metrics))
            metrics["clean_gate"] = metrics["status"] in ("gate", "rival_gate")
            write_run(output, f"defense_{case.name}_{arm}", metrics, arrays)
            arms[arm] = {key: val for key, val in metrics.items() if key != "decisions"}
            print(case.name, arm, metrics["status"], metrics["gate_winner"],
                  f"gap={metrics['finish_lead_m']:+.3f}",
                  f"slip={metrics['ego_beta_peak_deg']:.2f}/{metrics['rival_beta_peak_deg']:.2f}",
                  f"drift={metrics['longest_drift_s']:.3f}",
                  f"cutback={metrics['cutback'] is not None}", flush=True)
        solo = qualifier(track_data, case, ego, rival, output, engine_args)
        result[case.name] = dict(case=asdict(case), arms=arms, solo=solo, **compare(arms, solo))
        print(case.name, "solo", solo, flush=True)
        write_json(output / "summary.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", choices=("pilot", "evaluation"), required=True)
    parser.add_argument("--version", choices=(1, 2), type=int, default=1)
    args = parser.parse_args()
    cases = PILOT if args.phase == "pilot" else (EVALUATION if args.version == 1 else EVALUATION_V2)
    run(args.output, cases, args.phase, args.version)


if __name__ == "__main__":
    main()
