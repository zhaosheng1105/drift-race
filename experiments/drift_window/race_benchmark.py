"""Paired first-passage benchmark over lkarting starting stations and gaps."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np

from model import BASE, TRACK_FILE, Bend, rectangle_margin, road_margin
from race_planner import GripFollower, SEED_CASE, archive_seed, candidates
from race_rollout import GOAL_STATION, NOMINAL_MU, WIDTH, Schedule, initial_state, rollout
from spatial import PASS_GAP, PASS_HOLD, MovingRival, fastest_reference, position_map, slowed_reference

STARTS = (32.15, 32.60, 33.00, 33.55, 34.10, 34.65)
GAPS = (.55, .65, 1.15, 1.70)
METHODS = ("drift_race", "grip_nlp", "mppi", "sgtp_core", "raceline_feedback")
RANDOM_SEED = 731
MIN_SPAWN_SEPARATION = .035


def reproducible_rival(bend, reference, start, gap):
    for inset in (.975, .938):
        status, trace = slowed_reference(bend, WIDTH, NOMINAL_MU, reference, gap,
                                        ego_start=start, initial_inset=inset)
        if trace is not None:
            minimum = float(np.min(road_margin(bend, trace["x"], WIDTH)))
            max_beta = float(np.rad2deg(np.max(np.abs(trace["x"][:, 5]))))
            if minimum >= 0 and max_beta <= 7.25 and np.min(np.diff(trace["s"])) >= -1e-5:
                return MovingRival(trace, gap, "racing_line", start=start), dict(
                    status=status, max_beta_deg=max_beta, min_road_margin=minimum,
                    initial_inset=inset)
    return None, dict(status=status)


def spawn_state(bend, ref, start, rival, repair):
    q, x = initial_state(ref, bend, start, rival)
    other = rival.actual_at(0.)
    def clearance(state):
        return float(rectangle_margin(state[None], other[None])[0])
    original = clearance(x)
    if repair and original < MIN_SPAWN_SEPARATION:
        for magnitude in np.arange(.015, .5, .015):
            for offset in (magnitude, -magnitude):
                local = q.copy()
                local[0] += offset
                placed = position_map(bend, start, np.r_[local,0.])
                separation = clearance(placed)
                on_track = float(road_margin(bend,placed[None],WIDTH)[0]) >= .015
                if separation >= MIN_SPAWN_SEPARATION and on_track:
                    return local,placed,dict(offset_m=float(offset),nominal_clearance_m=original,
                                              actual_clearance_m=separation)
        raise ValueError(f"Could not fit non-overlapping body at start {start} m")
    return q,x,dict(offset_m=0.,nominal_clearance_m=original,actual_clearance_m=original)


def serial_candidates(rows):
    return [dict(mode=c.mode, seed=c.seed, solver=c.status,
                 preview_pass_s=c.forecast["pass_time"], preview_exit_gap=c.forecast["lead"])
            for c in rows]


def evaluate_case(job):
    output, case_id, start, gap, ref, methods, repair = job
    bend = Bend()
    rival, rival_status = reproducible_rival(bend, ref, start, gap)
    row = dict(id=case_id, start=start, gap=gap, opponent=rival_status, methods={})
    arrays = {}
    if rival is not None:
        q, initial, spawn = spawn_state(bend, ref, start, rival, repair)
        row["spawn"] = spawn
        row["initial_speed_ratio"] = float(rival.actual_at(0.)[3] / initial[3])
        cached = {mode: archive_seed(bend, mode) for mode in ("grip", "drift")}
        if "drift_race" in methods or "grip_nlp" in methods:
            before = time.perf_counter()
            plans = candidates(bend, ref, rival, start, q, seed_plans=cached)
            planning_time = time.perf_counter() - before
            row["candidates"] = serial_candidates(plans)
        for method in methods:
            meta = {}
            start_clock = time.perf_counter()
            follower = GripFollower(bend, ref, rival)
            if method in ("drift_race", "grip_nlp"):
                options = [c for c in plans if c.plan is not None
                           and (method == "drift_race" or c.mode == "grip")]
                if options:
                    selected = max(options, key=lambda c: c.forecast["rank"])
                    driver = Schedule.plan(selected.plan)
                    meta.update(planner_status=selected.status, candidate=selected.seed,
                                strategy=selected.mode, preview_pass_s=selected.forecast["pass_time"])
                    for name, data in zip(("plan_s", "plan_q", "plan_u"), selected.plan):
                        arrays[f"{method}_{name}"] = data
                else:
                    driver = follower
                    meta.update(planner_status="fallback", candidate="grip_follow", strategy="grip")
                meta["candidate_bank_wall_s"] = planning_time
            elif method in ("mppi", "sgtp_core"):
                from sampling_baselines import SamplingDriver
                driver = SamplingDriver(bend, ref, rival, ancillary=method=="sgtp_core",
                                        seed=RANDOM_SEED)
                meta["seed"] = RANDOM_SEED
            else:
                driver = follower
            summary, data = rollout(bend, initial, rival, driver)
            summary.update(wall_s=time.perf_counter()-start_clock, **meta)
            if method in ("mppi", "sgtp_core"):
                summary.update(solver_calls=driver.calls,
                               safety_replacements=driver.safety_replacements)
            row["methods"][method] = summary
            arrays.update({f"{method}_{key}": value for key, value in data.items()})

    if arrays:
        np.savez_compressed(output / f"{case_id}.npz", **arrays)
    (output / f"{case_id}.json").write_text(json.dumps(row, indent=2) + "\n")
    print(case_id, {m:(r["status"], round(r["elapsed"], 2)) for m,r in row["methods"].items()},
          flush=True)
    return row


def write_results(output, cases, methods):
    columns = ["id", "start", "gap", "method", "status", "success", "elapsed", "pass_time",
               "exit_gap", "minimum_body_margin", "minimum_road_margin", "strategy",
               "candidate", "candidate_bank_wall_s", "wall_s"]
    with (output / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, columns, extrasaction="ignore")
        writer.writeheader()
        for row in cases:
            for method in methods:
                result = row["methods"].get(method, dict(status="invalid_shared_rival"))
                writer.writerow({**{key: row[key] for key in ("id", "start", "gap")},
                                 "method":method, **result})
    totals = {}
    for method in methods:
        results = [row["methods"][method] for row in cases if method in row["methods"]]
        solved = [r["elapsed"] for r in results if r["success"]]
        totals[method] = dict(evaluated=len(results), successes=len(solved),
                              median_success_s=float(np.median(solved)) if solved else None,
                              status=dict(Counter(r["status"] for r in results)))
    (output / "summary.json").write_text(json.dumps(totals, indent=2) + "\n")
    print(json.dumps(totals, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--repair-from",type=Path)
    parser.add_argument("--methods",choices=METHODS,nargs="+",default=METHODS)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    grid = [(33.,.65)] if args.pilot else list(itertools.product(STARTS,GAPS))
    if args.repair_from:
        check=[]
        for start,gap in grid:
            name=f"s{start:.2f}_gap{gap:.2f}.npz"
            path=args.repair_from/name
            if path.exists():
                with np.load(path) as archive:
                    if archive["drift_race_body_gap"][0] < MIN_SPAWN_SEPARATION:
                        check.append((start,gap))
        grid=check
    bend = Bend()
    ref,statuses = fastest_reference(bend,WIDTH,NOMINAL_MU)
    np.savez_compressed(args.output / "grip_reference.npz", station=ref[0], states=ref[1], controls=ref[2])
    here = Path(__file__).resolve().parent
    files = [TRACK_FILE, BASE/"python_lmpc"/"vehicle_model.py", SEED_CASE,
             here/"spatial.py", here/"race_rollout.py", here/"race_planner.py",
             here/"sampling_baselines.py", Path(__file__)]
    manifest = dict(width=WIDTH,mu=NOMINAL_MU,gate=GOAL_STATION,pass_gap=PASS_GAP,pass_hold=PASS_HOLD,
                    reference_status=statuses, grid=grid,methods=args.methods,seed=RANDOM_SEED,
                    design_reference="s=33.00, gap=0.65",
                    repair_initial_placement=bool(args.repair_from),
                    min_spawn_separation_m=MIN_SPAWN_SEPARATION,
                    strategy_rank="first confirmed pass, then end gap",
                    sha256={str(file):hashlib.sha256(file.read_bytes()).hexdigest() for file in files})
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    jobs=[(args.output,f"s{start:.2f}_gap{gap:.2f}",start,gap,ref,args.methods,bool(args.repair_from)) for start,gap in grid]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        cases=[future.result() for future in as_completed([pool.submit(evaluate_case,job) for job in jobs])]
    write_results(args.output, sorted(cases,key=lambda r:(r["start"],r["gap"])), args.methods)


if __name__=="__main__":
    main()
