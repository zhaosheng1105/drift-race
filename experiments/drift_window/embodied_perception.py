"""Matched-information intervention for an announced spatial friction reduction."""

import argparse
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import time

import numpy as np

from model import Bend, road_margin
from race_benchmark import reproducible_rival
from race_planner import GripFollower, archive_seed, candidates, pose_rows
from race_rollout import (FrictionPatch, NOMINAL_MU, WIDTH, Schedule, frenet,
                          initial_state, rollout)
from spatial import MovingRival, fastest_reference, slowed_reference

EGO_START = 33.
GAP = .65
NOTICE = .40


def wet_rival(bend, reference, patch):
    """Use the identical precomputed physical grip rival in both information arms."""
    speed_patch = FrictionPatch(patch.start-1.20, patch.end+.80, .79,
                               nominal=1., transition=.88)
    for inset in (.975,.951):
        status, trace = slowed_reference(
            bend, WIDTH, NOMINAL_MU, reference, GAP, ego_start=EGO_START,
            initial_inset=inset, friction_profile=patch, speed_adjustment=speed_patch,
            profile_tolerance=.19)
        if trace is not None:
            road = float(np.min(road_margin(bend, trace["x"], WIDTH)))
            beta = float(np.rad2deg(np.max(abs(trace["x"][:,5]))))
            if road >= 0 and beta <= 7.25 and np.min(np.diff(trace["s"])) >= -1e-5:
                race = MovingRival(trace,GAP,"wet_grip",start=EGO_START)
                return race, dict(solver=status, road_margin=road, max_beta_deg=beta)
    return None, dict(solver=status)


def describe(candidate):
    if candidate is None:
        return dict(decision="yield", forecast_pass_s=None, forecast_max_beta_deg=None)
    q = candidate.plan[1]
    beta = np.rad2deg(q[4])
    mode = "yield" if candidate.forecast["pass_time"] is None else (
        "drift" if np.max(abs(beta)) >= 10. else "grip")
    return dict(decision=mode, seed=candidate.seed, forecast_pass_s=candidate.forecast["pass_time"],
                forecast_max_beta_deg=float(np.max(abs(beta))),
                forecast_terminal_lead=candidate.forecast["lead"])


def combine(prefix, segment):
    return {key: np.concatenate([value[:-1], segment[key]], axis=0) for key,value in prefix.items()}


def run_trial(bend, ref, nominal, cached, patch):
    opponent, other = wet_rival(bend,ref,patch)
    record = dict(patch=asdict(patch), notice_s=NOTICE, opponent=other)
    if opponent is None:
        return record, None
    ego_initial = initial_state(ref,bend,EGO_START,opponent)[1]
    # Both arms execute exactly this prefix. The map is nominal until the notice.
    _, prefix = rollout(bend,ego_initial,opponent,Schedule.plan(nominal),surface=patch,
                        horizon=NOTICE,stop_on_pass=False)
    if not np.isclose(prefix["t"][-1], NOTICE):
        return {**record,"invalid_prefix":True}, None
    common = prefix["ego"][-1]
    first,q = frenet(bend,common)
    q = q[:6]
    assert first < patch.start, (first,patch.start)
    assert all(prefix["mu"] == patch.nominal)
    predictor = MovingRival(opponent.trace,GAP,opponent.label,start=EGO_START,elapsed=NOTICE)
    logs = {}
    for tag, model in [("stale",None),("informed",patch)]:
        before = time.perf_counter()
        choices = candidates(bend,ref,predictor,first,q,surface=model,prior=nominal,
                             seed_plans=cached,fast=True)
        ranked = [candidate for candidate in choices if candidate.plan is not None
                  and (candidate.forecast["clean"] or candidate.forecast["pass_time"] is not None)]
        picked = max(ranked,key=lambda c:c.forecast["rank"]) if ranked else None
        if picked is None:
            driver = GripFollower(bend,ref,opponent,surface=model)
        else:
            driver = Schedule(picked.plan[1][6]+NOTICE,picked.plan[2].T)
            logs[tag+"_plan_station"] = picked.plan[0]
            logs[tag+"_plan_pose"] = pose_rows(bend,picked.plan[0],picked.plan[1])
        decision = describe(picked)
        decision["planning_wall_s"] = time.perf_counter()-before
        decision["alternatives"] = [
            dict(source=c.seed, status=c.status, predicted_pass=c.forecast["pass_time"],
                 preview_clean=c.forecast["clean"], predicted_terminal_lead=c.forecast["lead"])
            for c in choices]
        result, span = rollout(bend,common,opponent,driver,start_time=NOTICE,surface=patch)
        record[tag] = {**decision,**result}
        logs.update({f"{tag}_{key}":value for key,value in combine(prefix,span).items()})
    record["ego_station_at_notice"] = first
    return record, logs


def main():
    command=argparse.ArgumentParser(description=__doc__)
    command.add_argument("output",type=Path)
    command.add_argument("--pilot",action="store_true")
    args=command.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    bend=Bend()
    ref,_=fastest_reference(bend,WIDTH,NOMINAL_MU)
    rival,_=reproducible_rival(bend,ref,EGO_START,GAP)
    q=initial_state(ref,bend,EGO_START,rival)[0]
    cached={m:archive_seed(bend,m) for m in ("grip","drift")}
    bank=candidates(bend,ref,rival,EGO_START,q,seed_plans=cached,fast=True)
    nominal=max([p for p in bank if p.plan is not None],key=lambda c:c.forecast["rank"]).plan
    changes = [(35.55,39.15,.46)] if args.pilot else list(
        itertools.product([35.55],[38.45,39.15],[.40,.46,.53]))
    rows=[]
    for i,change in enumerate(changes):
        tag=f"surface_{i:02d}"
        patch=FrictionPatch(*change)
        row,trace=run_trial(bend,ref,nominal,cached,patch)
        row["id"]=tag
        rows.append(row)
        if trace is not None:
            np.savez_compressed(args.output/f"{tag}.npz",**trace)
        (args.output/f"{tag}.json").write_text(json.dumps(row,indent=2)+"\n")
        print(tag,change,row["opponent"],
              {m:(row[m]["decision"],row[m]["status"],row[m]["exit_gap"])
               for m in ("stale","informed") if m in row},flush=True)
    (args.output/"summary.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    main()
