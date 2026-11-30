"""Second-stage matched baselines with a grip warm start and an open-envelope NLP."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np

from model import Bend
from race_benchmark import METHODS, RANDOM_SEED, reproducible_rival, spawn_state, write_results
from race_planner import GripFollower, predicted_result
from race_rollout import GOAL_STATION, NOMINAL_MU, WIDTH, Schedule, rollout
from spatial import SpatialOptimizer

EXTRA_METHODS=("open_nlp","mppi_warm","sgtp_core_warm")
STEPS=36
SAMPLES=640


def evaluate(input_dir, output_dir, start, gap, reference):
    case_name=f"s{start:.2f}_gap{gap:.2f}"
    input_json=input_dir/f"{case_name}.json"
    deadline=time.monotonic()+600
    while not input_json.exists():
        if time.monotonic()>=deadline:
            raise TimeoutError(input_json)
        time.sleep(.5)
    row=json.loads(input_json.read_text())
    if not row["methods"]:
        (output_dir/input_json.name).write_text(json.dumps(row,indent=2)+"\n")
        return row
    bend=Bend()
    rival,_=reproducible_rival(bend,reference,start,gap)
    assert rival is not None
    q,x,_=spawn_state(bend,reference,start,rival,bool(row.get("spawn",{}).get("offset_m",0.)))
    with np.load(input_json.with_suffix(".npz")) as original:
        grip=tuple(original[f"grip_nlp_{name}"] for name in ("plan_s","plan_q","plan_u")) if (
            "grip_nlp_plan_s" in original) else None
    # The open-envelope baseline is free to discover drift. Its initial
    # guesses contain the same grip information as the bank's grip branch.
    search=SpatialOptimizer(bend,WIDTH,NOMINAL_MU,start,GOAL_STATION+.10,rival=rival,
                             recovery_station=GOAL_STATION)
    before=time.perf_counter()
    guesses=[("inside",reference,-.46),("outside",reference,.46),("nominal",reference,0.)]
    if grip is not None:
        guesses.append(("grip_seed",grip,0.))
    plans=[]
    for name,base,shift in guesses:
        status,schedule=search.solve(q,.43,-1.,search.guess(q,base,shift))
        if schedule is not None:
            plans.append((name,status,schedule,predicted_result(bend,schedule,rival,WIDTH)))
    elapsed=time.perf_counter()-before
    selected=max(plans,key=lambda item:item[3]["rank"]) if plans else None
    run=Schedule.plan(selected[2]) if selected else GripFollower(bend,reference,rival)
    outcome,trace=rollout(bend,x,rival,run)
    outcome.update(candidate=selected[0] if selected else "grip_follow",
                   candidate_bank_wall_s=elapsed)
    row["methods"]["open_nlp"]=outcome
    arrays={f"open_nlp_{key}":value for key,value in trace.items()}
    warm_plan=(grip[0],grip[1][6],grip[2]) if grip is not None else None
    from sampling_baselines import SamplingDriver
    for tag in ("mppi_warm","sgtp_core_warm"):
        before=time.perf_counter()
        driver=SamplingDriver(bend,reference,rival,ancillary=tag=="sgtp_core_warm",seed=RANDOM_SEED,
                              warm_plan=warm_plan,refined=True,steps=STEPS,samples=SAMPLES)
        outcome,trace=rollout(bend,x,rival,driver)
        outcome.update(wall_s=time.perf_counter()-before,warm_seed=warm_plan is not None,
                       solver_calls=driver.calls,safety_replacements=driver.safety_replacements)
        arrays.update({f"{tag}_{key}":value for key,value in trace.items()})
        row["methods"][tag]=outcome
    np.savez_compressed(output_dir/f"{case_name}.npz",**arrays)
    (output_dir/f"{case_name}.json").write_text(json.dumps(row,indent=2)+"\n")
    print(case_name,{tag:(row["methods"][tag]["status"],round(row["methods"][tag]["elapsed"],2))
                     for tag in EXTRA_METHODS},flush=True)
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((args.input/"manifest.json").read_text())
    (args.output/"manifest.json").write_text(json.dumps(
        dict(**manifest,supplement=dict(methods=EXTRA_METHODS,n_samples=SAMPLES,horizon_steps=STEPS,
                                       source=str(args.input))),indent=2)+"\n")
    with np.load(args.input/"grip_reference.npz") as base:
        reference=tuple(base[name] for name in ("station","states","controls"))
    grid=sorted(manifest["grid"],key=lambda pos:(not (args.input/f"s{pos[0]:.2f}_gap{pos[1]:.2f}.json").exists(),pos))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[f.result() for f in as_completed(
            [pool.submit(evaluate,args.input,args.output,start,gap,reference) for start,gap in grid])]
    write_results(args.output,sorted(rows,key=lambda r:(r["start"],r["gap"])),METHODS+EXTRA_METHODS)


if __name__=="__main__":
    main()
