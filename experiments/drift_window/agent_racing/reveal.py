"""Release forward observations at a scheduled replanning instant in a moving duel."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from attack import SEEDS
from engine import load_track, simulate, start_state, write_run

DELAYS=(.28,.56)
ARMS=("contact","full","oracle")


def run_case(job):
    directory,seed,wet,style,delay=job
    line="inside" if style==-1 else "outside"
    base=load_track()
    _,track,refs=base
    x=start_state(33.,track,refs)
    y=start_state(33.70,track,refs,index=2)
    y[3]=.90*x[3]
    controls={}
    summaries={}
    for arm in ARMS:
        m,a=simulate(base,x,y,role="attack",style=style,surface=wet,arm=arm,seed=seed,
                     ego_scale=1.,rival_scale=.84,gate=47.4,reveal_s=delay)
        controls[arm]=a
        summaries[arm]=m
        write_run(directory,f"{wet}_{line}_{seed}_{arm}",m,a)
    reference=controls["contact"]
    n=np.searchsorted(reference["t"],delay)
    assert np.isclose(reference["t"][n],delay)
    evidence={}
    for arm in ("full","oracle"):
        data=controls[arm]
        for k in ("t","ego","rival","q_ego","q_rival"):
            np.testing.assert_array_equal(reference[k][:n+1],data[k][:n+1])
        for k in ("choice","ego_control","rival_control"):
            np.testing.assert_array_equal(reference[k][:n],data[k][:n])
        ns=min(len(reference["t"]),len(data["t"]))
        diverged=np.flatnonzero((reference["choice"][:ns]!=data["choice"][:ns]))
        first=int(diverged[0]) if len(diverged) else None
        control_delta=np.max(np.abs(reference["ego_control"][:ns]-data["ego_control"][:ns]),axis=1)
        first_control=np.flatnonzero(control_delta>1e-5)
        control_time=float(data["t"][first_control[0]]) if len(first_control) else None
        evidence[arm]=dict(first_control_difference_s=control_time, first_choice_difference_s=None if first is None else float(data["t"][first]),
                           meters_before_patch=None if first is None else
                           summaries[arm]["true_patch"]["start"]-float(data["q_ego"][first,0]))
    return dict(seed=seed,surface=wet,opponent=line,identical_pre_reveal_samples=int(n),reveal_s=delay,
                patch_start=summaries["full"]["true_patch"]["start"],ego_station_at_reveal=float(reference["q_ego"][n,0]),
                arms={key:dict(gate=m["gate_lead"],first_pass_s=m["first_pass_s"],end_m=m["finish_lead_m"],
                               choice_at_reveal=next(d["mode"] for d in m["decisions"] if np.isclose(d["t"],delay))) for key,m in summaries.items()},
                differences=evidence)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--delay",type=float,choices=DELAYS,default=.56)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if args.output is None:
        args.output=Path(__file__).parent/"results"/("reveal_early" if args.delay==.28 else "reveal")
    jobs=[(args.output,seed,wet,style,args.delay) for seed in SEEDS for wet in ("inner","outer") for style in (-1,1)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(run_case,jobs))
    (args.output/"summary.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    main()
