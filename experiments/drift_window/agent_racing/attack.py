"""Run the locked matched wet-lane × defending-line grid; all output is physical replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

from engine import ARM_MODES, load_track, simulate, start_state, write_run

SEEDS=(4021,4229,4441,4651,4871,5101)
TRIALS=[(wet,style,seed,arm) for seed in SEEDS for wet in ("inner","outer")
        for style in (-1,1) for arm in ARM_MODES]
TRACK=None


def run(job):
    directory,wet,style,seed,arm,version=job
    global TRACK
    if TRACK is None:
        TRACK=load_track()
    _,track,refs=TRACK
    x=start_state(33.,track,refs)
    y=start_state(33.70,track,refs,index=2)
    y[3]=.90*x[3]
    name=f"{wet}_{'inside' if style<0 else 'outside'}_{seed}_{arm}"
    result,trace=simulate(TRACK,x,y,role="attack",style=style,surface=wet,arm=arm,
                          seed=seed,ego_scale=1.,rival_scale=.84,gate=47.4,defense_version=version)
    write_run(directory,name,result,trace)
    row={k:result[k] for k in ("surface","style","seed","arm","status","first_pass_s","gate_lead",
                               "finish_lead_m","hold_at_gate_s","final_beta_deg","peak_beta_deg",
                               "longest_drift_s","rival_peak_beta_deg","min_body_m","min_road_m")}
    print(name,result["status"],result["gate_lead"],round(result["finish_lead_m"],2),flush=True)
    return {"episode":name,**row}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path)
    p.add_argument("--version",type=int,choices=(1,2),default=1)
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    if args.output is None:
        args.output=Path(__file__).parent/"results"/("attack" if args.version==1 else "attack_v2")
    args.output.mkdir(parents=True,exist_ok=True)
    jobs=[(args.output,*case,args.version) for case in TRIALS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(run,jobs))
    with (args.output/"episodes.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
