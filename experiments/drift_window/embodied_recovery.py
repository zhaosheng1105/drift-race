"""Feedback tracking of a sustained drift followed by recovery after a yaw impulse."""

import argparse
import json
from pathlib import Path

import numpy as np

from embodied_perception import combine
from model import Bend, CarParams
from race_benchmark import reproducible_rival
from race_planner import GripFollower, SEED_CASE
from race_rollout import (CONTROL_LOWER, CONTROL_UPPER, NOMINAL_MU, WIDTH, Schedule,
                          rk4, rollout, wrap)
from spatial import fastest_reference

SHOCK_TIME = 2.965
FOLLOW_END = 4.12
CONTROL_DT = .025


def sample_rows(xp, rows, query):
    return np.stack([np.interp(query,xp,column) for column in rows.T],axis=-1)


def decoupled_step(state, u, dt, params):
    samples = max(1,int(np.ceil(dt/.010)))
    for _ in range(samples):
        state = rk4(state,u,dt/samples,params)
    return state


class DriftTrackingFeedback:
    """Time-varying full-state feedback around a drift-and-recovery reference."""

    def __init__(self, t, states, controls, start, end, q_scale=1.):
        self.schedule = Schedule(t,controls)
        self.t_ref,self.x_ref=t,states
        self.t_grid=np.r_[np.arange(start,end,CONTROL_DT),end]
        q = np.diag([16.,25.,13.,3.0,2.0,11.,2.0])*q_scale
        r = np.diag([.10,.82])
        riccati = 5*q
        params=CarParams(friction_coeff=NOMINAL_MU)
        gains=[]
        for index in range(len(self.t_grid)-2,-1,-1):
            time=self.t_grid[index]
            dt=self.t_grid[index+1]-time
            x=sample_rows(t,states,time)
            u=self.schedule(time,x,0.)
            a=[];b=[]
            h=1e-4
            for direction in np.eye(7):
                left=decoupled_step(x-h*direction,u,dt,params)
                right=decoupled_step(x+h*direction,u,dt,params)
                a.append((right-left)/(2*h))
            for direction in np.eye(2):
                left=decoupled_step(x,u-h*direction,dt,params)
                right=decoupled_step(x,u+h*direction,dt,params)
                b.append((right-left)/(2*h))
            a,b=np.asarray(a).T,np.asarray(b).T
            k=np.linalg.solve(r+b.T@riccati@b,b.T@riccati@a)
            riccati=q+k.T@r@k+(a-b@k).T@riccati@(a-b@k)
            gains.append(k)
        self.gains=gains[::-1]
        self.last_index=-1
        self.command=None

    def __call__(self,t,state,station):
        idx=np.searchsorted(self.t_grid,t+1e-8,side="right")-1
        if idx<0:
            return self.schedule(t,state,station)
        if idx!=self.last_index:
            reference=sample_rows(self.t_ref,self.x_ref,t)
            error=state-reference
            error[2]=wrap(error[2])
            command=self.schedule(t,state,station) - self.gains[min(idx,len(self.gains)-1)] @ error
            self.command=np.clip(command,CONTROL_LOWER,CONTROL_UPPER)
            self.last_index=idx
        return self.command

    def next_update(self,t):
        index=np.searchsorted(self.t_grid,t+1e-8,side="right")
        return self.t_grid[index] if index<len(self.t_grid) else t+CONTROL_DT


def drift_windows(t,mask):
    selected=np.flatnonzero(mask)
    return [block for block in np.split(selected,np.flatnonzero(np.diff(selected)>1)+1)
            if len(block)>1]


def extract_metrics(trace, reference_t, reference_x, shock):
    t=trace["t"]
    ego=trace["ego"]
    beta=np.rad2deg(ego[:,5])
    ref=sample_rows(reference_t,reference_x,t)
    error=ego-ref
    drift = (abs(beta)>=8.) & (abs(ego[:,4])>=.45) & (trace["rear_utilization"]>=.82)
    rejoined = ((abs(beta)<=7.) & (abs(trace["velocity_heading_error"])<=.22)
                & (abs(error[:,4])<=.65))
    intervals=drift_windows(t,drift & (t >= shock-1e-7))
    longest=max(intervals,key=lambda block:t[block[-1]]-t[block[0]]) if intervals else None
    after=longest is not None
    end=float(t[longest[-1]]) if after else shock
    windows=drift_windows(t,rejoined & (t>=end))
    recovery=next((float(t[j[0]]) for j in windows if t[j[-1]]-t[j[0]]>=.15),None)
    return dict(drift_hold_s=float(t[longest[-1]]-t[longest[0]]) if after else 0.,
                drift_start_s=float(t[longest[0]]) if after else None,
                drift_end_s=end if after else None,
                recovery_s=recovery, terminal_beta_deg=float(beta[-1]),
                terminal_yaw_error=float(error[-1,4]),
                max_abs_beta_deg=float(max(abs(beta[t>=shock-1e-7]))),
                trace_end_s=float(t[-1]))


def full_reference(bend,rival,grip_ref):
    with np.load(SEED_CASE) as z:
        t=z["drift_t"]
        x=z["drift_ego"]
        u=z["drift_controls"]
        other=z["drift_rival"]
    np.testing.assert_allclose(rival.actual_at(t),other,rtol=0,atol=1e-7)
    schedule=Schedule(t,u)
    initial=x[0]
    _,prefix=rollout(bend,initial,rival,schedule,horizon=t[-1],goal=49.15,stop_on_pass=False)
    np.testing.assert_allclose(prefix["ego"][-1],x[-1],rtol=0,atol=1e-5)
    follower=GripFollower(bend,grip_ref,rival,offset=-.055)
    outcome,tail=rollout(bend,prefix["ego"][-1],rival,follower,start_time=t[-1],
                         horizon=FOLLOW_END-t[-1],goal=49.15,stop_on_pass=False)
    if outcome["status"] in ("road","contact","nonfinite"):
        raise RuntimeError(f"Recovery reference tail became unsafe: {outcome}")
    whole=combine(prefix,tail)
    return whole,initial


def experiment(output, pilot=False):
    bend=Bend()
    grip_ref,_=fastest_reference(bend,WIDTH,NOMINAL_MU)
    rival,_=reproducible_rival(bend,grip_ref,33.,.65)
    reference,initial=full_reference(bend,rival,grip_ref)
    lead,prefix=rollout(bend,initial,rival,Schedule(reference["t"],reference["controls"]),
                         horizon=SHOCK_TIME,goal=49.15,stop_on_pass=False)
    assert np.isclose(prefix["t"][-1],SHOCK_TIME)
    assert lead["pass_time"] is not None and lead["pass_time"] < SHOCK_TIME
    state=prefix["ego"][-1]
    records=[]
    shocks=[(.72,-.062)] if pilot else [(.40,-.035),(.72,-.062),(1.00,-.080),(-.72,.062)]
    for i,(kick_rate,kick_beta) in enumerate(shocks):
        tag=f"recovery_{i:02d}"
        bank={}
        signals={}
        for mode in ("open","feedback","immediate_grip"):
            if mode=="open":
                driver=Schedule(reference["t"],reference["controls"])
            elif mode=="feedback":
                driver=DriftTrackingFeedback(reference["t"],reference["ego"],reference["controls"],
                                              SHOCK_TIME,reference["t"][-1])
            else:
                driver=GripFollower(bend,grip_ref,rival,offset=-.03)
            result,after=rollout(bend,state,rival,driver,start_time=SHOCK_TIME,
                                 disturbance=(SHOCK_TIME,kick_rate,kick_beta),
                                 horizon=FOLLOW_END-SHOCK_TIME, goal=49.15, stop_on_pass=False)
            summary=extract_metrics(after,reference["t"],reference["ego"],SHOCK_TIME)
            bank[mode]={**result,**summary}
            signals.update({f"{mode}_{key}":value for key,value in combine(prefix,after).items()})
        row=dict(id=tag,shock_time=SHOCK_TIME,delta_yaw_rate=kick_rate,
                 delta_beta_deg=float(np.rad2deg(kick_beta)),reference_pass_s=lead["pass_time"],
                 branches=bank)
        gap=prefix["stations"][:,0]-prefix["stations"][:,1]
        valid=np.flatnonzero((gap>=.52)&(prefix["clear_gap"]>0))
        if len(valid):
            row["lead_held_before_shock_s"]=float(prefix["t"][-1]-prefix["t"][valid[0]])
        np.savez_compressed(output/f"{tag}.npz",**signals,
                            **{f"ref_{key}":value for key,value in reference.items()})
        (output/f"{tag}.json").write_text(json.dumps(row,indent=2)+"\n")
        records.append(row)
        print(tag,{m:(r["status"], round(r["drift_hold_s"],3),
                      r["recovery_s"],round(r["terminal_beta_deg"],1))
                   for m,r in bank.items()}, flush=True)
    (output/"summary.json").write_text(json.dumps(records,indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    experiment(args.output,args.pilot)


if __name__=="__main__":
    main()
