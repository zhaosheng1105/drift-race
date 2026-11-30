"""Matched 2x2 study of reactive defense and uncertain vehicle capability."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from model import Bend, CarParams, rectangle_margin, road_margin, tire_forces
from race_benchmark import reproducible_rival, spawn_state
from race_rollout import FrictionPatch, NOMINAL_MU, WIDTH, car_corners, frenet, rk4
from spatial import PASS_GAP, PASS_HOLD, fastest_reference
from closed_loop_dynamics import (GATE, RIVAL_EXIT, build_tables, defensive_step,
                                  ego_control, evaluate_options, fast_step,
                                  option_bank, predict_rival_offset, rival_control)

STEP_PHYS = .005
PLAN_PERIOD = .18
SENSOR_PERIOD = .090
TIME_LIMIT = 6.7
GRIP_EXIT = np.deg2rad(7.25)
ASSUMED_DEFENSE = .29
ASSUMED_TAU = .19
RIVAL_SCALE = .79
ARMS = {
    "both": (True,True),
    "rival_only": (True,False),
    "ability_only": (False,True),
    "neither": (False,False),
}
MODE_NAMES = ("drift","grip","wait","recover","switch_drift")


@dataclass(frozen=True)
class Scenario:
    label: str
    low: float
    patch_start: float
    patch_end: float
    defense_gain: float
    defense_tau: float
    gap: float = .65
    seed: int = 382

    def surface(self):
        return FrictionPatch(self.patch_start,self.patch_end,self.low,transition=.29)


class CapabilityBelief:
    """Local friction posterior from the measured changes in v, r and beta."""

    def __init__(self,track):
        self.track=track
        self.grid=np.linspace(.32,.88,29)
        self.prob=np.exp(-.5*((self.grid-NOMINAL_MU)/.048)**2)
        self.prob/=self.prob.sum()
        self.samples=[]
        self.windows=0
        self.informative=0
        self.last_residual=0.

    def observe(self,t,local,u,noise):
        measured=local.copy()
        measured[[3,4,5]]+=noise
        self.samples.append((t,measured,u.copy()))
        if len(self.samples)<2 or t-self.samples[0][0]<SENSOR_PERIOD-1e-9:
            return
        start=self.samples[0][1]
        observed=self.samples[-1][1][[3,4,5]]
        results=[]
        for mu in self.grid:
            previous=start.copy()
            for (ta,_,control),(tb,_,_) in zip(self.samples[:-1],self.samples[1:]):
                previous=fast_step(previous,control,tb-ta,mu,self.track)
            results.append(previous[[3,4,5]])
        output=np.asarray(results)
        noise_sigma=np.array([.025,.052,.011])
        support=np.max(np.ptp(output,axis=0)/noise_sigma)
        mean=float(self.prob@self.grid)
        nearest=int(np.argmin(abs(self.grid-mean)))
        self.last_residual=float(np.linalg.norm((observed-output[nearest])/noise_sigma))
        if support>=.55:
            loss=np.sum(((output-observed)/noise_sigma)**2,axis=1)
            likelihood=np.exp(-.45*(loss-loss.min()))
            wander=.12 if self.last_residual<2.0 else .34
            prior=(1-wander)*self.prob+wander/len(self.grid)
            self.prob=prior*likelihood
            self.prob/=sum(self.prob)
            self.informative+=1
        self.windows+=1
        self.samples=self.samples[-1:]

    def limits(self):
        mean=float(self.prob@self.grid)
        cdf=np.cumsum(self.prob)
        contacts=np.interp([.20,.80],np.r_[0.,cdf],np.r_[self.grid[0],self.grid])
        return mean,float(contacts[0]),float(contacts[1])


def local_state(bend,state,hint):
    s,x=frenet(bend,state,hint)
    return np.r_[s,x[:6]]


def whole_vehicle_order(bend,ego,opponent,a,b):
    corners=np.vstack([car_corners(ego),car_corners(opponent)])
    station,_,_=bend.project(corners,initial=np.repeat([a,b],4))
    return float(np.min(station[:4])-np.max(station[4:]))


def summarize(trace,status,decisions,first_pass,defense_max,tracking_wall):
    t=trace["t"]
    gap=trace["progress"][:,0]-trace["progress"][:,1]
    end_beta=np.rad2deg(trace["ego"][-1,5])
    lead=gap>=PASS_GAP
    lead &= trace["full_clearance"]>0.
    bad=np.flatnonzero(~lead)
    hold=0. if not lead[-1] else float(t[-1]-t[int(bad[-1]+1)] if len(bad) else t[-1])
    confirmed=(status=="gate" and hold>=PASS_HOLD-1e-8 and abs(end_beta)<=np.rad2deg(GRIP_EXIT))
    active=(abs(trace["ego"][:,5])>=np.deg2rad(8))&(abs(trace["ego"][:,4])>=.45)&(trace["rear"]>=.82)
    ids=np.flatnonzero(active)
    blocks=np.split(ids,np.flatnonzero(np.diff(ids)>1)+1)
    longest=max((t[subset[-1]]-t[subset[0]] for subset in blocks if len(subset)),default=0.)
    forecasts=[d for d in decisions if abs(d["actual_block"])>=.055 and d["t"]+.36<=t[-1]]
    errors=[]
    for d in forecasts:
        actual=float(np.interp(d["t"]+.36,t,trace["rival_lateral"]))
        errors.append([abs(actual-d["predict_reactive"]),abs(actual-d["predict_frozen"])])
    mae=np.mean(errors,axis=0).tolist() if errors else [None,None]
    return dict(status=status,retained_pass=bool(confirmed),first_pass_s=first_pass,
                end_t=float(t[-1]),end_station=float(trace["progress"][-1,0]),end_gap=float(gap[-1]),
                end_speed_delta=float(trace["ego"][-1,3]-trace["rival"][-1,3]),
                lead_held_at_end_s=hold,end_beta_deg=float(end_beta),
                min_body=float(np.min(trace["body_gap"])),min_ego_road=float(np.min(trace["road"][:,0])),
                min_rival_road=float(np.min(trace["road"][:,1])),max_shift=float(defense_max),
                max_abs_ego_beta_deg=float(np.rad2deg(np.max(abs(trace["ego"][:,5])))),
                max_abs_rival_beta_deg=float(np.rad2deg(np.max(abs(trace["rival"][:,5])))),
                longest_drift_s=float(longest),forecast_eval_samples=len(errors),
                lateral_forecast_mae_m=dict(reactive=mae[0],frozen=mae[1]),
                median_replan_wall_s=float(np.median(tracking_wall)),decisions=decisions)


def drive_case(bend,scenario,ego_initial,rival_initial,track,refs,arm):
    reacts,updates=ARMS[arm]
    options=option_bank()
    true_mu=scenario.surface()
    ego=ego_initial.copy()
    rival=rival_initial.copy()
    params0,params1=CarParams(),CarParams()
    belief=CapabilityBelief(track)
    # Common, pre-indexed sensor noise across the four paired experiments.
    rng=np.random.default_rng(scenario.seed)
    noise=rng.standard_normal((int(TIME_LIMIT/STEP_PHYS)+2,3))*[.004,.008,.0014]
    records=[]
    decisions=[]
    tracking=[]
    hint0,hint1=None,None
    option_index=0
    option_start=0.
    block=0.
    status="time_limit"
    holding=None
    first_pass=None
    rival_done=False
    last_u=np.zeros(2)
    for tick in range(int(TIME_LIMIT/STEP_PHYS)+1):
        t=tick*STEP_PHYS
        q0=local_state(bend,ego,hint0)
        q1=local_state(bend,rival,hint1)
        hint0,hint1=q0[0],q1[0]
        if updates:
            belief.observe(t,q0,last_u,noise[tick])
        estimate=belief.limits() if updates else (NOMINAL_MU,NOMINAL_MU,NOMINAL_MU)
        if tick % round(PLAN_PERIOD/STEP_PHYS)==0:
            before=time.perf_counter()
            support=np.array([estimate[0],estimate[1]]) if updates else np.array([NOMINAL_MU])
            scores,forecast=evaluate_options(q0,q1,block,track,refs,options,support,
                                             reacts,ASSUMED_DEFENSE,ASSUMED_TAU,RIVAL_SCALE,4.6)
            choice=int(np.argmax(scores))
            if decisions and scores[option_index] >= scores[choice]-.18:
                choice=option_index
            if not decisions or choice!=option_index:
                option_start=t
            option_index=choice
            row=options[choice]
            seconds=time.perf_counter()-before
            if tick:
                tracking.append(seconds)
            decisions.append(dict(t=t,station=float(q0[0]),mode=MODE_NAMES[int(row[0])],
                                  nudge=float(row[1]),speed_scale=float(row[2]),wait=float(row[3]),
                                  predicted_end_gap=float(forecast[choice,1]),
                                  predicted_min_gap=float(forecast[choice,2]),score=float(scores[choice]),
                                  estimate=estimate,informative_windows=belief.informative,actual_block=block,
                                  predict_reactive=float(predict_rival_offset(
                                      q0,q1,block,track,refs,row,estimate[0],ASSUMED_DEFENSE,
                                      ASSUMED_TAU,RIVAL_SCALE,True)),
                                  predict_frozen=float(predict_rival_offset(
                                      q0,q1,block,track,refs,row,estimate[0],ASSUMED_DEFENSE,
                                      ASSUMED_TAU,RIVAL_SCALE,False))))
        option=options[option_index]
        u0=ego_control(q0,q1,t-option_start,estimate[0],track,refs,option)
        if not rival_done:
            block=defensive_step(q0,q1,block,STEP_PHYS,scenario.defense_gain,scenario.defense_tau)
        mu0=float(true_mu(q0[0]))
        mu1=float(true_mu(q1[0]))
        u1=rival_control(q1,block,track,refs[2],RIVAL_SCALE,mu1)
        body=float(rectangle_margin(ego[None,:],rival[None,:])[0])
        roads=road_margin(bend,np.vstack([ego,rival]),WIDTH)
        clear=whole_vehicle_order(bend,ego,rival,q0[0],q1[0])
        params0.friction_coeff=mu0
        params1.friction_coeff=mu1
        rear=tire_forces(ego[:6],[u0[0],ego[6]],params0)["utilization_rear"]
        if body>=0. and min(roads)>=0. and clear>0. and q0[0]-q1[0]>=PASS_GAP:
            if holding is None:
                holding=t
            if first_pass is None and t-holding>=PASS_HOLD-1e-8:
                first_pass=t
        else:
            holding=None
        records.append((t,ego.copy(),rival.copy(),u0,u1,[q0[0],q1[0]],body,roads,clear,
                        [mu0,mu1],estimate,block,option_index,q0[1],q1[1],belief.last_residual,rear))
        if body<0.:
            status="contact"
            break
        if roads[0]<0.:
            status="ego_road"
            break
        if roads[1]<0.:
            status="rival_road"
            break
        if q0[0]>=GATE:
            status="gate"
            break
        # associate an observation at a tick with the input applied after it
        if updates:
            belief.samples[-1]=(belief.samples[-1][0],belief.samples[-1][1],u0.copy())
        ego=rk4(ego,u0,STEP_PHYS,params0)
        if not rival_done:
            rival=rk4(rival,u1,STEP_PHYS,params1)
        rival_done=rival_done or q1[0]>=RIVAL_EXIT
        last_u=u0
    names=("t","ego","rival","ego_control","rival_control","progress","body_gap","road",
           "full_clearance","mu","estimate","block","option","ego_lateral","rival_lateral","residual","rear")
    trace={key:np.asarray(axis) for key,axis in zip(names,zip(*records))}
    summary=summarize(trace,status,decisions,first_pass,np.max(abs(trace["block"])),tracking or [0.])
    summary["final_friction_estimate"]=belief.limits() if updates else (NOMINAL_MU,)*3
    summary["informative_windows"]=belief.informative
    return summary,trace


def paired_run(config):
    output,scenario,chosen_arms,models=config
    bend=Bend()
    base,_=reproducible_rival(bend,models,33.,scenario.gap)
    if base is None:
        raise RuntimeError("A common grip opponent reference could not be generated")
    _,ego,spawn=spawn_state(bend,models,33.,base,True)
    rival=base.actual_at(0.)
    track,refs=build_tables(bend,base)
    row=dict(scenario=asdict(scenario),spawn=spawn,arms={})
    traces={}
    for arm in chosen_arms:
        rec,trace=drive_case(bend,scenario,ego,rival,track,refs,arm)
        row["arms"][arm]=rec
        traces.update({f"{arm}_{key}":value for key,value in trace.items()})
        print(scenario.label,arm,{k:round(v,3) if isinstance(v,float) else v
                                  for k,v in rec.items() if k in ("status","retained_pass","first_pass_s",
                                    "end_gap","end_t","max_shift","min_body","min_ego_road")},flush=True)
    np.savez_compressed(output/f"{scenario.label}.npz",**traces)
    (output/f"{scenario.label}.json").write_text(json.dumps(row,indent=2)+"\n")
    return row


def run(output,scenarios,chosen_arms,workers):
    output.mkdir(parents=True,exist_ok=False)
    bend=Bend()
    models,_=fastest_reference(bend,WIDTH,NOMINAL_MU)
    configs=[(output,scenario,chosen_arms,models) for scenario in scenarios]
    if workers==1:
        all_rows=[paired_run(config) for config in configs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            all_rows=list(pool.map(paired_run,configs))
    (output/"summary.json").write_text(json.dumps(all_rows,indent=2)+"\n")
    files=[Path(__file__),Path(__file__).parent/"closed_loop_dynamics.py"]
    manifest=dict(armpolicy=ARMS,goal_station=GATE,physics_step_s=STEP_PHYS,plan_period_s=PLAN_PERIOD,
                  sensor_period_s=SENSOR_PERIOD,assumed_defense_gain=ASSUMED_DEFENSE,
                  assumed_defense_time_constant=ASSUMED_TAU,deadline_s=TIME_LIMIT,
                  code_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return all_rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--arms",nargs="+",choices=tuple(ARMS),default=list(ARMS))
    args=p.parse_args()
    if args.pilot:
        scenarios=[Scenario("pilot",.50,35.45,39.30,.30,.19)]
    else:
        scenarios=[
            Scenario("wet",.50,35.45,39.30,.30,.19),
            Scenario("wet_stronger",.47,35.30,39.15,.34,.23,seed=728),
            Scenario("wet_later",.54,35.85,39.70,.26,.16,seed=519),
            Scenario("dry",.75,35.45,39.30,.30,.19,seed=232),
        ]
    run(args.output,scenarios,args.arms,args.workers)


if __name__=="__main__":
    main()
