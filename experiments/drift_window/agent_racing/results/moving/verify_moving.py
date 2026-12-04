"""Rescore archived moving-fork experiments without trusting their verdicts."""

import hashlib
import json
from itertools import combinations
from collections import Counter
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from engine import load_track, simulate, start_state
from model import CarParams, rectangle_margin, road_margin, tire_forces
from race_rollout import car_corners
from surface import SurfaceField


def read(path):
    return json.loads(path.read_text())


def spans(t, mask):
    idx = np.flatnonzero(mask)
    return [(float(t[g[0]]), float(t[g[-1]]))
            for g in np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1) if len(g)]


def same(a, b):
    np.testing.assert_allclose(a, b, atol=1e-8, rtol=0.)


def rank(rows, w, ordinary):
    w = w/w.sum()
    avg = np.average(rows[:, 7],weights=w)
    if ordinary:
        return rows[:, 7].min(), avg
    clean, stable, held = w@rows[:, :3]
    return stable-(1.-clean), clean, stable, held, avg


def check_selection(z, decision):
    odds = float(z["odds"])
    p = 1/(1+np.exp(-odds))
    w = np.array([1-p,p,1-p,p])/2
    same(w, decision["supports"])
    bank, entries, exits = (z[k] for k in ("matrix", "entries", "exits"))
    assert bank.shape == (52, 12, 4, 9)
    assert np.all(bank[...,1] <= bank[...,2]) and np.all(bank[...,2] <= bank[...,0])
    for label in ("drift","grip","ordinary"):
        ordinary = label=="ordinary"
        choices = []
        for i,row in enumerate(bank):
            guarded = entries[i,0] in (1,2,3)
            if not ordinary and guarded != (label=="grip"):
                continue
            available = [j for j,e in enumerate(exits) if label!="grip" or e[0] in (1,2,3)]
            keys = row[0,:,8].astype(int)
            np.testing.assert_array_equal(row[:,:,8], np.broadcast_to(keys,row[:,:,8].shape))
            def best(idx):
                return max(available,key=lambda j:rank(row[j,idx],w[idx],ordinary))
            fallback = best(np.arange(4))
            policy = {str(k):best(np.flatnonzero(keys==k)) for k in set(keys) if k>=0}
            selected = row[[policy.get(str(k),fallback) for k in keys],np.arange(4)]
            score = rank(selected,w,ordinary)
            actual = rank(selected,w,False)
            drift = selected[int(odds>0),5]
            if label=="drift":
                score = (True,*score) if drift>=.12-1e-8 else (False,drift,*score)
            if label=="grip":
                score = (selected[int(odds>0),6]<=7.25,*score)
            choices.append((score,i,fallback,policy,actual,drift))
        _,i,fallback,policy,actual,drift = max(choices,key=lambda z:z[0])
        plan = decision["plans"][label]
        assert (plan["entry"],plan["fallback"],plan["exits"]) == (i,fallback,policy)
        same(actual[:4],[plan[k] for k in ("predicted_value","clean_support","stable_support","pass_support")])
        same(drift,plan["predicted_drift_s"])
    d,g = (decision["plans"][k] for k in ("drift","grip"))
    delta = d["predicted_value"]-g["predicted_value"]
    same(delta,decision["advantage"])
    assert decision["action"]==("drift" if d["predicts_drift"] and delta>.05 else "grip")


def rescore(bend, refs, a, m, plan, surface):
    t,x,y,q,r = (a[k] for k in ("t","ego","rival","q_ego","q_rival"))
    fork = float(a["fork_s"])
    i = int(np.searchsorted(t,fork-1e-9))
    same(np.diff(t),.01)
    body = rectangle_margin(x,y)
    road = road_margin(bend,np.r_[x,y],1.5).reshape(2,-1).T
    same(body,a["body_gap"]); same(road,a["road"])
    corners = [bend.project(np.vstack([car_corners(z) for z in pose]),
                            initial=np.repeat(state[:,0],4))[0].reshape(-1,4)
               for pose,state in ((x,q),(y,r))]
    clear = corners[0].min(axis=1)-corners[1].max(axis=1)
    same(clear,a["full_clearance"])
    mu = np.c_[surface(q[:,0],q[:,1]), surface(r[:,0],r[:,1])]
    same(mu,a["mu"])
    rear = [tire_forces(s[:6],(u[0],s[6]),CarParams(friction_coeff=fric))["utilization_rear"]
            for s,u,fric in zip(x,a["ego_control"],mu[:,0])]
    same(rear,a["rear"])
    clean = (body>=0)&(road.min(axis=1)>=0)
    status = ("contact" if body[-1]<0 else "ego_road" if road[-1,0]<0 else "rival_road"
              if road[-1,1]<0 else "gate" if q[-1,0]>=47.4 else "timeout")
    assert clean[:-1].all() and np.all(q[:-1,0]<47.4) and status==m["status"]
    lead = clean & (q[:,0]-r[:,0]>=.52) & (clear>0)
    pass_ranges = spans(t,lead)
    pass_at = next((s+.4 for s,e in pass_ranges if e-s>=.4-1e-8),None)
    assert (pass_at is None)==(m["first_pass_s"] is None)
    if pass_at is not None: same(pass_at,m["first_pass_s"])
    beta = np.rad2deg(x[:,5])
    hold = status=="gate" and bool(lead[-1]) and pass_ranges[-1][1]-pass_ranges[-1][0]>=.4-1e-8 and abs(beta[-1])<=7.25
    handoff = fork+.65
    recovery = np.zeros(len(t),bool)
    eligible = t>=handoff-1e-8
    if eligible.any():
        j=np.flatnonzero(eligible)[0]
        gap=q[j,0]-r[j,0]
        key=2*(3*(0 if gap<-.6 else 1 if gap<.6 else 2)+(0 if beta[j]<-7 else 1 if beta[j]<=7 else 2))+int(r[j,1]>=-.22)
        assert m["handoff_bin"]==key and m["exit_choice"]==plan["exits"].get(str(key),plan["fallback"])
        s=30.+.025*np.arange(len(refs[1]))
        yaw_ref,rate_ref,slip_ref=[np.interp(q[:,0],s,refs[1,:,col]) for col in (1,3,4)]
        err=(q[:,2]+q[:,5]-yaw_ref-slip_ref+np.pi)%(2*np.pi)-np.pi
        recovery=eligible&(abs(beta)<=7)&(abs(q[:,4]-rate_ref)<=.65)&(abs(err)<=.22)
    else:
        assert m["handoff_bin"]==m["exit_choice"]==-1
    np.testing.assert_array_equal(recovery,a["recovery_condition"])
    st=spans(t,recovery&clean)
    duration=st[-1][1]-st[-1][0] if st and st[-1][1]==t[-1] else 0.
    same(duration,m["final_stable_s"])
    stable=bool(hold and duration>=.15-1e-8)
    value=int(stable)-int(status!="gate")
    assert (stable,value)==(m["stable_pass"],m["race_value"])
    drift = clean & (abs(beta)>=8)&(abs(x[:,4])>=.45)&(np.array(rear)>=.82)
    windows=[(s,e) for s,e in spans(t[i:],drift[i:]) if e-s>=.12-1e-8]
    same(np.array(windows),np.array(m["qualified_spans"]))
    assert bool(windows)==m["qualified_drift"]
    assert m["drift_before_pass"]==bool(pass_at is not None and any(start<=pass_at for start,_ in windows))
    return dict(value=value,stable=stable,spans=windows,pass_at=pass_at,fork_beta=float(beta[i]),
                fork_drift=bool(drift[i]),prefix_drift=max((e-s for s,e in spans(t[:i],drift[:i])),default=0.),
                pass_before_fork=pass_at is not None and pass_at<fork-1e-8,
                window_before_pass=pass_at is not None and any(e<=pass_at+1e-8 for _,e in windows),
                fork=fork)


def verify(root, regenerate=False):
    for source, digest in read(root/"design.json")["sources"].items():
        assert hashlib.sha256((HERE.parents[1]/source).read_bytes()).hexdigest()==digest
    data=load_track()
    bend,track,refs=data
    rows=[]
    for name in sorted(p.parent for p in root.glob("*/outcomes.json")):
        style=-1 if "inside" in name.name else 1
        wet,_,seed=name.name.split("_")
        decision=read(name/"decision.json")
        traces={arm:dict(np.load(name/f"{arm}.npz")) for arm in decision["plans"]}
        metrics=read(name/"outcomes.json")
        with np.load(name/"forecast.npz") as z:
            check_selection(z,decision)
            ref=traces["grip"]
            fork=float(ref["fork_s"])
            i=int(np.searchsorted(ref["t"],fork-1e-9))
            same(z["x"],ref["q_ego"][i]); same(z["y"],ref["q_rival"][i])
            for a in traces.values():
                for key in ("t","ego","rival","q_ego","q_rival","mu","road","body_gap","full_clearance","rival_block"):
                    np.testing.assert_array_equal(a[key][:i+1],ref[key][:i+1])
                for key in ("ego_control","rival_control","rear"):
                    np.testing.assert_array_equal(a[key][:i],ref[key][:i])
            for arm, other in combinations(traces,2):
                if decision["plans"][arm]["entry"] != decision["plans"][other]["entry"]:
                    continue
                a,b=traces[arm],traces[other]
                end=min(len(a["t"]),len(b["t"]),i+66)
                for key in ("t","ego","rival","q_ego","q_rival"):
                    np.testing.assert_array_equal(a[key][:end],b[key][:end])
                for key in ("ego_control","rival_control"):
                    limit=min(end,i+65)
                    np.testing.assert_array_equal(a[key][:limit],b[key][:limit])
                assert metrics[arm]["handoff_bin"]==metrics[other]["handoff_bin"]
            good=(ref["q_ego"][:i+1,0]-ref["q_rival"][:i+1,0]>=.52)&(ref["full_clearance"][:i+1]>0)
            holding=spans(ref["t"][:i+1],good)
            same(z["initial_hold"],holding[-1][1]-holding[-1][0] if good[-1] else 0.)
            if regenerate:
                x,y=start_state(33.,track,refs),start_state(33.7,track,refs,index=2)
                y[3]=.9*x[3]
                m,a=simulate(data,x,y,seed=int(seed),surface=wet,style=style,fork_station=42.)
                assert m["status"]=="decision"
                same(a["t"][-1],fork)
                for key in ("t","ego","rival","q_ego","q_rival"):
                    same(a[key],ref[key][:i+1])
                for key in ("ego_control","rival_control"):
                    same(a[key][:-1],ref[key][:i])
                same(np.stack([a["sensor_mean"][-1],a["sensor_lower"][-1]]),z["maps"])
                same(a["modeled_blocks_at_stop"],z["blocks"])
                same(m["decisions"][-1]["style_log_odds"],z["odds"])
        outcome={k:rescore(bend,refs,a,metrics[k],decision["plans"][k],SurfaceField(wet,int(seed))) for k,a in traces.items()}
        measured_delta=outcome["drift"]["value"]-outcome["grip"]["value"]
        predicted_delta=decision["advantage"]
        rows.append(dict(case=name.name,action=decision["action"],advantage=predicted_delta,
                         measured_delta=measured_delta,outcomes=outcome))
    for k in ("grip","ordinary"):
        print(f"{root.name} selected vs {k}",Counter(np.sign(r["outcomes"][r["action"]]["value"]-r["outcomes"][k]["value"]) for r in rows))
    return rows


if __name__=="__main__":
    for phase in ("pilot","evaluation"):
        print(json.dumps(verify(HERE/phase,"--regenerate" in sys.argv),indent=2))
