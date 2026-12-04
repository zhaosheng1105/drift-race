"""Paired racing on lkarting with an observed surface and a causal opponent model."""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from closed_loop_dynamics import (build_tables, fast_step, rival_control, ego_control,
                                  blend01, clip, lookup, sat, wall_margin)
from grip_ablation.planning import choose_option, execution_guard, BETA_LIMIT
from model import Bend, CarParams, rectangle_margin, road_margin, tire_forces
from race_rollout import car_corners, rk4
from race_planner import SEED_CASE
from spatial import position_map
from defense_policy import challenger
from defense_control_v2 import challenger_v2, defense_ego_control
from surface import SurfaceField, SurfaceObserver

DT = .01
PLAN_TICKS = 28
TIME_LIMIT = 8.0
MODES = ("drift", "grip", "wait", "recover", "switch_drift", "corridor_grip")
ARM_MODES = {"full":"observed", "grip":"observed", "fixed_rival":"observed",
             "oracle":"oracle", "contact":"contact"}
PASS_GAP = .52
HOLD = .4


def load_track():
    bend = Bend()
    with np.load(SEED_CASE) as seed:
        t = seed["grip_t"]
        rival = seed["grip_rival"]
        # The opponent speed controller needs a racing-line position and speed.
        # The third reference contains the archived grip rival on this corner.
        controls = np.column_stack([np.gradient(rival[:,3], t), np.gradient(rival[:,6], t)])
        base = SimpleNamespace(trace={"x":rival, "u":controls[:-1]})
        track, refs = build_tables(bend, base)
    return bend, track, refs


def start_state(station, track, refs, index=1, speed_scale=1., offset=0.):
    ref = lookup(refs[index], float(station))
    return np.array([station, ref[0]+offset, ref[1], ref[2]*speed_scale,
                     ref[3]*speed_scale, ref[4], ref[5]], dtype=float)


def options_for(ego_scale, version=1):
    options = [(mode, offset, scale*ego_scale, 0.) for mode in (0.,1.)
               for offset in (-.38,-.18,0.,.20,.40,.62)
               for scale in (.72,.86,1.,1.055)]
    options += [(2., off, scale*ego_scale, 0.) for off in (-.24,.0,.35) for scale in (.78,.95)]
    options += [(4., off, scale*ego_scale, 0.) for off in (-.45,.45) for scale in (.8,.98)]
    if version==2:
        options += [(5., off, scale*ego_scale, 0.) for off in (-.28,0.,.28)
                    for scale in (.75,.90,1.)]
    return np.asarray(options)


@njit(cache=True)
def grip_at(grid,s,n):
    i=clip((s-30.)*5.,0.,grid.shape[0]-1.000001)
    j=clip((n+1.)*10.,0.,grid.shape[1]-1.000001)
    a,b=int(i),int(j)
    f,g=i-a,j-b
    return ((1-f)*((1-g)*grid[a,b]+g*grid[a,b+1])
            +f*((1-g)*grid[a+1,b]+g*grid[a+1,b+1]))


@njit(cache=True)
def opponent(y,x,block,dt,track,refs,mu,role,style,scale,version=1):
    if role == 1 and version == 2:
        return challenger_v2(y,x,block,dt,track,refs,mu,style,scale)
    if role == 1:
        return challenger(y,x,block,dt,track,refs,mu,style,scale)
    # The defender moves toward its preferred lane while the attacker approaches,
    # then commits as soon as the cars overlap. An unmodeled rival tracks the line.
    gap = y[0]-x[0]
    turn = blend01((y[0]-33.35)/.85)*blend01((45.-y[0])/1.8)
    approach = blend01((2.8-gap)/1.25)*blend01((gap+.8)/.48)
    intent = math.tanh((x[1]-y[1]+.32*math.sin(x[2]+x[5]))/.27)
    wanted = style*(.27 + .07*style*intent)*turn*approach
    if style != 0 and -.20 < gap < .42 and abs(block)>.04:
        wanted = block
    nxt = block + min(dt/.20,1.)*(wanted-block)
    return rival_control(y,nxt,track,refs[2],scale,mu), nxt


@njit(cache=True)
def infer_opponent(xs, y0, y1, blocks, previous_log_odds, dt, track, refs, grid, role, scale, version=1):
    """Two causal hypotheses fitted to the last observed motion segment."""
    costs = np.empty(2)
    for i in range(2):
        style = 2*i-1
        y = y0.copy()
        block=blocks[i]
        for x in xs:
            mu=grip_at(grid,y[0],y[1])
            u,block=opponent(y,x,block,dt,track,refs,mu,role,style,scale,version)
            y=fast_step(y,u,dt,mu,track)
        costs[i]=min(15., ((y[1]-y1[1])/.035)**2+((y[2]-y1[2])/.066)**2
                     +((y[4]-y1[4])/.28)**2)
        blocks[i]=block
    return clip(.80*previous_log_odds + .5*(costs[0]-costs[1]),-8.,8.)


@njit(cache=True)
def forecasts(x0,y0,block,track,refs,options,maps,role,style,rival_scale,gate,solo,version=1):
    """All arms roll out the same action bank and both friction hypotheses."""
    dt = .035
    horizon = 3.78
    scores=np.empty(len(options))
    peaks=np.empty(len(options))
    predictions=np.empty((len(options),6))
    for i, opt in enumerate(options):
        worst=1e12
        peak=abs(x0[5])
        for h in range(len(maps)):
            grid=maps[h]
            x,y=x0.copy(),y0.copy()
            b=block
            body,road,other_road=10.,10.,10.
            elapsed=0.
            holding=0.
            for step in range(int(horizon/dt)):
                mu=grip_at(grid,x[0],x[1])
                u=(defense_ego_control(x,y,step*dt,mu,track,refs,opt) if version==2
                   else ego_control(x,y,step*dt,mu,track,refs,opt))
                if not solo:
                    my=grip_at(grid,y[0],y[1])
                    v,b=opponent(y,x,b,dt,track,refs,my,role,style,rival_scale,version)
                    y=fast_step(y,v,dt,my,track)
                x=fast_step(x,u,dt,mu,track)
                peak=max(peak,abs(x[5]))
                road=min(road,wall_margin(x,track))
                if not solo:
                    body=min(body,sat(x,y,track))
                    other_road=min(other_road,wall_margin(y,track))
                elapsed=(step+1)*dt
                holding=holding+dt if x[0]-y[0]>.60 else 0.
                if min(body,road,other_road)<-.02 or x[0]>=gate:
                    break
            clean=min(body,road,other_road)>=.001
            gap=x[0]-y[0]
            progress=x[0]-x0[0]
            speed_exit=x[3]*math.cos(x[2]+x[5])
            success=(x[0]>=gate and holding>=HOLD and abs(x[5])<.135)
            score=(.61*progress + .42*speed_exit - .32*elapsed - .96*abs(x[5]))
            if not solo:
                score+=1.65*clip(gap,-3.,3.) + 4.*int(success)
            if not clean:
                score=-45. + 4.8*elapsed + 75.*min(road,body,other_road)
            else:
                score-=33.*max(.024-body,0.)+32.*max(.028-road,0.)
            if version==2:
                # Penalize the nearly exhausted footprint margin already on clean
                # forecasts; the executed road check uses the original spline.
                score -= 59.*max(.065-road,0.) + 25.*max(.04-other_road,0.)
                score -= 32.*max(.04-body,0.)
            if h==0:
                predictions[i]=np.array([gap,road,body,elapsed,x[0],score])
            worst=min(worst,score)
        scores[i],peaks[i]=worst,peak
    return scores,peaks,predictions


def to_world(bend,q):
    return position_map(bend,q[0],np.r_[q[1:],0.])


def from_world(bend,states,hints):
    station, offset, yaw = bend.project(states[:,:2], initial=hints)
    angle=states[:,2]-yaw
    return np.column_stack([station,offset,np.arctan2(np.sin(angle),np.cos(angle)),states[:,3:]])


def intervals(t,mask):
    edges=np.diff(np.r_[False,mask,False].astype(int))
    return list(zip(t[edges[:-1]==1],t[edges[1:]==-1]))


def score(arrays,status,gate):
    a=arrays
    t=a["t"]
    lead=a["q_ego"][:,0]-a["q_rival"][:,0]
    clean=(a["body_gap"]>=0.) & (a["road"].min(axis=1)>=0.)
    ahead=(lead>=PASS_GAP)&(a["full_clearance"]>0)&clean
    behind=(-lead>=PASS_GAP)&(a["rival_clearance"]>0)&clean
    runs=intervals(t,ahead)
    pass_t=next((s+HOLD for s,e in runs if e-s>=HOLD-1e-8),None)
    overtaken=next((s+HOLD for s,e in intervals(t,behind) if e-s>=HOLD-1e-8),None)
    hold=runs[-1][1]-runs[-1][0] if runs and ahead[-1] else 0.
    beta=np.rad2deg(a["ego"][:,5])
    measured=(abs(beta)>=8.)&(abs(a["ego"][:,4])>=.45)&(a["rear"]>=.82)
    drift=intervals(t,measured)
    return dict(status=status,gate_station=gate,time_s=float(t[-1]),first_pass_s=pass_t,
                rival_first_clear_s=overtaken,finish_lead_m=float(lead[-1]),hold_at_gate_s=float(hold),
                gate_lead=bool(status=="gate" and hold>=HOLD-1e-8 and abs(beta[-1])<=7.25),
                finish_speed_difference_mps=float(a["ego"][-1,3]-a["rival"][-1,3]),
                peak_beta_deg=float(np.max(abs(beta))),
                rival_peak_beta_deg=float(np.rad2deg(np.max(abs(a["rival"][:,5])))),
                peak_rival_beta_in_race_deg=float(np.rad2deg(np.max(abs(a["rival"][:,5])))),
                longest_drift_s=float(max([e-s for s,e in drift],default=0.)),
                drift_intervals=[[float(s),float(e)] for s,e in drift if e>s],
                min_body_m=float(a["body_gap"].min()),min_road_m=float(a["road"].min()),
                final_beta_deg=float(beta[-1]))


def simulate(track_data, ego_q,rival_q, *,role="attack",style=-1,surface="inner",arm="full",
             seed=309,ego_scale=1.,rival_scale=.84,gate=47.4,solo=False,reveal_s=0.,defense_version=1,
             perturb=None,after_grip=False,replay_inputs=None,fork_station=None):
    bend,track,refs=track_data
    field=SurfaceField(surface,seed)
    sensor=SurfaceObserver(field,mode=ARM_MODES[arm],seed=seed+17001,bend=bend)
    before_oracle=(SurfaceObserver(field,mode="contact") if arm=="oracle" and reveal_s>0 else None)
    if defense_version not in (1,2):
        raise ValueError("Planner version must be 1 or 2")
    period=PLAN_TICKS if defense_version==1 else PLAN_TICKS//2
    options=options_for(ego_scale,defense_version)
    role_id=int(role=="defense")
    params=[CarParams(),CarParams()]
    world=np.array([to_world(bend,q) for q in (ego_q,rival_q)])
    q=np.array([ego_q.copy(),rival_q.copy()])
    block=0.
    model_blocks=np.zeros(2)
    odds=0.
    previous=None
    selected=None
    chosen_at=0.
    log,decisions,snapshots=[],[],[]
    history=[]
    n_guards=0
    start_world=world.copy()
    if reveal_s and not np.isclose(reveal_s/(DT*period),round(reveal_s/(DT*period))):
        raise ValueError("Sensor reveal must coincide with a planning update")
    for tick in range(round(TIME_LIMIT/DT)+1):
        t=tick*DT
        if perturb is not None and tick==perturb[0]:
            world[0,4:6]+=np.asarray(perturb[1:])
        post=perturb is not None and tick>=perturb[0]
        limited=arm=="grip" or (post and after_grip)
        if tick:
            last_q=q.copy()
            q=from_world(bend,world,last_q[:,0])
            sensor.update_contact(last_q[0],q[0],u,DT,track)
            if before_oracle is not None and t<=reveal_s:
                before_oracle.update_contact(last_q[0],q[0],u,DT,track)
        if tick % period == 0:
            if history and not solo and arm!="fixed_rival":
                odds=infer_opponent(np.array(history),previous,q[1],model_blocks,odds,
                                    DT,track,refs,mean,role_id,rival_scale,defense_version)
            history=[]
            previous=q[1].copy()
            observed_style=int(np.sign(odds)) if abs(odds)>.45 and arm!="fixed_rival" else 0
            observer=before_oracle if before_oracle is not None and t<reveal_s else sensor
            mean,lower,diag=observer.snapshot(q[0],None if solo else q[1],tick,forward_available=t>=reveal_s)
            maps=np.stack([mean,lower])
            pred_block=0. if not observed_style else model_blocks[int(observed_style>0)]
            scores,peaks,pred=forecasts(q[0],q[1],pred_block,track,refs,options,maps,role_id,
                                        observed_style,rival_scale,gate,solo,defense_version)
            old=selected
            selected,feasible=choose_option(scores,peaks,old,limited)
            if old!=selected:
                chosen_at=t
            decisions.append(dict(t=t,station=float(q[0,0]),choice=selected,
                                  mode=MODES[int(options[selected,0])],offset=float(options[selected,1]),
                                  speed_scale=float(options[selected,2]),predicted_gap=float(pred[selected,0]),
                                  score=float(scores[selected]),modeled_style=observed_style,
                                  style_log_odds=float(odds),grip_feasible=feasible,
                                  predicted_peak_beta_deg=float(np.rad2deg(peaks[selected])),sensor=diag))
            snapshots.append((t,mean.astype('f4'),lower.astype('f4'),sensor.visible.copy(),sensor.blocked.copy()))
        mu_x=float(field(q[0,0],q[0,1]))
        mu_y=float(field(q[1,0],q[1,1]))
        estimated=grip_at(mean,q[0,0],q[0,1])
        driver=defense_ego_control if defense_version==2 else ego_control
        u=driver(q[0],q[1],t-chosen_at,estimated,track,refs,options[selected])
        if limited:
            support=np.array([estimated,grip_at(lower,q[0,0],q[0,1])])
            u,trials=execution_guard(q[0],u,support,track)
            n_guards+=int(trials>1)
        if post and replay_inputs is not None:
            u=np.asarray(replay_inputs[min(tick,len(replay_inputs)-1)]).copy()
        v,nxt_block=opponent(q[1],q[0],block,DT,track,refs,mu_y,role_id,style,rival_scale,defense_version)
        v,_=execution_guard(q[1],v,np.array([mu_y]),track)
        for par,val in zip(params,(mu_x,mu_y)):
            par.friction_coeff=val
        rear=tire_forces(world[0,:6],[u[0],world[0,6]],params[0])["utilization_rear"]
        body=float(rectangle_margin(world[:1],world[1:])[0])
        roads=road_margin(bend,world,1.50)
        corners=np.vstack([car_corners(p) for p in world])
        ss=bend.project(corners,initial=np.repeat(q[:,0],4))[0].reshape(2,4)
        clears=[ss[0].min()-ss[1].max(),ss[1].min()-ss[0].max()]
        log.append((t,world[0].copy(),world[1].copy(),q[0].copy(),q[1].copy(),
                    u.copy(),v.copy(),(mu_x,mu_y),rear,body,roads,*clears,selected,block))
        if not solo and body<0: status="contact"
        elif roads[0]<0: status="ego_road"
        elif not solo and roads[1]<0: status="rival_road"
        elif not solo and role=="defense" and q[1,0]>=gate and (q[0,0]<gate or
                (gate-last_q[1,0])/(q[1,0]-last_q[1,0]) <
                (gate-last_q[0,0])/(q[0,0]-last_q[0,0])): status="rival_gate"
        elif q[0,0]>=gate: status="gate"
        elif fork_station is not None and tick % period == 0 and q[0,0] >= fork_station:
            status="decision"
        elif tick==round(TIME_LIMIT/DT): status="timeout"
        else:
            history.append(q[0].copy())
            world[0]=rk4(world[0],u,DT,params[0])
            if not solo:
                world[1]=rk4(world[1],v,DT,params[1])
            block=nxt_block
            continue
        break
    keys=("t","ego","rival","q_ego","q_rival","ego_control","rival_control","mu","rear","body_gap",
          "road","full_clearance","rival_clearance","choice","rival_block")
    arrays={k:np.asarray(a) for k,a in zip(keys,zip(*log))}
    for k,a in zip(("sensor_t","sensor_mean","sensor_lower","sensor_visible","sensor_blocked"),zip(*snapshots)):
        arrays[k]=np.asarray(a)
    arrays.update(options=options,truth_grid=field.grid,start_world=start_world)
    if fork_station is not None:
        arrays["modeled_blocks_at_stop"]=model_blocks.copy()
    metrics=score(arrays,status,gate)
    metrics.update(role=role,surface=surface,style=style,arm=arm,seed=seed,ego_scale=ego_scale,
            rival_scale=rival_scale,candidate_count=len(options),guard_ticks=n_guards,
            retained_position=bool(metrics["gate_lead"] and metrics["rival_first_clear_s"] is None),
            contact_updates=int(sensor.contact_count),decisions=decisions,
            true_patch=field.properties,reveal_s=reveal_s,planner_version=defense_version,plan_period_s=period*DT)
    if perturb is not None:
        metrics["intervention"]=dict(tick=int(perturb[0]),yaw_rate_rad_s=float(perturb[1]),
                                     sideslip_rad=float(perturb[2]),immediate_grip=after_grip,
                                     replay_nominal_ego_inputs=replay_inputs is not None)
    return metrics,arrays


def simulate_solo(track_data,q,actor,ego_scale=1.,rival_scale=1.,gate=47.4,style=2,
                  surface="dry",seed=309,arm="full",defense_version=1):
    """Unobstructed sector time on the paired plant and common gate; returns (metrics, arrays)."""
    bend,track,refs=track_data
    if actor=="ego":
        ghost=start_state(30.,track,refs,offset=.3)
        return simulate(track_data,q,ghost,role="defense",surface=surface,style=2,arm=arm,
                        seed=seed,ego_scale=ego_scale,rival_scale=rival_scale,gate=gate,solo=True,defense_version=defense_version)
    ghost=start_state(30.,track,refs)
    field=SurfaceField(surface,seed)
    world=to_world(bend,q)
    par=CarParams()
    b=0.
    rows=[]
    for i in range(round(TIME_LIMIT/DT)+1):
        if i:
            q=from_world(bend,world[None],q[:1])[0]
        par.friction_coeff=float(field(q[0],q[1]))
        driver=challenger_v2 if defense_version==2 else challenger
        u,b=driver(q,ghost,b,DT,track,refs,par.friction_coeff,style,rival_scale)
        u,_=execution_guard(q,u,np.array([par.friction_coeff]),track)
        road=float(road_margin(bend,world[None],1.50)[0])
        rows.append((i*DT,world.copy(),q.copy(),u.copy(),road))
        if road<0 or q[0]>=gate or i==round(TIME_LIMIT/DT):
            break
        world=rk4(world,u,DT,par)
    arrays={k:np.asarray(a) for k,a in zip(("t","ego","q_ego","ego_control","road"),zip(*rows))}
    return dict(status="gate" if q[0]>=gate and road>=0 else ("ego_road" if road<0 else "timeout"),
                time_s=float(arrays["t"][-1]),peak_beta_deg=float(np.rad2deg(abs(arrays["ego"][:,5]).max()))),arrays


def write_run(out_dir,name,metrics,arrays):
    out_dir=Path(out_dir)
    out_dir.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out_dir/(name+".npz"),**arrays)
    (out_dir/(name+".json")).write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n")
