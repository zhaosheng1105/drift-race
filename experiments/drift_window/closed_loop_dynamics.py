"""Fast nonlinear forecasts for the interactive lkarting experiment."""

import math
import numpy as np
from numba import njit

from model import CarParams
from race_planner import SEED_CASE
from race_rollout import NOMINAL_MU, WIDTH, wrap
from spatial import geometry_at

FIRST, STEP = 30.0, .025
GATE = 47.4
RIVAL_EXIT = 49.05
P = CarParams()
MASS, G = P.mass, P.gravity
LF, LR, HC, IZ = P.l_f, P.l_r, P.h_cg, P.I_z
WB, C_FRONT, C_REAR = P.wheelbase, P.cs_f, P.cs_r
CAR_LENGTH, CAR_WIDTH = .48, .24


@njit(cache=False)
def clip(x, lower, upper):
    return min(max(x, lower), upper)


@njit(cache=False)
def lookup(table, s):
    index = clip((s-FIRST)/STEP,0.,len(table)-1.001)
    at = int(index)
    return table[at]+(index-at)*(table[at+1]-table[at])


@njit(cache=False)
def blend01(x):
    t=clip(x,0.,1.)
    return t*t*(3.-2.*t)


@njit(cache=False)
def tire(alpha, normal, mu, stiffness):
    limit=mu*normal
    if limit<1e-7:
        return 0.
    a=clip(alpha,-1.35,1.35)
    h=clip(stiffness*math.tan(a)/(3.*mu),-1.,1.)
    return -limit*(3.*h-3.*abs(h)*h+h*h*h)


@njit(cache=False)
def derivatives(x, u, mu, track):
    s,n,e,v,r,beta,delta=x
    v_safe=max(v,.15)
    delta=clip(delta,-.41,.41)
    g=lookup(track,s)
    k,metric=g[0],g[1]
    cap=mu*MASS*G
    fx=clip(u[0]*MASS,-min(MASS*5.,cap),min(MASS*4.,cap,24./max(.5,v)))
    a=(fx-.018*MASS*G*blend01(v/.20)-.045*v*v)/MASS
    fzf=max(MASS*(G*LR-a*HC)/WB,.05*MASS*G)
    fzr=max(MASS*(G*LF+a*HC)/WB,.05*MASS*G)
    mu_side=math.sqrt(max(mu*mu-(fx/(fzf+fzr))**2,0.))
    vx=max(v_safe*math.cos(beta),.15)
    vy=v_safe*math.sin(beta)
    ff=tire(math.atan2(vy+LF*r,vx)-delta,fzf,mu_side,C_FRONT)*math.cos(delta)
    fr=tire(math.atan2(vy-LR*r,vx),fzr,mu_side,C_REAR)
    w=blend01((v-.45)/.45)
    yaw_kin=v*math.tan(delta)/WB
    yaw=(1.-w)*yaw_kin+w*r
    heading=e+w*beta
    station_rate=v*math.cos(heading)/(metric*max(1.-k*n,.23))
    return np.array([station_rate,v*math.sin(heading),yaw-k*metric*station_rate,a,
                     (1.-w)*(yaw_kin-r)/.12+w*(LF*ff-LR*fr)/IZ,
                     -(1.-w)*beta/.10+w*((ff+fr)/(MASS*v_safe)-r),u[1]])


@njit(cache=False)
def fast_step(x,u,dt,mu,track):
    mid=x+.5*dt*derivatives(x,u,mu,track)
    y=x+dt*derivatives(mid,u,mu,track)
    y[3]=clip(y[3],.02,8.)
    y[4]=clip(y[4],-10.,10.)
    y[5]=clip(y[5],-1.35,1.35)
    y[6]=clip(y[6],-.41,.41)
    return y


@njit(cache=False)
def response_target(ego,rival,gain):
    gap=rival[0]-ego[0]
    if gap < .30 or gap > 2.25:
        return 0.
    # Lateral position plus the direction of travel previews the side the
    # approaching car is taking. The turn gate suppresses late weaves.
    gate=blend01((rival[0]-34.15)/.90)*blend01((42.40-rival[0])/1.65)
    distance=blend01((2.25-gap)/1.15)*blend01((gap-.30)/.43)
    intent=math.tanh((ego[1]-.65*rival[1]+.34*math.sin(ego[2]+ego[5])+.12)/.25)
    return gain*distance*gate*intent


@njit(cache=False)
def defensive_step(ego,rival,offset,dt,gain,tau):
    wanted=response_target(ego,rival,gain)
    return offset + min(dt/max(tau,.02),1.)*(wanted-offset)


@njit(cache=False)
def track_control(x, ref, geometry, offset, scale, speed_ceiling):
    s,n,e,v,r,beta,delta=x
    k,metric=geometry[0],geometry[1]
    n_ref,e_ref,v_ref,r_ref,beta_ref,delta_ref,ax_ref,dd_ref=ref
    station_rate=v*math.cos(e+beta)/(metric*max(1.-k*n,.36))
    ref_rate=max(.55,v_ref*math.cos(e_ref+beta_ref)/(metric*max(1.-k*n_ref,.36)))
    n_target=clip(n_ref+offset,-.57,.57)
    aim=clip(delta_ref-1.18*(n-n_target)-.82*((e+beta)-(e_ref+beta_ref))
             -.11*(e-e_ref)-.045*(r-r_ref*scale),-.41,.41)
    steer=clip(dd_ref*clip(station_rate/ref_rate,.45,1.65)+10.5*(aim-delta),-1.,1.)
    speed_wanted=min(v_ref*scale,speed_ceiling)
    accel=clip(ax_ref*scale*scale+3.8*(speed_wanted-v),-5.,4.)
    return np.array([accel,steer])


@njit(cache=False)
def ego_control(x,y,phase,applied,track,refs,option):
    mode, offset, speed_scale, hold = option
    nominal_s=x[0]
    is_waiting=mode==2. or (mode==0. and phase<hold)
    reference=lookup(refs[0] if (mode==0. or mode==4.) and not is_waiting else refs[1],nominal_s)
    gate=blend01((nominal_s-33.0)/.95)*blend01((46.6-nominal_s)/1.6)
    off=offset*gate
    if mode==4.:
        # Signal one side, then use the other side after the defender acts.
        sign=2.*blend01((nominal_s-35.45)/1.14)-1.
        off *= sign
    limit=8.
    if is_waiting:
        lead=y[0]-x[0]
        if lead>-.15:
            limit=max(.75,y[3]+1.40*(lead-.82))
    if mode==3.:
        # Preserve a lane while returning to a smaller speed/slip envelope.
        limit=min(limit,2.25 + .8*blend01((nominal_s-39.)/2.))
    return track_control(x,reference,lookup(track,x[0]),off,speed_scale,limit)


@njit(cache=False)
def rival_control(x,offset,track,reference,speed_scale,mu):
    s,n,e,v,r,beta,delta=x
    ref=lookup(reference,s)
    geometry=lookup(track,s+.24)
    k=geometry[0]
    curvature=k/max(.52,1.-k*n)
    # The rival keeps a safely inset version of the grip line. This
    # preserves steering room when it follows its causal blocking offset.
    future=lookup(reference,s+.53)
    target_n=clip(.54*future[0]+offset,-.38,.38)
    aim=clip(math.atan(WB*curvature)-1.17*(e+.85*beta)-1.02*(n-target_n)
             -.085*(r-v*curvature),-.41,.41)
    speed=min(ref[2]*speed_scale+.20,2.60)
    speed=min(speed,2.60-5.5*max(abs(beta)-.065,0.))
    for ahead in (0.,.28,.55,.85,1.10):
        k_a=abs(lookup(track,s+ahead)[0])
        cap=math.sqrt(.45*mu*G/max(.14,k_a/max(.54,1.-k*n)))
        speed=min(speed,cap+ahead*.49)
    return np.array([clip(3.7*(speed-v)+.24,-5.,4.),clip(11.5*(aim-delta),-1.,1.)])


@njit(cache=False)
def sat(ego,rival,track):
    g0=lookup(track,ego[0])
    g1=lookup(track,rival[0])
    # Compute oriented rectangles in Cartesian coordinates.
    yaw0,yaw1=g0[4]+ego[2],g1[4]+rival[2]
    x0=g0[2]-ego[1]*math.sin(g0[4])
    y0=g0[3]+ego[1]*math.cos(g0[4])
    x1=g1[2]-rival[1]*math.sin(g1[4])
    y1=g1[3]+rival[1]*math.cos(g1[4])
    dx,dy=x0-x1,y0-y1
    best=-100.
    for yaw in (yaw0,yaw1):
        for turn in (0.,math.pi/2):
            phi=yaw+turn
            separation=abs(dx*math.cos(phi)+dy*math.sin(phi))
            for car_yaw in (yaw0,yaw1):
                a=phi-car_yaw
                separation-=.5*(CAR_LENGTH*abs(math.cos(a))+CAR_WIDTH*abs(math.sin(a)))
            best=max(best,separation)
    return best


@njit(cache=False)
def wall_margin(x,track):
    k=lookup(track,x[0])[0]
    e=x[2]
    reach=-1.
    for longitudinal in (-CAR_LENGTH/2,CAR_LENGTH/2):
        for lateral in (-CAR_WIDTH/2,CAR_WIDTH/2):
            along=longitudinal*math.cos(e)-lateral*math.sin(e)
            cross=longitudinal*math.sin(e)+lateral*math.cos(e)
            offset=x[1]+cross-.5*k*along**2/max(.27,1-k*x[1])
            reach=max(reach,abs(offset))
    return WIDTH/2-reach


@njit(cache=False)
def forecast_mu(mu,s,origin):
    # Extrapolate the local estimate over the remaining corner and fade
    # toward the prior outside its short support. No map of the hidden
    # patch is available to the ego planner.
    factor=1.-blend01((s-origin-3.1)/2.5)
    return NOMINAL_MU+(mu-NOMINAL_MU)*factor


@njit(cache=False)
def evaluate_options(state,rival,block,track,refs,options,friction_support,reactive,
                     forecast_gain,forecast_tau,rival_scale,lookahead):
    dt=.03125
    scores=np.empty(len(options))
    outputs=np.empty((len(options),7))
    for i,option in enumerate(options):
        worst=1e9
        nominal=np.zeros(7)
        for j,mu in enumerate(friction_support):
            x=state.copy()
            y=rival.copy()
            release=block
            min_body=10.
            min_road=10.
            min_rival_road=10.
            holding=0.
            lead_at_gate=False
            v_rel=0.
            when=0.
            for tick in range(int(lookahead/dt)):
                when=tick*dt
                u=ego_control(x,y,when,mu,track,refs,option)
                predicted_block=defensive_step(x,y,release,dt,forecast_gain,forecast_tau) if reactive else 0.
                mu_r=forecast_mu(mu,y[0],state[0])
                a=rival_control(y,predicted_block,track,refs[2],rival_scale,mu_r)
                release=predicted_block
                x=fast_step(x,u,dt,forecast_mu(mu,x[0],state[0]),track)
                if y[0]<RIVAL_EXIT:
                    y=fast_step(y,a,dt,mu_r,track)
                gap=x[0]-y[0]
                holding=holding+dt if gap>=.52 else 0.
                body=sat(x,y,track)
                road=wall_margin(x,track)
                min_body=min(min_body,body)
                min_road=min(min_road,road)
                min_rival_road=min(min_rival_road,wall_margin(y,track))
                v_rel=x[3]-y[3]
                if body < -.022 or road < -.038 or x[0]>=GATE:
                    break
            clean=(min_body>=-.006 and min_road>=-.014 and min_rival_road>=-.025)
            lead_at_gate=x[0]>=GATE and holding>=.4 and abs(x[5])<=.14
            score=(7.5*int(lead_at_gate)+.65*clip(x[0]-y[0],-3.,3.)+
                   .32*(x[0]-state[0])+.16*clip(v_rel,-1.5,1.5)-
                   1.10*abs(x[5])-.12*when)
            if not clean:
                score=-40.+4.*when+min(min_body,min_road,min_rival_road)*85.
            else:
                score-=48.*max(.014-min_body,0.)+36.*max(.013-min_road,0.)
            worst=min(worst,score)
            if j==0:
                nominal[:]=np.array([x[0],x[0]-y[0],min_body,min_road,holding,when,score])
        scores[i]=worst
        outputs[i]=nominal
    return scores,outputs


@njit(cache=False)
def predict_rival_offset(state,rival,block,track,refs,option,mu,gain,tau,rival_scale,reactive):
    """A 0.36 s counterfactual forecast for the same selected ego option."""
    x,y=state.copy(),rival.copy()
    dt=.03
    for i in range(12):
        u=ego_control(x,y,i*dt,mu,track,refs,option)
        release=defensive_step(x,y,block,dt,gain,tau) if reactive else 0.
        mu_r=forecast_mu(mu,y[0],state[0])
        v=rival_control(y,release,track,refs[2],rival_scale,mu_r)
        x=fast_step(x,u,dt,forecast_mu(mu,x[0],state[0]),track)
        y=fast_step(y,v,dt,mu_r,track)
        block=release
    return y[1]


def table_from_states(bend,sample,states,controls):
    station,n,yaw=bend.project(states[:,:2])
    station=np.maximum.accumulate(station)
    local=wrap(states[:,2]-yaw)
    data=np.column_stack([n,local,states[:,3:7],controls])
    return np.column_stack([np.interp(sample,station,col) for col in data.T])


def build_tables(bend,rival):
    sample=np.arange(FIRST,52.9+STEP/2,STEP)
    geom=geometry_at(bend,sample).T
    center=bend.center(sample).T
    tangent=bend.center(sample,1).T
    yaw=np.unwrap(np.arctan2(tangent[:,1],tangent[:,0]))
    track=np.column_stack([geom,center,yaw])
    with np.load(SEED_CASE) as archive:
        tables=[table_from_states(bend,sample,archive[f"{method}_ego"],
                                  archive[f"{method}_controls"]) for method in ("drift","grip")]
    r=rival.trace
    tables.append(table_from_states(bend,sample,r["x"],np.vstack([r["u"],r["u"][-1]])))
    return track,np.stack(tables)


def option_bank():
    moves=[]
    for scale in (.74,.83,.92,1.,1.055):
        for off in (-.38,-.21,-.10,0.,.11,.22,.36,.50,.65):
            moves.extend([(0,off,scale,0.),(1,off,scale,0.)])
    for off in (-.32,-.16,0.,.22,.43,.58):
        for scale in (.77,.88,1.):
            moves.extend([(2,off,scale,0.),(0,off,scale,.45),(3,off,scale,0.)])
    for off in (-.5,-.36,.36,.50,.59):
        for scale in (.80,.90,1.):
            moves.append((4,off,scale,0.))
    return np.asarray(moves,dtype=float)
