"""MPPI and ancillary-sampled SGTP core adapted to the common drift plant."""

from pathlib import Path
import sys

import numpy as np
import torch

from model import CAR_LENGTH, CAR_WIDTH, CarParams
from race_rollout import CONTROL_LOWER, CONTROL_UPPER, NOMINAL_MU, WIDTH, frenet, wrap
from spatial import geometry_at

CORE_DIR = Path(__file__).resolve().parents[2] / "SGTP-Racer" / "players" / "planner" / "biased_mppi"
sys.path.insert(0, str(CORE_DIR))
from biased_mppi_core import BiasedMPPI

DT = .085
HORIZON = 48
SAMPLES = 640


class Dynamics:
    """Batched Frenet-coordinate predictor with the source Fiala force law."""

    def __init__(self, bend, reference, mu=NOMINAL_MU):
        self.first = 28.
        self.ds = .025
        samples = np.arange(self.first, 52.9 + self.ds / 2, self.ds)
        track = geometry_at(bend, samples).T
        s, q, _ = reference
        self.lookup_table = torch.as_tensor(np.column_stack(
            [track, np.interp(samples, s, q[0]), np.interp(samples, s, q[2])]), dtype=torch.float32)
        self.params = CarParams()
        self.mu = mu

    def sample(self, station):
        idx = ((station - self.first) / self.ds).clamp(0., len(self.lookup_table) - 1.01)
        base = idx.long()
        return torch.lerp(self.lookup_table[base], self.lookup_table[base + 1], (idx-base)[:, None])

    def derivative(self, x, u):
        s, n, e, v, r, beta, delta = x.T
        delta = delta.clamp(-.41, .41)
        k, metric = self.sample(s)[:, :2].T
        p = self.params
        fz = p.mass * p.gravity
        vs = v.clamp(min=.15)
        limit = torch.minimum(p.maximum_wheel_power / v.clamp(min=.5),
                              torch.full_like(v, min(p.maximum_drive_force, self.mu*fz)))
        fx = torch.minimum((p.mass*u[:, 0]).clamp(min=-min(p.maximum_brake_force, self.mu*fz)), limit)
        roll = (v/.20).clamp(0., 1.)
        a = (fx - p.rolling_resistance_coefficient * fz * roll.square()*(3-2*roll)
             - p.aerodynamic_drag_coefficient*v.square()) / p.mass
        front = (p.mass*(p.gravity*p.l_r-a*p.h_cg)/p.wheelbase).clamp(min=.05*fz)
        rear = (p.mass*(p.gravity*p.l_f+a*p.h_cg)/p.wheelbase).clamp(min=.05*fz)
        lat = (self.mu**2 - (fx/(front+rear)).square()).clamp(min=0.).sqrt()
        vx, vy = (vs*torch.cos(beta)).clamp(min=.15), vs*torch.sin(beta)
        slip_f = torch.atan2(vy + p.l_f*r, vx)-delta
        slip_r = torch.atan2(vy - p.l_r*r, vx)

        def force(slip, load, stiffness):
            h = (stiffness*torch.tan(slip.clamp(-1.35,1.35))/(3*lat.clamp(min=1e-7))).clamp(-1.,1.)
            return -load*lat*(3*h-3*h*torch.abs(h)+h**3)

        ff = force(slip_f, front, p.cs_f)*torch.cos(delta)
        fr = force(slip_r, rear, p.cs_r)
        r_dot = (p.l_f*ff-p.l_r*fr)/p.I_z
        beta_dot = (ff+fr)/(p.mass*vs)-r
        weight = ((v-.45)/.45).clamp(0., 1.)
        weight = weight.square()*(3-2*weight)
        s_dot = v*torch.cos(e+weight*beta)/(metric*(1-k*n).clamp(min=.23))
        n_dot = v*torch.sin(e+weight*beta)
        yaw_dot = torch.lerp(v*torch.tan(delta)/p.wheelbase, r, weight)
        return torch.stack([s_dot,n_dot,yaw_dot-k*metric*s_dot,a,
                            torch.lerp((yaw_dot-r)/p.low_speed_yaw_tau, r_dot, weight),
                            torch.lerp(-beta/p.low_speed_beta_tau,beta_dot,weight),u[:,1]],dim=1)

    def __call__(self, state, action):
        # Two midpoint substeps for stability during high-slip sampling.
        x = state
        h = DT/2
        for _ in range(2):
            midpoint = x + (h/2)*self.derivative(x,action)
            x = x + h*self.derivative(midpoint,action)
            x[:, 3] = x[:, 3].clamp(0., 7.)
            x[:, 4] = x[:, 4].clamp(-8., 8.)
            x[:, 5] = x[:, 5].clamp(-1., 1.)
            x[:, 6] = x[:, 6].clamp(-.41, .41)
        return x


class CandidateControllers:
    """Raceline, inside, outside, and car-following control priors."""

    def __init__(self, predictor):
        self.predictor = predictor
        self.sketches = np.array([0., .27, -.27, .51, -.51, 0.], dtype=float)

    def select_policies(self, state, info, budget):
        del state, info
        return np.resize(np.arange(len(self.sketches)), budget).tolist()

    def sample_with_policies(self, states, info, step, policies):
        s,n,e,v,r,beta,delta = states.T
        ref = self.predictor.sample(s+.26)
        curvature = ref[:,0]/(1-ref[:,0]*n).clamp(min=.48)
        idx = np.asarray(policies, dtype=int)
        offset = torch.tensor(self.sketches[idx], dtype=s.dtype)
        nominal = (ref[:,2]+offset).clamp(-.51,.51)
        target = torch.atan(.3302*curvature)-1.13*(e+.58*beta)-1.2*(n-nominal)+.055*(v*curvature-r)
        target_speed = ref[:,3] + .08
        for inc in (.30,.65,1.00):
            k = self.predictor.sample(s+inc)[:,0].abs().clamp(min=.12)
            target_speed = torch.minimum(target_speed, (.66*self.predictor.mu*9.81/k).sqrt())
        lead = info["opp"][step,0] - s
        lead_v = info["opp"][step,3]
        follow = torch.tensor(idx==5)
        target_speed = torch.where(follow & (lead>-.15),
                                   torch.minimum(target_speed,lead_v+1.5*(lead-.71)),target_speed)
        return torch.stack([3.0*(target_speed-v)+.24, 10.*(target-delta)],dim=1).clamp(
            torch.tensor(CONTROL_LOWER,dtype=s.dtype),torch.tensor(CONTROL_UPPER,dtype=s.dtype))


class SamplingDriver:
    """Receding-horizon driver built on the local SGTP-Racer MPPI implementation."""

    def __init__(self, bend, reference, rival, *, ancillary=False, seed=42,
                 steps=HORIZON, samples=SAMPLES, warm_plan=None, refined=False):
        torch.set_num_threads(1)
        self.bend, self.rival, self.ancillary = bend, rival, ancillary
        self.dynamics = Dynamics(bend,reference)
        self.prior = CandidateControllers(self.dynamics)
        self.step = steps
        self.warm_plan = warm_plan
        self.refined = refined
        self.core = BiasedMPPI(
            horizon=steps, num_samples=samples, dim_state=7, dim_control=2,
            dynamics=self.dynamics, cost_func=self.cost, device=torch.device("cpu"),
            u_min=torch.tensor(CONTROL_LOWER,dtype=torch.float32),
            u_max=torch.tensor(CONTROL_UPPER,dtype=torch.float32),
            sigmas=torch.tensor([1.0,.42]), lambda_="ESSPS", essps_target_ess=9.,
            lambda_min=.04, lambda_max=4.5, exploration=.07, seed=seed,
            sampling_bias_mode="prior" if ancillary else "none", prior_sampler=self.prior,
            num_prior_samples=min(42,samples//8) if ancillary else 0,
        )
        self.t_next = 0.
        self.command = np.zeros(2)
        self.prediction = None
        self.calls = 0
        self.safety_replacements = 0

    def separation(self, x, other):
        s,n,e,*_ = x.T
        track = self.dynamics.sample(s)
        met = track[:,1]*(1-track[:,0]*(n+other[1])/2).clamp(min=.35)
        d_s,d_n = (s-other[0]).abs()*met,(n-other[1]).abs()
        c0,c1 = e.cos().abs(),other[2].cos().abs()
        sin0,sin1 = e.sin().abs(),other[2].sin().abs()
        ds = d_s - (CAR_LENGTH*(c0+c1)+CAR_WIDTH*(sin0+sin1))/2
        dn = d_n - (CAR_LENGTH*(sin0+sin1)+CAR_WIDTH*(c0+c1))/2
        return torch.maximum(ds,dn)

    def cost(self, x, u, info):
        s,n,e,v,r,beta,_ = x.T
        track = self.dynamics.sample(s)
        body_half_width = (CAR_LENGTH*e.sin().abs()+CAR_WIDTH*e.cos().abs())/2
        margin = WIDTH/2-(n.abs()+body_half_width)
        rival = info["opp"][info["t"]]
        sep = self.separation(x,rival)
        soft_risk = ((.009 if self.refined else .030)-sep).relu()
        wall = ((.009 if self.refined else .018)-margin).relu()
        unstable = (beta.abs()-.42).relu()+.7*(e.abs()-.58).relu()
        if info["is_terminal_step"]:
            return -2.8*(s-info["s_initial"])+95*wall+125*soft_risk+8*unstable+.6*beta.square()
        projected_speed = v*torch.cos(e+beta)/(1-track[:,0]*n).clamp(min=.4)
        return (.023*(n-track[:,2]).square()+.034*(e+beta).square()+.016*beta.square()
                +.0012*u[:,0].square()+.005*u[:,1].square()-.078*projected_speed
                +105*wall+140*soft_risk+8*unstable)

    def __call__(self,t,state,station):
        if t < self.t_next-1e-8:
            return self.command
        with torch.no_grad():
            _, local = frenet(self.bend,state,station)
            x = torch.tensor(np.r_[station,local[:6]],dtype=torch.float32)
            when = t + DT*np.arange(self.step+1)
            rival = self.rival.actual_at(when)
            opp_s,opp_n,opp_psi = self.bend.project(rival[:,:2])
            opp = torch.tensor(np.c_[opp_s,opp_n,wrap(rival[:,2]-opp_psi),rival[:,3]],dtype=torch.float32)
            info = {"opp":opp,"s_initial":station}
            if self.prediction is None and self.warm_plan is not None:
                station_nodes, clock, controls = self.warm_plan
                phase = np.interp(station,station_nodes,clock)
                idx = np.searchsorted(clock,phase+when[:-1]-t,side="right")-1
                guess = controls[:,np.clip(idx,0,controls.shape[1]-1)].T.copy()
                self.core._previous_action_seq = torch.tensor(guess,dtype=torch.float32)
            elif self.prediction is None:
                guess = []
                y = x[None,:].clone()
                for i in range(self.step):
                    u = self.prior.sample_with_policies(y, info, i, [5])
                    guess.append(u[0])
                    y = self.dynamics(y,u)
                self.core._previous_action_seq = torch.stack(guess)
            else:
                self.core._previous_action_seq = torch.cat([self.prediction[1:],self.prediction[-1:]])

            actions, states = self.core(x,info)
            # The upstream SGTP post-selection uses hard feasibility. Apply
            # the same collision post-selection to the two sampling baselines.
            predicted = states[0]
            near_scores = torch.stack([self.separation(predicted[k:k+1],opp[k])[0]
                                       for k in range(1,min(7,len(predicted)))])
            if self.refined or near_scores.min() < -.006:
                batch = self.core._state_seq_batch
                clearance = torch.stack([self.separation(batch[:,k],opp[k])
                                         for k in range(1,min(7,batch.shape[1]))],dim=1).min(dim=1).values
                feasible = clearance >= -.006
                score = torch.where(feasible,self.core._last_costs,torch.full_like(self.core._last_costs,torch.inf))
                if torch.any(feasible):
                    pick = torch.argmin(score)
                    if not self.refined or score[pick] + .02 < self.core._compute_batch_costs(
                            states,actions[None],info)[0] or near_scores.min() < -.006:
                        actions = self.core._perturbed_action_seqs[pick].clone()
                        self.safety_replacements += 1
                else:
                    actions = actions.clone()
                    actions[0,0] = min(float(actions[0,0]),-3.5)
                    self.safety_replacements += 1
            self.command = actions[0].numpy().copy()
            self.prediction = actions.clone()
            self.t_next = t + DT
            self.calls += 1
        return self.command

    def next_update(self,t):
        return self.t_next if self.t_next>t+1e-8 else t+DT
