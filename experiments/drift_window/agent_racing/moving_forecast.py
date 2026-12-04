"""Common bounded moving-state action bank for the paired decision experiment."""
import math

import numpy as np
from numba import njit

from engine import (CarParams, HOLD, PASS_GAP, ego_control, execution_guard, fast_step,
                    grip_at, lookup, opponent, sat, wall_margin)
from closed_loop_dynamics import blend01, clip, tire

HANDOFF = .65
STEP = .025
HORIZON = 5.
GATE = 47.4
RIVAL_SCALE = .84
GRIP_LIMIT = math.radians(7.)
GATE_LIMIT = math.radians(7.25)
DRIFT_LIMIT = math.radians(8.)
CAR_HALF_LENGTH = .24
CAR_HALF_WIDTH = .12
P = CarParams()
MASS, G = P.mass, P.gravity
LF, LR, WB, HC = P.l_f, P.l_r, P.wheelbase, P.h_cg
REAR_STIFFNESS = P.cs_r
BRAKE, DRIVE, POWER = P.maximum_brake_force, P.maximum_drive_force, P.maximum_wheel_power
ROLL, DRAG = P.rolling_resistance_coefficient, P.aerodynamic_drag_coefficient

# Controller mode, lateral offset, speed scale and steering pulse rate (mode 7).
ENTRIES = np.array(
    [(m, off, scale, 0.) for m in (0., 1.) for off in (-.38, -.18, 0., .22, .42)
     for scale in (.82, .96, 1.055)]
    + [(2., off, scale, 0.) for off in (-.22, 0., .24) for scale in (.78, .96)]
    + [(7., off, scale, steer) for off in (-.24, .22) for scale in (.90, 1.035)
       for steer in (-1., -.65, .65, 1.)])
EXITS = np.array([
    (1., -.36, .79, 0.), (1., -.20, .91, 0.), (1., 0., .84, 0.),
    (1., 0., .98, 0.), (1., .20, .91, 0.), (1., .36, .80, 0.),
    (1., -.20, 1.035, 0.), (1., .20, 1.035, 0.),
    (2., 0., .84, 0.), (3., -.22, .88, 0.), (3., 0., .89, 0.), (3., .22, .88, 0.),
])
FIELDS = ("safe_gate", "stable_held_pass", "held_pass", "gate_lead_m", "min_margin_m",
          "joint_drift_seconds", "peak_abs_beta_deg", "nominal_score", "handoff_bin")


@njit(cache=True)
def is_guarded(opt):
    return opt[0] == 1. or opt[0] == 2. or opt[0] == 3.


@njit(cache=True)
def command(x, y, phase, maps, track, refs, opt):
    """Evaluate the frozen option against estimated mean/lower grip only."""
    mu = grip_at(maps[0], x[0], x[1])
    if opt[0] == 7.:
        drift = np.array([0., opt[1], opt[2], 0.])
        u = ego_control(x, y, phase, mu, track, refs, drift)
        if phase < .20:
            u[1] = opt[3]
        return u
    u = ego_control(x, y, phase, mu, track, refs, opt)
    if is_guarded(opt):
        u, _ = execution_guard(x, u, np.array([mu, grip_at(maps[1], x[0], x[1])]), track)
    return u


@njit(cache=True)
def rear_utilization(x, a, mu):
    """The shared bicycle-model rear combined utilization with longitudinal transfer."""
    v, r, beta = x[3:6]
    weight = MASS * G
    capacity = mu * weight
    fx = clip(a * MASS, -min(BRAKE, capacity), min(DRIVE, POWER/max(.5, v), capacity))
    acc = (fx - ROLL*weight*blend01(v/.20) - DRAG*v*v) / MASS
    zf = max(.05*weight, MASS*(G*LR-acc*HC)/WB)
    zr = max(.05*weight, MASS*(G*LF+acc*HC)/WB)
    fx_rear = fx*zr/(zf+zr)
    side_mu = math.sqrt(max(mu*mu-(fx/(zf+zr))**2, 0.))
    speed = max(v, .15)
    slip = math.atan2(speed*math.sin(beta)-LR*r, max(.15, speed*math.cos(beta)))
    fy = tire(slip, zr, side_mu, REAR_STIFFNESS)
    return math.hypot(fx_rear, fy) / max(1.e-6, mu*zr)


@njit(cache=True)
def handoff_bin(x, y):
    gap = x[0]-y[0]
    gap_bin = 0 if gap < -.60 else (1 if gap < .60 else 2)
    slip_bin = 0 if x[5] < -GRIP_LIMIT else (1 if x[5] <= GRIP_LIMIT else 2)
    rival_lane = int(y[1] >= -.22)
    return (gap_bin * 3 + slip_bin) * 2 + rival_lane


@njit(cache=True)
def station_extent(q, track):
    g = lookup(track, q[0])
    metric = g[1] * max(1.-g[0]*q[1], .23)
    return (CAR_HALF_LENGTH*abs(math.cos(q[2])) + CAR_HALF_WIDTH*abs(math.sin(q[2]))) / metric


@njit(cache=True)
def has_full_lead(x, y, track):
    gap = x[0]-y[0]
    return gap >= PASS_GAP and gap > station_extent(x, track) + station_extent(y, track)


@njit(cache=True)
def has_recovered(x, refs):
    ref = lookup(refs[1], x[0])
    heading = (x[2] + x[5] - ref[1] - ref[4] + math.pi) % (2. * math.pi) - math.pi
    return abs(x[5]) <= GRIP_LIMIT and abs(x[4]-ref[3]) <= .65 and abs(heading) <= .22


@njit(cache=True)
def bank(x, y, blocks, maps, track, refs, initial_hold):
    """Roll the same entry/exit pairs under mean/inside, mean/outside, lower/inside, lower/outside."""
    matrix = np.empty((len(ENTRIES), len(EXITS), 4, len(FIELDS)))
    for i in range(len(ENTRIES)):
        for j in range(len(EXITS)):
            for h in range(4):
                state, rival = x.copy(), y.copy()
                block = blocks[h % 2]
                style = -1 if h % 2 == 0 else 1
                grid = maps[h//2]
                margin = min(sat(state, rival, track), wall_margin(state, track), wall_margin(rival, track))
                held = initial_hold if has_full_lead(state, rival, track) and margin >= 0. else 0.
                sustained_recovery = 0.
                drift_run, drift_peak, drift_started = 0., 0., False
                peak = abs(state[5])
                observed_bin, elapsed = -1, 0.
                for k in range(round(HORIZON / STEP)):
                    elapsed = k * STEP
                    if margin < 0. or state[0] >= GATE:
                        break
                    post = elapsed >= HANDOFF - 1.e-9
                    if post and observed_bin < 0:
                        observed_bin = handoff_bin(state, rival)
                    opt = EXITS[j] if post else ENTRIES[i]
                    u = command(state, rival, elapsed-HANDOFF if post else elapsed, maps, track, refs, opt)
                    mu = grip_at(grid, state[0], state[1])
                    drift = (abs(state[5]) >= DRIFT_LIMIT and abs(state[4]) >= .45
                             and rear_utilization(state, u[0], mu) >= .82)
                    if drift:
                        drift_run = drift_run + STEP if drift_started else 0.
                    else:
                        drift_run = 0.
                    drift_started = drift
                    drift_peak = max(drift_peak, drift_run)
                    my = grip_at(grid, rival[0], rival[1])
                    v, block = opponent(rival, state, block, STEP, track, refs, my, 0, style, RIVAL_SCALE)
                    v, _ = execution_guard(rival, v, np.array([my]), track)
                    was_recovered = post and has_recovered(state, refs)
                    rival = fast_step(rival, v, STEP, my, track)
                    state = fast_step(state, u, STEP, mu, track)
                    margin = min(margin, sat(state, rival, track), wall_margin(state, track), wall_margin(rival, track))
                    held = held+STEP if has_full_lead(state, rival, track) and margin >= 0. else 0.
                    stable_step = post and has_recovered(state, refs) and margin >= 0.
                    if stable_step and was_recovered:
                        sustained_recovery += STEP
                    else:
                        sustained_recovery = 0.
                    elapsed += STEP
                    peak = max(peak, abs(state[5]))
                safe = state[0] >= GATE and margin >= 0.
                retained = safe and held >= HOLD - 1.e-9 and abs(state[5]) <= GATE_LIMIT
                stable = retained and sustained_recovery >= .15 - 1.e-9
                lead = state[0]-rival[0]
                progress = state[0]-x[0]
                speed_exit = state[3] * math.cos(state[2] + state[5])
                value = .61*progress + .42*speed_exit - .32*elapsed - .96*abs(state[5])
                value += 1.65*clip(lead, -3., 3.) + 4.*retained
                if margin < 0.:
                    value = -45. + 4.8*elapsed + 75.*margin
                else:
                    value -= 33.*max(.025-margin, 0.)
                matrix[i, j, h] = np.array([safe, stable, retained, lead, margin, drift_peak,
                                            math.degrees(peak), value, observed_bin])
    return matrix
