"""Instrument the archived forecasts and constrain the ego side-slip envelope."""

import math

import numpy as np
from numba import njit

from closed_loop_dynamics import (
    GATE, RIVAL_EXIT, clip, defensive_step, ego_control, fast_step,
    forecast_mu, rival_control, sat, wall_margin,
)

BETA_LIMIT = math.radians(7.0)
GUARD_TARGET = math.radians(6.5)
GUARD_DT = 0.02
GUARD_STEPS = 6


@njit(cache=False)
def evaluate_envelope(state, rival, block, track, refs, options, support,
                      gain, tau, rival_scale):
    """Use the original full-arm scores and track the peak beta and work."""
    dt = .03125
    scores = np.empty(len(options))
    outputs = np.empty((len(options), 7))
    peaks = np.empty(len(options))
    steps = 0
    for i, option in enumerate(options):
        worst = 1e9
        peak = abs(state[5])
        for j, mu in enumerate(support):
            x, y = state.copy(), rival.copy()
            release = block
            min_body, min_road, min_rival_road = 10., 10., 10.
            holding, v_rel, when = 0., 0., 0.
            for tick in range(int(4.6 / dt)):
                when = tick * dt
                u = ego_control(x, y, when, mu, track, refs, option)
                release = defensive_step(x, y, release, dt, gain, tau)
                mu_r = forecast_mu(mu, y[0], state[0])
                a = rival_control(y, release, track, refs[2], rival_scale, mu_r)
                x = fast_step(x, u, dt, forecast_mu(mu, x[0], state[0]), track)
                steps += 1
                if y[0] < RIVAL_EXIT:
                    y = fast_step(y, a, dt, mu_r, track)
                peak = max(peak, abs(x[5]))
                gap = x[0] - y[0]
                holding = holding + dt if gap >= .52 else 0.
                body, road = sat(x, y, track), wall_margin(x, track)
                min_body = min(min_body, body)
                min_road = min(min_road, road)
                min_rival_road = min(min_rival_road, wall_margin(y, track))
                v_rel = x[3] - y[3]
                if body < -.022 or road < -.038 or x[0] >= GATE:
                    break
            clean = min_body >= -.006 and min_road >= -.014 and min_rival_road >= -.025
            lead_at_gate = x[0] >= GATE and holding >= .4 and abs(x[5]) <= .14
            score = (7.5 * int(lead_at_gate) + .65 * clip(x[0] - y[0], -3., 3.)
                     + .32 * (x[0] - state[0]) + .16 * clip(v_rel, -1.5, 1.5)
                     - 1.10 * abs(x[5]) - .12 * when)
            if not clean:
                score = -40. + 4. * when + min(min_body, min_road, min_rival_road) * 85.
            else:
                score -= 48. * max(.014 - min_body, 0.) + 36. * max(.013 - min_road, 0.)
            worst = min(worst, score)
            if j == 0:
                outputs[i, :] = np.array([x[0], x[0] - y[0], min_body, min_road, holding, when, score])
        scores[i] = worst
        peaks[i] = peak
    return scores, outputs, peaks, steps


def choose_option(scores, peaks, previous, restricted):
    feasible = peaks <= BETA_LIMIT
    allowed = np.ones(len(scores), dtype=bool)
    if restricted:
        allowed = feasible if feasible.any() else peaks <= peaks.min() + 1e-9
    ranked = np.where(allowed, scores, -np.inf)
    choice = int(np.argmax(ranked))
    if previous is not None and ranked[previous] >= ranked[choice] - .18:
        choice = previous
    return choice, int(feasible.sum())


@njit(cache=False)
def control_peak(state, control, support, track):
    peak = 0.
    for mu in support:
        x = state
        for _ in range(GUARD_STEPS):
            x = fast_step(x, control, GUARD_DT, mu, track)
            peak = max(peak, abs(x[5]))
    return peak


@njit(cache=False)
def execution_guard(state, requested, support, track):
    """Select a bounded input using observed state and the estimated friction."""
    best = requested.copy()
    nominal_peak = control_peak(state, requested, support, track)
    trials = 1
    if nominal_peak <= GUARD_TARGET:
        return best, trials

    best_constraint = nominal_peak - GUARD_TARGET
    best_distance = 0.
    accel, steer = requested
    for candidate_accel in (accel, min(accel, 0.), min(accel, -2.5), -5.):
        for candidate_steer in (steer, 0., -.5, .5, -1., 1.):
            if candidate_accel == accel and candidate_steer == steer:
                continue
            candidate = np.array([candidate_accel, candidate_steer])
            peak = control_peak(state, candidate, support, track)
            trials += 1
            constraint = max(peak - GUARD_TARGET, 0.)
            distance = ((candidate_accel - accel) / 9.) ** 2 + ((candidate_steer - steer) / 2.) ** 2
            if (constraint, distance) < (best_constraint, best_distance):
                best, best_constraint, best_distance = candidate, constraint, distance
    return best, trials
