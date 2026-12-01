"""Geometry-based corridor controls for the second defense experiment."""

import math

import numpy as np
from numba import njit

from closed_loop_dynamics import G, WB, blend01, clip, ego_control, lookup, track_control


@njit(cache=True)
def corridor_control(x, target, limit, acceleration, track, mu):
    s, n, e, v, r, beta, delta = x
    look = clip(.57 + .21 * v, .73, 1.43)
    current = lookup(track, s)
    ahead = lookup(track, s + look)
    x0 = current[2] - n * math.sin(current[4])
    y0 = current[3] + n * math.cos(current[4])
    x1 = ahead[2] - target * math.sin(ahead[4])
    y1 = ahead[3] + target * math.cos(ahead[4])
    dx, dy = x1 - x0, y1 - y0
    alpha = math.atan2(dy, dx) - current[4] - e - beta
    k = clip(2. * math.sin(alpha) / max(math.sqrt(dx * dx + dy * dy), .35), -1.30, 1.30)
    steer = clip(math.atan(WB * k) - .074 * (r - v * k), -.41, .41)
    limit = min(limit, max(.9, 4.5 - 34. * max(abs(beta) - .063, 0.)))
    for distance in (0., .35, .70, 1.05, 1.40, 1.76):
        curvature = lookup(track, s + distance)[0]
        lane = n + blend01(distance / 1.15) * (target - n)
        curvature = abs(curvature) / max(.51, 1. - curvature * lane)
        if distance < .40:
            curvature = max(curvature, .86 * abs(k))
        turn_speed = math.sqrt(.46 * mu * G / max(.12, curvature))
        limit = min(limit, math.sqrt(turn_speed * turn_speed + 2. * 1.33 * distance))
    longitudinal = clip(3.1 * (limit - v) + .31, -4.3, acceleration)
    return np.array([longitudinal, clip(10.7 * (steer - delta), -1., 1.)])


@njit(cache=True)
def wall_risk(x):
    _, n, e, v, r, beta, _ = x
    future_n = n + .24 * v * math.sin(e + beta)
    span = .12 * abs(math.cos(e + .08 * r)) + .24 * abs(math.sin(e + .08 * r))
    return blend01((max(abs(n), abs(future_n)) + span - .65) / .085)


@njit(cache=True)
def defense_ego_control(x, y, phase, mu, track, refs, option):
    mode, offset, scale, hold = option
    if mode >= 5.:
        # Absolute corridor offsets offer an independently stabilizing action.
        target = offset
        side = x[1] - y[1]
        if abs(x[0] - y[0]) < .68 and abs(side) > .17:
            direction = math.copysign(1., side)
            adjustment = clip(y[1] + direction * .34, -.46, .46)
            target = direction * max(direction * target, direction * adjustment)
        return corridor_control(x, target, 4.85 * scale, 2.7, track, mu)

    nominal = ego_control(x, y, phase, mu, track, refs, option)
    risk = wall_risk(x)
    if risk > 0.:
        slow = corridor_control(x, clip(x[1], -.26, .26), 2.3, 1.7, track, mu)
        return (1. - risk) * nominal + risk * slow
    return nominal


@njit(cache=True)
def challenger_v2(y, x, block, dt, track, refs, mu, style, scale):
    """A corridor-based pursuit action with an outside-to-inside cutback."""
    s, n, e, v, r, beta, delta = y
    gap = x[0] - s
    cutback = block > 1.5 and style < 0
    commitment = block - 3. if cutback else block
    side, weight = 0., 0.
    rival_lateral = x[1]
    approach = math.sin(x[2] + x[5])
    outside_room = .46 - x[1]
    if abs(style) == 1:
        rival_lateral = clip(x[1] + .18 * x[3] * approach, -.54, .54)
        side = 1.
        if abs(gap) < .66 and abs(n - x[1]) > .20:
            side = math.copysign(1., n - x[1])
        elif style < 0:
            outside_established = n > -.04 and commitment > .25
            outside_covered = rival_lateral > -.10
            cuts_from_behind = .70 < gap < 1.55
            cutback = cutback or (outside_established and outside_covered and cuts_from_behind)
            if cutback:
                side = -1.
        weight = blend01((1.85 - gap) / 1.06) * blend01((gap + .94) / .40)
        if side > 0.:
            weight *= .50 + .50 * blend01((outside_room - .27) / .20)

    commitment += min(dt / .37, 1.) * (side * weight - commitment)
    preferred_side = 1. if commitment >= 0. else -1.
    lane = clip(rival_lateral + preferred_side * .39, -.46, .46)
    lane = preferred_side * max(.10, preferred_side * lane)
    reference = lookup(refs[1], s)
    base_lane = clip(reference[0] + .033, -.51, .43)
    target = (1. - abs(commitment)) * base_lane + abs(commitment) * lane
    if abs(style) == 1 and abs(gap) < .66 and abs(n - x[1]) > .20:
        target = side * max(side * target, side * clip(x[1] + side * .34, -.46, .46))

    speed_limit = 6.
    if abs(style) == 1 and gap > .02:
        x_speed = x[3] * math.cos(x[2] + x[5])
        progress_delta = v * math.cos(e + beta) - x_speed
        close = gap < .74 + .42 * max(progress_delta, 0.)
        if close and abs(n - x[1]) < .33:
            speed_limit = max(.75, x_speed + 3.1 * (gap - .68))

    normal = track_control(y, reference, lookup(track, s), base_lane - reference[0], scale, speed_limit)
    # A recovering car keeps corridor feedback until it actually returns to the line.
    error = max(abs(target - base_lane), .78 * abs(n - base_lane))
    risk = max(blend01((error - .045) / .25), wall_risk(y))
    slip_risk = blend01((abs(beta) - .087) / .024)
    grip = corridor_control(y, target, min(speed_limit, 5.1 * scale), 2.6, track, mu)
    mix = max(risk, slip_risk)
    control = (1. - mix) * normal + mix * grip
    return control, commitment + (3. if cutback else 0.)
