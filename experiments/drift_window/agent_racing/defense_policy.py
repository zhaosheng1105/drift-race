"""Causal grip challenger with outside attack and cutback policies."""

import math

import numpy as np
from numba import njit

from closed_loop_dynamics import G, WB, blend01, clip, lookup, track_control

ROOM = .33
LANE_EDGE = .44


@njit(cache=False)
def challenger(q_rival, q_ego, block, dt, track, refs, mu, style, rival_scale):
    """Return bounded controls and the passing-lane state.

    The main right-hand sequence has positive outside and negative inside
    offsets. The memory stores a filtered signed lane command and a cutback latch.
    Style 2 is the free-running policy. Style 0 follows a fixed line.
    """
    s, n, e, v, r, beta, delta = q_rival
    geometry = lookup(track, s)
    reference = lookup(refs[1], s)
    nominal = clip(reference[0], -.57, .57)
    cutback = block > 1.5 and style < 0
    lane_state = block - 3. if cutback else block
    side, engagement = 0., 0.
    ego_lateral = q_ego[1]
    gap = q_ego[0] - s
    ego_heading = q_ego[2] + q_ego[5]
    speed_ego = q_ego[3] * math.cos(ego_heading)
    closing = v * math.cos(e + beta) - speed_ego
    if abs(style) == 1:
        ego_lateral = clip(q_ego[1] + .26 * q_ego[3] * math.sin(ego_heading),
                           -LANE_EDGE, LANE_EDGE)
        side = 1.
        if abs(gap) < .67 and abs(n - q_ego[1]) > .18:
            side = math.copysign(1., n - q_ego[1])
        elif style < 0:
            # Show the outside first. Switch behind the leader once it
            # covers the outside and leaves sufficient inside space.
            switching_room = .70 < gap < 1.45 and ego_lateral > -.12
            outside_established = n > -.05 and lane_state > .24
            cutback = cutback or (switching_room and outside_established)
            if cutback:
                side = -1.
        engagement = blend01((1.70 - gap) / .92) * blend01((gap + .95) / .35)

    commanded = side * engagement
    lane_state += min(dt / .24, 1.) * (commanded - lane_state)
    lat_side = 1. if lane_state >= 0. else -1.
    lane = clip(ego_lateral + lat_side * (ROOM + .06), -LANE_EDGE, LANE_EDGE)
    lane = lat_side * max(lat_side * lane, .24)
    target = nominal + abs(lane_state) * (lane - nominal)
    if abs(style) == 1 and abs(gap) < .62 and side != 0.:
        # At wheel overlap the observed side fixes the lane. Never steer
        # behind the car until its rear is clear.
        target = side * max(side * target, side * clip(q_ego[1] + side * ROOM,
                                                       -LANE_EDGE, LANE_EDGE))
    speed = max(.85, 5.35 - 31. * max(abs(beta) - .075, 0.))
    line_error = max(abs(target - nominal), .85 * abs(n - nominal))
    departure = blend01((line_error - .05) / .32)
    lateral_exit = n + .25 * v * math.sin(e + beta)
    if abs(style) == 1:
        speed = min(speed, 5.3 - 3.65 * blend01((abs(lateral_exit) - .43) / .24))
    if abs(style) == 1 and departure > .01:
        lane_speed = 4.35 - 2.05 * blend01(abs(n - target) / .62)
        for ahead in (0., .24, .50, .80, 1.14):
            future_k = lookup(track, s + ahead)[0]
            future_n = n + blend01(ahead / 1.2) * (target - n)
            lateral_need = abs(future_k) / max(.48, 1. - future_k * future_n)
            corner_cap = math.sqrt(.42 * mu * G / max(.13, lateral_need))
            lane_speed = min(lane_speed, math.sqrt(corner_cap**2 + 2. * 1.5 * ahead))
        speed = (1. - departure) * speed + departure * min(lane_speed, speed)

    if abs(style) == 1 and gap > .02:
        # Pace the leader if reaching its rear before an adjacent lane opens.
        approaching = gap < .71 + .43 * max(closing, 0.)
        gap_ok = abs(n - q_ego[1]) >= ROOM
        if approaching and not gap_ok:
            speed = min(speed, max(.55, speed_ego + 3.4 * (gap - .67)))

    control = track_control(q_rival, reference, geometry, target - reference[0],
                            rival_scale, speed)
    if abs(style) == 1 and departure > .01:
        k = lookup(track, s + .28)[0]
        curvature = k / max(.52, 1. - k * n)
        target_heading = clip(1.16 * (target - n), -.30, .30)
        aim = clip(math.atan(WB * curvature) - 1.04 * (e + beta - target_heading)
                   - .062 * (r - v * curvature), -.41, .41)
        control[1] = (1. - departure) * control[1] + departure * clip(10. * (aim - delta), -1., 1.)
        control[0] = min(control[0], clip(3.65 * (speed - v) + .23, -5., 4.))
    return control, lane_state + (3. if cutback else 0.)
