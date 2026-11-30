"""Shared nonlinear grip/drift planning and deterministic candidate selection."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from model import GRIP, rectangle_margin, road_margin
from race_rollout import (CAR_CORNERS, GOAL_STATION, NOMINAL_MU, WIDTH, frenet)
from spatial import PASS_GAP, PASS_HOLD, SpatialOptimizer, geometry_at, position_map

SEED_CASE = (Path(__file__).parent / "results_extended_settled"
             / "w1.50_mu0.75_gap0.65_racing_line.npz")


def pose_rows(bend, station, state):
    center = bend.center(station).T
    tangent = bend.center(station, 1).T
    yaw = np.arctan2(tangent[:, 1], tangent[:, 0])
    normal = np.column_stack([-np.sin(yaw), np.cos(yaw)])
    return np.column_stack((center + state[0, :, None] * normal, yaw + state[1], state[2:6].T))


def archive_seed(bend, mode):
    with np.load(SEED_CASE) as record:
        x = record[f"{mode}_ego"]
        t = record[f"{mode}_t"]
        u = record[f"{mode}_controls"][:-1]
    station, offset, yaw = bend.project(x[:, :2])
    keep = np.r_[True, np.diff(station) > 1e-5]
    head = np.arctan2(np.sin(x[:, 2] - yaw), np.cos(x[:, 2] - yaw))
    q = np.vstack([offset, head, x[:, 3:].T, t])
    return station[keep], q[:, keep], u.T[:, np.flatnonzero(keep)[:-1]]


def predicted_result(bend, plan, opponent, width):
    if plan is None:
        return dict(rank=(-1, -np.inf), pass_time=None, lead=None, clean=False)
    station, q, _ = plan
    t = np.r_[np.arange(0., q[6, -1], .025), q[6, -1]]
    at = np.interp(t, q[6], station)
    dense = np.asarray([np.interp(t, q[6], row) for row in q])
    ego = pose_rows(bend, at, dense)
    other = opponent.actual_at(t)
    other_s, _, _ = bend.project(other[:, :2])
    body = rectangle_margin(ego, other)
    road = road_margin(bend, ego, width)
    gap = at - other_s

    both = np.vstack([ego, other])
    c, s = np.cos(both[:, 2]), np.sin(both[:, 2])
    local_x = c[:, None] * CAR_CORNERS[:, 0] - s[:, None] * CAR_CORNERS[:, 1]
    local_y = s[:, None] * CAR_CORNERS[:, 0] + c[:, None] * CAR_CORNERS[:, 1]
    corners = (both[:, None, :2] + np.stack((local_x, local_y), axis=-1)).reshape(-1, 2)
    box_s, _, _ = bend.project(corners, initial=np.repeat(np.r_[at, other_s], 4))
    ego_s, rival_s = np.split(box_s.reshape(-1, 4), 2)
    clear = np.min(ego_s, axis=1) - np.max(rival_s, axis=1)
    first_bad = np.flatnonzero((body < -.006) | (road < -.006))
    stop = int(first_bad[0]) if len(first_bad) else len(t)
    available = np.flatnonzero((gap >= PASS_GAP) & (clear > 0) & (np.arange(len(t)) < stop))
    blocks = np.split(available, np.flatnonzero(np.diff(available) > 1) + 1)
    pass_times = [t[block[0]] + PASS_HOLD for block in blocks
                  if len(block) and t[block[-1]] - t[block[0]] >= PASS_HOLD]
    finish = pass_times[0] if pass_times else None
    clean = stop == len(t)
    lead = float(gap[max(0, stop-1)])
    if finish is not None:
        rank = (2, -float(finish), lead)
    elif clean:
        rank = (1, lead, -float(t[-1]))
    else:
        rank = (0, float(t[min(stop, len(t)-1)]), lead)
    return dict(rank=rank, pass_time=finish, lead=lead, clean=clean)


@dataclass
class Candidate:
    mode: str
    seed: str
    status: str
    plan: object
    forecast: dict


def candidates(bend, reference, opponent, first, initial, *, width=WIDTH, mu=NOMINAL_MU,
               goal=GOAL_STATION, surface=None, prior=None, seed_plans=None,
               fast=False):
    optimizer = SpatialOptimizer(bend, width, mu, first, goal+.10, rival=opponent,
                                 recovery_station=goal, friction_profile=surface)
    out = []

    def add(mode, seed, limit, force, ref, shift=0.):
        status, plan = optimizer.solve(initial, limit, force, optimizer.guess(initial, ref, shift))
        outcome = predicted_result(bend, plan, opponent, width)
        row = Candidate(mode, seed, status, plan, outcome)
        out.append(row)
        return row

    grip_limit = GRIP-.002
    if abs(initial[4]) < grip_limit:
        shifts = [("inside", -.46), ("outside", .46), ("racing", 0.)]
        if fast:
            shifts = shifts[::2]
        for title, shift in shifts:
            add("grip", title, grip_limit, -1., reference, shift)
        if seed_plans is not None:
            add("grip", "grip_reference", grip_limit, -1., seed_plans["grip"])
    valid_grip = [c for c in out if c.plan is not None]
    if valid_grip:
        add("drift", "grip_release", .43, -1., max(valid_grip, key=lambda c: c.forecast["rank"]).plan)
    for title, shift in [("inside", -.46), ("outside", .46)]:
        matched = next((c.plan for c in valid_grip if c.seed == title), reference)
        forced = add("drift", "entry_" + title, .43, np.deg2rad(10.5), matched, 0. if matched is not reference else shift)
        if forced.plan is not None:
            add("drift", "release_" + title, .43, -1., forced.plan)
    if seed_plans is not None:
        add("drift", "drift_reference", .43, -1., seed_plans["drift"])
    if prior is not None:
        add("drift", "previous_plan", .43, -1., prior)
    return out


class GripFollower:
    """Low-risk fall-back using the grip raceline and measured relative progress."""

    def __init__(self, bend, reference, rival, surface=None, mu=NOMINAL_MU, offset=0.):
        self.bend = bend
        self.reference = reference
        self.rival = rival
        self.surface = surface
        self.mu = mu
        self.offset = offset

    def __call__(self, t, state, station):
        _, local = frenet(self.bend, state, station)
        n, e, v, r, beta, steer = local[:6]
        s, raceline, _ = self.reference
        k = float(geometry_at(self.bend, station+.26)[0])
        k /= max(.45, 1-k*n)
        offset = np.clip(np.interp(station + .4, s, raceline[0]) + self.offset, -.46, .46)
        aim = np.arctan(.3302 * k) - .95*(e+.5*beta) - 1.05*(n-offset) + .06*(v*k-r)
        preview_s = station + np.linspace(0, 1.4, 7)
        curv = abs(geometry_at(self.bend, preview_s)[0])
        mu_values = np.full_like(curv, self.mu) if self.surface is None else self.surface(preview_s)
        corner_speed = np.min(np.sqrt(.47*mu_values*9.81/np.maximum(curv, .12)))
        speed = min(np.interp(station, s, raceline[2]), corner_speed)
        if self.rival is not None:
            position = self.rival.actual_at(t)
            rival_s, _ = frenet(self.bend, position)
            if rival_s > station - .23:
                speed = min(speed, position[3] + 1.45*(rival_s-station-.68))
        return np.array([np.clip(3.3*(speed-v)+.25, -4.5, 3.5), np.clip(10*(aim-steer), -1., 1.)])
