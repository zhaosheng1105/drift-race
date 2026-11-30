"""Common physical rollout and first-passage accounting for lkarting races."""

from dataclasses import dataclass
import math
import numpy as np

from model import (CAR_LENGTH, CAR_WIDTH, CarParams, get_dynamics_derivative,
                   rectangle_margin, road_margin, tire_forces)
from spatial import PASS_GAP, PASS_HOLD, REPLAY_STEP, position_map
from vehicle_model import longitudinal_dynamics

WIDTH = 1.50
NOMINAL_MU = .75
GOAL_STATION = 47.4
CAR_CORNERS = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * [CAR_LENGTH / 2, CAR_WIDTH / 2]
CONTROL_LOWER = np.array([-5., -1.])
CONTROL_UPPER = np.array([4., 1.])


@dataclass(frozen=True)
class FrictionPatch:
    start: float
    end: float
    low: float
    nominal: float = NOMINAL_MU
    transition: float = .22

    def __call__(self, station):
        s = np.asarray(station)
        leading = np.clip((s - self.start) / self.transition, 0., 1.)
        trailing = np.clip((self.end - s) / self.transition, 0., 1.)
        scale = np.minimum(leading, trailing)
        return self.nominal + (self.low - self.nominal) * scale**2 * (3 - 2 * scale)


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def frenet(bend, state, station_hint=None):
    s, n, yaw = bend.project(state[:2], initial=station_hint)
    return float(s), np.r_[n, wrap(state[2] - yaw), state[3:], 0.]


def car_corners(state):
    angle = state[2]
    c, s = np.cos(angle), np.sin(angle)
    return CAR_CORNERS @ np.array([[c, s], [-s, c]]) + state[:2]


def rk4(state, control, dt, params):
    def derivative(x):
        return np.r_[get_dynamics_derivative(x[:6], [control[0], np.clip(x[6], -.41, .41)], params),
                     control[1]]
    a = derivative(state)
    b = derivative(state + .5 * dt * a)
    c = derivative(state + .5 * dt * b)
    d = derivative(state + dt * c)
    next_state = state + dt / 6 * (a + 2 * b + 2 * c + d)
    next_state[6] = np.clip(next_state[6], -.41, .41)
    next_state[3] = max(0., next_state[3])
    return next_state


class Schedule:
    def __init__(self, time, control):
        self.time = np.asarray(time)
        self.control = np.asarray(control)
        self.total_time = self.time[-1]

    @classmethod
    def plan(cls, plan):
        _, states, controls = plan
        return cls(states[6], controls.T)

    def __call__(self, t, state, station):
        del state, station
        index = min(len(self.control) - 1, np.searchsorted(self.time, t + 1e-9, side="right") - 1)
        return self.control[max(0, index)]

    def next_update(self, t):
        index = np.searchsorted(self.time, t + 1e-8, side="right")
        return self.time[index] if index < len(self.time) else t + .05


def rollout(bend, initial, rival, driver, *, horizon=5.25, goal=GOAL_STATION,
            mu=NOMINAL_MU, surface=None, start_time=0., stop_on_pass=True,
            width=WIDTH, max_step=REPLAY_STEP, disturbance=None):
    """Integrate both cars' evaluated poses chronologically and stop on first full pass."""
    params = CarParams(friction_coeff=mu)
    state = np.asarray(initial, dtype=float).copy()
    t = float(start_time)
    end_time = min(t + horizon, rival.max_time)
    times, ego_log, rival_log, control_log = [], [], [], []
    station_log, clear_log, rear_log, friction_log = [], [], [], []
    road_log, body_log, accel_log, rel_heading_log = [], [], [], []
    held_from = None
    pass_t = None
    impulse_time = None
    first_station, first_other_station = None, None
    result = "timeout"

    while True:
        if disturbance is not None and impulse_time is None and t >= disturbance[0] - 1e-8:
            state[4] += disturbance[1]
            state[5] += disturbance[2]
            impulse_time = t
        other = rival.actual_at(t)
        station, _ = frenet(bend, state, first_station)
        other_station, _ = frenet(bend, other, first_other_station)
        first_station, first_other_station = station, other_station
        if surface is not None:
            params.friction_coeff = float(surface(station))
        control = np.clip(driver(t, state.copy(), station), CONTROL_LOWER, CONTROL_UPPER)
        body = float(rectangle_margin(state[None], other[None])[0])
        road = float(road_margin(bend, state[None], width)[0])
        ego_box = car_corners(state)
        other_box = car_corners(other)
        s_boxes, _, _ = bend.project(np.vstack([ego_box, other_box]),
                                     initial=np.repeat([station, other_station], 4))
        full_clearance = float(np.min(s_boxes[:4]) - np.max(s_boxes[4:]))
        grip_ok = road >= 0. and body >= 0. and np.all(np.isfinite(state))
        gap = station - other_station
        if grip_ok and gap >= PASS_GAP and full_clearance > 0.:
            if held_from is None:
                held_from = t
            if pass_t is None and t - held_from >= PASS_HOLD - 1e-9:
                pass_t = t
        else:
            held_from = None
        times.append(t)
        ego_log.append(state.copy())
        rival_log.append(other)
        control_log.append(control)
        station_log.append([station, other_station])
        clear_log.append(full_clearance)
        road_log.append(road)
        body_log.append(body)
        tire = tire_forces(state[:6], [control[0], state[6]], params)
        rear_log.append(tire["utilization_rear"])
        friction_log.append(params.friction_coeff)
        accel_log.append(longitudinal_dynamics(state[3], control[0], params)["realized_acceleration"])
        derivative = bend.center(station, 1)
        rel_heading_log.append(wrap(state[2] + state[5] - math.atan2(derivative[1], derivative[0])))

        if not grip_ok:
            result = "contact" if body < 0. else "road" if road < 0. else "nonfinite"
            break
        if stop_on_pass and pass_t is not None:
            result = "success"
            break
        if t >= end_time - 1e-8:
            break
        if station >= goal:
            result = "sector_end"
            break

        step_end = min(end_time, t + max_step)
        if hasattr(driver, "next_update"):
            step_end = min(step_end, driver.next_update(t))
        if disturbance is not None and impulse_time is None and disturbance[0] > t:
            step_end = min(step_end, disturbance[0])
        dt = step_end - t
        if dt < 1e-9:
            dt = min(max_step, end_time - t)
        state = rk4(state, control, dt, params)
        t += dt

    trace = dict(t=np.array(times), ego=np.array(ego_log), rival=np.array(rival_log),
                 controls=np.array(control_log), stations=np.array(station_log),
                 body_gap=np.array(body_log), road_margin=np.array(road_log),
                 clear_gap=np.array(clear_log), rear_utilization=np.array(rear_log),
                 mu=np.array(friction_log), acceleration=np.array(accel_log),
                 velocity_heading_error=np.array(rel_heading_log))
    return dict(status=result, success=result == "success", pass_time=pass_t,
                elapsed=float(t-start_time), exit_gap=float(trace["stations"][-1, 0] - trace["stations"][-1, 1]),
                minimum_body_margin=float(np.min(trace["body_gap"])),
                minimum_road_margin=float(np.min(trace["road_margin"])),
                impulse_time=impulse_time), trace


def initial_state(reference, bend, start, rival):
    stations, states, _ = reference
    row = np.asarray([np.interp(start, stations, entry) for entry in states])
    speed = float(rival.actual_at(0.)[3] / .9)
    row[3] *= speed / row[2]
    row[2] = speed
    row[4] = np.clip(row[4], -.116, .116)
    row[6] = 0
    return row[:6], position_map(bend, start, row)
