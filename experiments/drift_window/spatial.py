"""Single-bend grip-versus-drift overtaking using the LearningMPCtoDrift plant."""

import math
import os

import casadi as ca
import numpy as np

from model import (Bend, CAR_BUFFER, CAR_LENGTH, CAR_WIDTH, CarParams, GRIP,
                 ROAD_BUFFER, get_dynamics_derivative, rectangle_margin,
                 road_margin, tire_force)

START = 33.0
GATE = 44.5
REFERENCE_START = 31.8
REFERENCE_END = 48.75
GEOMETRY_STEP = 0.17
REPLAY_STEP = 0.005
SPEED_RATIO = 0.9
DRIFT_THRESHOLD = np.deg2rad(8)
PASS_GAP = 0.52
PASS_HOLD = 0.40


def make_spatial_model(mu):
    state = ca.MX.sym("state", 7)
    control = ca.MX.sym("control", 2)
    geometry = ca.MX.sym("geometry", 3 if mu is None else 2)
    if mu is None:
        mu = geometry[2]
    n, e, v, r, beta, delta, clock = (state[i] for i in range(7))
    k, metric = geometry[0], geometry[1]
    s_dot = v * ca.cos(e + beta) / (metric * ca.fmax(1 - k * n, .20))
    p = CarParams()
    v_safe = ca.fmax(v, .9)
    fz = p.mass * p.gravity
    fx = p.mass * control[0]
    a = (fx - p.rolling_resistance_coefficient * fz
         - p.aerodynamic_drag_coefficient * v_safe ** 2) / p.mass
    normal_front = p.mass * (p.gravity * p.l_r - a * p.h_cg) / p.wheelbase
    normal_rear = fz - normal_front
    # The NLP bounds the longitudinal force inside the envelope separately.
    lateral = ca.sqrt(ca.fmax(mu ** 2 - (fx / fz) ** 2, 1e-6))
    vx, vy = v_safe * ca.cos(beta), v_safe * ca.sin(beta)
    ff = tire_force(ca.atan2(vy + p.l_f * r, vx) - delta,
                    normal_front, normal_front * lateral, p.cs_f) * ca.cos(delta)
    fr = tire_force(ca.atan2(vy - p.l_r * r, vx),
                    normal_rear, normal_rear * lateral, p.cs_r)
    motion = ca.vertcat(a, (p.l_f * ff - p.l_r * fr) / p.I_z,
                        (ff + fr) / (p.mass * v_safe) - r)
    derivative = ca.vertcat(v * ca.sin(e + beta), r - k * metric * s_dot,
                           motion, control[1], 1.)
    return ca.Function("spatial_model", [state, control, geometry], [derivative / s_dot])


def geometry_at(bend, station):
    dx, dy = bend.center(station, 1)
    ddx, ddy = bend.center(station, 2)
    norm = np.hypot(dx, dy)
    return np.array([(dx * ddy - dy * ddx) / norm ** 3, norm])


def local_limits(opti, q, data, half_width, limit, road_buffer):
    n, e, _, _, beta, _, _ = (q[i] for i in range(7))
    curvature = float(data[0])
    # In the optimizer, approximate lateral coordinate of the corners.
    # Replay checks the footprint against the original centerline.
    local_x = (np.array([-1, -1, 1, 1]) * CAR_LENGTH / 2 * ca.cos(e)
               - np.array([-1, 1, -1, 1]) * CAR_WIDTH / 2 * ca.sin(e))
    local_n = (np.array([-1, -1, 1, 1]) * CAR_LENGTH / 2 * ca.sin(e)
               + np.array([-1, 1, -1, 1]) * CAR_WIDTH / 2 * ca.cos(e))
    lateral = n + local_n - .5 * curvature * local_x ** 2 / ca.fmax(1 - curvature * n, .25)
    opti.subject_to(opti.bounded(-half_width + road_buffer, lateral, half_width - road_buffer))
    opti.subject_to(1 - curvature * n >= .27)
    opti.subject_to(opti.bounded(-limit, beta, limit))


def car_pose(bend, state, station):
    center = bend.center(station)
    angle = float(np.arctan2(*bend.center(station, 1)[::-1]))
    normal = ca.DM([-np.sin(angle), np.cos(angle)])
    return ca.DM(center) + state[0] * normal, state[1] + angle


def footprint_clearance(ego_pose, opponent_pose):
    ego_xy, ego_yaw = ego_pose
    rival_xy, rival_yaw = opponent_pose[:2], opponent_pose[2]

    def axes(yaw):
        return ca.horzcat(ca.vertcat(ca.cos(yaw), ca.sin(yaw)),
                          ca.vertcat(-ca.sin(yaw), ca.cos(yaw)))

    def magnitude(value):
        return ca.sqrt(value ** 2 + 1e-7)

    ego_axes, rival_axes = axes(ego_yaw), axes(rival_yaw)
    combined = ca.horzcat(ego_axes, rival_axes)
    radius = ca.DM([CAR_LENGTH / 2, CAR_WIDTH / 2])
    margin = (magnitude(combined.T @ (ego_xy - rival_xy))
              - magnitude(combined.T @ ego_axes) @ radius
              - magnitude(combined.T @ rival_axes) @ radius)
    peak = ca.mmax(margin)
    smooth_peak = peak + ca.log(ca.sum1(ca.exp((margin - peak) * 70))) / 70
    return smooth_peak - math.log(4) / 70 - CAR_BUFFER


def position_map(bend, s, q):
    n, angle, v, r, beta, steer, _ = q
    tangent = bend.center(s, 1)
    heading = np.arctan2(tangent[1], tangent[0])
    xy = bend.center(s) + n * np.array([-np.sin(heading), np.cos(heading)])
    return np.array([*xy, heading + angle, v, r, beta, steer])


def replay(bend, plan, mu, max_step=REPLAY_STEP, friction_profile=None):
    """Independent Cartesian 5 ms replay using the source plant."""
    station, q, controls = plan
    time_nodes = q[6]
    p = CarParams(friction_coeff=mu)
    state = position_map(bend, station[0], q[:, 0])
    rows = [state.copy()]
    timestamps = [0.]
    applied = []

    def derivative(x, u):
        return np.r_[get_dynamics_derivative(x[:6], [u[0], x[6]], p), u[1]]

    for i, u in enumerate(controls.T):
        interval = time_nodes[i + 1] - time_nodes[i]
        samples = max(1, math.ceil(interval / max_step))
        dt = interval / samples
        for j in range(samples):
            if friction_profile is not None:
                current_s, _, _ = bend.project(state[:2], raw=False)
                p.friction_coeff = float(friction_profile(current_s))
            k1 = derivative(state, u)
            k2 = derivative(state + k1 * dt / 2, u)
            k3 = derivative(state + k2 * dt / 2, u)
            k4 = derivative(state + k3 * dt, u)
            state = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            timestamps.append(time_nodes[i] + (j + 1) * dt)
            rows.append(state.copy())
            applied.append(u.copy())
    rows, time = np.asarray(rows), np.asarray(timestamps)
    station, offset, yaw = bend.project(rows[:, :2], raw=True)
    return dict(t=time, x=rows, s=station, n=offset, yaw_ref=yaw, u=np.asarray(applied))


class MovingRival:
    def __init__(self, trace, gap, label, *, start=START, elapsed=0.):
        self.label = label
        self.trace = trace
        if np.min(np.diff(trace["s"])) < -1e-5:
            raise ValueError("Rival track progress was not monotonic")
        self.start_time = float(np.interp(start + gap, trace["s"], trace["t"])) + elapsed
        self.max_time = float(trace["t"][-1] - self.start_time)
        # Use a 25 ms pose grid for smooth collision predictions. Replay uses
        # the original trajectory with sub-5 ms resolution.
        times = np.linspace(0, self.max_time, math.ceil(self.max_time / .025) + 1)
        poses = self.actual_at(times)
        self.interpolants = [ca.interpolant(f"r{i}", "bspline", [times], poses[:, i])
                             for i in range(3)]

    def __call__(self, time):
        # Keep optimization iterates inside the data domain, including
        # during restoration after an infeasible initial guess.
        time = ca.fmin(ca.fmax(time, 0.), self.max_time)
        return ca.vertcat(*(field(time) for field in self.interpolants))

    def actual_at(self, time):
        return np.stack([np.interp(time + self.start_time, self.trace["t"], column)
                         for column in self.trace["x"].T], axis=-1)

    def progress_at(self, time):
        return np.interp(time + self.start_time, self.trace["t"], self.trace["s"])


class SpatialOptimizer:
    def __init__(self, bend, width, mu, first, last, rival=None, profile=None,
                 target=None, extra_road_margin=0., recovery_station=None, friction_profile=None,
                 profile_tolerance=.008):
        self.first, self.last = first, last
        interval_count = math.ceil((last - first) / GEOMETRY_STEP)
        station = self.station = np.linspace(first, last, interval_count + 1)
        mids = (station[1:] + station[:-1]) / 2
        n_count = len(station)
        dt = station[1] - station[0]
        node_geometry = geometry_at(bend, station)
        mid_geometry = geometry_at(bend, mids)
        dynamics = make_spatial_model(mu if friction_profile is None else None)
        if friction_profile is not None:
            node_geometry = np.vstack([node_geometry, friction_profile(station)])
            mid_geometry = np.vstack([mid_geometry, friction_profile(mids)])
        p = self.opti = ca.Opti()
        q = self.q = p.variable(7, n_count)
        u = self.u = p.variable(2, n_count - 1)
        q_initial = self.q_initial = p.parameter(6)
        limit = self.beta = p.parameter()
        minimum = self.minimum = p.parameter()
        p.subject_to(q[:6, 0] == q_initial)
        p.subject_to(q[6, 0] == 0)
        p.subject_to(p.bounded(-.72, q[1, :], .72))
        p.subject_to(p.bounded(1.1, q[2, :], 6.0))
        p.subject_to(p.bounded(-6., q[3, :], 6.))
        p.subject_to(p.bounded(-.41, q[5, :], .41))
        friction = mu
        if friction_profile is not None:
            friction = np.minimum.reduce([node_geometry[2, :-1],
                                          mid_geometry[2], node_geometry[2, 1:]])
            friction = friction[None, :]
        drive_bound = np.minimum(4., .93 * friction * 9.81)
        brake_bound = np.minimum(5., .93 * friction * 9.81)
        p.subject_to(p.bounded(-brake_bound, u[0, :], drive_bound))
        p.subject_to(u[0, :] * q[2, :-1] <= .985 * 24 / 3.17)
        p.subject_to(u[0, :] * q[2, 1:] <= .985 * 24 / 3.17)
        p.subject_to(p.bounded(-1., u[1, :], 1.))
        p.subject_to(p.bounded(-.21, q[1, -1] + q[4, -1], .21))
        p.subject_to(p.bounded(-GRIP + .003, q[4, -1], GRIP - .003))
        if profile is not None:
            p.subject_to(p.bounded(profile[1:][None, :] - profile_tolerance, q[2, 1:],
                                    profile[1:][None, :] + profile_tolerance))
        if rival is not None:
            p.subject_to(q[6, -1] <= rival.max_time - .015)
        for i, s in enumerate(station):
            margin = ROAD_BUFFER + extra_road_margin * min((s - first) / .65, 1.)
            local_limits(p, q[:, i], node_geometry[:, i], width / 2, limit, margin)
            if rival is not None and i != 0:
                p.subject_to(footprint_clearance(car_pose(bend, q[:, i], s), rival(q[6, i])) >= 0)
            if 35.75 <= s <= 37.1:
                p.subject_to(q[4, i] >= minimum)
            if recovery_station is not None and recovery_station - .23 <= s < last:
                p.subject_to(p.bounded(-GRIP + .005, q[4, i], GRIP - .005))
                p.subject_to(p.bounded(-.22, q[1, i] + q[4, i], .22))
        for i, s in enumerate(mids):
            control = u[:, i]
            g0, gm, g1 = node_geometry[:, i], mid_geometry[:, i], node_geometry[:, i + 1]
            k1 = dynamics(q[:, i], control, g0)
            mid = q[:, i] + dt * k1 / 2
            k2 = dynamics(mid, control, gm)
            k3 = dynamics(q[:, i] + dt * k2 / 2, control, gm)
            k4 = dynamics(q[:, i] + dt * k3, control, g1)
            p.subject_to(q[:, i + 1] == q[:, i] + dt * (k1 + 2*k2 + 2*k3 + k4) / 6)
            if rival is not None:
                # An additional spacing constraint between transcription nodes.
                p.subject_to(footprint_clearance(car_pose(bend, mid, s), rival(mid[6])) >= 0)
        penalty = .00035 * ca.sumsqr(u[1, :]) + .000025 * ca.sumsqr(u[0, :])
        if target is None:
            p.minimize(q[6, -1] + penalty)
        else:
            p.minimize((ca.sumsqr(q[0, :] - target[None, :])
                        + 5 * ca.sumsqr(q[2, :] - profile[None, :])) / n_count + .25 * penalty)
        p.solver("ipopt", {"print_time": False, "expand": True}, {
                 "print_level": int(os.getenv("DRIFT_IPOPT_PRINT", 0)), "sb": "yes",
                 "tol": 1e-6, "acceptable_tol": 3e-4, "acceptable_iter": 5,
                 "max_iter": 400, "max_cpu_time": 30., "mu_strategy": "monotone",
                 "mu_init": .015, "bound_relax_factor": 1e-7})

    def feasible_guess(self, bend, initial, mu, offset=0.):
        q = np.empty((7, len(self.station)))
        q[:, 0] = np.r_[initial, 0.]
        controls = np.empty((2, len(self.station) - 1))
        d = make_spatial_model(mu)
        for i, (s, following) in enumerate(zip(self.station[:-1], self.station[1:])):
            z = q[:, i]
            k_preview = geometry_at(bend, s + .22)[0] / max(1. - geometry_at(
                bend, s + .22)[0] * z[0], .5)
            target = (np.arctan(.3302 * k_preview) - .95 * (z[1] + .5 * z[4])
                      - .8 * (z[0] - offset) + .05 * (z[2] * k_preview - z[3]))
            curv = np.max(abs(geometry_at(bend, np.array([s, s + .55, s + .90]))[0]))
            target_v = min(2.25, np.sqrt(.32 * mu * 9.81 / max(curv, .15)))
            u = controls[:, i] = [np.clip(3.4 * (target_v - z[2]) + .22, -3., 2.),
                                   np.clip(9 * (target - z[5]), -1., 1.)]
            dt = following - s
            g1, gm, g2 = (geometry_at(bend, x) for x in (s, (s + following) / 2, following))
            a = np.asarray(d(z, u, g1)).ravel()
            b = np.asarray(d(z + dt * a / 2, u, gm)).ravel()
            c = np.asarray(d(z + dt * b / 2, u, gm)).ravel()
            e = np.asarray(d(z + dt * c, u, g2)).ravel()
            q[:, i + 1] = z + dt * (a + 2 * b + 2 * c + e) / 6
        return q, controls

    def guess(self, initial, reference=None, shift=0.):
        if reference is None:
            q = np.repeat(np.r_[initial, 0.][:, None], len(self.station), axis=1)
            q[6] = (self.station - self.first) / initial[2]
            controls = np.zeros((2, len(self.station) - 1))
        else:
            s, qs, us = reference
            q = np.asarray([np.interp(self.station, s, row) for row in qs])
            q[6] -= q[6, 0]
            mids = (self.station[:-1] + self.station[1:]) / 2
            controls = np.asarray([np.interp(mids, (s[:-1] + s[1:]) / 2, row) for row in us])
        phase = (self.station - self.first) / (self.last - self.first)
        q[0] += shift * np.sin(np.pi * phase) ** 1.25
        q[:6, 0] = initial
        return q, controls

    def solve(self, initial, limit, minimum, guess):
        self.opti.set_value(self.q_initial, initial)
        self.opti.set_value(self.beta, limit)
        self.opti.set_value(self.minimum, minimum)
        self.opti.set_initial(self.q, guess[0])
        self.opti.set_initial(self.u, guess[1])
        try:
            result = self.opti.solve()
        except RuntimeError:
            stats = self.opti.stats()
            if os.getenv("DRIFT_TRACE_ATTEMPTS"):
                res = stats.get("iterations", {})
                print("solver", self.first, self.last, stats.get("return_status"),
                      stats.get("iter_count"),
                      [res.get(f, [None])[-1] for f in ("inf_pr", "inf_du")], flush=True)
            if os.getenv("DRIFT_TRACE_CONSTRAINTS"):
                self.opti.debug.show_infeasibilities(2e-4)
            return stats.get("return_status", "failed"), None
        return result.stats()["return_status"], (
            self.station, result.value(self.q), result.value(self.u))


def initial_reference_state():
    return np.array([.06, -.11, 2.30, 0., 0., -.045])


def fastest_reference(bend, width, mu):
    opt = SpatialOptimizer(bend, width, mu, REFERENCE_START, REFERENCE_END)
    initial = initial_reference_state()
    attempts = []
    for shift in (.0, -.15, .15):
        guess = opt.feasible_guess(bend, initial, mu, shift)
        status, plan = opt.solve(initial, GRIP - .0025, -1., guess)
        attempts.append((status, plan))
        if os.getenv("DRIFT_TRACE_ATTEMPTS"):
            print("solo", width, mu, shift, status, None if plan is None else plan[1][6,-1], flush=True)
    plans = [p for _, p in attempts if p is not None]
    if not plans:
        raise ValueError(f"Grip reference search failed {width=} {mu=} {attempts=}")
    return min(plans, key=lambda row: row[1][6, -1]), [status for status, _ in attempts]


def slowed_reference(bend, width, mu, reference, gap, lane_shift=0., extra_margin=0.,
                     *, ego_start=START, initial_inset=.975, friction_profile=None,
                     speed_adjustment=None, profile_tolerance=.008):
    # All policy variants start from the same point on the nominal rival
    # line. Their nodal speeds share the fixed 0.9x reference profile.
    start = ego_start + gap
    end = REFERENCE_END
    count = math.ceil((end - start) / GEOMETRY_STEP)
    station = np.linspace(start, end, count + 1)
    s, q, _ = reference
    speeds = SPEED_RATIO * np.interp(station, s, q[2])
    if speed_adjustment is not None:
        speeds *= speed_adjustment(station)
    base = np.interp(station, s, q[0])
    phase = np.clip((station - start) / (42.5 - start), 0, 1)
    desired = base + lane_shift * np.sin(np.pi * phase) ** 1.6

    row = np.asarray([np.interp(start, s, value) for value in q])[:6]
    row[2] = speeds[0]
    row[3] *= SPEED_RATIO
    row[4] *= SPEED_RATIO ** 2
    row[5] *= SPEED_RATIO
    # A small initial inset keeps the interpolated racing-line footprint
    # within the slower car's separately discretized road constraints.
    row[0] *= initial_inset
    opt = SpatialOptimizer(bend, width, mu, start, end, profile=speeds, target=desired,
                           extra_road_margin=extra_margin, friction_profile=friction_profile,
                           profile_tolerance=profile_tolerance)
    guess = opt.guess(row, reference, shift=lane_shift)
    guess[0][2] = speeds
    guess[0][6] /= SPEED_RATIO
    status, plan = opt.solve(row, GRIP - .005, -1., guess)
    if plan is None:
        return status, plan
    return status, replay(bend, plan, mu, friction_profile=friction_profile)


if __name__ == "__main__":
    import sys
    import time
    bend = Bend()
    width, mu = [float(v) for v in sys.argv[1:]] or [1.8, .6]
    now = time.monotonic()
    ref, status = fastest_reference(bend, width, mu)
    print("reference", time.monotonic()-now, status, ref[1][6,-1], flush=True)
    for shift in (0., -.28, .28):
        status, opponent = slowed_reference(bend, width, mu, ref, .85, shift)
        print("rival", shift, time.monotonic()-now, status,
              None if opponent is None else (opponent["t"][-1], opponent["s"][-1],
                  np.rad2deg(max(abs(opponent["x"][:,5]))),
                  np.min(road_margin(bend, opponent["x"], width))), flush=True)
