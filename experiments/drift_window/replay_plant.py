"""Portable Cartesian bicycle plant for the released lkarting sector.

The geometry and physical constants are numeric experiment inputs. This module
implements the published force balance and uses the original simulator only
when a caller explicitly configures it through model.py.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import PPoly

HERE = Path(__file__).resolve().parent
PARAMS = json.loads((HERE / "vehicle_parameters.json").read_text())


class CarParams:
    def __init__(self, friction_coeff=.8):
        self.__dict__.update(PARAMS)
        self.friction_coeff = friction_coeff


class SectorTrack:
    def __init__(self):
        with np.load(HERE / "sector_geometry.npz") as data:
            self.x_spline = PPoly(data["x"], data["knots"])
            self.y_spline = PPoly(data["y"], data["knots"])


def smooth(z):
    z = min(max(z, 0.), 1.)
    return z*z*(3.-2.*z)


def lateral(alpha, load, lateral_capacity, stiffness):
    if lateral_capacity < 1e-6:
        return 0.
    angle = min(max(alpha, -1.35), 1.35)
    h = min(max(load*stiffness*math.tan(angle)/(3*lateral_capacity), -1.), 1.)
    return -lateral_capacity * (3*h-3*abs(h)*h+h**3)


def longitudinal_dynamics(v, a, p):
    weight = p.mass*p.gravity
    fx = min(max(a*p.mass, -min(p.maximum_brake_force, p.friction_coeff*weight)),
             p.maximum_drive_force, p.maximum_wheel_power/max(.5,v), p.friction_coeff*weight)
    drag = p.rolling_resistance_coefficient*weight*smooth(v/.2) + p.aerodynamic_drag_coefficient*v*v
    acceleration = (fx-drag)/p.mass
    return {"force": fx, "realized_acceleration": acceleration}


def axle_response(state, command, p):
    v, r, beta = state[3:6]
    a, delta = command
    weight = p.mass*p.gravity
    longitudinal = longitudinal_dynamics(v, a, p)
    fx, acceleration = longitudinal["force"], longitudinal["realized_acceleration"]
    transfer = acceleration*p.h_cg
    zf = max(.05*weight, p.mass*(p.gravity*p.l_r-transfer)/p.wheelbase)
    zr = max(.05*weight, p.mass*(p.gravity*p.l_f+transfer)/p.wheelbase)
    fx_front, fx_rear = fx*zf/(zf+zr), fx*zr/(zf+zr)
    v_safe = max(v, .15)
    vx = max(v_safe*math.cos(beta), .15)
    vy = v_safe*math.sin(beta)
    def capacity(load, longitudinal):
        return math.sqrt(max(0., (p.friction_coeff*load)**2-longitudinal**2))
    front = lateral(math.atan2(vy+p.l_f*r,vx)-delta,zf,capacity(zf,fx_front),p.cs_f)
    rear = lateral(math.atan2(vy-p.l_r*r,vx),zr,capacity(zr,fx_rear),p.cs_r)
    utilization = math.hypot(fx_rear,rear)/max(1e-6,p.friction_coeff*zr)
    return acceleration, front*math.cos(delta), rear, utilization


def tire_forces(state, command, params):
    return {"utilization_rear": axle_response(state,command,params)[3]}


def get_dynamics_derivative(state, command, p):
    yaw, v, r, beta = state[2:6]
    ax, front, rear, _ = axle_response(state, command, p)
    w = smooth((abs(v)-p.blend_speed_low)/(p.blend_speed_high-p.blend_speed_low))
    v_safe = max(v,.15)
    kinematic_yaw = v*math.tan(command[1])/p.wheelbase
    return np.array([
        (1-w)*v*math.cos(yaw)+w*v_safe*math.cos(yaw+beta),
        (1-w)*v*math.sin(yaw)+w*v_safe*math.sin(yaw+beta),
        (1-w)*kinematic_yaw+w*r, ax,
        (1-w)*(kinematic_yaw-r)/p.low_speed_yaw_tau+w*(p.l_f*front-p.l_r*rear)/p.I_z,
        -(1-w)*beta/p.low_speed_beta_tau+w*((front+rear)/(p.mass*v_safe)-r),
    ])
