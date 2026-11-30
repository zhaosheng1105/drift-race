"""Source-plant imports, lkarting geometry, and vehicle footprint checks."""

import itertools
import os
from pathlib import Path
import sys

import casadi as ca
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

BASE = Path(os.environ["LEARNING_MPC_TO_DRIFT"]) if os.getenv("LEARNING_MPC_TO_DRIFT") else None
if BASE:
    sys.path.insert(0, str(BASE / "python_lmpc"))
    from track import Track
    from vehicle_model import CarParams, get_dynamics_derivative, tire_forces, longitudinal_dynamics
    TRACK_FILE = BASE / "data" / "lkarting_scaled_centerline.csv"
else:
    from replay_plant import SectorTrack, CarParams, get_dynamics_derivative, tire_forces, longitudinal_dynamics
    TRACK_FILE = Path(__file__).parent / "sector_geometry.npz"
PLANT_FILE = BASE / "python_lmpc" / "vehicle_model.py" if BASE else Path(__file__).parent / "replay_plant.py"
CAR_LENGTH = .48
CAR_WIDTH = .24
GRIP = np.deg2rad(7.)
ROAD_BUFFER = .02
CAR_BUFFER = .015


def tire_force(alpha, normal, capacity, stiffness):
    """Symbolic expression corresponding to vehicle_model.fiala_tire_force."""
    stiffness *= normal
    positive_capacity = ca.fmax(capacity, 1e-8)
    h = stiffness * ca.tan(ca.fmin(ca.fmax(alpha, -1.35), 1.35)) / (3 * positive_capacity)
    h = ca.fmin(ca.fmax(h, -1), 1)
    return ca.if_else(capacity > 1e-6 * normal,
                      -capacity * (3 * h - 3 * ca.fabs(h) * h + h ** 3), 0)


class Bend:
    def __init__(self):
        self.raw = Track(str(TRACK_FILE), width=.75) if BASE else SectorTrack()
        stations = np.arange(28.0, 53.001, 0.025)
        raw_xy = self.center(stations, raw=True)
        smoothed = gaussian_filter1d(raw_xy, 0.18 / .025, axis=1)
        stations, smoothed = stations[::3], smoothed[:, ::3]
        self.x = CubicSpline(stations, smoothed[0])
        self.y = CubicSpline(stations, smoothed[1])
        self.map_station = np.arange(29.0, 52.001, 0.025)
        self.raw_tree = cKDTree(self.center(self.map_station, raw=True).T)
        self.smooth_tree = cKDTree(self.center(self.map_station).T)

    def center(self, s, order=0, raw=False):
        x, y = (self.raw.x_spline, self.raw.y_spline) if raw else (self.x, self.y)
        return np.array([x(s, order), y(s, order)])

    def project(self, points, raw=False, initial=None):
        """Vectorized closest-point refinement in the local bend."""
        points = np.asarray(points)
        if initial is None:
            tree = self.raw_tree if raw else self.smooth_tree
            _, nearest = tree.query(points)
            s = self.map_station[nearest]
        else:
            s = np.array(initial, dtype=float)
        for _ in range(6):
            error = self.center(s, raw=raw).T - points
            first = self.center(s, 1, raw=raw).T
            second = self.center(s, 2, raw=raw).T
            gradient = np.sum(error * first, axis=-1)
            hessian = np.sum(first ** 2 + error * second, axis=-1)
            s = np.clip(s - np.clip(gradient / np.maximum(hessian, .25), -.08, .08),
                        29., 52.)
        tangent = self.center(s, 1, raw=raw).T
        yaw = np.arctan2(tangent[..., 1], tangent[..., 0])
        normal = np.stack([-np.sin(yaw), np.cos(yaw)], axis=-1)
        n = np.sum((points - self.center(s, raw=raw).T) * normal, axis=-1)
        return s, n, yaw

def rectangle_margin(ego, rival):
    def axes(rows):
        c, s = np.cos(rows[:, 2]), np.sin(rows[:, 2])
        return np.stack([np.stack([c, s], axis=-1), np.stack([-s, c], axis=-1)], axis=1)

    axes_ego, axes_rival = axes(ego), axes(rival)
    combined = np.concatenate([axes_ego, axes_rival], axis=1)
    projection = np.abs(np.einsum("nkd,nd->nk", combined, ego[:, :2] - rival[:, :2]))
    for vehicle_axes in (axes_ego, axes_rival):
        projection -= np.abs(np.einsum("nkd,njd->nkj", combined, vehicle_axes)) @ (
            np.array([CAR_LENGTH, CAR_WIDTH]) / 2)
    return np.max(projection, axis=1)


def road_margin(bend, rows, width):
    c, s = np.cos(rows[:, 2]), np.sin(rows[:, 2])
    local = np.array(list(itertools.product([-CAR_LENGTH / 2, 0, CAR_LENGTH / 2],
                                            [-CAR_WIDTH / 2, 0, CAR_WIDTH / 2])))
    x = c[:, None] * local[:, 0] - s[:, None] * local[:, 1]
    y = s[:, None] * local[:, 0] + c[:, None] * local[:, 1]
    points = (rows[:, None, :2] + np.stack([x, y], axis=-1)).reshape(-1, 2)
    _, offset, _ = bend.project(points, raw=True)
    return width / 2 - np.max(np.abs(offset.reshape(len(rows), -1)), axis=1)


