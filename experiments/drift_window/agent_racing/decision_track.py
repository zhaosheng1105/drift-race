"""Independent Moscow Raceway sector from SGTP-Racer MapZoo.

The source centerline is MIT licensed, copyright 2026 Zhouheng Li. The
simulation uses a 1.50 m corridor inside the source road. Stations are
translated by 25 m to retain the decision engine's numerical grid.
"""

from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from closed_loop_dynamics import FIRST, STEP
from model import Bend, GRIP
from race_rollout import NOMINAL_MU, WIDTH
from spatial import REFERENCE_START, SpatialOptimizer, geometry_at, initial_reference_state

SOURCE = Path(__file__).resolve().parent / "decision_geometry" / "moscow_raceway_centerline_slice.csv"
STATION_ORIGIN = 25.
GATE = 47.4


class HoldoutBend(Bend):
    """Use Bend's point-projection algorithm with independent source splines."""

    def __init__(self, source=SOURCE):
        data = np.loadtxt(source, delimiter=";", skiprows=1)
        station = data[:, 1] - STATION_ORIGIN
        use = (station >= 27.) & (station <= 54.)
        station, geometry = station[use], data[use, 3:7]
        if len(station) < 150 or np.min(geometry[:, 2:]) < WIDTH / 2:
            raise ValueError("The holdout source must enclose the complete analysis corridor")
        raw_x, raw_y = (CubicSpline(station, xy) for xy in geometry[:, :2].T)
        self.raw = SimpleNamespace(x_spline=raw_x, y_spline=raw_y)
        s = np.arange(28., 53.001, .025)
        smoothed = gaussian_filter1d(self.center(s, raw=True), .18 / .025, axis=1)
        self.x, self.y = (CubicSpline(s[::3], coord[::3]) for coord in smoothed)
        self.map_station = np.arange(29., 52.001, .025)
        self.raw_tree = cKDTree(self.center(self.map_station, raw=True).T)
        self.smooth_tree = cKDTree(self.center(self.map_station).T)


def reference_table(sample, plan):
    s, q, controls = plan
    mids = (s[:-1] + s[1:]) / 2
    return np.column_stack([np.interp(sample, s, z) for z in q[:6]]
                           + [np.interp(sample, mids, u) for u in controls])


@lru_cache(maxsize=1)
def load_holdout_track():
    """Return the attack engine's (bend, track, refs) without lkarting traces."""
    bend = HoldoutBend()
    sample = np.arange(FIRST, 52.9 + STEP / 2, STEP)
    geometry = geometry_at(bend, sample).T
    center = bend.center(sample).T
    tangent = bend.center(sample, 1)
    yaw = np.unwrap(np.arctan2(tangent[1], tangent[0]))
    track = np.column_stack([geometry, center, yaw])

    model = SpatialOptimizer(bend, WIDTH, NOMINAL_MU, REFERENCE_START, 49.05)
    initial = initial_reference_state()
    grip_trials = [model.solve(initial, GRIP - .0025, -1.,
                               model.feasible_guess(bend, initial, NOMINAL_MU, shift))
                   for shift in (0., -.15, .15)]
    grip_solved = [plan for _, plan in grip_trials if plan is not None]
    if not grip_solved:
        raise RuntimeError(f"No grip reference for Moscow Raceway: {[s for s, _ in grip_trials]}")
    grip = min(grip_solved, key=lambda plan: plan[1][6, -1])
    drift_trials = [model.solve(initial, .43, np.deg2rad(10.5), model.guess(initial, grip, shift))
                    for shift in (0., -.15, .15)]
    drift_solved = [plan for _, plan in drift_trials if plan is not None]
    if not drift_solved:
        raise RuntimeError(f"No forced drift reference for Moscow Raceway: {[s for s, _ in drift_trials]}")
    drift = min(drift_solved, key=lambda plan: plan[1][6, -1])
    # The actual rival uses the existing feedback controller and its retained
    # pace multiplier, not this single-car reference as a scripted trajectory.
    return bend, track, np.stack([reference_table(sample, plan) for plan in (drift, grip, grip)])


if __name__ == "__main__":
    _, track, refs = load_holdout_track()
    print(f"Moscow Raceway {SOURCE.name}: {track.shape}, {refs.shape}, "
          f"reference peak slip {np.rad2deg(abs(refs[:, :, 4]).max(axis=1))}")
