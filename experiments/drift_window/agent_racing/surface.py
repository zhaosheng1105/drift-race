"""Spatial surface truth, a forward appearance sensor, and an onboard grip map."""
from dataclasses import dataclass
from functools import cached_property, lru_cache
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import label

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from closed_loop_dynamics import fast_step
from model import Bend, CAR_LENGTH, CAR_WIDTH
from race_rollout import NOMINAL_MU

STATIONS = np.linspace(30., 53., 116)
LATERALS = np.linspace(-1., 1., 21)
SHAPE = (len(STATIONS), len(LATERALS))
ROAD = np.broadcast_to(abs(LATERALS) <= .751, SHAPE)
RANGE = 4.8
HALF_FOV = np.deg2rad(65.)
CONTACT_GRID = np.linspace(.33, .88, 23)
CALIBRATION = Path(__file__).parent / "results" / "perception" / "physical_calibration.json"


def taper(x):
    t = np.clip(x, 0., 1.)
    return t * t * (3. - 2. * t)


@dataclass(frozen=True)
class SurfaceField:
    kind: str = "dry"
    seed: int = 0

    def __post_init__(self):
        if self.kind not in ("dry", "inner", "outer"):
            raise ValueError(f"Unknown surface kind: {self.kind}")

    @cached_property
    def properties(self):
        rng = np.random.default_rng(self.seed)
        return dict(start=rng.uniform(35.38, 35.72), end=rng.uniform(39.55, 40.12),
                    edge=rng.uniform(-.035, .055), wet_mu=rng.uniform(.41, .49),
                    phase=rng.uniform(0., 2. * np.pi))

    def moisture(self, s, n):
        """Continuous latent wetness used to render appearance and wet boundaries."""
        if self.kind == "dry":
            return np.zeros(np.broadcast(s, n).shape)
        p = self.properties
        side = -1. if self.kind == "inner" else 1.
        edge = p["edge"] + .035 * np.sin(2.1 * (s - 35.) + p["phase"])
        return (taper((s - p["start"]) / .50) * taper((p["end"] - s) / .65)
                * taper((side * n - edge) / .28))

    def __call__(self, station, lateral):
        s, n = np.broadcast_arrays(station, lateral)
        m = self.moisture(s, n)
        p = self.properties
        dry = NOMINAL_MU + .011 * np.sin(2.0 * n + .82 * s + p["phase"])
        wet = p["wet_mu"] + .017 * np.sin(2.7 * n - 1.12 * s + p["phase"])
        return dry + m * (wet - dry)

    @cached_property
    def grid(self):
        return self(STATIONS[:, None], LATERALS[None, :])


@lru_cache(maxsize=1)
def default_bend():
    return Bend()


def project(bend, station, lateral):
    forward = np.moveaxis(bend.center(station, 1), 0, -1)
    forward /= np.linalg.norm(forward, axis=-1, keepdims=True)
    normal = np.stack([-forward[..., 1], forward[..., 0]], axis=-1)
    center = np.moveaxis(bend.center(station), 0, -1)
    return center + np.asarray(lateral)[..., None] * normal, forward


class ForwardAppearance:
    """Simulated road appearance classifier with depth and a rival shadow."""

    def __init__(self, field, seed, bend):
        self.bend = bend
        self.rng = np.random.default_rng(seed)
        self.points, _ = project(bend, *np.meshgrid(STATIONS, LATERALS, indexing="ij"))
        self.moisture = field.moisture(STATIONS[:, None], LATERALS[None, :])
        texture_rng = np.random.default_rng(np.random.SeedSequence([seed, 511]))
        texture = texture_rng.normal(0., .052, SHAPE)
        glare = .025 * np.sin(STATIONS[:, None] * 4.6 + 5.0 * LATERALS[None, :])
        self.appearance = .20 + .60 * self.moisture + texture + glare

    def capture(self, ego, rival):
        center, forward = project(self.bend, ego[0], ego[1])
        yaw = np.arctan2(forward[1], forward[0]) + ego[2]
        view = np.array([np.cos(yaw), np.sin(yaw)])
        camera = center + .21 * view
        rays = self.points - camera
        distance = np.linalg.norm(rays, axis=-1)
        in_view = (ROAD & (distance <= RANGE) & (distance >= .25)
                   & ((rays @ view) >= np.cos(HALF_FOV) * distance))
        blocked = np.zeros(SHAPE, dtype=bool)
        if rival is not None:
            origin, direction = project(self.bend, rival[0], rival[1])
            angle = np.arctan2(direction[1], direction[0]) + rival[2]
            axes = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]])
            relative = (camera - origin) @ axes
            local = rays @ axes
            half_extent = np.array([CAR_LENGTH / 2, CAR_WIDTH / 2])
            near_parallel = abs(local) < 1e-9
            local = np.where(near_parallel, 1e-9, local)
            a = (-half_extent - relative) / local
            b = (half_extent - relative) / local
            first = np.maximum.reduce(np.minimum(a, b), axis=-1)
            last = np.minimum.reduce(np.maximum(a, b), axis=-1)
            blocked = in_view & (last >= np.maximum(first, 0.)) & (first <= .993)
        visible = in_view & ~blocked
        sigma = .093 + .026 * distance
        noisy = self.appearance + self.rng.normal(0., sigma, SHAPE)
        scores = np.where(visible, np.clip(noisy, 0., 1.), np.nan)
        return scores, distance, visible, blocked


def wet_clusters(mask, min_cells=3):
    """Return spatially connected wet detections large enough to flag a patch."""
    groups, _ = label(mask)
    sizes = np.bincount(groups.ravel())
    sizes[0] = 0
    return sizes[groups] >= min_cells


def contact_likelihood(previous, current, control, dt, track):
    """Evaluate measured inertial response for each hypothesized local grip."""
    if previous[3] < 1.6 or dt <= 0.:
        return None
    # Speed, yaw rate and body slip increments use the same units as the sensors.
    scale = np.array([.026, .095, .022]) * np.sqrt(dt / .05)
    predicted = np.array([fast_step(previous, control, dt, mu, track)[3:6]
                          for mu in CONTACT_GRID])
    spread = np.linalg.norm((predicted[-1] - predicted[0]) / scale)
    if spread < 2.0:
        return None
    residual = (current[3:6] - predicted) / scale
    loss = np.sum(residual ** 2, axis=1) / 2.
    if min(loss) > 14.:
        return None
    probability = np.exp(-(loss - loss.min()))
    return probability / probability.sum()


@lru_cache(maxsize=1)
def calibration():
    return json.loads(CALIBRATION.read_text())["classes"]


class SurfaceObserver:
    def __init__(self, field, mode="observed", seed=0, bend=None):
        if mode not in ("observed", "contact", "stale", "oracle"):
            raise ValueError(f"Unknown surface observation mode: {mode}")
        self.mode = mode
        self.oracle = field.grid if mode == "oracle" else None
        self.sensor = (ForwardAppearance(field, seed, bend or default_bend())
                       if mode == "observed" else None)
        self.log_evidence = np.zeros(SHAPE)
        self.seen = np.zeros(SHAPE, dtype=bool)
        self.visible = np.zeros(SHAPE, dtype=bool)
        self.blocked = np.zeros(SHAPE, dtype=bool)
        self.last_scores = np.full(SHAPE, np.nan)
        self.last_distance = np.full(SHAPE, np.nan)
        self.contact_window = None
        self.first_wet = None
        self.first_confident_wet = None
        self.first_wet_cluster = None
        self.last_tick = None
        self.contact_mean = np.zeros(SHAPE)
        self.contact_precision = np.zeros(SHAPE)
        self.contact_count = 0
        self.last_contact = None
        self.wet_probability = np.zeros(SHAPE)

    def update_contact(self, previous, current, control, dt, track):
        if self.mode not in ("observed", "contact"):
            return False
        if self.contact_window is None:
            self.contact_window = (previous.copy(), np.zeros(2), 0.)
        start, impulse, elapsed = self.contact_window
        elapsed += dt
        impulse += np.asarray(control) * dt
        if elapsed < .045:
            self.contact_window = start, impulse, elapsed
            return False
        self.contact_window = None
        previous, control, dt = start, impulse / elapsed, elapsed
        p = contact_likelihood(previous, current, control, dt, track)
        if p is None:
            return False
        mean = float(p @ CONTACT_GRID)
        variance = float(p @ (CONTACT_GRID - mean) ** 2 + .035 ** 2)
        s, n = (previous[:2] + current[:2]) * .5
        weights = np.exp(-.5 * ((STATIONS[:, None]-s) / .20)**2
                         -.5 * ((LATERALS[None, :]-n) / .09)**2)
        evidence = np.where(weights >= .20, weights / variance, 0.)
        old = self.contact_precision
        new = old + evidence
        self.contact_mean = (old * self.contact_mean + evidence * mean) / np.maximum(new, 1.e-9)
        self.contact_precision = np.minimum(new, 1. / .028 ** 2)
        self.contact_count += 1
        self.last_contact = dict(station=float(s), lateral=float(n), mean=mean,
                                 std=float(np.sqrt(variance)))
        return True

    def snapshot(self, ego_frenet, rival_frenet, tick, forward_available=True):
        info = dict(visible_cells=0, occluded_cells=0, seen_cells=0, wet_cells=0,
                    contact_updates=self.contact_count, last_contact=self.last_contact,
                    first_wet=self.first_wet, first_confident_wet=self.first_confident_wet,
                    first_wet_cluster=self.first_wet_cluster)
        if self.mode == "oracle":
            return self.oracle, self.oracle, info
        if self.mode == "stale":
            nominal = np.full(SHAPE, NOMINAL_MU)
            return nominal, nominal, info
        if self.sensor is not None and forward_available and tick != self.last_tick:
            scores, distance, self.visible, self.blocked = self.sensor.capture(ego_frenet, rival_frenet)
            self.last_scores = scores
            self.last_distance = distance
            variance = (.105 + .026 * distance) ** 2
            # Equal-variance class log likelihood ratio, tempered for correlated road texture.
            evidence = .6 * (scores - .5) / variance
            v = self.visible
            self.log_evidence[v] = np.clip(.68 * self.log_evidence[v] + .58 * evidence[v], -8., 8.)
            self.seen |= v
            self.last_tick = tick
        self.wet_probability = 1. / (1. + np.exp(2.6 - self.log_evidence))
        physical = calibration()
        dry, wet = physical["dry"], physical["wet"]
        p = self.wet_probability
        mean = (1.-p) * dry["mean"] + p * wet["mean"]
        variance = ((1.-p) * dry["std"]**2 + p * wet["std"]**2
                    + p * (1.-p) * (dry["mean"] - wet["mean"])**2)
        precision = 1. / variance + self.contact_precision
        mean = (mean / variance + self.contact_mean * self.contact_precision) / precision
        lower = np.maximum(.30, mean - 1.28 / np.sqrt(precision))
        for name, threshold in (("first_wet", .5), ("first_confident_wet", .8),
                                ("first_wet_cluster", .8)):
            detected = self.visible & (p >= threshold)
            if name == "first_wet_cluster" and self.sensor is not None:
                detected = wet_clusters(detected)
            if getattr(self, name) is None and detected.any():
                i, j = np.unravel_index(np.argmax(np.where(detected, p, -1.)), SHAPE)
                setattr(self, name, dict(tick=int(tick), station=float(STATIONS[i]),
                                         lateral=float(LATERALS[j]), distance=float(self.last_distance[i, j]),
                                         wet_probability=float(p[i, j])))
        info.update(first_wet=self.first_wet, first_confident_wet=self.first_confident_wet,
                    first_wet_cluster=self.first_wet_cluster, visible_cells=int(self.visible.sum()), occluded_cells=int(self.blocked.sum()),
                    seen_cells=int(self.seen.sum()), wet_cells=int((p >= .5).sum()))
        return mean, lower, info
