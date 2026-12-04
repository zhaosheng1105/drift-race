"""Render English films from the saved racing episodes, with no simulation at render time."""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import Bend
from race_rollout import WIDTH, car_corners
from surface import LATERALS, STATIONS, project

W, H, FPS = 1600, 900, 24
BG = "#0c1520"
PANEL = "#142230"
MAP = "#101a26"
ROAD = "#344a5b"
EDGE = "#668296"
GRID = "#355064"
WHITE = "#f0f7fb"
MUTE = "#a8bfcd"
TEAL = "#69dfce"
ORANGE = "#ffbf70"
RIVAL = "#ced8e0"
WET = "#297eb1"
BLUE = "#79c7ff"
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")


@lru_cache(maxsize=32)
def font(size, weight="regular"):
    names = {
        "regular": "DejaVuSans.ttf",
        "bold": "DejaVuSans-Bold.ttf",
        "mono": "DejaVuSansMono.ttf",
    }
    return ImageFont.truetype(str(FONT_DIR / names[weight]), size)


def text(draw, at, value, size=20, color=WHITE, weight="regular", anchor="lt"):
    draw.text(at, str(value), font=font(size, weight), fill=color, anchor=anchor)


def legend(draw, x, y, name, color, dashed=False):
    draw.line((x, y + 9, x + 10, y + 9), fill=color, width=3)
    draw.line((x + (15 if dashed else 10), y + 9, x + 25, y + 9), fill=color, width=3)
    text(draw, (x + 33, y), name, 17, MUTE)


def card(draw, bounds, color=PANEL):
    draw.rounded_rectangle(bounds, radius=18, fill=color, outline=GRID, width=1)


def stage(section, title, subtitle, t, horizon):
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, W, 5), fill=TEAL)
    text(draw, (53, 30), section, 18, TEAL, "bold")
    text(draw, (51, 64), title, 46, WHITE, "bold")
    text(draw, (54, 121), subtitle, 22, MUTE)
    text(draw, (1548, 37), f"{t:05.2f} / {horizon:05.2f} s", 21, MUTE, "mono", "rt")
    bar(draw, (52, 866, 1548, 873), t / horizon, TEAL)
    return image, draw


def bar(draw, bounds, fraction, color):
    x0, y0, x1, y1 = bounds
    draw.rounded_rectangle(bounds, radius=3, fill=GRID)
    if fraction > 0:
        draw.rounded_rectangle((x0, y0, x0 + (x1 - x0) * min(1., fraction), y1),
                               radius=3, fill=color)


def segments(draw, xy, tone, width=2, size=6):
    for i in range(0, len(xy) - 1, 2 * size):
        draw.line(xy[i:i + size + 1], fill=tone, width=width)


def tuples(coordinates):
    return list(map(tuple, np.asarray(coordinates)))


def polygon(draw, coordinates, color, outline=None, width=1):
    draw.polygon(tuples(coordinates), fill=color, outline=outline, width=width)


def blend(first, second, fraction):
    rgb_a = np.array(tuple(bytes.fromhex(first[1:])), dtype=float)
    rgb_b = np.array(tuple(bytes.fromhex(second[1:])), dtype=float)
    return tuple(np.rint(rgb_a + (rgb_b - rgb_a) * fraction).astype(int))


class RecordedRun:
    def __init__(self, path):
        self.path = path
        self.meta = json.loads(path.with_suffix(".json").read_text())
        with np.load(path, allow_pickle=False) as archive:
            self.data = {name: archive[name] for name in archive.files}
        self.t = self.data["t"]
        self.end = float(self.t[-1])
        self.gap = self.data["q_ego"][:, 0] - self.data["q_rival"][:, 0]

    def index(self, t, key="t"):
        return max(0, np.searchsorted(self.data[key], t, side="right") - 1)

    def pose(self, name, t):
        states = self.data[name]
        i = self.index(t)
        j = min(i + 1, len(self.t) - 1)
        if i == j:
            return states[i]
        fraction = (t - self.t[i]) / (self.t[j] - self.t[i])
        difference = states[j] - states[i]
        difference[2] = np.arctan2(np.sin(difference[2]), np.cos(difference[2]))
        return states[i] + fraction * difference


class TrackView:
    def __init__(self, bend, bounds, runs, finish=47.4, begin=0., padding=(84, 52)):
        self.bounds = bounds
        self.begin = begin
        low = min(np.min(run.data[key][run.index(begin):, 0]) for run in runs for key in ("q_ego", "q_rival"))
        high = max(np.max(run.data[key][run.index(begin):, 0]) for run in runs for key in ("q_ego", "q_rival"))
        raw_s = np.linspace(max(30., low - .85), min(53., max(high + .65, finish + .2)), 700)
        center = bend.center(raw_s, raw=True).T
        tangent = bend.center(raw_s, 1, raw=True).T
        normals = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        edges = [center + direction * normals * WIDTH / 2 for direction in (-1, 1)]
        axis = np.linalg.svd(center - center.mean(axis=0), full_matrices=False)[2][0]
        if axis @ (center[-1] - center[0]) < 0:
            axis *= -1
        cross = np.array([-axis[1], axis[0]])
        self.rotation = np.column_stack((axis, -cross))
        all_points = np.vstack(edges) @ self.rotation
        extent = np.ptp(all_points, axis=0)
        self.center = (all_points.max(axis=0) + all_points.min(axis=0)) / 2
        x0, y0, x1, y1 = bounds
        self.scale = min((x1 - x0 - padding[0]) / extent[0], (y1 - y0 - padding[1]) / extent[1])
        self.origin = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        self.edges = [self.xy(line) for line in edges]
        self.centerline = self.xy(center)
        self.gate = [self.xy(line[np.argmin(abs(raw_s - finish))]) for line in edges]
        s = np.linspace(STATIONS[0] - .1, STATIONS[-1] + .1, len(STATIONS) + 1)
        n = np.linspace(LATERALS[0] - .05, LATERALS[-1] + .05, len(LATERALS) + 1)
        ss, nn = np.meshgrid(s, n, indexing="ij")
        knots = self.xy(project(bend, ss, nn)[0])
        self.cells = np.stack((knots[:-1, :-1], knots[:-1, 1:], knots[1:, 1:], knots[1:, :-1]), axis=-2)
        self.cells_visible = (abs(LATERALS[None, :]) <= WIDTH / 2 + .001) & (
            (STATIONS[:, None] >= raw_s[0] + .1) & (STATIONS[:, None] <= raw_s[-1] - .1)
        )

    def xy(self, points):
        return (np.asarray(points) @ self.rotation - self.center) * self.scale + self.origin

    def base(self, draw):
        draw.rounded_rectangle(self.bounds, radius=11, fill=MAP)
        polygon(draw, np.vstack([self.edges[0], self.edges[1][::-1]]), ROAD)

    def terrain(self, draw, truth):
        for i, j in zip(*np.where(self.cells_visible & (truth < .69))):
            color = blend(ROAD, WET, np.clip((.73 - truth[i, j]) / .26, .35, 1.))
            polygon(draw, self.cells[i, j], color)

    def sensor(self, draw, belief, visible, blocked=None):
        for i, j in zip(*np.where(self.cells_visible & ((belief < .69) | visible))):
            tint = np.clip((.74 - belief[i, j]) / .3, 0., 1.)
            shade = blend("#466574", "#428fcb", tint)
            polygon(draw, self.cells[i, j], shade, "#80a9b7" if visible[i, j] else None)
        if blocked is not None:
            for i, j in zip(*np.where(self.cells_visible & blocked)):
                draw.line(tuples(self.cells[i, j, [0, 2]]), fill=ORANGE, width=1)

    def boundaries(self, draw, gate=True):
        for edge in self.edges:
            draw.line(tuples(edge), fill=EDGE, width=2)
        segments(draw, tuples(self.centerline), EDGE, 1, 10)
        if gate:
            draw.line(tuples(self.gate), fill=WHITE, width=3)

    def car(self, draw, state, color):
        corners = self.xy(car_corners(state)[[0, 1, 3, 2]])
        body = corners.mean(axis=0)
        front = corners[2:].mean(axis=0)
        polygon(draw, corners, color, WHITE, 1)
        draw.line(tuples([body, front]), fill=BG, width=2)

    def paths(self, draw, run, t, ego_color):
        i = run.index(t)
        start = run.index(self.begin)
        for name, tone in (("rival", RIVAL), ("ego", ego_color)):
            history = self.xy(run.data[name][start:i + 1, :2])
            if name == "rival":
                segments(draw, tuples(history), tone, 2, 6)
            elif len(history) > 1:
                draw.line(tuples(history), fill=tone, width=3, joint="curve")
            self.car(draw, run.pose(name, t), tone)

    def scale_bar(self, draw):
        x0, _, _, y1 = self.bounds
        x, y = x0 + 20, y1 - 25
        draw.line((x, y, x + self.scale, y), fill=MUTE, width=2)
        for v in (x, x + self.scale):
            draw.line((v, y - 3, v, y + 3), fill=MUTE, width=2)
        text(draw, (x, y - 9), "1 m", 14, MUTE, anchor="lb")


def plot(draw, bounds, title, lines, t, horizon, ylim, yticks, labels=(), reference=None, spans=(),
         event=None, xlabel="Simulation time (s)"):
    card(draw, bounds)
    x0, y0, x1, y1 = bounds
    text(draw, (x0 + 20, y0 + 12), title, 20, WHITE, "bold")
    cursor = x1 - 18
    for caption, color, broken in reversed(labels):
        width = draw.textlength(caption, font=font(17)) + 48
        cursor -= width
        legend(draw, cursor, y0 + 15, caption, color, broken)
    left, top, right, bottom = x0 + 64, y0 + 52, x1 - 20, y1 - 51
    x = lambda value: left + np.asarray(value) * (right - left) / horizon
    y = lambda value: bottom - (np.asarray(value) - ylim[0]) * (bottom - top) / (ylim[1] - ylim[0])
    for begin, end in spans:
        if t > begin:
            draw.rectangle((float(x(begin)), top, float(x(min(t, end))), bottom), fill="#224451")
    for tick in yticks:
        py = float(y(tick))
        draw.line((left, py, right, py), fill=GRID, width=1)
        if tick == 0 or 0. not in yticks or abs(py - float(y(0.))) >= 20:
            text(draw, (left - 9, py), f"{tick:g}", 15, MUTE, "mono", "rm")
    for tick in np.linspace(0, horizon, 5):
        px = float(x(tick))
        draw.line((px, top, px, bottom), fill=GRID, width=1)
        text(draw, (px, bottom + 9), f"{tick:.1f}", 15, MUTE, "mono", "mt")
    text(draw, ((left + right) / 2, y1 - 6), xlabel, 15, MUTE, anchor="mb")
    if reference is not None and ylim[0] <= reference <= ylim[1]:
        py = float(y(reference))
        draw.line((left, py, right, py), fill=EDGE, width=2)
    if event is not None and t >= event:
        px = float(x(event))
        draw.line((px, top, px, bottom), fill=TEAL, width=2)
    for tt, values, color, broken in lines:
        valid = (tt <= t + 1e-7) & np.isfinite(values)
        xy = tuples(np.column_stack((x(tt[valid]), y(np.clip(values[valid], *ylim)))))
        if len(xy) >= 2:
            if broken:
                segments(draw, xy, color, 3, 3)
            else:
                draw.line(xy, fill=color, width=3, joint="curve")
        if xy:
            px, py = xy[-1]
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=color)
    px = float(x(t))
    draw.line((px, top, px, bottom), fill="#7395a8", width=1)


def reading(draw, x, y, caption, value, tone=WHITE):
    text(draw, (x, y), caption, 16, MUTE)
    text(draw, (x, y + 24), value, 26, tone, "mono")


def header_pair(draw, run, name, end_text, box, tone, t, show_offset=False):
    card(draw, box)
    x0, y0, x1, y1 = box
    text(draw, (x0 + 19, y0 + 16), name, 24, tone, "bold")
    decisions = run.meta.get("decisions")
    if t >= run.end - 1e-7:
        reading = end_text
    elif decisions:
        decision = decisions[run.index(t, "sensor_t")]
        mode = decision["mode"]
        reading = {"drift": "Drift reference", "grip": "Grip reference", "wait": "Wait",
                   "recover": "Recovery reference", "switch_drift": "Switch-side drift",
                   "corridor_grip": "Corridor grip reference"}.get(mode, mode.replace("_", " ").capitalize())
        if show_offset:
            reading = f"{mode.capitalize()} · Ref. offset {decision['offset']:+.2f} m"
        if mode in ("drift", "switch_drift") and run.meta.get("arm") == "grip":
            reading = "Grip-capped drift reference"
        intervals = run.meta.get("drift_intervals", [])
        if not show_offset and any(begin <= t <= end for begin, end in intervals):
            reading = "Measured drift"
        cutback = run.meta.get("cutback")
        if cutback and cutback["t_s"] <= t <= cutback["t_s"] + .60:
            reading = "Rival initiates cutback"
    else:
        reading = f"Center lead {run.gap[run.index(t)]:+.2f} m"
    text(draw, (x1 - 19, y0 + 19), reading, 17, WHITE, anchor="rt")
    legend(draw, x0 + 20, y1 - 23, "Ego", tone)
    legend(draw, x0 + 118, y1 - 23, "Rival", RIVAL, True)
    wet = np.min(run.data["truth_grid"]) < .69
    if wet:
        legend(draw, x0 + 229, y1 - 23, "Low grip", "#508fb5")
    legend(draw, x0 + (373 if wet else 229), y1 - 23, "Finish", WHITE)


PAIR_CARDS = ((52, 164, 787, 622), (813, 164, 1548, 622))
PAIR_PLOTS = ((52, 643, 787, 839), (813, 643, 1548, 839))
COLORS = (TEAL, ORANGE)


class RaceReplay:
    def __init__(self, bend, runs, labels, ends, report, defense=False, detail=""):
        self.runs = runs
        self.labels = labels
        self.ends = ends
        self.subtitle = report
        self.detail = detail
        self.horizon = max(run.end for run in runs)
        self.defense = defense
        gate = runs[0].meta.get("gate_station", 47.4)
        self.views = [
            TrackView(bend, (x0 + 15, y0 + 56, x1 - 15, y1 - 37), runs, finish=gate)
            for x0, y0, x1, y1 in PAIR_CARDS
        ]
        self.min_gap = min(-.5, np.floor(min(run.gap.min() for run in runs) * 2) / 2)
        self.max_gap = max(.5, np.ceil(max(run.gap.max() for run in runs) * 2) / 2)
        self.max_sideslip = max(10., np.ceil(max(np.rad2deg(abs(run.data["ego"][:, 5])).max()
                                                for run in runs) / 5) * 5)
        self.sideslip = [np.rad2deg(run.data["ego"][:, 5]) for run in runs]

    def __call__(self, t):
        section = "DEFENSE  /  CLOSED-LOOP RACE" if self.defense else "ATTACK  /  CLOSED-LOOP RACE"
        title = "Defending the lead against a closing rival" if self.defense else "Choosing how to pass on split grip"
        image, draw = stage(section, title, self.subtitle, t, self.horizon)
        for box, view, run, caption, result, color in zip(PAIR_CARDS, self.views, self.runs,
                                                         self.labels, self.ends, COLORS):
            header_pair(draw, run, caption, result, box, color, t)
            view.base(draw)
            view.terrain(draw, run.data["truth_grid"])
            view.boundaries(draw)
            view.paths(draw, run, t, color)
            view.scale_bar(draw)
        short_labels = [("Left replay", TEAL, False), ("Right replay", ORANGE, True)]
        plot(draw, PAIR_PLOTS[0], "Ego center lead (m)",
             [(run.t, run.gap, color, bool(i)) for i, (run, color) in enumerate(zip(self.runs, COLORS))],
             t, self.horizon, (self.min_gap, self.max_gap), (self.min_gap, 0., self.max_gap),
             short_labels, reference=0.)
        bounds = (-self.max_sideslip, self.max_sideslip)
        plot(draw, PAIR_PLOTS[1], "Ego sideslip (°)",
             [(run.t, signal, color, bool(i))
              for i, (run, signal, color) in enumerate(zip(self.runs, self.sideslip, COLORS))],
             t, self.horizon, bounds, (bounds[0], 0., bounds[1]), short_labels, reference=0.,
             spans=self.runs[0].meta.get("drift_intervals", []))
        if self.detail:
            text(draw, (55, 844), self.detail, 16, MUTE)
        return image


class RevealReplay(RaceReplay):
    def __init__(self, bend, runs, details):
        names = ("Forward appearance + contact", "Contact only")
        ends = []
        for run in runs:
            result = outcome(run, False)
            if run.meta["status"] == "gate":
                result += f" · {run.meta['hold_at_gate_s']:.2f} s held"
            ends.append(result)
        super().__init__(bend, runs, names, ends, "")
        self.details = details
        self.reveal_at = details["reveal_s"]
        self.pause_at = self.reveal_at
        n = details["identical_pre_reveal_samples"]
        for field in ("t", "ego", "rival", "ego_control", "rival_control", "choice"):
            if not np.array_equal(runs[0].data[field][:n], runs[1].data[field][:n]):
                raise ValueError(f"Pre-reveal history differs for {field}")

    def __call__(self, t):
        action = self.details["differences"]["full"]
        first_change = action["first_control_difference_s"]
        patch = self.details["patch_start"]
        if t < self.reveal_at:
            caption = f"Identical motion and control histories before the {self.reveal_at:.2f} s reveal."
        elif first_change is None or t < first_change:
            caption = f"Forward appearance enabled at {self.reveal_at:.2f} s while both cars are moving."
        else:
            full = self.runs[0]
            station = full.data["q_ego"][full.index(first_change), 0]
            lead = patch - station
            if lead >= 0:
                caption = f"Control first differs at s = {station:.2f} m, {lead:.2f} m before the wet patch at s = {patch:.2f} m."
            else:
                caption = f"Control first differs at s = {station:.2f} m, after the wet patch starts at s = {patch:.2f} m."
        image, draw = stage("PERCEPTION  /  TIMED SENSOR REVEAL", "The same race until the sensor turns on",
                            caption, t, self.horizon)
        for i, (box, view, run, name, result, color) in enumerate(zip(
                PAIR_CARDS, self.views, self.runs, self.labels, self.ends, COLORS)):
            header_pair(draw, run, name, result, box, color, t, show_offset=True)
            view.base(draw)
            view.terrain(draw, run.data["truth_grid"])
            if i == 0 and t >= self.reveal_at:
                visible = run.data["sensor_visible"][run.index(t, "sensor_t")]
                for row, col in zip(*np.where(view.cells_visible & visible)):
                    polygon(draw, view.cells[row, col], None, "#5d8994")
                legend(draw, box[0] + 466, box[3] - 23, "Visible cells", "#80a9b7")
            view.boundaries(draw)
            view.paths(draw, run, t, color)
            view.scale_bar(draw)
        labels = (("Forward + contact", TEAL, False), ("Contact only", ORANGE, True))
        plots = (
            ("Ego center lead (m)", [run.gap for run in self.runs], (self.min_gap, self.max_gap)),
            ("Ego steering rate (rad/s)", [run.data["ego_control"][:, 1] for run in self.runs], (-1., 1.)),
        )
        for box, (caption, signals, ylim) in zip(PAIR_PLOTS, plots):
            lines = [(run.t, signal, color, bool(i))
                     for i, (run, signal, color) in enumerate(zip(self.runs, signals, COLORS))]
            plot(draw, box, caption, lines, t, self.horizon, ylim, (ylim[0], 0., ylim[1]), labels,
                 reference=0., event=self.reveal_at)
        return image


RECOVERY_NAMES = ("Full feedback", "Immediate grip cap", "Open-loop replay")
RECOVERY_COLORS = (TEAL, ORANGE, "#c2adff")
RECOVERY_ARMS = ("feedback", "immediate_grip", "open")
RECOVERY_CARDS = ((52, 164, 537, 622), (557, 164, 1042, 622), (1062, 164, 1548, 622))


class RecoveryReplay:
    def __init__(self, bend, runs):
        self.runs = runs
        self.shock = runs[0].meta["shock_s"]
        self.begin = self.shock - .18
        self.pause_at = self.shock - self.begin
        self.horizon = max(run.end for run in runs) - self.begin
        gate = runs[0].meta["gate_station"]
        self.views = [
            TrackView(bend, (x0 + 15, y0 + 64, x1 - 15, y1 - 37), runs, finish=gate, begin=self.begin)
            for x0, y0, x1, y1 in RECOVERY_CARDS
        ]
        shared_count = np.searchsorted(runs[0].t, self.shock)
        for i, run in enumerate(runs):
            if run.meta["recovery_branch"] != RECOVERY_ARMS[i] or run.meta["shock_s"] != self.shock:
                raise ValueError("Recovery branches must share one impulse and follow the documented ordering.")
            for key in ("t", "ego", "rival", "ego_control", "rival_control", "choice"):
                if not np.array_equal(run.data[key][:shared_count], runs[0].data[key][:shared_count]):
                    raise ValueError(f"Pre-impulse history differs for {key}")

    def __call__(self, elapsed):
        t = self.begin + elapsed
        since_shock = t - self.shock
        impulse = self.runs[0].meta["intervention"]
        subtitle = (f"Common impulse at {self.shock:.2f} s · Yaw rate {impulse['yaw_rate_rad_s']:+.2f} rad/s"
                    f" · Sideslip {np.rad2deg(impulse['sideslip_rad']):+.2f}°")
        image, draw = stage("RECOVERY  /  SAME RACING AGENT", "Recovering after a post-pass impulse",
                            subtitle, elapsed, self.horizon)
        draw.rectangle((1170, 26, 1550, 53), fill=BG)
        text(draw, (1548, 37), f"{min(t, self.begin + self.horizon):.2f} s simulation time", 21, MUTE, "mono", "rt")
        for box, view, run, name, tone in zip(RECOVERY_CARDS, self.views, self.runs, RECOVERY_NAMES, RECOVERY_COLORS):
            card(draw, box)
            x0, y0, _, y1 = box
            text(draw, (x0 + 19, y0 + 13), name, 25, tone, "bold")
            confirmed = run.meta["recovery_confirmed_s"]
            phase = "Shared run before impulse"
            if t >= run.end and run.meta["status"] != "gate":
                phase = outcome(run, False)
            elif confirmed is not None and t >= confirmed:
                phase = f"Rejoined in {run.meta['recovery_latency_s']:.2f} s"
                if t >= run.end and run.meta["gate_lead"]:
                    phase += f" · Drift {run.meta['longest_post_drift_s']:.2f} s · Pass retained"
            elif since_shock >= 0:
                phase = "Measured drift" if run.data["recovery_drift"][run.index(t)] else "Post-impulse response"
            text(draw, (x0 + 20, y0 + 43), phase, 16, MUTE)
            view.base(draw)
            view.terrain(draw, run.data["truth_grid"])
            view.boundaries(draw)
            view.paths(draw, run, t, tone)
            view.scale_bar(draw)
            legend(draw, x0 + 21, y1 - 23, "Ego", tone)
            legend(draw, x0 + 115, y1 - 23, "Rival", RIVAL, True)
            legend(draw, x0 + 208, y1 - 23, "Finish", WHITE)
        labels = (("Feedback", TEAL, False), ("Grip cap", ORANGE, True), ("Open loop", RECOVERY_COLORS[2], True))
        for box, title, signal in zip(PAIR_PLOTS, ("Ego sideslip (°)", "Ego center lead (m)"),
                                      (lambda run: np.rad2deg(run.data["ego"][:, 5]), lambda run: run.gap)):
            lines = []
            for i, (run, tone) in enumerate(zip(self.runs, RECOVERY_COLORS)):
                keep = run.t >= self.begin - 1e-7
                lines.append((run.t[keep] - self.begin, signal(run)[keep], tone, bool(i)))
            values = np.concatenate([values for _, values, _, _ in lines])
            pad = 5. if title.endswith("(°)") else .25
            lower = np.floor(min(values.min(), 0.) / pad) * pad
            upper = np.ceil(max(values.max(), pad) / pad) * pad
            plot(draw, box, title, lines, elapsed, self.horizon, (lower, upper), (lower, 0., upper),
                 labels, reference=0., event=self.pause_at, xlabel="Time in replay (s)")
        text(draw, (55, 844), "Teal marker indicates the impulse. Rejoin requires 0.15 s within the matched-station recovery bounds.",
             16, MUTE)
        return image


def recovery_card(summary):
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, W, 5), fill=TEAL)
    text(draw, (53, 63), "RECOVERY  /  DEVELOPMENT DIAGNOSTICS", 22, TEAL, "bold")
    text(draw, (51, 112), "Rejoining and retaining a pass", 51, WHITE, "bold")
    text(draw, (53, 186), "Four matched impulses on each of two archived passes.", 26, MUTE)
    card(draw, (52, 277, 1548, 655))
    cases = [case for profile in summary["profiles"] for case in profile["impulses"]]
    for x, name, color in zip((590, 948, 1306), RECOVERY_NAMES, RECOVERY_COLORS):
        text(draw, (x, 321), name, 25, color, "bold", "mt")
    for y, label, predicate in (
        (417, "Rejoined the reference", lambda row: row["recovery_confirmed_s"] is not None),
        (528, "Retained the pass", lambda row: row["gate_lead"]),
    ):
        draw.line((89, y - 25, 1510, y - 25), fill=GRID)
        text(draw, (91, y + 11), label, 27, WHITE, "bold")
        for x, key, color in zip((590, 948, 1306), RECOVERY_ARMS, RECOVERY_COLORS):
            count = sum(predicate(case["branches"][key]) for case in cases)
            text(draw, (x, y), f"{count} / {len(cases)}", 41, color, "mono", "mt")
    text(draw, (54, 729), "Rejoin is measured against the unperturbed car at the same track station.", 25, WHITE)
    text(draw, (54, 769), "The immediate grip cap constrains the controller. Actual sideslip still comes from the simulation.", 24, MUTE)
    return image


def nearest_cells(run, key="t"):
    tt = run.data[key]
    states = run.data["q_ego"]
    offset = np.interp(tt, run.t, states[:, 1])
    station = np.interp(tt, run.t, states[:, 0])
    i = np.clip(np.rint((station - STATIONS[0]) / (STATIONS[1] - STATIONS[0])).astype(int),
                0, len(STATIONS) - 1)
    j = np.clip(np.rint((offset - LATERALS[0]) / (LATERALS[1] - LATERALS[0])).astype(int),
                0, len(LATERALS) - 1)
    return i, j


class PerceptionReplay:
    def __init__(self, bend, run, report):
        self.run = run
        self.horizon = run.end
        self.report = report
        self.bend = bend
        self.views = [
            TrackView(bend, (x0 + 15, y0 + 56, x1 - 15, y1 - 37), [run])
            for x0, y0, x1, y1 in PAIR_CARDS
        ]
        self.sensor_t = run.data["sensor_t"]
        cells = nearest_cells(run, "sensor_t")
        self.estimate = run.data["sensor_mean"][np.arange(len(self.sensor_t)), cells[0], cells[1]]
        self.lower = run.data["sensor_lower"][np.arange(len(self.sensor_t)), cells[0], cells[1]]
        self.visible = run.data["sensor_visible"].astype(bool)
        self.blocked = next((run.data[key].astype(bool) for key in ("sensor_blocked", "sensor_occluded")
                             if key in run.data), None)
        self.diagnostics = [item.get("sensor", {}) for item in run.meta.get("decisions", [])]

    def __call__(self, t):
        run = self.run
        image, draw = stage("PERCEPTION  /  SPLIT-GRIP ROAD", "Seeing the wet lane before reaching it",
                            self.report, t, self.horizon)
        event = run.index(t, "sensor_t")
        diagnose = self.diagnostics[event] if self.diagnostics else {}
        last_contact = diagnose.get("last_contact")
        for i, (box, view) in enumerate(zip(PAIR_CARDS, self.views)):
            card(draw, box)
            x0, y0, x1, y1 = box
            text(draw, (x0 + 19, y0 + 16), ("Simulated road truth", "Onboard friction map")[i],
                 24, (BLUE, TEAL)[i], "bold")
            view.base(draw)
            if i == 0:
                view.terrain(draw, run.data["truth_grid"])
            else:
                view.sensor(draw, run.data["sensor_mean"][event], self.visible[event],
                            None if self.blocked is None else self.blocked[event])
            view.boundaries(draw, gate=False)
            view.paths(draw, run, t, TEAL)
            if i == 1 and last_contact:
                point, _ = project(self.bend, last_contact["station"], last_contact["lateral"])
                x, y = view.xy(point)
                draw.polygon([(x, y - 6), (x + 6, y), (x, y + 6), (x - 6, y)], fill=WHITE, outline=BG)
            view.scale_bar(draw)
            legend(draw, x0 + 20, y1 - 23, "Ego", TEAL)
            legend(draw, x0 + 118, y1 - 23, "Rival", RIVAL, True)
            if i == 0:
                legend(draw, x0 + 229, y1 - 23, "True low grip", "#508fb5")
            else:
                legend(draw, x0 + 229, y1 - 23, "Visible cells", "#80a9b7")
                legend(draw, x0 + 408, y1 - 23, "Rival shadow" if self.blocked is not None else "Lower grip",
                       ORANGE if self.blocked is not None else "#508fb5", self.blocked is not None)
                if self.diagnostics:
                    legend(draw, x0 + 564, y1 - 23, "Latest contact", WHITE)
        labels = (("Truth", BLUE, True), ("Mean", TEAL, False), ("Lower estimate", ORANGE, True))
        plot(draw, PAIR_PLOTS[0], "Local friction μ at ego", [(run.t, run.data["mu"][:, 0], BLUE, True),
             (self.sensor_t, self.estimate, TEAL, False), (self.sensor_t, self.lower, ORANGE, True)],
             t, self.horizon, (.3, .85), (.35, .50, .75), labels)
        card(draw, PAIR_PLOTS[1])
        x0, y0, _, _ = PAIR_PLOTS[1]
        text(draw, (x0 + 20, y0 + 12), "Onboard readout", 20, WHITE, "bold")
        reading(draw, x0 + 20, y0 + 56, "Visible cells", f"{self.visible[event].sum():d}", TEAL)
        if self.blocked is not None:
            reading(draw, x0 + 246, y0 + 56, "Occluded cells", f"{self.blocked[event].sum():d}", ORANGE)
        if "contact_updates" in diagnose:
            reading(draw, x0 + 470, y0 + 56, "Contact updates", f"{diagnose['contact_updates']:d}")
        detection = diagnose.get("first_wet_cluster")
        annotation = (f"First wet cluster detected at {detection['distance']:.2f} m range." if detection else
                      "Cell colors encode estimated friction. Outlines mark the latest view.")
        text(draw, (x0 + 20, y0 + 150), annotation, 17, MUTE)
        return image


def heldout_card(summary):
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, W, 5), fill=TEAL)
    text(draw, (53, 66), "PERCEPTION  /  HELD-OUT SIMULATION", 22, TEAL, "bold")
    text(draw, (51, 114), "Detecting a wet patch before entry", 54, WHITE, "bold")
    text(draw, (54, 201), f"Synthetic appearance tested across {summary['heldout_scenes']} independent scenes.", 28, MUTE)
    metrics = (
        (f"{summary['wet_scenes_with_patch_detection_before_entry']} / {summary['wet_scenes']}",
         "Wet scenes detected", "Cluster confirmed before the front of the patch"),
        (f"{summary['first_wet_patch_detection_median_range_m']:.2f} m",
         "Median detection range", "Camera-to-cell distance at first detection"),
        (f"{summary['dry_scenes_with_false_patch_alarm']} / {summary['dry_scenes']}",
         "Dry scenes with false alarms", "Using the same cluster criterion"),
    )
    for i, (value, title, note) in enumerate(metrics):
        x = 52 + 503 * i
        card(draw, (x, 322, x + 490, 621))
        text(draw, (x + 29, 367), value, 62, (TEAL, BLUE, ORANGE)[i], "mono")
        text(draw, (x + 30, 477), title, 25, WHITE, "bold")
        text(draw, (x + 30, 530), note, 18, MUTE)
    text(draw, (53, 727), "Detection requires at least three edge-connected visible cells", 25, WHITE)
    text(draw, (53, 771), "with estimated wet probability of at least 0.80.", 25, WHITE)
    return image


def attack_grid_card(episodes, episode_directory):
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, W, 5), fill=TEAL)
    text(draw, (53, 49), "ATTACK  /  MATCHED EVALUATION", 22, TEAL, "bold")
    text(draw, (51, 96), "Which passes hold to the finish?", 51, WHITE, "bold")
    full = {}
    for row in episodes:
        if row["arm"] == "full":
            result = json.loads((episode_directory / f"{row['episode']}.json").read_text())
            full[(row["style"], row["seed"], row["surface"])] = result
    matched = [(inner, full[(style, seed, "outer")])
               for (style, seed, wet), inner in full.items() if wet == "inner"]
    changed = sum(a["decisions"][0]["choice"] != b["decisions"][0]["choice"] for a, b in matched)
    leads = [run["true_patch"]["start"] - run["decisions"][0]["station"] for run in full.values()]
    message = f"Mirroring the wet lane changes the launch choice in {changed} / {len(matched)} matched pairs."
    text(draw, (54, 165), message, 25, MUTE)
    text(draw, (54, 203), f"Launch is {min(leads):.2f}–{max(leads):.2f} m before the patch.", 21, MUTE)
    card(draw, (52, 253, 1548, 732))
    arms = (
        ("full", "Full agent", TEAL),
        ("grip", "7° limit", ORANGE),
        ("contact", "Contact only", WHITE),
        ("fixed_rival", "Fixed forecast", WHITE),
        ("oracle", "Exact map", WHITE),
    )
    cols = (540, 751, 962, 1173, 1384)
    for x, (_, name, color) in zip(cols, arms):
        text(draw, (x, 274), name, 23, color, "bold", "mt")
    conditions = [(wet, side) for wet in ("inner", "outer") for side in ("-1", "1")]
    for i, (wet, side) in enumerate(conditions):
        y = 347 + i * 81
        draw.line((79, y - 25, 1521, y - 25), fill=GRID)
        text(draw, (82, y), f"{'Inside' if wet == 'inner' else 'Outside'} wet", 23, WHITE, "bold")
        text(draw, (253, y + 2), f"Rival {'inside' if side == '-1' else 'outside'}", 21, MUTE)
        for x, (arm, _, color) in zip(cols, arms):
            rows = [r for r in episodes if r["arm"] == arm and r["surface"] == wet and r["style"] == side]
            passes = sum(row["gate_lead"] == "True" for row in rows)
            text(draw, (x, y), f"{passes} / {len(rows)}", 27, color, "mono", "mt")
    text(draw, (82, 687), "All conditions", 22, WHITE, "bold", "lm")
    for x, (arm, _, color) in zip(cols, arms):
        rows = [r for r in episodes if r["arm"] == arm]
        passes = sum(row["gate_lead"] == "True" for row in rows)
        text(draw, (x, 687), f"{passes} / {len(rows)}", 27, color, "mono", "mm")
    text(draw, (55, 777), "At the finish, retention requires a ≥0.52 m center lead with whole-car clearance for ≥0.40 s.", 24, MUTE)
    text(draw, (55, 813), "Both cars must remain on track without contact. Ego finish sideslip must stay within ±7.25°.", 24, MUTE)
    return image


def reveal_card(grids):
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, W, 5), fill=TEAL)
    text(draw, (53, 65), "PERCEPTION  /  MATCHED TIMING TEST", 22, TEAL, "bold")
    text(draw, (51, 113), "When appearance arrives changes the result", 50, WHITE, "bold")
    text(draw, (53, 185), "The same conditions are replayed with each reveal time.", 26, MUTE)
    card(draw, (52, 274, 1548, 652))
    text(draw, (88, 320), "Reveal time", 25, WHITE, "bold")
    text(draw, (883, 320), "Forward appearance + contact", 25, TEAL, "bold", "mt")
    text(draw, (1325, 320), "Contact only", 25, ORANGE, "bold", "mt")
    for i, rows in enumerate(sorted(grids, key=lambda grid: grid[0]["reveal_s"])):
        y = 415 + i * 112
        draw.line((88, y - 28, 1512, y - 28), fill=GRID)
        text(draw, (88, y), f"{rows[0]['reveal_s']:.2f} s", 34, WHITE, "mono")
        for x, key, tone in ((883, "full", TEAL), (1325, "contact", ORANGE)):
            retained = sum(row["arms"][key]["gate"] for row in rows)
            text(draw, (x, y), f"{retained} / {len(rows)}", 42, tone, "mono", "mt")
    text(draw, (55, 745), "Counts are passes retained at the finish.", 27, WHITE)
    text(draw, (55, 786), "Both branches use vehicle response throughout the race.", 24, MUTE)
    return image


def defense_card(grids):
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, W, 5), fill=TEAL)
    text(draw, (53, 63), "DEFENSE  /  PAIRED EVALUATION", 22, TEAL, "bold")
    text(draw, (51, 112), "Defense results across two lineups", 51, WHITE, "bold")
    text(draw, (53, 187), "The second lineup repeats the featured launch geometry with new seeds.", 26, MUTE)
    card(draw, (52, 274, 1548, 651))
    columns = (
        (625, "Faster solo challenger", "challenger_qualified_vs_ego_full", BLUE),
        (965, "Qualified drift defenses", "faster_challenger_clean_drift_hold", TEAL),
        (1332, "Strict winner reversals", "matched_drift_win", ORANGE),
    )
    for x, caption, _, color in columns:
        text(draw, (x, 320), caption, 25, color, "bold", "mt")
    for i, (label, summary) in enumerate(zip(("Frozen varied lineup", "Same-grid seed replication"), grids)):
        y = 415 + i * 112
        rows = list(summary.values())
        draw.line((87, y - 28, 1510, y - 28), fill=GRID)
        text(draw, (87, y + 10), label, 27, WHITE, "bold")
        for x, _, key, color in columns:
            count = sum(row[key] for row in rows)
            text(draw, (x, y), f"{count} / {len(rows)}", 40, color, "mono", "mt")
    text(draw, (55, 733), "Solo pace uses equal starts. Qualified defenses require clean retention under challenge", 24, WHITE)
    text(draw, (55, 772), "with measured drift and rival sideslip within 7°. A strict reversal also requires a clean loss under the cap.", 24, MUTE)
    return image


def outcome(run, defense):
    metrics = run.meta.get("metrics", run.meta)
    status = str(metrics.get("status", run.meta.get("status", "")))
    invalid = {"contact": "Contact", "ego_road": "Ego road exit", "rival_road": "Rival road exit",
               "road": "Road exit", "timeout": "Timed out"}
    if status in invalid:
        return invalid[status]
    if defense:
        winner = metrics.get("gate_winner", run.meta.get("gate_winner"))
        gate_gap = metrics.get("gate_gap_m")
        if winner == "ego":
            return f"Ego first · {gate_gap:+.2f} m" if gate_gap is not None else "Ego finishes first"
        if winner == "rival":
            return f"Rival first · {gate_gap:+.2f} m" if gate_gap is not None else "Rival finishes first"
    else:
        if metrics.get("gate_lead"):
            return "Pass retained"
        if metrics.get("first_pass_s") is not None:
            return "Pass not retained"
        if status == "gate":
            return "No confirmed pass"
    return f"Final center lead {run.gap[-1]:+.2f} m"


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("perception", "attack", "defense", "reveal", "recovery"))
    parser.add_argument("output", type=Path, help="MP4 output path. A poster JPG is saved alongside it.")
    parser.add_argument("episodes", type=Path, nargs="+", help="One perception run or ordered race pairs.")
    parser.add_argument("--name", action="append", help="Name for each race run, in input order.")
    parser.add_argument("--caption", action="append", help="English caption for each replay pair.")
    parser.add_argument("--detail", action="append", help="Additional caption below the charts for each replay pair.")
    parser.add_argument("--poster-time", type=float, help="Simulation time for the first replay's poster.")
    parser.add_argument("--hold", type=float, default=1.8, help="Hold the final frame of each replay (s).")
    parser.add_argument("--perception-summary", type=Path, help="Add held-out perception results to the film.")
    parser.add_argument("--attack-summary", type=Path, help="Add the matched attack results from episodes.csv.")
    parser.add_argument("--reveal-summary", action="append", type=Path,
                        help="Reveal summary JSON. Pass both deadlines for the comparison card.")
    parser.add_argument("--defense-summary", action="append", type=Path,
                        help="Defense summary JSON. Give the frozen varied lineup then seed replication.")
    parser.add_argument("--recovery-summary", type=Path, help="Add aggregate matched recovery diagnostics.")
    return parser


def write_video(output, scenes, hold, poster_time, closing=None, intro_hold=0.):
    output.parent.mkdir(parents=True, exist_ok=True)
    first = scenes[0]
    if poster_time is None:
        poster_time = min(first.horizon, max(.5, first.horizon * .72))
    poster = first(np.clip(poster_time, 0., first.horizon))
    temporary = output.with_suffix(".encoding.mp4")
    ffmpeg = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
              "-pixel_format", "rgb24", "-video_size", f"{W}x{H}", "-framerate", str(FPS),
              "-i", "-", "-an", "-c:v", "libx264", "-threads", "4", "-preset", "fast",
              "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
    with subprocess.Popen(ffmpeg, stdin=subprocess.PIPE) as process:
        for index, scene in enumerate(scenes):
            if index == 0 and intro_hold > 0:
                frame = scene(0.).tobytes()
                for _ in range(round(intro_hold * FPS)):
                    process.stdin.write(frame)
            duration = max(7., scene.horizon * 1.65)
            pause = getattr(scene, "pause_at", None)
            for t in np.linspace(0, scene.horizon, round(duration * FPS)):
                if pause is not None and t >= pause:
                    paused_frame = scene(pause).tobytes()
                    for _ in range(round(1.2 * FPS)):
                        process.stdin.write(paused_frame)
                    pause = None
                frame = scene(t).tobytes()
                process.stdin.write(frame)
            for _ in range(round(hold * FPS)):
                process.stdin.write(frame)
        if closing is not None:
            frame = closing.tobytes()
            for _ in range(round(4.5 * FPS)):
                process.stdin.write(frame)
        process.stdin.close()
        if process.wait():
            raise RuntimeError(f"Could not encode {output}")
    temporary.replace(output)
    poster.save(output.with_suffix(".jpg"), quality=93)


def main():
    parser = build_parser()
    args = parser.parse_args()
    runs = [RecordedRun(path) for path in args.episodes]
    bend = Bend()
    if args.mode == "perception":
        if len(runs) != 1:
            parser.error("perception requires one recorded episode")
        caption = (args.caption or ["Simulated road appearance and vehicle response update the onboard map."])[0]
        scenes = [PerceptionReplay(bend, runs[0], caption)]
    elif args.mode == "recovery":
        if len(runs) != 3:
            parser.error("recovery requires the feedback, immediate-grip and open-loop episodes")
        scenes = [RecoveryReplay(bend, runs)]
    elif args.mode == "reveal":
        if len(runs) != 2 or not args.reveal_summary or len(args.reveal_summary) != 2:
            parser.error("reveal requires the forward and contact episodes and both reveal summaries")
        grids = [json.loads(path.read_text()) for path in args.reveal_summary]
        run = runs[0].meta
        opponent = "inside" if run["style"] < 0 else "outside"
        details = next(row for grid in grids for row in grid
                       if (row["seed"], row["surface"], row["opponent"], row["reveal_s"])
                       == (run["seed"], run["surface"], opponent, run["reveal_s"]))
        scenes = [RevealReplay(bend, runs, details)]
    else:
        if len(runs) % 2:
            parser.error("attack and defense require complete pairs")
        labels = args.name or ["Full racing agent", "Comparison"] * (len(runs) // 2)
        if len(labels) != len(runs):
            parser.error("provide one name per episode")
        captions = args.caption or ["Both arms use the same road and initial conditions."] * (len(runs) // 2)
        if len(captions) != len(runs) // 2:
            parser.error("provide one caption per episode pair")
        details = args.detail or [""] * (len(runs) // 2)
        if len(details) != len(runs) // 2:
            parser.error("provide a detail caption or empty string for each replay pair")
        defense = args.mode == "defense"
        scenes = [RaceReplay(bend, runs[i:i + 2], labels[i:i + 2],
                             [outcome(run, defense) for run in runs[i:i + 2]], captions[i // 2],
                             defense, details[i // 2])
                  for i in range(0, len(runs), 2)]
        opening_drifts = runs[0].meta.get("drift_intervals", [])
        if defense and opening_drifts:
            scenes[0].pause_at = sum(opening_drifts[0]) / 2
    closing = None
    if args.mode == "reveal":
        closing = reveal_card(grids)
    if args.perception_summary:
        closing = heldout_card(json.loads(args.perception_summary.read_text()))
    if args.recovery_summary:
        closing = recovery_card(json.loads(args.recovery_summary.read_text()))
    if args.defense_summary:
        if len(args.defense_summary) != 2:
            parser.error("defense summary requires both the varied lineup and seed replication")
        closing = defense_card([json.loads(path.read_text()) for path in args.defense_summary])
    if args.attack_summary:
        with args.attack_summary.open(newline="") as file:
            closing = attack_grid_card(list(csv.DictReader(file)), args.attack_summary.parent)
    write_video(args.output, scenes, args.hold, args.poster_time, closing,
                intro_hold=1.1 if args.mode in ("attack", "reveal") else 0.)


if __name__ == "__main__":
    main()
