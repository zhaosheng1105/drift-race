"""Render an English comparison of the recorded wet and dry ablation pairs."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DRIFT_WINDOW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DRIFT_WINDOW))

from closed_loop_dynamics import GATE  # noqa: E402
from closed_loop_experiment import GRIP_EXIT  # noqa: E402
from model import Bend  # noqa: E402
from race_rollout import WIDTH, car_corners  # noqa: E402
from render_race_study import FPS, H, W, dashed, phase_at  # noqa: E402
from spatial import PASS_GAP, PASS_HOLD  # noqa: E402

BG = "#0c1520"
PANEL = "#142231"
BORDER = "#2b3d50"
INK = "#f1f6fa"
MUTED = "#adbed1"
GRID = "#314458"
ROAD = "#223448"
PATCH = "#254b57"
OPEN = "#69e2cd"
LIMIT = "#ffbd73"
RIVAL = "#a7b5c5"
CONTACT = "#ff9c9b"
ARMS = ("both", "grip_envelope")
NAMES = ("Open sideslip", "7° sideslip limit")
TONES = (OPEN, LIMIT)
HEADER = ("Representative low grip", "Uniform dry track")
FONT_DIR = Path("/usr/share/fonts/truetype/noto")
VIDEO_STEM = "grip_envelope_comparison_en"
AXIS_END = 6.0


@lru_cache(maxsize=32)
def font(size, bold):
    name = "NotoSans-Bold.ttf" if bold else "NotoSans-Regular.ttf"
    return ImageFont.truetype(str(FONT_DIR / name), size)


def text(draw, xy, value, size, color=INK, bold=False, anchor="lt"):
    draw.text(xy, value, font=font(size, bold), fill=color, anchor=anchor)


def pairs(points):
    return [tuple(point) for point in points]


def panel(draw, box, fill=PANEL):
    draw.rounded_rectangle(box, radius=20, fill=fill, outline=BORDER, width=2)


def center_distance(trace):
    return trace["progress"][:, 0] - trace["progress"][:, 1]


def load_case(folder, name):
    row = json.loads((folder / f"{name}.json").read_text())
    traces = []
    with np.load(folder / f"{name}.npz") as archive:
        for arm in ARMS:
            trace = {field: archive[f"{arm}_{field}"] for field in (
                "t", "ego", "rival", "progress", "full_clearance", "body_gap", "road",
            )}
            clock = trace["t"]
            gap = center_distance(trace)
            good = (gap >= PASS_GAP) & (trace["full_clearance"] > 0.)
            starts = np.maximum.accumulate(np.where(good, -1, np.arange(len(clock)))) + 1
            lead = np.where(good, clock - clock[np.minimum(starts, len(clock) - 1)], 0.)
            beta = np.rad2deg(trace["ego"][:, 5])
            result = row["arms"][arm]
            if trace["body_gap"].min() < 0.:
                status = "contact"
            elif trace["road"].min() < 0.:
                status = "ego_road" if trace["road"][-1, 0] < 0. else "rival_road"
            else:
                status = "gate" if trace["progress"][-1, 0] >= GATE else "time_limit"
            held = status == "gate" and lead[-1] >= PASS_HOLD - 1e-8 and abs(beta[-1]) <= np.rad2deg(GRIP_EXIT)
            np.testing.assert_allclose(
                [clock[-1], gap[-1], lead[-1], beta[-1], max(abs(beta))],
                [result[key] for key in ("end_t", "end_gap", "lead_held_at_end_s", "end_beta_deg",
                                         "max_abs_ego_beta_deg")], rtol=0, atol=1e-10,
            )
            assert status == result["status"] and held == result["retained_pass"]
            assert int(np.count_nonzero(abs(beta) > 7.)) == result["beta_over_limit_samples"]
            trace.update(beta=beta, lead=lead, gap=gap, result=result)
            traces.append(trace)
    return row["scenario"], traces


class TrackMap:
    def __init__(self, bend, box, scenario):
        x0, y0, x1, y1 = box
        station = np.linspace(32.2, 49.2, 500)
        center = bend.center(station, raw=True).T
        tangents = bend.center(station, 1, raw=True).T
        normal = np.c_[-tangents[:, 1], tangents[:, 0]]
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        edges = np.array([center + side * normal * WIDTH / 2. for side in (-1, 1)])
        extent = np.ptp(edges, axis=(0, 1))
        self.scale = min((x1 - x0) / extent[0], (y1 - y0) / extent[1])
        self.mid = (edges.max(axis=(0, 1)) + edges.min(axis=(0, 1))) / 2.
        self.origin = np.array([(x0 + x1) / 2., (y0 + y1) / 2.])
        self.edges = self.transform(edges)
        self.center = self.transform(center)
        self.gate = self.edges[:, np.argmin(abs(station - GATE))]
        self.patch = None
        if scenario["low"] < .75:
            active = (station >= scenario["patch_start"]) & (station <= scenario["patch_end"])
            self.patch = np.vstack((self.edges[0, active], self.edges[1, active][::-1]))

    def transform(self, points):
        return (points - self.mid) * [self.scale, -self.scale] + self.origin

    def paint(self, draw, label_finish=True):
        draw.polygon(pairs(np.vstack((self.edges[0], self.edges[1, ::-1]))), fill=ROAD)
        if self.patch is not None:
            draw.polygon(pairs(self.patch), fill=PATCH)
        for edge in self.edges:
            draw.line(pairs(edge), fill="#637b93", width=2)
        dashed(draw, pairs(self.center), "#48627b", width=2, period=7)
        draw.line(pairs(self.gate), fill=INK, width=3)
        if label_finish:
            x, y = self.gate[np.argmin(self.gate[:, 0])]
            text(draw, (x - 11, y + 1), "Finish", 17, INK, True, "rm")

    def trail(self, draw, states, stop, color, broken=False, width=4):
        indices = np.r_[np.arange(0, stop, 4), stop]
        points = pairs(self.transform(states[indices, :2]))
        if len(points) < 2:
            return
        if broken:
            dashed(draw, points, color, width=width, period=6)
        else:
            draw.line(points, fill=color, width=width, joint="curve")

    def car(self, draw, state, color):
        corners = car_corners(state)[[0, 1, 3, 2]]
        draw.polygon(pairs(self.transform(corners)), fill=color, outline=BG, width=2)
        front = (corners[2] + corners[3]) / 2.
        draw.line(pairs(self.transform(np.stack([state[:2], front]))), fill=BG, width=2)


def status_text(trace, time):
    result = trace["result"]
    end = result["end_t"]
    if time < end - 1e-9:
        return "Running", MUTED
    if result["retained_pass"]:
        return f"Pass held · {end:.3f} s", OPEN
    labels = {
        "contact": ("Contact stop", CONTACT), "ego_road": ("Boundary exit", CONTACT),
        "rival_road": ("Boundary exit", CONTACT), "time_limit": ("Time limit", MUTED),
    }
    if result["status"] == "gate":
        label = "Followed to finish" if result["end_gap"] < 0. else "Lead test failed"
        return f"{label} · {end:.3f} s", LIMIT
    label, color = labels[result["status"]]
    return f"{label} · {end:.3f} s", color


def replay_card(draw, box, course, trace, time, arm):
    x0, y0, x1, _ = box
    color = TONES[arm]
    panel(draw, box)
    text(draw, (x0 + 24, y0 + 22), NAMES[arm], 30, color, True)
    caption, tone = status_text(trace, time)
    edge = x1 - 24
    length = draw.textlength(caption, font=font(18, True)) + 26
    draw.rounded_rectangle((edge - length, y0 + 21, edge, y0 + 54), radius=10, fill=BG)
    text(draw, (edge - 13, y0 + 38), caption, 18, tone, True, "rm")

    index = phase_at(trace, time + 1e-9)
    values = (
        ("CENTER LEAD", f"{trace['gap'][index]:+.3f} m"),
        ("ACTUAL SIDESLIP", f"{trace['beta'][index]:+.2f}°"),
        ("LEAD HELD", f"{trace['lead'][index]:.3f} s"),
    )
    for item, (label, value) in enumerate(values):
        top = y0 + 96 + item * 73
        text(draw, (x0 + 24, top), label, 15, MUTED, True)
        text(draw, (x0 + 24, top + 21), value, 30, INK, True)

    course.paint(draw)
    course.trail(draw, trace["rival"], index, RIVAL, broken=True, width=2)
    course.trail(draw, trace["ego"], index, color, broken=arm == 1)
    course.car(draw, trace["rival"][index], RIVAL)
    course.car(draw, trace["ego"][index], color)
    if trace["result"]["status"] == "contact" and index == len(trace["t"]) - 1:
        x, y = course.transform(trace["ego"][index, :2])
        draw.ellipse((x - 13, y - 13, x + 13, y + 13), outline=CONTACT, width=3)


def chart(draw, box, traces, time, signal, title, ticks, thresholds, guide):
    x0, y0, x1, y1 = box
    panel(draw, box)
    text(draw, (x0 + 24, y0 + 18), title, 24, INK, True)
    text(draw, (x1 - 24, y0 + 24), guide, 17, MUTED, anchor="rt")
    left, right, top, bottom = x0 + 61, x1 - 30, y0 + 65, y1 - 51

    def sx(t):
        return left + np.asarray(t) / AXIS_END * (right - left)

    def sy(value):
        return bottom - (np.asarray(value) - ticks[0]) / (ticks[-1] - ticks[0]) * (bottom - top)

    for value in ticks:
        y = float(sy(value))
        draw.line((left, y, right, y), fill=GRID, width=1)
        text(draw, (left - 11, y), f"{value:g}", 15, MUTED, anchor="rm")
    for value in range(0, int(AXIS_END) + 1):
        x = float(sx(value))
        draw.line((x, top, x, bottom), fill=GRID, width=1)
        text(draw, (x, bottom + 8), f"{value}", 15, MUTED, anchor="mt")
    text(draw, ((left + right) / 2., bottom + 29), "Simulation time (s)", 15, MUTED, anchor="mt")
    for value in thresholds:
        y = float(sy(value))
        dashed(draw, [(x, y) for x in range(left, right + 1, 6)], "#879ab2", width=2, period=2)

    x = float(sx(time))
    draw.line((x, top, x, bottom), fill="#61788f", width=1)
    for arm, trace in enumerate(traces):
        stop = phase_at(trace, time + 1e-9)
        indices = np.r_[np.arange(0, stop, 3), stop]
        xx, yy = sx(trace["t"][indices]), sy(trace[signal][indices])
        points = pairs(np.c_[xx, yy])
        color = TONES[arm]
        if len(points) > 1:
            if arm == 0:
                draw.line(points, fill=color, width=6, joint="curve")
            else:
                dashed(draw, points, color, width=4, period=5)
        px, py = points[-1]
        dot = (px - 4, py - 4, px + 4, py + 4)
        if arm == 0:
            draw.ellipse(dot, fill=color)
        else:
            draw.rectangle(dot, fill=color)


def cover(bend, wet, dry):
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    scenario, wet_traces = wet
    _, dry_traces = dry
    text(draw, (64, 63), "LKARTING  /  MATCHED SIMULATION", 20, OPEN, True)
    text(draw, (60, 154), "Sideslip in a", 78, INK, True)
    text(draw, (60, 247), "defensive overtake", 78, INK, True)
    text(draw, (65, 375), "Open sideslip and a 7° limit", 31, MUTED)
    text(draw, (65, 421), "against a reactive defender", 31, MUTED)

    panel(draw, (922, 61, 1546, 815))
    text(draw, (953, 94), "Ego trajectories in low grip", 26, INK, True)
    text(draw, (953, 134), f"Marked sector drops to μ = {scenario['low']:.2f}", 19, MUTED)
    course = TrackMap(bend, (959, 197, 1510, 698), scenario)
    course.paint(draw)
    for index, (trace, color) in enumerate(zip(wet_traces, TONES)):
        course.trail(draw, trace["ego"], len(trace["t"]) - 1, color, broken=index == 1, width=5)
        course.car(draw, trace["ego"][-1], color)
    for index, (name, color) in enumerate(zip(NAMES, TONES)):
        x = 953 + index * 273
        points = [(v, 757) for v in range(x, x + 33, 4)]
        if index == 0:
            draw.line(points, fill=color, width=5)
        else:
            dashed(draw, points, color, width=4, period=3)
        text(draw, (x + 42, 757), name, 20, INK, anchor="lm")

    wet_result = wet_traces[0]["result"]
    dry_result = dry_traces[0]["result"]
    for box, label, value, detail, comparison in (
        ((64, 568, 464, 775), "LOW GRIP", "Open sideslip held the pass",
         f"{wet_result['lead_held_at_end_s']:.3f} s continuous lead at the finish",
         "7° limit finished behind the defender"),
        ((484, 568, 884, 775), "DRY TRACK", "Open sideslip stopped",
         f"Contact at {dry_result['end_t']:.3f} s",
         "7° limit reached the finish"),
    ):
        panel(draw, box)
        x, y, _, _ = box
        text(draw, (x + 20, y + 28), label, 17, MUTED, True)
        text(draw, (x + 20, y + 70), value, 25, INK, True)
        text(draw, (x + 20, y + 126), detail, 18, MUTED)
        text(draw, (x + 20, y + 157), comparison, 18, LIMIT)
    return image


def scene(bend, data, label, time, courses=None):
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    scenario, traces = data
    text(draw, (52, 31), label, 44, INK, True)
    if scenario["low"] < .75:
        condition = f"μ drops to {scenario['low']:.2f} in the marked sector · μ = 0.75 outside"
    else:
        condition = f"μ = {scenario['low']:.2f} throughout the course"
    text(draw, (53, 94), condition, 23, MUTED)
    text(draw, (1548, 39), f"SIMULATION TIME  {time:.2f} s", 23, INK, True, "rt")
    text(draw, (1548, 94), "Reactive defender in gray", 21, MUTED, anchor="rt")

    boxes = [(52, 145, 787, 485), (813, 145, 1548, 485)]
    if courses is None:
        courses = [TrackMap(bend, (x0 + 254, 220, x1 - 32, 463), scenario) for x0, _, x1, _ in boxes]
    for arm, (box, course, trace) in enumerate(zip(boxes, courses, traces)):
        replay_card(draw, box, course, trace, time, arm)
    chart(draw, (52, 508, 787, 798), traces, time, "beta", "Actual sideslip β (°)",
          (-14., -7., 0., 7., 14.), (-7., 7.), "Dashed lines mark ±7°")
    chart(draw, (813, 508, 1548, 798), traces, time, "lead", "Continuous whole-car lead (s)",
          (0., .2, .4, .6), (.4,), "0.40 s required")
    text(draw, (53, 816), "PASS AT THE 47.4 m FINISH", 17, OPEN, True)
    text(draw, (53, 849), "Whole car ahead with at least 0.52 m center lead for 0.40 s or longer. Finish with |β| at most 7.25°. Contact or boundary exit ends the run.",
         19, MUTED)
    return image


def render(folder, output):
    cases = [load_case(folder, name) for name in ("wet", "dry")]
    bend = Bend()
    image = cover(bend, *cases)
    output.mkdir(parents=True, exist_ok=True)
    image.save(output / f"{VIDEO_STEM}_poster.jpg", quality=94, optimize=True, subsampling=0)
    arguments = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                 "-pixel_format", "rgb24", "-video_size", f"{W}x{H}", "-framerate", str(FPS),
                 "-i", "-", "-an", "-c:v", "libx264", "-threads", "4", "-crf", "18",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output / f"{VIDEO_STEM}.mp4")]
    with subprocess.Popen(arguments, stdin=subprocess.PIPE) as ffmpeg:
        pixels = image.tobytes()
        for _ in range(4 * FPS):
            ffmpeg.stdin.write(pixels)
        for case, heading in zip(cases, HEADER):
            scenario, traces = case
            courses = [TrackMap(bend, (left + 254, 220, right - 32, 463), scenario)
                       for left, right in ((52, 787), (813, 1548))]
            end = max(trace["t"][-1] for trace in traces)
            for time in np.linspace(0., end, 8 * FPS):
                pixels = scene(bend, case, heading, time, courses).tobytes()
                ffmpeg.stdin.write(pixels)
            for _ in range(2 * FPS):
                ffmpeg.stdin.write(pixels)
        ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise RuntimeError("FFmpeg failed to encode the English ablation comparison")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.results, args.output)
