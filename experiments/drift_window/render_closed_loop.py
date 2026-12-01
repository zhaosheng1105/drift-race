"""Synchronize the paired closed-loop traces in an English-language MP4."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from model import Bend
from render_race_study import BG, FAIL, FPS, GRAY, GREEN, H, INK, LINE, MUTED, PLAIN, TEAL, W
from render_race_study import CoursePanel, dashed, header, label, phase_at, text


ARMS = ("both", "rival_only", "ability_only", "neither")
NAMES = ("Both on", "Rival only", "Friction only", "Both fixed")
LABELS = ("Reactive rival + friction update", "Reactive rival + fixed friction",
          "Fixed rival + friction update", "Fixed rival + fixed friction")
COLORS = ("#196e60", "#9e4c2b", "#375892", "#665179")
CASES = ("wet", "wet_stronger", "wet_later", "dry")
CASETITLES = ("Representative wet", "Lower friction", "Wet segment later", "Uniformly dry")
MODES = {
    "grip": ("Grip", "#3c72a8"),
    "drift": ("Drift reference", "#a94b36"),
    "switch_drift": ("Switch-side drift", "#8b3f72"),
    "wait": ("Wait", "#b37e29"),
    "recover": ("Recover", "#1a8278"),
}
PANELS = [(52, 153, 784, 462), (816, 153, 1548, 462),
          (52, 488, 784, 797), (816, 488, 1548, 797)]
HOLD, THRESHOLD = .40, .52


def canvas():
    image = Image.new("RGB", (W, H), BG)
    return image, ImageDraw.Draw(image)


def load(folder, case):
    data = json.loads((folder / f"{case}.json").read_text())
    with np.load(folder / f"{case}.npz") as archive:
        traces = []
        for arm in ARMS:
            trace = {key: archive[f"{arm}_{key}"] for key in
                     ("t", "ego", "rival", "progress", "mu", "estimate", "block")}
            trace["stations"] = trace["progress"]
            trace["gap"] = trace["progress"][:, 0] - trace["progress"][:, 1]
            traces.append(trace)
    results = [data["arms"][arm] for arm in ARMS]
    return data["scenario"], traces, results


def status(result):
    if result["retained_pass"]:
        return "Pass retained", GREEN, "#e0f1e8"
    if result["status"] == "contact":
        return "Contact", FAIL, "#f6e6e2"
    if result["status"] in ("ego_road", "rival_road"):
        return "Road exit", FAIL, "#f6e6e2"
    if result["status"] != "gate":
        return "Timed out", MUTED, "#e9edf1"
    if result["end_gap"] < THRESHOLD:
        return "No clear lead", MUTED, "#e9edf1"
    if result["lead_held_at_end_s"] < HOLD:
        return "Lead too brief", "#905721", "#f7eddd"
    return "Exit sideslip high", "#905721", "#f7eddd"


def overview():
    image, draw = canvas()
    header(draw, "L KARTING  /  CLOSED-LOOP COMPARISON", "Reacting to the defender and the road",
           "All four arms share the initial state and road. The defender blocks in response to the attacker's approach.")
    draw.rounded_rectangle((52, 157, 1548, 655), radius=24, fill=PLAIN, outline=LINE, width=2)
    xstarts = (395, 955)
    for x, name in zip(xstarts, ("Friction from vehicle response", "Friction fixed at 0.75")):
        text(draw, (x + 250, 226), name, 34, INK, True, "mm")
    for y, description in ((335, "Reactive prediction"), (514, "Fixed rival forecast")):
        text(draw, (94, y), description, 25, MUTED, True, "lm")
    cards = ((0, 0, 0), (0, 1, 1), (1, 0, 2), (1, 1, 3))
    for rr, cc, idx in cards:
        x, y = xstarts[cc], 273 + 178 * rr
        draw.rounded_rectangle((x, y, x + 495, y + 129), radius=16, fill=BG, outline=LINE, width=2)
        draw.rounded_rectangle((x + 22, y + 24, x + 30, y + 106), radius=4, fill=COLORS[idx])
        text(draw, (x + 49, y + 25), NAMES[idx], 28, COLORS[idx], True)
        text(draw, (x + 49, y + 77), LABELS[idx], 22, MUTED)
    text(draw, (55, 696), "Pass criteria", 26, INK, True)
    text(draw, (55, 746), "At the shared 47.4 m finish, the whole car must be ahead with a center lead ≥ 0.52 m for ≥ 0.40 s.", 26)
    text(draw, (55, 797), "Both cars must stay on track without contact. Attacker sideslip at the finish must be within ±7.25°.", 26)
    return image


class ReplayCourse(CoursePanel):
    def __init__(self, bend, box, gate, patch):
        x, y, _, _ = box
        self.shift = np.array([110, 7])
        self.focus = np.array([x + 366, y + 180])
        super().__init__(bend, box, gate, patch)

    def transform(self, points):
        native = super().transform(points)
        return self.focus + 1.10 * (native - self.focus) + self.shift

    def car(self, draw, state, color):
        x, y = self.transform(state[:2])
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=color, width=2)
        super().car(draw, state, color)


def replay(t, scenario, courses, traces, results, held):
    image, draw = canvas()
    header(draw, "01  /  FOUR SYNCHRONIZED REPLAYS", "Four strategies on the same wet road",
           f"Teal marks the wet segment (μ = {scenario['low']:.2f}). The rival is gray. The black line marks the finish.")
    for idx, (course, trace, result, box) in enumerate(zip(courses, traces, results, PANELS)):
        end = t >= result["end_t"] - 1e-8
        chip = status(result) if end else None
        if chip:
            chip = (*chip, 17, 138)
        course.backdrop(draw, LABELS[idx], COLORS[idx], chip)
        course.run(draw, trace, t, COLORS[idx])
        i = phase_at(trace, t)
        decision = result["decisions"][min(int((t + 1e-8) / .18), len(result["decisions"]) - 1)]
        name, color = MODES[decision["mode"]]
        x0, y0, _, _ = box
        text(draw, (x0 + 26, y0 + 74), name, 21, color, True)
        readings = (("Estimated μ", f"{trace['estimate'][i, 0]:.2f}"),
                    ("Center lead", f"{trace['gap'][i]:+.2f} m"),
                    ("Lead held", f"{held[idx][i]:.2f} s"),
                    ("Ego sideslip", f"{np.rad2deg(trace['ego'][i, 5]):+.1f}°"))
        for row, (metric, value) in enumerate(readings):
            y = y0 + 121 + row * 38
            text(draw, (x0 + 26, y), metric, 18, MUTED)
            text(draw, (x0 + 176, y), value, 20, INK, True)
    text(draw, (55, 835), f"Simulation time  {t:.2f} s", 25, INK, True)
    text(draw, (1545, 836), "Mode labels show the current planner choice.", 22, MUTED, anchor="rt")
    return image


def axes(draw, card, title, ylimits, levels, xmax):
    x0, y0, x1, y1 = card
    draw.rounded_rectangle(card, radius=20, fill=PLAIN, outline=LINE, width=2)
    text(draw, (x0 + 23, y0 + 13), title, 24, INK, True)
    left, right, top, bottom = x0 + 64, x1 - 26, y0 + 59, y1 - 38

    def x(v):
        return left + np.asarray(v) * (right - left) / xmax

    def y(v):
        return bottom - (np.asarray(v) - ylimits[0]) * (bottom - top) / (ylimits[1] - ylimits[0])

    for v in levels:
        draw.line((left, float(y(v)), right, float(y(v))), fill=LINE)
        text(draw, (left - 11, float(y(v))), f"{v:g}", 15, MUTED, anchor="rm")
    for v in range(6):
        draw.line((float(x(v)), top, float(x(v)), bottom), fill=LINE)
        text(draw, (float(x(v)), bottom + 9), f"{v} s", 16, MUTED, anchor="mt")
    return x, y, top, bottom


def points(x, y):
    return [tuple(p) for p in np.column_stack((x, y))]


def plotted(draw, x, y, t, tt, values, color, broken=False, thick=4):
    mask = tt <= t + 1e-8
    xy = points(x(tt[mask]), y(values[mask]))
    if len(xy) < 2:
        return
    if broken:
        dashed(draw, xy, color, thick, period=13)
    else:
        draw.line(xy, fill=color, width=thick, joint="curve")


def timing(draw, x, top, bottom, time, color=GRAY):
    xpos = float(x(time))
    draw.line((xpos, top, xpos, bottom), fill=color, width=2)


def legend(draw, x, y, caption, color):
    draw.line((x, y + 11, x + 30, y + 11), fill=color, width=4)
    text(draw, (x + 40, y), caption, 18, MUTED)


def telemetry(t, traces, results, end):
    image, draw = canvas()
    header(draw, "02  /  FRICTION FEEDBACK AND CENTER LEAD", "Waiting before choosing how to pass",
           "The full planner estimates friction from speed, yaw and sideslip. The four lead traces share a time axis.")
    tr = traces[0]
    x, y, top, bottom = axes(draw, (52, 152, 1548, 372), "Local friction μ with both updates on",
                             (.40, .875), (.45, .60, .75), end)
    legend(draw, 947, 169, "True μ", "#1e728c")
    legend(draw, 1080, 169, "Estimated mean", COLORS[0])
    legend(draw, 1292, 169, "20–80% quantiles", "#b5dccc")
    mask = tr["t"] <= t + 1e-8
    xx = x(tr["t"][mask])
    if len(xx) > 1:
        limits = tr["estimate"][mask]
        band = points(xx, y(limits[:, 1])) + points(xx[::-1], y(limits[::-1, 2]))
        draw.polygon(band, fill="#d2e9e0")
    draw.line((float(x(0)), float(y(.75)), float(x(end)), float(y(.75))), fill="#a2aeb6", width=1)
    plotted(draw, x, y, t, tr["t"], tr["mu"][:, 0], "#1e728c", True)
    plotted(draw, x, y, t, tr["t"], tr["estimate"][:, 0], COLORS[0])
    timing(draw, x, top, bottom, t)

    x, y, top, bottom = axes(draw, (52, 391, 1548, 630), "Ego center lead Δs (m)",
                             (-1.45, 1.05), (-1.25, -.75, 0, .52, 1), end)
    for xpos, name, color in zip((742, 918, 1110, 1318), NAMES, COLORS):
        legend(draw, xpos, 411, name, color)
    for trace, color in zip(traces, COLORS):
        plotted(draw, x, y, t, trace["t"], trace["gap"], color)
    timing(draw, x, top, bottom, t)

    draw.rounded_rectangle((52, 647, 1548, 828), radius=20, fill=PLAIN, outline=LINE, width=2)
    text(draw, (75, 664), "Planner mode", 24, INK, True)
    for xpos, key in zip((930, 1075, 1220, 1380), ("wait", "grip", "drift", "recover")):
        name, color = MODES[key]
        legend(draw, xpos, 664, name, color)
    px = lambda v: 237 + v / end * (1518 - 237)
    for idx, result in enumerate(results):
        yrow = 705 + 27 * idx
        text(draw, (76, yrow + 7), NAMES[idx], 18, COLORS[idx], True, "lm")
        draw.rounded_rectangle((px(0), yrow, px(end), yrow + 15), radius=5, fill=BG)
        timeline = result["decisions"]
        ends = [m["t"] for m in timeline[1:]] + [result["end_t"]]
        for segment, stop in zip(timeline, ends):
            if segment["t"] >= min(t, result["end_t"]):
                break
            color = MODES[segment["mode"]][1]
            draw.rectangle((px(segment["t"]), yrow, px(min(stop, t)), yrow + 15), fill=color)
    text(draw, (55, 854), f"Simulation time  {t:.2f} s", 24, INK, True)
    text(draw, (1545, 857), "Retention also depends on whole-car clearance, lead duration and exit sideslip.", 20, MUTED, anchor="rt")
    return image


def scoreboard(cases):
    image, draw = canvas()
    header(draw, "03  /  FOUR CONDITIONS  /  16 PAIRED TRIALS", "Passing outcomes depend on the condition",
           "Each row shares the road and opponent parameters. All columns use the same planner and action library.")
    cols = (561, 827, 1093, 1359)
    draw.rounded_rectangle((52, 155, 1548, 649), radius=22, fill=PLAIN, outline=LINE, width=2)
    for x, name, tone in zip(cols, NAMES, COLORS):
        text(draw, (x, 195), name, 25, tone, True, "mm")
    for idx, ((case, _, results), name) in enumerate(zip(cases, CASETITLES)):
        y = 252 + 83 * idx
        draw.line((78, y - 30, 1523, y - 30), fill=LINE, width=1)
        text(draw, (79, y), name, 22, INK, True)
        text(draw, (80, y + 28), f"μ = {case['low']:.2f}", 18, MUTED)
        for x, result in zip(cols, results):
            caption, color, fill = status(result)
            label(draw, (x, y + 15), caption, color, fill, 20, 170)
    for idx, (x, color) in enumerate(zip(cols, COLORS)):
        count = sum(results[idx]["retained_pass"] for _, _, results in cases)
        text(draw, (x, 615), f"{count} / {len(cases)}", 29, color, True, "mm")
    text(draw, (80, 615), "Retained passes", 23, INK, True, "lm")
    main = cases[0][2][0]
    text(draw, (55, 697), f"Representative wet case, both on  ·  Lead {main['end_gap']:.2f} m  ·  Held for {main['lead_held_at_end_s']:.2f} s"
         f"  ·  Exit sideslip {abs(main['end_beta_deg']):.1f}°", 25, INK, True)
    text(draw, (55, 747), "The representative wet case was used in development. Three additional conditions test transfer.", 23, MUTED)
    return image


def lead_hold(folder, traces):
    with np.load(folder / "wet.npz") as archive:
        durations = []
        for arm, trace in zip(ARMS, traces):
            good = (trace["gap"] >= THRESHOLD) & (archive[f"{arm}_full_clearance"] > 0)
            start_index = np.maximum.accumulate(np.where(good, -1, np.arange(len(good)))) + 1
            start_index = np.minimum(start_index, len(good) - 1)
            durations.append(np.where(good, trace["t"] - trace["t"][start_index], 0))
    return durations


def render(folder, output):
    cases = [load(folder, case) for case in CASES]
    scenario, traces, results = cases[0]
    held = lead_hold(folder, traces)
    last = max(result["end_t"] for result in results)
    patch = {"start": scenario["patch_start"], "end": scenario["patch_end"]}
    bend = Bend()
    courses = [ReplayCourse(bend, box, 47.4, patch) for box in PANELS]
    first_frame, last_frame = overview(), scoreboard(cases)
    output.parent.mkdir(parents=True, exist_ok=True)
    args = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{W}x{H}", "-framerate", str(FPS), "-i", "-", "-an", "-c:v",
            "libx264", "-threads", "4", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags",
            "+faststart", str(output)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as process:
        for _ in range(5 * FPS):
            process.stdin.write(first_frame.tobytes())
        replay_frame = lambda t: replay(t, scenario, courses, traces, results, held)
        tele_frame = lambda t: telemetry(t, traces, results, last)
        for make, seconds in ((replay_frame, 14), (tele_frame, 9)):
            for t in np.linspace(0., last, seconds * FPS):
                process.stdin.write(make(t).tobytes())
            frame = make(last).tobytes()
            for _ in range(2 * FPS):
                process.stdin.write(frame)
        last_pixels = last_frame.tobytes()
        for _ in range(7 * FPS):
            process.stdin.write(last_pixels)
        process.stdin.close()
        if process.wait():
            raise RuntimeError("FFmpeg failed to encode the closed-loop video")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.results, args.output)


if __name__ == "__main__":
    main()
