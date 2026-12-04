"""Make short English replays from archived vehicle poses. Run with --help for input formats."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from render_films import BG, GRID, H, RIVAL, TEAL, W, WHITE
from render_films import Bend, TrackView, car_corners, font, polygon, text, tuples

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path("agent_racing/results")
FPS = 24
TONES = (TEAL, TEAL, TEAL)


@dataclass(frozen=True)
class Episode:
    source: Path
    arm: str = ""
    label: str = ""
    result: str = ""
    map_layer: str = "truth"


class ReplayRun:
    def __init__(self, episode):
        self.episode = episode
        path = episode.source
        sidecar = path.with_suffix(".json")
        metadata = json.loads(sidecar.read_text()) if sidecar.exists() else {}
        branch = {}
        for section in ("arms", "methods", "branches"):
            branch = metadata.get(section, {}).get(episode.arm, branch)
        self.meta = {**metadata, **branch}
        prefix = f"{episode.arm}_" if episode.arm else ""
        with np.load(path, allow_pickle=False) as source:
            self.data = {key.removeprefix(prefix): source[key] for key in source.files if key.startswith(prefix)}
        self.t = self.data["t"]
        self.end = float(self.t[-1])
        for name, column in (("ego", 0), ("rival", 1)):
            if "q_" + name not in self.data:
                stations = self.data.get("progress", self.data.get("stations"))
                self.data["q_" + name] = stations[:, column:column + 1]
        from surface import LATERALS, STATIONS
        if "truth_grid" not in self.data:
            scenario = metadata.get("patch", metadata.get("scenario", {}))
            start = scenario.get("start", scenario.get("patch_start", 0.))
            end = scenario.get("end", scenario.get("patch_end", 0.))
            mu = np.where((STATIONS >= start) & (STATIONS <= end), scenario.get("low", .48), .75)
            self.data["truth_grid"] = np.broadcast_to(mu[:, None], (len(STATIONS), len(LATERALS)))

    def index(self, t, key="t"):
        return max(0, int(np.searchsorted(self.data[key], t, side="right") - 1))

    def pose(self, name, t):
        rows = self.data[name]
        i = self.index(t)
        j = min(i + 1, len(rows) - 1)
        if i == j:
            return rows[i]
        alpha = np.clip((t - self.t[i]) / (self.t[j] - self.t[i]), 0., 1.)
        delta = rows[j] - rows[i]
        delta[2] = np.arctan2(np.sin(delta[2]), np.cos(delta[2]))
        return rows[i] + alpha * delta


class Track(TrackView):
    def __init__(self, bend, bounds, runs, begin, end, finish):
        self.bounds = bounds
        self.begin = begin
        # Restrict the map extent to the playback window. Interpolation still uses the archived states.
        active = []
        for run in runs:
            cropped = object.__new__(ReplayRun)
            cropped.t, cropped.end = run.t, run.end
            cropped.data = {key: run.data[key] for key in ("q_ego", "q_rival")}
            first, last = run.index(begin), max(run.index(begin), run.index(end))
            cropped.t = cropped.t[first:last + 1]
            cropped.data = {key: array[first:last + 1] for key, array in cropped.data.items()}
            cropped.data["t"] = cropped.t
            active.append(cropped)
        selected_end = max(float(np.max(run.data["q_ego"][:, 0])) for run in active)
        self.show_finish = finish <= selected_end + .55
        super().__init__(bend, bounds, active, finish=finish if self.show_finish else selected_end, padding=(36, 44))

    def paint(self, draw, run, t, start, tone):
        self.base(draw)
        layer = run.episode.map_layer
        if layer == "truth":
            self.terrain(draw, run.data["truth_grid"])
        elif layer == "sensor":
            k = run.index(t, "sensor_t")
            self.sensor(draw, run.data["sensor_mean"][k], run.data["sensor_visible"][k],
                        run.data.get("sensor_blocked", [None] * len(run.data["sensor_t"]))[k])
        self.boundaries(draw, gate=self.show_finish)
        a, b = run.index(start), run.index(t)
        for name, color in (("rival", RIVAL), ("ego", tone)):
            path = self.xy(run.data[name][a:b + 1, :2])
            if len(path) > 1:
                faded = "#8397ab" if name == "rival" else "#459487"
                draw.line(tuples(path), fill=faded, width=3)
            self.mark(draw, run.pose(name, t), color)

    def mark(self, draw, state, color):
        corners = self.xy(car_corners(state)[[0, 1, 3, 2]])
        center = corners.mean(axis=0)
        nose = corners[2:].mean(axis=0)
        # White outline and center glow preserve the physical footprint at small display sizes.
        x, y = center
        radius = max(18., np.linalg.norm(nose - center) * 1.22)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=3)
        polygon(draw, corners, color, WHITE, 2)
        draw.line(tuples([center, nose]), fill=BG, width=3)


def fit_text(draw, point, value, limit, size, color=WHITE):
    while draw.textlength(value, font=font(size, "bold")) > limit and size > 27:
        size -= 2
    text(draw, point, value, size, color, "bold")



class Film:
    def __init__(self, title, episodes, start=None, end=None, event=None, poster=None,
                 track=None, min_playback=7.125):
        self.title = title
        self.runs = [ReplayRun(episode) for episode in episodes]
        self.start = max(run.t[0] for run in self.runs) if start is None else start
        self.end = max(run.end for run in self.runs) if end is None else end
        if self.end <= self.start:
            raise ValueError("Replay end must follow its start.")
        self.event = event
        self.poster = poster
        self.min_playback = min_playback
        width = (W - 56 - 18 * (len(episodes) - 1)) // len(episodes)
        self.cards = [(28 + i * (width + 18), 123, 28 + i * (width + 18) + width, 848)
                      for i in range(len(episodes))]
        known_tracks = {run.meta.get("track") for run in self.runs if run.meta.get("track")}
        if len(known_tracks) > 1 or (track and known_tracks and track not in known_tracks):
            raise ValueError("A comparison must use one common track.")
        track = track or next(iter(known_tracks), "lkarting")
        if track == "moscow":
            from decision_track import HoldoutBend
            bend = HoldoutBend()
        elif track == "lkarting":
            bend = Bend()
        else:
            raise ValueError(f"No render geometry registered for {track}")
        finish = self.runs[0].meta.get("gate_station", 47.4)
        self.views = [Track(bend, (x0 + 9, y0 + 72, x1 - 9, y1 - 14),
                            self.runs, self.start, self.end, finish)
                      for x0, y0, x1, y1 in self.cards]


    def render(self, t, results=False, event_title=None):
        image = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(image)
        fit_text(draw, (35, 35), event_title or self.title, W - 70, 57)
        for view, run, box, tone in zip(self.views, self.runs, self.cards, TONES):
            x0, y0, x1, _ = box
            draw.rounded_rectangle(box, radius=20, fill="#162536", outline=GRID, width=2)
            heading = run.episode.result if results and run.episode.result else run.episode.label
            fit_text(draw, (x0 + 23, y0 + 20), heading, x1 - x0 - 46, 42, TEAL if results else WHITE)
            view.paint(draw, run, min(t, run.end), self.start, tone)
        return image

    def write(self, output):
        output = output.with_suffix(".mp4")
        output.parent.mkdir(parents=True, exist_ok=True)
        target = output.with_suffix(".encoding.mp4")
        frames = min(360, max(round(self.min_playback * FPS), round((self.end - self.start) * FPS * 1.85)))
        timeline = np.linspace(self.start, self.end, frames)
        command = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
                   "-threads", "2", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(target)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            def hold(frame, count):
                pixels = frame.tobytes()
                for _ in range(count):
                    process.stdin.write(pixels)

            hold(self.render(self.start), 29)
            pending = self.event
            for t in timeline:
                if pending and t >= pending[0]:
                    hold(self.render(pending[0], event_title=pending[1]), 21)
                    pending = None
                process.stdin.write(self.render(t).tobytes())
            hold(self.render(self.end, results=True), 58)
            process.stdin.close()
            if process.wait():
                raise RuntimeError(f"Unable to encode {target}")
        target.replace(output)
        time = self.poster if self.poster is not None else self.start + .62 * (self.end - self.start)
        self.render(time).save(output.with_suffix(".jpg"), quality=94)
        print(output, *(f"{run.episode.source}#{run.episode.arm}" for run in self.runs), sep="\n")


def archive(path, arms, labels, outcomes, layers=None):
    layers = layers or ["truth"] * len(arms)
    return [Episode(ROOT / path, arm, label, result, layer)
            for arm, label, result, layer in zip(arms, labels, outcomes, layers)]


def moving_pair(case, arms, labels, results):
    case_root = ROOT / RESULTS / "moving" / case
    return [Episode(case_root / f"{arm}.npz", label=label, result=result)
            for arm, label, result in zip(arms, labels, results)]


def presets():
    attack = RESULTS / "attack"
    perception = attack / "inner_inside_4441_full.npz"
    reveal = RESULTS / "reveal_early"
    defense = RESULTS / "defense_v2_replicate"
    recovery = RESULTS / "recovery_race"
    return {
        "exit-check": ("Evaluating the exit",
                       archive(RESULTS / "decision/evaluation/outer_outside_6727/recovery_aware.npz",
                               ("",), ("Checks for recovery",), ("Lead held",))
                       + archive(RESULTS / "decision/evaluation/outer_outside_6727/conventional.npz",
                                 ("",), ("Scores the pass",), ("Finishes behind",)),
                       {"event": (1.4, "Exit plan takes over"), "poster": 2.9}),
        "decision-grip": ("When grip wins",
                          moving_pair("evaluation/inner_inside_8219", ("grip", "drift"),
                                      ("Choose grip", "Try a slide"), ("Lead held", "Contact")),
                          {"start": 2.05, "event": (3.36, "Two choices here"),
                           "poster": 4.22}),
        "decision-drift": ("Sliding to keep the lead",
                           moving_pair("evaluation/inner_inside_8803", ("drift", "grip"),
                                       ("Manage the slide", "Grip plan"), ("Lead held", "Leaves the road")),
                           {"start": 1.55, "event": (2.8, "Two choices here"),
                            "poster": 3.73}),
        "decision-entry": ("Two ways through the same bend",
                           moving_pair("pilot/inner_inside_301", ("drift", "grip"),
                                       ("Manage the slide", "Grip plan"), ("Pass held", "Pass held")),
                           {"start": 2.66, "event": (3.36, "Two choices here"),
                            "poster": 4.23, "min_playback": 5.0}),
        "passing": ("Making a pass around the bend",
                    archive("study_results/final/s32.15_gap1.70.npz", ("drift_race", "open_nlp"),
                            ("Drift2Race", "General planner"), ("Pass completed", "No pass")), {}),
        "perception": ("Spotting a wet lane ahead",
                       archive(perception, ("", ""), ("Actual road", "What our car sees"),
                               ("Actual road", "Wet lane spotted"), ("truth", "sensor")),
                       {"end": 2.3, "poster": .8}),
        "reveal": ("Seeing the wet road changes the pass",
                   [Episode(ROOT / reveal / f"inner_outside_4651_{suffix}.npz", label=label, result=result)
                    for suffix, label, result in (("full", "Road preview", "Lead held"),
                                                   ("contact", "Tire feedback only", "Lead too brief"))],
                   {"event": (.28, "Road preview turns on"), "poster": 3.6}),
        "attack": ("Picking a passing line on a wet bend",
                   [Episode(ROOT / attack / f"{side}_inside_4021_full.npz", label=label, result=result)
                    for side, label, result in (("inner", "Inside lane wet", "Pass completed"),
                                                 ("outer", "Outside lane wet", "No pass"))],
                   {"poster": 2.75}),
        "agent-defense": ("Keeping the lead under pressure",
                          [Episode(ROOT / defense / f"defense_rep_outside_5067_{arm}.npz", label=label,
                                   result=result)
                           for arm, label, result in (("full", "Drift allowed", "Clear lead at finish"),
                                                       ("grip", "Sliding limited", "Narrow lead at finish"))],
                          {"poster": 1.4}),
        "recovery-agent": ("Recovering after a sudden shove",
                           [Episode(ROOT / recovery / f"attack_v2_inner_outside_4229_full_recovery_01_{arm}.npz",
                                    label=label, result=result)
                            for arm, label, result in (
                                ("feedback", "Steers to recover", "Pass held"),
                                ("immediate_grip", "Limits the slide", "Pass held"),
                                ("open", "Keeps old inputs", "Leaves the road"))],
                           {"start": 3.67, "event": (3.95, "Same shove"), "poster": 4.51}),
        "recovery": ("Controlling the slide after a pass",
                     archive("study_results/recovery/recovery_01.npz", ("feedback", "immediate_grip", "open"),
                             ("Manages the slide", "Limits the slide", "Keeps old inputs"),
                             ("Recovers first", "Recovers later", "Leaves the road")),
                     {"start": 2.60, "event": (2.965, "Same shove"), "poster": 3.24}),
        "envelope": ("How much slide helps the pass?",
                     archive("grip_ablation_results/wet.npz", ("both", "grip_envelope"),
                             ("Drift allowed", "Sliding limited"), ("Lead held", "No pass")), {}),
        "defense": ("Adjusting to the car ahead",
                    archive("closed_loop_results/wet.npz", ("both", "neither"),
                            ("Adapts to road and rival", "Keeps its first estimates"),
                            ("Lead held", "No pass")), {}),
        "preview": ("What changes with a wet-road notice?",
                    archive("study_results/perception/surface_00.npz", ("informed", "stale"),
                            ("Gets a road update", "Keeps the old map"), ("Pass completed", "Leaves the road")),
                    {"event": (.40, "Wet-road notice")}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    preset = sub.add_parser("preset", help="Render an existing website replay from its audited archive.")
    preset.add_argument("name", choices=presets())
    preset.add_argument("output", type=Path)
    compare = sub.add_parser("compare", help="Replay one to three paired NPZ files on a common clock.")
    compare.add_argument("output", type=Path)
    compare.add_argument("traces", type=Path, nargs="+")
    compare.add_argument("--title", required=True)
    compare.add_argument("--label", action="append", required=True, help="One short heading per trace.")
    compare.add_argument("--result", action="append", help="One short final result per trace.")
    compare.add_argument("--map-layer", action="append", choices=("truth", "sensor", "none"))
    compare.add_argument("--track", choices=("lkarting", "moscow"),
                         help="Geometry name. Automatically uses the matching JSON track when recorded.")
    compare.add_argument("--start", type=float)
    compare.add_argument("--end", type=float)
    compare.add_argument("--poster", type=float)
    compare.add_argument("--event", nargs=2, metavar=("TIME", "CAPTION"))
    args = parser.parse_args()
    if args.mode == "preset":
        title, episodes, settings = presets()[args.name]
    else:
        n = len(args.traces)
        results = args.result or [""] * n
        layers = args.map_layer or ["truth"] * n
        if not 1 <= n <= 3 or not (len(args.label) == len(results) == len(layers) == n):
            parser.error("give one to three traces and one of each provided flag per trace")
        episodes = [Episode(path, label=label, result=result, map_layer=layer)
                    for path, label, result, layer in zip(args.traces, args.label, results, layers)]
        event = (float(args.event[0]), args.event[1]) if args.event else None
        title = args.title
        settings = dict(start=args.start, end=args.end, event=event, poster=args.poster, track=args.track)
    Film(title, episodes, **settings).write(args.output)


if __name__ == "__main__":
    main()
