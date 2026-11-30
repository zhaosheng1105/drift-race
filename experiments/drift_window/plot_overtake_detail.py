"""Plot recorded paths, vehicle states, and controls for a paired overtaking case."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np

from model import Bend, CAR_LENGTH, CAR_WIDTH, CarParams, tire_forces
from plot_results import DRIFT_COLOR, GRIP_COLOR, RIVAL_COLOR
from spatial import DRIFT_THRESHOLD, PASS_GAP, START, MovingRival, fastest_reference, slowed_reference
from vehicle_model import longitudinal_dynamics


STYLE = {
    "grip": (GRIP_COLOR, "--", "自车抓地"),
    "drift": (DRIFT_COLOR, "-", "自车漂移"),
    "rival": (RIVAL_COLOR, ":", "对手抓地"),
}
EGO_MODES = ("grip", "drift")
GRID = "#e2e7ec"
REFERENCE = "#9ca8b4"


def xy_footprint(row):
    x, y, heading = row[:3]
    body = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]], dtype=float)
    body *= [CAR_LENGTH / 2, CAR_WIDTH / 2]
    cosine, sine = np.cos(heading), np.sin(heading)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    return body @ rotation.T + [x, y]


def restored_rival(bend, scenario, runs):
    """Recover the shared opponent commands and verify the archived state match."""
    reference, _ = fastest_reference(bend, scenario["width"], scenario["mu"])
    _, trace = slowed_reference(bend, scenario["width"], scenario["mu"], reference, scenario["gap"])
    if trace is None:
        raise RuntimeError("Could not reproduce opponent controls")
    moving = MovingRival(trace, scenario["gap"], scenario["policy"])
    for run in runs.values():
        np.testing.assert_allclose(moving.actual_at(run["t"]), run["rival"], rtol=0, atol=1e-7)
    horizon = max(run["t"][-1] for run in runs.values())
    shifted_times = trace["t"] - moving.start_time
    interior = shifted_times[(shifted_times > 0.) & (shifted_times < horizon)]
    times = np.r_[0., interior, horizon]
    indices = np.searchsorted(shifted_times, times, side="right") - 1
    return {
        "t": times,
        "state": moving.actual_at(times),
        "controls": trace["u"][np.clip(indices, 0, len(trace["u"]) - 1)],
    }


def add_legend(fig, y):
    handles = [Line2D([], [], color=color, linestyle=style, lw=1.8, label=name)
               for color, style, name in STYLE.values()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, y), ncol=3,
               columnspacing=2.5, handlelength=2.6)


def set_heading(fig, title, subtitle):
    fig.text(.082, .968, title, fontsize=18, va="top", fontweight="bold")
    fig.text(.082, .919, subtitle, fontsize=10.0, va="top", color="#52606d")


def time_axis(ax, horizon, pass_time):
    ax.set_xlim(0, horizon + .14)
    ax.xaxis.set_major_locator(MultipleLocator(.5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(color=GRID, linewidth=.7)
    ax.set_axisbelow(True)
    ax.axvline(pass_time, color=REFERENCE, linestyle=(0, (4, 3)), lw=1.0, zorder=1)


def draw_paths(bend, scenario, runs, gate, pass_time, subtitle):
    fig = plt.figure(figsize=(11.4, 9.2))
    fig.subplots_adjust(left=.095, right=.955, top=.825, bottom=.13, hspace=.37, wspace=.15)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.95, 1])
    left = fig.add_subplot(grid[0, 0])
    right = fig.add_subplot(grid[0, 1], sharex=left, sharey=left)
    gap_ax = fig.add_subplot(grid[1, :])

    station = np.linspace(START - .65, gate + .85, 600)
    center = bend.center(station, raw=True).T
    tangent = bend.center(station, 1, raw=True).T
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    road = [center + sign * normal * scenario["width"] / 2 for sign in (-1., 1.)]
    outline = np.concatenate([road[0], road[1][::-1]])
    gate_center = bend.center(gate, raw=True)
    gate_extent = normal[np.argmin(abs(station - gate))] * scenario["width"] / 2
    gate_segment = np.stack([gate_center - gate_extent, gate_center + gate_extent])
    for ax, mode in zip((left, right), EGO_MODES):
        run = runs[mode]
        color, line, name = STYLE[mode]
        ax.add_patch(Polygon(outline, fc="#f2f5f7", ec="none"))
        for edge in road:
            ax.plot(*edge.T, color="#aab4bd", lw=1.)
        ax.plot(*center.T, color="#bdc6cc", linestyle=(0, (2, 3)), lw=.8)
        ax.plot(*gate_segment.T, color="#283643", lw=1.2)
        ax.annotate("终点", gate_segment[1], xytext=(-8, -5), textcoords="offset points",
                    ha="right", color="#364754", fontsize=9.0)
        ax.annotate("行驶方向", bend.center(34.6, raw=True),
                    xytext=bend.center(33.4, raw=True), ha="left", color="#52606d",
                    fontsize=8.7, arrowprops=dict(arrowstyle="->", color="#687783", lw=.9))
        for key, entry in (("rival", "rival"), (mode, "state")):
            path = run[entry]
            c, ls, _ = STYLE[key]
            ax.plot(*path[:, :2].T, color=c, linestyle=ls, lw=2.05 if key == mode else 1.75)
            car = np.array([np.interp(pass_time, run["t"], column) for column in path.T])
            ax.add_patch(Polygon(xy_footprint(car), fc=c, ec=c, lw=1.15, alpha=.24, zorder=5))
            ax.plot(*car[:2], marker="o", ms=3.4, color=c, zorder=6)
            ax.plot(*path[-1, :2], marker="o", ms=5.3, mfc="white", mec=c, mew=1.35,
                    linestyle="none", zorder=7)
        gap = run["gap"]
        ax.set_title(f"{name}   {gap[-1]:+.2f} m", loc="left", fontsize=13.2, color=color)
        ax.set_aspect("equal")
        ax.set_xlim(outline[:, 0].min() - .22, outline[:, 0].max() + .25)
        ax.set_ylim(outline[:, 1].min() - .24, outline[:, 1].max() + .23)
        ax.set_xlabel("x (m)")
        ax.xaxis.set_major_locator(MultipleLocator(2))
        ax.yaxis.set_major_locator(MultipleLocator(2))
        gap_ax.plot(run["t"], gap, color=color, linestyle=line, lw=2.)
        gap_ax.plot(run["t"][-1], gap[-1], marker="o", ms=4.7, color=color)
        gap_ax.annotate(f"{gap[-1]:+.2f} m", (run["t"][-1], gap[-1]),
                        xytext=(-8, 6), textcoords="offset points", ha="right",
                        color=color, fontsize=10.0)

    left.set_ylabel("y (m)")
    right.tick_params(labelleft=False)
    horizon = runs["grip"]["t"][-1]
    time_axis(gap_ax, horizon, pass_time)
    gap_ax.axhline(0, color=REFERENCE, lw=.8)
    gap_ax.axhline(PASS_GAP, color="#667582", lw=.95, linestyle=(0, (2, 2)))
    gap_ax.axvspan(pass_time, runs["drift"]["t"][-1], color=DRIFT_COLOR, alpha=.07, lw=0)
    gap_ax.set_ylim(-1.12, 1.56)
    gap_ax.set_yticks([-1, -.5, 0, PASS_GAP, 1.0, 1.5], labels=[
        "−1.00", "−0.50", "0.00", "+0.52", "+1.00", "+1.50"])
    gap_ax.text(.10, PASS_GAP + .065, "完整领先门槛", color="#52606d", fontsize=9.5)
    gap_ax.annotate(f"{pass_time:.2f} s", xy=(pass_time, PASS_GAP), xytext=(-9, 13),
                    textcoords="offset points", ha="right", color=DRIFT_COLOR, fontsize=10.)
    gap_ax.set_xlabel("起步后时间 (s)")
    gap_ax.set_ylabel("自车 − 对手进度 (m)")

    set_heading(fig, "双车轨迹与超越过程", subtitle)
    add_legend(fig, .88)
    fig.text(.095, .061, f"车身框为两组在 {pass_time:.2f} s 的位置。空心圆为各组自车到达终点时的两车位置。",
             fontsize=9.7, color="#52606d")
    fig.text(.095, .033, "进度按赛道中心线投影计算，急弯处的跳变来自投影切换。",
             fontsize=9.7, color="#52606d")
    return fig


def plot_signals(series, metrics, pass_time, title, subtitle, note):
    rows = len(metrics) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(11.4, 2.3 * rows + 1.65), sharex=True)
    fig.subplots_adjust(left=.102, right=.956, top=.81, bottom=.15, hspace=.50, wspace=.28)
    horizon = series["grip"]["t"][-1]
    for ax, metric in zip(axes.flat, metrics):
        key, label, drawstyle = metric
        time_axis(ax, horizon, pass_time)
        ax.set_ylabel(label)
        for method in ("rival", "grip", "drift"):
            color, style, _ = STYLE[method]
            run = series[method]
            ax.plot(run["t"], run[key], color=color, linestyle=style, drawstyle=drawstyle,
                    lw=1.82 if method != "rival" else 1.5)
        if key in ("yaw_rate", "beta", "v_y", "accel_cmd", "accel", "steer", "steer_rate"):
            ax.axhline(0, color=REFERENCE, lw=.7, zorder=0)
    for ax in axes[-1]:
        ax.set_xlabel("起步后时间 (s)")
    set_heading(fig, title, subtitle)
    add_legend(fig, .869)
    fig.text(.102, .037, note, fontsize=9.7, color="#52606d")
    return fig


def prepare_series(runs, opponent, mu):
    series = {**runs, "rival": opponent}
    params = CarParams(friction_coeff=mu)
    for method, run in series.items():
        state, controls = run["state"], run["controls"]
        run.update(
            speed=state[:, 3], v_y=state[:, 3] * np.sin(state[:, 5]),
            heading=np.rad2deg(np.unwrap(state[:, 2])), yaw_rate=state[:, 4],
            beta=np.rad2deg(state[:, 5]), steer=np.rad2deg(state[:, 6]),
            accel_cmd=controls[:, 0], steer_rate=np.rad2deg(controls[:, 1]),
            accel=np.asarray([longitudinal_dynamics(v, command, params)["realized_acceleration"]
                              for v, command in zip(state[:, 3], controls[:, 0])]),
        )
        if method == "rival":
            run["rear"] = np.asarray([
                tire_forces(x[:6], [u[0], x[6]], params)["utilization_rear"]
                for x, u in zip(state, controls)])
    return series


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="archived paired NPZ")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    scenario = json.loads(args.case.with_suffix(".json").read_text())
    if scenario["policy"] != "racing_line" or not scenario["drift"]["pass_held"]:
        raise ValueError("Select a successful drift case against the grip racing line")
    gate = json.loads((args.case.parent / "manifest.json").read_text())["gate"]
    args.output.mkdir(parents=True, exist_ok=True)
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    cjk = next(f for f in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Droid Sans Fallback")
               if f in fonts)
    plt.rcParams.update({
        "font.family": [cjk, "DejaVu Sans"],
        "mathtext.fontset": "dejavusans", "pdf.fonttype": 3,
        "font.size": 10.5, "text.color": "#18252f", "axes.labelcolor": "#33434f",
        "axes.edgecolor": "#566470", "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .78, "legend.frameon": False, "axes.unicode_minus": True,
        "xtick.color": "#52606d", "ytick.color": "#52606d", "savefig.facecolor": "white",
    })
    fields = {"t": "t", "state": "ego", "rival": "rival", "rear": "rear_utilization",
              "controls": "controls", "s_ego": "s_ego", "s_rival": "s_rival"}
    with np.load(args.case) as saved:
        runs = {method: {dest: saved[f"{method}_{key}"] for dest, key in fields.items()}
                for method in EGO_MODES}
    for run in runs.values():
        run["gap"] = run["s_ego"] - run["s_rival"]
    drift = runs["drift"]
    last_short = np.flatnonzero(drift["gap"] < PASS_GAP)[-1]
    pass_time = drift["t"][last_short + 1]
    np.testing.assert_allclose(drift["t"][-1] - pass_time, scenario["drift"]["lead_hold_s"])
    subtitle = (f"lkarting   ·   总宽 {scenario['width']:.2f} m   ·   "
                f"μ = {scenario['mu']:.2f}   ·   初始落后 {scenario['gap']:.2f} m   ·   终点 s = {gate:.1f} m")
    bend = Bend()
    opponent = restored_rival(bend, scenario, runs)
    series = prepare_series(runs, opponent, scenario["mu"])

    state_metrics = [
        ("speed", "速度 v (m/s)", "default"),
        ("v_y", "车体横向速度 $v_y$ (m/s)", "default"),
        ("heading", "航向角 ψ (°)", "default"),
        ("yaw_rate", "横摆角速度 r (rad/s)", "default"),
        ("beta", "侧偏角 β (°)", "default"),
        ("rear", "后轴附着利用率", "default"),
    ]
    control_metrics = [
        ("accel_cmd", "加速度指令 (m/s²)", "steps-post"),
        ("accel", "实现加速度 (m/s²)", "default"),
        ("steer_rate", "转向角速度指令 (°/s)", "steps-post"),
        ("steer", "实际转向角 δ (°)", "default"),
    ]
    state_figure = plot_signals(series, state_metrics, pass_time, "两车状态量", subtitle,
                                f"虚线标记漂移车从 {pass_time:.2f} s 起保持完整领先。航向角沿时间连续展开。")
    for level in (-np.rad2deg(DRIFT_THRESHOLD), np.rad2deg(DRIFT_THRESHOLD)):
        state_figure.axes[4].axhline(level, color=REFERENCE, linestyle=":", lw=.85, zorder=0)
    state_figure.axes[5].axhline(.82, color=REFERENCE, linestyle=":", lw=.85, zorder=0)
    control_figure = plot_signals(
        series, control_metrics, pass_time, "两车控制量与执行响应", subtitle,
        f"虚线标记 {pass_time:.2f} s。指令按零阶保持绘制，实现加速度由原车辆模型计算。")
    trajectory = draw_paths(bend, scenario, runs, gate, pass_time, subtitle)
    with PdfPages(args.output / "overtake_details.pdf") as pdf:
        for name, figure in (("trajectories", trajectory), ("states", state_figure),
                             ("controls", control_figure)):
            figure.savefig(args.output / f"{name}.png", dpi=280)
            pdf.savefig(figure)
            plt.close(figure)


if __name__ == "__main__":
    main()
