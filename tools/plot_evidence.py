"""Build the four Drift2Race experiment figures from the archived physical replay.

Run from any directory. PDF files use embedded text and vector geometry at
IEEE column widths. Set SOURCE_DATE_EPOCH when byte-stable PDFs are required.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator
from scipy.interpolate import PPoly


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments" / "drift_window"
STUDY = DATA / "study_results"
OUT = ROOT / "paper"
SINGLE, DOUBLE = 3.5, 7.16
BLUE, ORANGE, TEAL, GREY = "#14598A", "#A64A23", "#33786E", "#4E5052"
PRIMARY = dict(color=BLUE, linestyle="-")
SECONDARY = dict(color=ORANGE, linestyle="--")
THIRD = dict(color=TEAL, linestyle="-.")
NEUTRAL = dict(color=GREY, linestyle=":")
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 8.5,
    "axes.titlesize": 9, "xtick.labelsize": 7.6, "ytick.labelsize": 7.6,
    "legend.fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
    "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "lines.linewidth": 1.45, "savefig.facecolor": "white",
    "legend.frameon": False, "legend.handlelength": 2.0, "legend.labelspacing": .23,
})


def panel(ax, name):
    ax.set_title(name, loc="left", pad=4)


def threshold(ax, value):
    ax.axhline(value, color="#777777", lw=.75, ls=(0, (2, 2)), zorder=0)


def delta(stations):
    return stations[:, 0] - stations[:, 1]


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), metadata={"Title": name, "Creator": "Drift2Race"})
    plt.close(fig)


def read_json(path):
    return json.loads(path.read_text())


def prescribed_rival():
    runs = STUDY / "final"
    with (runs / "episodes.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    starts = sorted({float(r["start"]) for r in rows})
    gaps = sorted({float(r["gap"]) for r in rows})
    solved = {(float(r["gap"]), float(r["start"]), r["method"]): r["success"] == "True" for r in rows}
    counts = []
    for gap in gaps:
        line = []
        for start in starts:
            proposed, open_slip, grip = (solved[gap, start, k] for k in ("drift_race", "open_nlp", "grip_nlp"))
            assert not grip and not (open_slip and not proposed)
            line.append(int(proposed) + int(open_slip))
        counts.append(line)
    fig, (grid, course, lead) = plt.subplots(1, 3, figsize=(DOUBLE, 2.23),
                                             gridspec_kw={"width_ratios": [1.22, .86, 1.12]})
    fig.subplots_adjust(left=.063, right=.985, bottom=.29, top=.85, wspace=.39)
    panel(grid, "(a) Passing windows")
    grid.imshow(counts, cmap=ListedColormap(["#FAFAFA", "#F4C393", "#A9CCDF"]),
                vmin=0, vmax=2, aspect="auto", interpolation="nearest")
    for (i, j), c in np.ndenumerate(counts):
        grid.text(j, i, ("–", "+", "2")[c], ha="center", va="center", weight="bold")
    grid.set_xticks(range(len(starts)), [f"{s:.2f}" for s in starts], rotation=40, ha="right")
    grid.set_yticks(range(len(gaps)), [f"{g:.2f}" for g in gaps])
    grid.set(xlabel="Start station (m)", ylabel="Initial gap (m)")
    for edge in grid.spines.values():
        edge.set_visible(True)
    panel(course, "(b) Corner paths")
    with np.load(DATA / "sector_geometry.npz") as g:
        splines = [PPoly(g[q], g["knots"]) for q in ("x", "y")]
    stations = np.linspace(31.2, 47.8, 400)
    center = np.column_stack([sp(stations) for sp in splines])
    tangents = np.column_stack([sp(stations, 1) for sp in splines])
    n = np.column_stack([-tangents[:, 1], tangents[:, 0]]) / np.linalg.norm(tangents, axis=1)[:, None]
    edges = [center + .75 * n, center - .75 * n]
    poly = np.vstack((edges[0], edges[1][::-1]))
    course.fill(*poly.T, facecolor="#EEEEEE", edgecolor="none")
    for edge in edges:
        course.plot(*edge.T, color="#AAAAAA", lw=.65)
    course.set_aspect("equal", adjustable="datalim")
    course.set(xlabel=r"$x$ (m)", ylabel=r"$y$ (m)")
    course.xaxis.set_major_locator(MaxNLocator(3, integer=True))
    course.yaxis.set_major_locator(MaxNLocator(3, integer=True))
    panel(lead, "(c) Relative progress")
    with np.load(runs / "s32.15_gap1.70.npz") as z:
        for k, name, sty in (("drift_race","Drift2Race",PRIMARY),("open_nlp","Open-slip NLP",SECONDARY),
                             ("grip_nlp","Grip NLP",THIRD)):
            course.plot(*z[k+"_ego"][:, :2].T, **sty, lw=1.1)
            lead.plot(z[k+"_t"], delta(z[k+"_stations"]), label=name, **sty)
        threshold(lead, .52)
    lead.set(xlabel="Time (s)", ylabel=r"$\Delta s$ (m)")
    handles, labels = lead.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.71, -.002), ncol=3, columnspacing=1)
    save(fig, "experiment_1_windows")


def reactive_defense():
    fig, ax = plt.subplots(2, 3, figsize=(DOUBLE, 2.95), sharex="col")
    fig.subplots_adjust(left=.077, right=.986, bottom=.20, top=.88, wspace=.34, hspace=.18)
    with np.load(DATA / "closed_loop_results" / "wet.npz") as z:
        t = z["both_t"]
        mean, lo, hi = z["both_estimate"].T
        ax[0,0].fill_between(t, lo, hi, color="#CCDFEA", linewidth=0)
        ax[0,0].plot(t, mean, label="Estimate", **PRIMARY)
        ax[0,0].plot(t, z["both_mu"][:,0], label="True", **NEUTRAL)
        ax[0,0].set_ylabel(r"Friction $\mu$")
        ax[0,0].legend(loc="lower right", ncol=2, columnspacing=.8, borderpad=.1, handlelength=1.3,
                       bbox_to_anchor=(1.02,-.02))
        ax[0,0].set_ylim(.34,.87)
        decisions = read_json(DATA/"closed_loop_results"/"wet.json")["arms"]["both"]["decisions"]
        categories = {"wait":0, "grip":1, "drift":2}
        sequence = [categories[d["mode"]] for d in decisions]
        ax[1,0].step([d["t"] for d in decisions]+[t[-1]], sequence+[sequence[-1]], where="post", **PRIMARY)
        ax[1,0].set_yticks([0,1,2], ["Wait", "Grip", "Drift ref."])
        ax[1,0].set_ylim(-.35,2.35)
    panel(ax[0,0], "(a) Estimate and choice")
    for col, (scene, title) in enumerate((("wet", "(b) Low friction"), ("dry", "(c) Dry pavement")), start=1):
        panel(ax[0,col], title)
        with np.load(DATA/"grip_ablation_results"/(scene+".npz")) as z:
            for k, label, sty in (("both","Open envelope",PRIMARY),("grip_envelope","7° cap",SECONDARY)):
                t = z[k+"_t"]
                for row, v in enumerate((delta(z[k+"_progress"]), np.abs(np.rad2deg(z[k+"_ego"][:,5])))):
                    axis = ax[row,col]
                    axis.plot(t, v, label=label, **sty)
                    marker = "x" if scene=="dry" and k=="both" else "o"
                    axis.plot(t[-1], v[-1], marker=marker, color=sty["color"], ms=4, clip_on=False)
        threshold(ax[0,col], .52)
        threshold(ax[1,col], 7.)
        ax[0,col].set_ylim(-1.6,1.17)
        ax[1,col].set_ylim(-.3,12.6)
        if col==1:
            ax[0,col].set_ylabel(r"$\Delta s$ (m)")
            ax[1,col].set_ylabel(r"$|\beta|$ (deg)")
    for col in range(3):
        ax[1,col].set(xlabel="Time (s)", xlim=(-.08,6.1), xticks=[0,2,4,6])
    handles, labels = ax[0,1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.67,-.005), ncol=2)
    save(fig, "experiment_2_defense")


def advance_notice():
    folder = STUDY/"perception"
    report = read_json(folder/"surface_00.json")
    patch = report["patch"]
    fig, (speed, lead) = plt.subplots(2, 1, figsize=(SINGLE, 2.82), sharex=True)
    fig.subplots_adjust(left=.155, right=.977, top=.91, bottom=.17, hspace=.55)
    panel(speed,"(a) Speed through the patch")
    panel(lead,"(b) Realized relative progress")
    with np.load(folder/"surface_00.npz") as z:
        notice = np.interp(report["notice_s"], z["informed_t"], z["informed_stations"][:,0])
        for ax in (speed, lead):
            ax.axvspan(patch["start"], patch["end"], color="#E1E8EC", zorder=0)
            ax.axvline(notice, color=GREY, ls=":", lw=.8)
        for k, name, sty in (("informed","Updated map",PRIMARY),("stale","Nominal map",SECONDARY)):
            s = z[k+"_stations"][:,0]
            v = z[k+"_ego"][:,3]
            ds = delta(z[k+"_stations"])
            speed.plot(s, v, label=name, **sty)
            speed.plot(36.61, np.interp(36.61, s, v), marker="o", ms=3, color=sty["color"])
            lead.plot(s, ds, **sty)
            lead.plot(s[-1], ds[-1], "o" if k=="informed" else "x", color=sty["color"], ms=4)
    threshold(lead, .52)
    speed.set_ylabel("Speed (m/s)")
    lead.set(xlabel="Ego station (m)", ylabel=r"$\Delta s$ (m)", xticks=[33,36,39,42,45])
    speed.legend(loc="upper left", ncol=2, fontsize=7, bbox_to_anchor=(.0,1.01), borderpad=.12, frameon=True, framealpha=1, facecolor="white", edgecolor="none",
                 columnspacing=.8, handlelength=1.6)
    save(fig,"experiment_3_preview")


def post_pass():
    folder = STUDY/"recovery"
    episode = read_json(folder/"recovery_01.json")
    shock = episode["shock_time"]
    fig, (slip, duration) = plt.subplots(2, 1, figsize=(SINGLE, 3.05))
    fig.subplots_adjust(left=.17, right=.98, top=.90, bottom=.21, hspace=.80)
    panel(slip,"(a) Response to the matched perturbation")
    panel(duration,"(b) Continuous drift across perturbations")
    branches = [("feedback","Drift feedback",PRIMARY,"o"), ("immediate_grip","Grip feedback",SECONDARY,"s"),
                ("open","Open loop",NEUTRAL,"^")]
    with np.load(folder/"recovery_01.npz") as z:
        for key, name, sty, marker in branches:
            t = z[key+"_t"]
            keep = t >= shock-1e-8
            v = np.rad2deg(z[key+"_ego"][:,5])
            slip.plot(t[keep]-shock, v[keep], label=name, **sty)
            event = episode["branches"][key]["recovery_s"]
            when = t[-1] if event is None else event
            slip.plot(when-shock, np.interp(when,t,v), marker="x" if event is None else marker,
                      ms=4, color=sty["color"])
    slip.set(xlabel="Time after perturbation (s)", ylabel=r"$\beta$ (deg)")
    cases = read_json(folder/"summary.json")
    for j, (key,name,sty,marker) in enumerate(branches):
        for i, report in enumerate(cases):
            duration.plot(i+(j-1)*.13, report["branches"][key]["drift_hold_s"],
                          marker=marker, ms=4, mfc="white" if j else sty["color"], mec=sty["color"])
    duration.set(xlabel=r"Yaw-rate impulse (rad/s)", ylabel="Duration (s)",
                 xticks=np.arange(len(cases)), xticklabels=[f"{r['delta_yaw_rate']:+.2f}" for r in cases],
                 xlim=(-.5,3.5), ylim=(-.05,.57), yticks=[0,.25,.50])
    handles = [plt.Line2D([0],[0],marker=mark,ms=3.6,label=name,**sty) for _,name,sty,mark in branches]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.52,.005),ncol=3,columnspacing=.6,
               fontsize=7.3,handlelength=1.4)
    save(fig,"experiment_4_recovery")


if __name__ == "__main__":
    prescribed_rival()
    reactive_defense()
    advance_notice()
    post_pass()
