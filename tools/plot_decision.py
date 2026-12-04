"""Plot paired outcomes and two physical replays at IEEE double-column width."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PPoly

from plot_evidence import ROOT, BLUE, ORANGE, GREY, DOUBLE

DATA = ROOT / "experiments/drift_window/agent_racing/results/moving"


def race_paths():
    with np.load(DATA.parents[2] / "sector_geometry.npz") as raw:
        xy = [PPoly(raw[key], raw["knots"]) for key in ("x", "y")]
    station = np.linspace(40.85, 47.9, 280)
    center = np.column_stack([f(station) for f in xy])
    tangent = np.column_stack([f(station, nu=1) for f in xy])
    normal = tangent[:, ::-1] * [-1., 1.] / np.linalg.norm(tangent, axis=1)[:, None]
    left, right = center+.75*normal, center-.75*normal
    polygon = np.vstack([left, right[::-1]])
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.35), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.99, bottom=.29, top=.83, wspace=.13)
    for ax, name, selected, title in zip(axes, ("inner_inside_8219", "inner_inside_8803"),
            ("grip", "drift"), ("(a) Decline the slide", "(b) Hold a lead through a slide")):
        ax.fill(polygon[:, 1], -polygon[:, 0], color="#EDF0F1")
        for edge in (left, right):
            ax.plot(edge[:, 1], -edge[:, 0], color="#859299", lw=.75)
        gate_idx = np.argmin(abs(station-47.4))
        ax.plot([left[gate_idx, 1], right[gate_idx, 1]], [-left[gate_idx, 0], -right[gate_idx, 0]],
                ":", color=GREY, lw=1)
        for arm, color, line in [("grip", BLUE, "--"), ("drift", ORANGE, "-")]:
            with np.load(DATA/"evaluation"/name/(arm+".npz")) as z:
                use = z["t"] >= float(z["fork_s"])-1.e-8
                ego, rival = z["ego"][use], z["rival"][use]
                ax.plot(ego[:, 1], -ego[:, 0], line, color=color, lw=1.35, label=arm.title())
                ax.plot(ego[-1, 1], -ego[-1, 0], "o" if arm==selected else "x", color=color,
                        ms=4.5, markerfacecolor="white")
                if arm == selected:
                    ax.plot(rival[:, 1], -rival[:, 0], ":", color=GREY, label="Reacting rival", lw=1.2)
                    ax.plot(ego[0, 1], -ego[0, 0], "D", color="#243238", ms=3.5)
        ax.set_title(title, loc="left")
        ax.set(xlabel="Map $y$ (m)", aspect="equal")
    axes[0].set_ylabel("Map $-x$ (m)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.5)
    fig.savefig(ROOT/"paper/decision_paths.pdf", metadata={"Title":"Paired racing trajectories"})
    plt.close(fig)


def main():
    with (DATA / "evaluation/cases.csv").open() as f:
        cases = list(csv.DictReader(f))
    fig, (matrix, reject, accept) = plt.subplots(1, 3, figsize=(DOUBLE, 2.18),
        gridspec_kw={"width_ratios": [.82, 1.08, 1.13]})
    fig.subplots_adjust(left=.055, right=.984, top=.82, bottom=.28, wspace=.50)
    tab = np.zeros((2, 3), dtype=int)
    for row in cases:
        delta = int(row["drift_race_value"])-int(row["grip_race_value"])
        tab[int(row["action"] == "drift"), int(np.sign(delta))+1] += 1
    matrix.imshow(tab, cmap="Blues", vmin=0, vmax=14, aspect="auto")
    for (i, j), n in np.ndenumerate(tab):
        matrix.text(j, i, str(n), ha="center", va="center", size=10, color="white" if n>7 else "#142727")
    matrix.set_xticks(range(3), ["Grip", "Tie", "Slide"])
    matrix.set_yticks(range(2), ["Grip", "Slide"])
    matrix.set(xlabel="Higher replay payoff", ylabel="Choice")
    matrix.set_title("(a) Moving decisions", loc="left", pad=6)
    for i, (ax, directory, title) in enumerate([
        (reject, "evaluation/inner_inside_8219", "(b) Decline the slide"),
        (accept, "pilot/inner_inside_301", "(c) Before a pass (pilot)")]):
        ax.axhline(8, lw=.65, ls=":", c=GREY)
        for arm, line, color in [("drift", "-", ORANGE), ("grip", "--", BLUE)]:
            with np.load(DATA / directory / (arm+".npz")) as z:
                t = z["t"]-float(z["fork_s"])
                slip = np.abs(np.rad2deg(z["ego"][:, 5]))
                mask = (abs(z["ego"][:, 4])>=.45) & (z["rear"]>=.82) & (slip>=8.)
                use = t>=-1e-7
                ax.plot(t[use], slip[use], line, lw=1.15, color=color, label=arm.title())
                ax.plot(t[use], np.where(mask[use],slip[use],np.nan), lw=2.4, color=color)
                ax.scatter(t[-1], slip[-1], s=15, marker="x" if i==0 and arm=="drift" else "o", color=color)
        ax.set(xlabel="Time from fork (s)", ylabel=r"$|\beta|$ (deg)", xlim=(-.03, 1.55))
        ax.set_title(title, loc="left", pad=6)
    reject.set_ylim(-2,98)
    accept.set_ylim(-.5,17)
    accept.legend(frameon=False, ncol=2, loc="upper left", fontsize=7, handlelength=1.35,
                  borderaxespad=.14, columnspacing=.7)
    fig.savefig(ROOT/"paper/decision_value.pdf", metadata={"Title":"Predicting when a drift is worth taking"})
    plt.close(fig)


if __name__ == "__main__":
    main()
    race_paths()
