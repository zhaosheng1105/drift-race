"""Regenerate manuscript figures from public, self-contained episode records."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "experiments" / "drift_window"
OUT = REPO / "paper"
GREEN, BLUE, RED = "#19675d", "#395e9a", "#a0562a"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})


def main():
    table = DATA / "study_results" / "final"
    with (table / "episodes.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    starts = sorted({float(row["start"]) for row in rows})
    gaps = sorted({float(row["gap"]) for row in rows})
    counts = np.zeros((len(gaps), len(starts)), int)
    for row in rows:
        if row["method"] in ("open_nlp", "drift_race") and row["success"] == "True":
            counts[gaps.index(float(row["gap"])), starts.index(float(row["start"]))] += 1
    fig, ax = plt.subplots(figsize=(4.15, 2.55), layout="constrained")
    ax.imshow(counts, cmap=ListedColormap(["#f1f2ee", "#e2ab78", "#377a68"]), vmin=0, vmax=2, aspect="auto")
    for (i, j), number in np.ndenumerate(counts):
        ax.text(j, i, ("0", "+", "2")[number], va="center", ha="center",
                color="white" if number==2 else "#242424", weight="bold")
    ax.set_xticks(range(len(starts)), [f"{s:.2f}" for s in starts])
    ax.set_yticks(range(len(gaps)), [f"{s:.2f}" for s in gaps])
    ax.set_xlabel("Ego starting station (m)")
    ax.set_ylabel("Initial gap (m)")
    fig.savefig(OUT / "starts.pdf")
    plt.close(fig)

    with np.load(table / "s32.15_gap1.70.npz") as data:
        fig, axs = plt.subplots(2, 1, figsize=(4.1, 3.65), sharex=True, layout="constrained")
        for k, label, c, ls in (("drift_race","Drift+Race",GREEN,"-"),("open_nlp","Open-slip NLP",RED,"--"),("grip_nlp","Grip NLP",BLUE,"-.")):
            t = data[k+"_t"]
            s = data[k+"_stations"]
            axs[0].plot(t, s[:,0]-s[:,1], ls, color=c, label=label)
            axs[1].plot(t, np.rad2deg(data[k+"_ego"][:,5]), ls, color=c)
        axs[0].axhline(.52, color="#888", ls=":", lw=1)
        axs[0].set_ylabel("Relative progress (m)")
        axs[1].set_ylabel("Sideslip (deg)")
        axs[1].set_xlabel("Time from start (s)")
        axs[0].legend(fontsize=7, ncol=3, loc="lower right", frameon=False)
        fig.savefig(OUT/"window.pdf")
        plt.close(fig)

    with np.load(DATA / "closed_loop_results" / "wet.npz") as data:
        fig, axs = plt.subplots(2, 1, figsize=(4.1,3.6), sharex=True, layout="constrained")
        t, estimate = data["both_t"], data["both_estimate"]
        axs[0].fill_between(t,estimate[:,1],estimate[:,2],color="#aacebd",alpha=.75)
        axs[0].plot(t,estimate[:,0],color=GREEN,label="Estimate")
        axs[0].plot(t,data["both_mu"][:,0],"--",color="#384d66",label="Surface")
        axs[0].set_ylabel("Friction coefficient")
        axs[0].legend(fontsize=7,ncol=2,frameon=False)
        for k,n,c,ls in (("both","Both",GREEN,"-"),("rival_only","Response only",RED,"--"),("ability_only","Friction only",BLUE,"-."),("neither","Neither","#756277",":")):
            s=data[k+"_progress"]
            axs[1].plot(data[k+"_t"],s[:,0]-s[:,1],ls,color=c,label=n)
        axs[1].axhline(.52,color="#888",ls=":",lw=1)
        axs[1].set_ylabel("Relative progress (m)")
        axs[1].set_xlabel("Time from start (s)")
        axs[1].legend(ncol=2,fontsize=7,frameon=False,loc="upper left")
        fig.savefig(OUT/"feedback.pdf")
        plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(7.1, 3.0), sharex=True, sharey="row", layout="constrained")
    for col, (scene, title) in enumerate((("wet", "Representative low friction"), ("dry", "Uniform dry pavement"))):
        with np.load(DATA / "grip_ablation_results" / f"{scene}.npz") as data:
            for arm, name, color, style in (("both", "Open envelope", GREEN, "-"), ("grip_envelope", "7° cap", BLUE, "--")):
                t = data[arm+"_t"]
                gap = -np.diff(data[arm+"_progress"], axis=1)[:, 0]
                beta = abs(np.rad2deg(data[arm+"_ego"][:, 5]))
                for ax, values in zip(axs[:, col], [gap, beta]):
                    ax.plot(t, values, style, color=color, lw=1.5, label=name)
                    ax.plot(t[-1], values[-1], "o", ms=3, color=color)
        axs[0, col].set_title(title, fontsize=9)
        axs[0, col].axhline(.52, ls=":", lw=.8, color="#888")
        axs[1, col].axhline(7., ls=":", lw=.8, color="#888")
        axs[1, col].set_xlabel("Time from start (s)")
    axs[0, 0].set_ylabel("Δs (m)")
    axs[1, 0].set_ylabel("|β| (deg)")
    axs[0, 0].legend(fontsize=7, frameon=False)
    fig.savefig(OUT / "envelope.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
