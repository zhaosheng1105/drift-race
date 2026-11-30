"""Plot the paired results of the racing-line sweep and a representative rollout."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from model import Bend
from spatial import DRIFT_THRESHOLD, GATE, PASS_GAP, START

GRIP_COLOR = "#15488b"
DRIFT_COLOR = "#bf4e30"
RIVAL_COLOR = "#525b66"


def read_rows(folder):
    return [json.loads(p.read_text()) for p in sorted(folder.glob("w*.json"))]


def metric(row):
    if "grip" not in row or "drift" not in row:
        return None
    return row["drift"]["gap"] - row["grip"]["gap"]


def plot_sweep(rows, target):
    widths = sorted({r["width"] for r in rows})
    mus = sorted({r["mu"] for r in rows})
    gaps = sorted({r["gap"] for r in rows})
    max_abs = max([.4] + [abs(metric(r)) for r in rows if metric(r) is not None])
    fig, axes = plt.subplots(1, len(gaps), figsize=(11, 3.9), layout="constrained", squeeze=False)
    fig.suptitle("Drift gain at the downstream gate", x=.05, ha="left", fontsize=15)
    colors = plt.get_cmap("RdBu", 21).copy()
    colors.set_bad("#edf0f2")
    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs)
    for gap, ax in zip(gaps, axes[0]):
        filtered = {(r["width"], r["mu"]): r for r in rows if r["gap"] == gap}
        deltas = np.array([[metric(filtered[(w, m)]) if (w, m) in filtered else None
                            for w in widths] for m in mus], dtype=float)
        img = ax.imshow(deltas, cmap=colors, norm=norm, origin="lower")
        ax.set_xticks(range(len(widths)), labels=[f"{w:.2f}" for w in widths])
        ax.set_yticks(range(len(mus)), labels=[f"{m:.2f}" for m in mus])
        ax.set_xlabel("Track width (m)")
        if ax is axes[0, 0]:
            ax.set_ylabel("Friction coefficient")
        ax.set_title(f"Initial gap {gap:.2f} m", fontsize=11)
        for j, m in enumerate(mus):
            for i, w in enumerate(widths):
                row = filtered.get((w, m))
                value = deltas[j, i]
                if np.isfinite(value):
                    mark = ("*" if row["drift"]["pass_held"] and not row["grip"]["pass_held"]
                            else "†" if row["drift"]["pass_held"] and row["grip"]["pass_held"] else "")
                    label = f"{value:+.2f}{mark}"
                elif row and "grip" in row:
                    label = "No drift\nrollout"
                else:
                    label = "No pair"
                rgb = colors(norm(value))[:3] if np.isfinite(value) else (1., 1., 1.)
                linear = [c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4
                          for c in rgb]
                luminance = np.dot(linear, [.2126, .7152, .0722])
                color = "white" if luminance < .24 else "#152330"
                ax.text(i, j, label, ha="center", va="center", fontsize=9, color=color)
        for spine in ax.spines.values():
            spine.set_visible(False)
    colorbar = fig.colorbar(img, ax=axes.ravel().tolist(), shrink=.83, pad=.04)
    colorbar.set_label("Drift minus grip station gap (m)")
    if any(r.get("drift", {}).get("pass_held") for r in rows):
        fig.supxlabel("* Drift alone maintained a full pass    † Both modes maintained a full pass",
                      x=.05, ha="left", fontsize=9)
    fig.savefig(target, dpi=180)
    plt.close(fig)


def plot_example(row, source, target, gate=GATE):
    a = np.load(source / (row["id"] + ".npz"))
    fig, axes = plt.subplot_mosaic([["track", "gap"], ["track", "beta"]], figsize=(10.4, 5.8),
                                   gridspec_kw={"width_ratios": [1, 1.5]}, layout="constrained")
    fig.suptitle(f"Paired rollout   |   width {row['width']:.2f} m   |   "
                 f"μ {row['mu']:.2f}   |   initial gap {row['gap']:.2f} m",
                 x=.04, ha="left", fontsize=14)
    track, gap, beta = [axes[key] for key in ("track", "gap", "beta")]
    bend = Bend()
    s = np.linspace(START - .25, gate + .45, 400)
    points = bend.center(s, raw=True).T
    tangent = bend.center(s, 1, raw=True).T
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    first = points + normal * row["width"] / 2
    second = points - normal * row["width"] / 2
    outline = np.vstack([first, second[::-1]])
    track.fill(*outline.T, color="#f0f2f4", zorder=0)
    for boundary in (first, second):
        track.plot(*boundary.T, color="#89959f", lw=.85, zorder=1)
    track.plot(*points.T, color="#b0b8bf", lw=.8, linestyle=":", zorder=1)

    matchup = [("grip", GRIP_COLOR, "Grip ego"), ("drift", DRIFT_COLOR, "Drift ego")]
    for mode, color, label in matchup:
        station = a[f"{mode}_s_ego"]
        rival_s = a[f"{mode}_s_rival"]
        ego = a[f"{mode}_ego"]
        rival = a[f"{mode}_rival"]
        track.plot(*ego[:, :2].T, color=color, label=label, lw=1.65)
        track.scatter(*ego[-1, :2], marker="o", color=color, s=15, zorder=4)
        gap.plot(station, station - rival_s, lw=1.65, color=color, label=label)
        beta.plot(station, np.rad2deg(ego[:, 5]), lw=1.65, color=color)
        if mode == "drift":
            track.plot(*rival[:, :2].T, color=RIVAL_COLOR, lw=1.2, ls="--", label="Grip rival")
    target_xy = bend.center(gate, raw=True)
    gate_norm = normal[np.argmin(abs(s - gate))]
    off = row["width"] / 2 * gate_norm
    track.plot(*np.vstack([target_xy - off, target_xy + off]).T, color="#16191e", lw=1.)
    track.annotate("Gate", target_xy - off, xytext=(3, 6), textcoords="offset points", fontsize=8)
    track.set_aspect("equal")
    track.set_xlabel("x (m)")
    track.set_ylabel("y (m)")
    track.legend(loc="lower left", fontsize=8, facecolor="white", framealpha=.9)
    for ax in (gap, beta):
        ax.set_xlim(START, gate)
        ax.grid(alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    gap.axhline(0., color="#626b75", lw=.8)
    gap.axhline(PASS_GAP, color="#626b75", lw=.8, ls=":")
    gap.set_ylabel("Ego minus rival station (m)")
    beta.axhline(np.rad2deg(DRIFT_THRESHOLD), color="#626b75", lw=.8, ls=":")
    beta.axhline(-np.rad2deg(DRIFT_THRESHOLD), color="#626b75", lw=.8, ls=":")
    beta.set_ylabel("Ego sideslip (deg)")
    beta.set_xlabel("Ego station (m)")
    fig.savefig(target, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--case")
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    rows = read_rows(args.source)
    manifest = json.loads((args.source / "manifest.json").read_text())
    gate = manifest.get("gate", GATE)
    if args.case:
        row = next(r for r in rows if r["id"] == args.case)
        plot_example(row, args.source, args.output / (row["id"] + ".png"), gate)
        return
    racing_line = [row for row in rows if row["policy"] == "racing_line"]
    if racing_line:
        plot_sweep(racing_line, args.output / "drift_window.png")
    pairs = [r for r in (racing_line or rows) if metric(r) is not None]
    if pairs:
        row = max(pairs, key=lambda r: (r["drift"]["pass_held"] and not r["grip"]["pass_held"],
                                        metric(r)))
        plot_example(row, args.source, args.output / "paired_rollout.png", gate)


if __name__ == "__main__":
    main()
