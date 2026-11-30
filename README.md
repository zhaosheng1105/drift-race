# Drift2Race

**Drift2Race: An Autonomous Racing Agent That Chooses When to Drift for Overtaking**

[Project page and videos](https://drift-race.cozynutmeg2.chatgpt.site) · [Workshop manuscript (PDF)](paper/paper.pdf) · [LaTeX source](paper/paper.tex)

Drift2Race (drift to race) is a model-based autonomous racing agent that can wait, pursue under grip, or select a drift-oriented maneuver to overtake. We test whether that line clears the entire rival car, whether the advantage persists at corner exit, and how the car responds to a change in friction or a post-pass disturbance.

| Experiment | Paired comparison | Observed result |
| --- | --- | --- |
| Prescribed grip rival, 24 starts | Drift2Race / open-sideslip NLP / grip-constrained NLP | 17 / 15 / 0 confirmed first passes |
| Reactive defender, four conditions | Full planner / same planner with a 7-degree execution and prediction envelope | 2 / 0 retained passes. All four restricted runs finish cleanly |
| Advance friction message | Updated / nominal map, identical history to message time | Pass at 3.21 s / track exit at 1.82 s |
| Matched post-pass disturbance | Drift-reference feedback / immediate grip tracking | Continuous drift for 0.460 / 0.305 s, followed by sustained recovery |

The fixed-rival grid stops at the first 0.40 s of full clearance. Reactive trials run to a common gate at 47.4 m. One reactive condition was used in development. The sampling baselines are local MPPI and SGTP-core adaptations. Each result refers to the recorded lkarting sector and planner budget.

## Reproduce the figures and scores

With Python 3.9 or newer, install NumPy, SciPy and Matplotlib, then run from the repository root:

    python -m pip install numpy scipy matplotlib
    python tools/check_results.py
    python tools/plot_evidence.py

The score checker recomputes first passes, common-gate outcomes, the seven-degree cap, matched preview speeds, and post-pass drift and recovery intervals from the archived physical state arrays. The plot script rebuilds the four vector figures used in the manuscript. Build the PDF with two passes of pdflatex from the paper directory. The project page is a static site in docs; open docs/index.html to browse the videos locally.

## Experiment records

- [All trials in the 24-start grid](experiments/drift_window/study_results/final/episodes.csv), with paired JSON summaries and NPZ trajectories alongside the CSV.
- [Four-way reactive comparison](experiments/drift_window/closed_loop_results/metrics.csv) and [seven-degree ablation](experiments/drift_window/grip_ablation_results/summary.json).
- [Friction preview](experiments/drift_window/study_results/perception/summary.json) and [post-pass recovery](experiments/drift_window/study_results/recovery/summary.json).
- [Simulation configuration and execution commands](experiments/drift_window/study_results/REPORT.md) and [closed-loop protocol](experiments/drift_window/closed_loop_results/REPORT.md).

## Simulation dependencies

The default simulator uses the included Cartesian bicycle plant, vehicle parameters and lkarting sector splines. The public implementation reproduced all four archived unrestricted trajectories on the 17 recorded channels to an absolute tolerance of 1e-10, and reproduced the four restricted outcomes. A separate rerun of all 16 reactive-defense trials had maximum absolute differences below 5e-13 across all recorded NPZ fields. To use the original simulator instead, set LEARNING_MPC_TO_DRIFT to a compatible local checkout. Install the Python packages listed in requirements-sim.txt and place [SGTP-Racer](https://github.com/zhouhengli/SGTP-Racer) at SGTP-Racer in the repository root (tested revision c1f8cd29ce7e83f336b4f33d220de940c159edf8). Video rendering additionally uses FFmpeg and Noto Sans CJK.

    git clone https://github.com/zhouhengli/SGTP-Racer.git SGTP-Racer
    git -C SGTP-Racer checkout c1f8cd29ce7e83f336b4f33d220de940c159edf8
    python -m pip install -r requirements-sim.txt

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python experiments/drift_window/closed_loop_experiment.py /tmp/drift-race-reactive --workers 4
    python experiments/drift_window/grip_ablation/run.py /tmp/drift-race-envelope --workers 1

Original project software is released under the [MIT license](LICENSE). External dependencies retain their own terms.
