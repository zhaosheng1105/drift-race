# Drift2Race

**Drift2Race: When Should an Autonomous Racing Agent Drift?**

[Project page and videos](https://drift-race.cozynutmeg2.chatgpt.site) · [Workshop manuscript (PDF)](paper/paper.pdf) · [LaTeX source](paper/paper.tex)

Drift2Race is a model-based racing agent that compares the value of a slide with staying on grip or waiting. It predicts how the rival will react and which exits allow both cars to finish the corner. The English films show paired replays from the same moving state.

## Choosing whether to drift

At the first planning update beyond 42 m, both selectors receive the same two-car state and score the same 2,496 forecasts. They commit before either physical branch runs. Across 16 evaluation conditions on lkarting, the agent selected grip 14 times and a drift-capable entry twice. The realized payoff favored grip in 12, favored the alternate entry in two and tied in two. The agent reached 15 clean gates, held six passes, and finished with three stable passes. The conventional same-budget score reached 12 clean gates, held four passes and finished with one stable pass.

One authorized entry produced measured drift after pass confirmation. The other reached the gate without sustained drift. A development case shows the car drifting before its first confirmed pass, followed by stable recovery; the grip branch also passed. A separate launch decision on a Moscow Raceway sector failed in all eight matched conditions before reaching its handoff.

[Moving-branch protocol and reproduction](experiments/drift_window/agent_racing/results/moving/README.md) · [All 16 decisions](experiments/drift_window/agent_racing/results/moving/evaluation/cases.csv) · [Independent check](experiments/drift_window/agent_racing/results/moving/INDEPENDENT_AUDIT.md) · [Which traces each film shows](experiments/drift_window/agent_racing/MEDIA_SOURCES.md)

## Earlier controlled comparisons

| Experiment | Paired comparison | Observed result |
| --- | --- | --- |
| Prescribed grip rival, 24 starts | Drift2Race / open-sideslip NLP / grip-constrained NLP | 17 / 15 / 0 confirmed first passes |
| Reactive defender, four conditions | Full planner / same planner with a 7-degree execution and prediction envelope | 2 / 0 retained passes. All four restricted runs finish cleanly |
| Advance friction message | Updated / nominal map, identical history to message time | Pass at 3.21 s / track exit at 1.82 s |
| Matched post-pass disturbance | Drift-reference feedback / immediate grip tracking | Continuous drift for 0.460 / 0.305 s, followed by sustained recovery |

The fixed-rival grid stops at the first 0.40 s of full clearance. Reactive trials run to a common gate at 47.4 m. One reactive condition was used in development. The sampling baselines are local MPPI and SGTP-core adaptations. Each result refers to the recorded lkarting sector and planner budget.

## The racing agent senses, attacks, defends and recovers

The new [paired agent study](experiments/drift_window/agent_racing/README.md) releases the two-dimensional grip fields, single-car calibration probes, two-car trajectories, controller revisions and independent score checker. Nine qualified defensive drift holds were observed across two separately defined eight-case sets. In the closing-speed example, the pursuer starts at 1.22 times the leader’s speed. Their longitudinal footprints overlap for 1.60 s, and the leader holds the gate by 2.52 m. Across all 30 defensive pairs no clean finish-order reversal meets all solo-pace and actual grip requirements.

On the split-grip attack grid, the first controller retains 13/24 passes, versus 7/24 with the cap, 9/24 on contact feedback alone and 5/24 with a fixed rival forecast. Its revised corridor-tracking counterpart retains 11/24, and contact feedback alone retains 16/24 in that revision. Opening the appearance channel while the car is moving changes the applied command upstream of the patch in 12/24 pairs at each tested release time. [English films](https://drift-race.cozynutmeg2.chatgpt.site/#experiments) · [Trajectory-based results](experiments/drift_window/agent_racing/results)

## Reproduce the figures and scores

With Python 3.9 or newer, install NumPy, SciPy and Matplotlib, then run from the repository root:

    python -m pip install numpy scipy matplotlib
    python tools/check_results.py
    python tools/plot_evidence.py
    python tools/plot_decision.py

The score checker recomputes first passes, common-gate outcomes, the seven-degree cap, matched preview speeds, and post-pass drift and recovery intervals from the archived physical state arrays. The plot script rebuilds the original four vector figures. Run experiments/drift_window/agent_racing/plot_study.py to regenerate the two racing-agent figures. Build the PDF with two passes of pdflatex from the paper directory. The project page is a static site in docs; open docs/index.html to browse the videos locally.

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
