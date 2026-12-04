# When should the agent drift?

At the first regular planning tick at or beyond 42.0 m, the racing agent evaluates the rest of the lkarting turn from its current state. Its decision covers a 0.65 s entry and an exit feedback action indexed by the subsequently observed rival lane, relative station and ego sideslip. Simultaneous sensor and rival histories are identical until the fork. The outcome table uses four new surface/noise draws crossed with two wet lanes and two defender preferences. Four cases on the development draw are available separately.

The two cars start 0.70 m apart. The grip rival starts at 90% of ego speed and can respond to the move. The shared forecast contains 52 entries, 12 exits and four combinations of estimated grip and inferred opponent preference. An unfavorable modeled race is charged one point for failing to reach the gate cleanly. Reaching it with a stable retained pass earns one point. Other clean gates score zero. Within each family the exit can depend on observable feedback at handoff. The agent chooses an eligible drift-capable entrance when its modeled payoff exceeds the best guarded policy by more than 0.05. The baseline uses worst-case then weighted mean conventional terminal score over the same array of physical predictions. These comparisons address a particular finite bank and racing payoff.

A predicted slide requires at least 0.12 s with absolute sideslip of 8 degrees or more, absolute yaw rate of at least 0.45 rad/s and rear tire utilization of at least 0.82 under the mean grip map and more likely rival. The guarded alternative prefers a predicted peak sideslip at or below 7.25 degrees. If a family lacks a qualifying candidate, its fallback remains in the physical comparison. Every branch is measured again with the actual plant. A stable finish requires a full-body pass and a center lead of 0.52 m held over the last 0.40 s, exit sideslip within 7.25 degrees, and a final 0.15 s within the grip reference limits for sideslip, yaw rate and velocity heading. The physical replay checks both oriented footprints and the original road every 0.01 s.

## Reading the records

- [Evaluation table](evaluation/cases.csv) and [development table](pilot/cases.csv). The selected branch is the actual trace named by `action`. Each row includes the result had the car taken the other entry. A guarded entry can still slide. A drift-capable entry can finish without sustained drift.
- Each case folder contains the shared forecast tensor and observations in `forecast.npz`, and the decision written before replay in `decision.json`. It also contains `drift.npz`, `grip.npz`, `ordinary.npz` and their JSON metrics. The NPZs carry the complete common approach, both Cartesian state histories, both control histories, footprint checks and physical tire use.
- [Independent re-score and scope](INDEPENDENT_AUDIT.md). The 16 evaluation conditions form four related groups. Five forks were already 0.52 m or more ahead and four had already confirmed a pass. Use the stored chronology to distinguish starting a pass from holding one.
- [Earlier decision from launch and held-out track](../decision/INDEPENDENT_AUDIT.md) and [film source manifest](../../MEDIA_SOURCES.md).

## Reproduce

Install the repository simulation requirements and use Python 3.9 or newer. From the release repository root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python experiments/drift_window/agent_racing/moving_decision.py --output /tmp/drift2race-moving-fresh
python experiments/drift_window/agent_racing/moving_decision.py --pilot --output /tmp/drift2race-moving-pilot
python experiments/drift_window/agent_racing/results/moving/verify_moving.py --regenerate
python tools/plot_decision.py
```

Use a fresh output directory for each run. The evaluation command writes its source hashes, seeds, thresholds and case list to `design.json` before the first case. The verifier re-scores the published arrays; `--regenerate` also re-runs each common approach and checks the causal inputs.
