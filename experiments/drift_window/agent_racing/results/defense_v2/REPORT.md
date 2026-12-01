# Defense with corridor control

The second planner reached the gate in six of eight drift-enabled runs and five of eight grip-constrained runs. Three lineups qualified the challenger as faster in both equal-pose solo comparisons. The drift-enabled ego retained position in those three lineups. None met the full near-rival drift and grip-compliance criteria. A separate seed replication at two pilot lineups produced six clean drift holds in eight trials. Neither set produced a strict winner reversal. [Seed replication](../defense_v2_replicate/REPORT.md)

## Controller and protocol

Both ego arms evaluate the same action bank and replan every 0.14 s. The revised bank adds nine geometric corridor actions. Archived tracking actions receive anticipatory footprint guidance near the road boundary. Both arms use the same planner scoring with a road margin penalty. The grip arm adds the existing seven-degree forecast filter and command guard. The v2 challenger blends grip-line tracking with corridor control when passing or recovering its line. Its outside and cutback strategies preserve clearance when alongside and pace the leader when the lane has insufficient room.

The v2 equal-pose solo qualification uses the actual race-grid ego pose and speed for all three controllers. Separate staggered-grid solo results use each actor's own race spawn. Both vehicles' geometric pose and dynamics remain identical across arm comparisons. The first clean center-gate crossing determines race order, with linear interpolation and a 0.02 m order tolerance. A qualified clean drift hold requires an equal-pose solo advantage above 0.03 s over both ego controllers, at least 0.40 s of continuous whole-body clearance at the gate, no earlier confirmed pass by the challenger, settled ego sideslip at the gate, and challenger sideslip at or below 7°. It also requires at least 0.12 s of measured drift, with the challenger no more than 1.25 m away in station at some point in the interval. A strict winner reversal additionally requires the challenger to win the clean matched grip duel with both vehicles at or below 7°.

## Eight new lineups

Solo advantage is ego time minus challenger time from equal pose. A dash indicates an invalid qualification run or missing clean gate crossing.

| Case | Gate (m) | Drift-enabled ego | Grip-constrained ego | Solo advantage vs full / grip (s) |
| --- | ---: | --- | --- | ---: |
| Outside 91 | 44.4 | Ego first, +3.814 m | Challenger road exit | +0.155 / +0.319 |
| Cutback policy 92 | 44.4 | Ego first, +4.055 m | Challenger road exit | +0.129 / +0.294 |
| Outside 76 | 44.4 | Ego first, +3.107 m | Ego first, +1.835 m | — / — |
| Cutback policy 83 | 44.4 | Ego first, +1.973 m | Ego first, +1.204 m | — / — |
| Outside 77 | 44.4 | Challenger road exit | Ego first, +1.569 m | — / — |
| Outside 90 extended | 47.4 | Ego first, +2.394 m | Challenger road exit | +0.294 / +0.294 |
| Cutback policy 84 extended | 47.4 | Challenger road exit | Ego first, +1.646 m | — / — |
| Cutback policy 71 extended | 47.4 | Ego first, +1.507 m | Ego first, +1.260 m | — / — |

The 47.4 m Outside 90 case also qualified from the staggered race-grid starts, where the challenger was 0.080 s faster than either ego arm. Its drift-enabled race included 0.26 s of measured drift and retained the lead. The challenger exceeded 7° and was more than 2.14 m away during sustained drift. In Cutback 83, the challenger switched from the outside and moved 0.737 m inward behind the drift-enabled ego, and both arms reached the gate. The challenger exceeded 7° in both.

The engineering comparison used 36 identical lineups sampled from the first engineering batch. V1 completed 10 of the 72 matched-arm runs at the gate, compared with 45 for v2. This comparison changes the candidate bank, replanning interval, road scoring and challenger controller together. [Paired development totals](engineering/summary.json)

[Protocol and source checksums](protocol.json) · [Results and solo qualification](summary.json)

From the repository root:

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/drift-defense-v2-repro-cache \
  .conda/sgtp-racer/bin/python \
  workshop/release/experiments/drift_window/agent_racing/defense.py \
  /tmp/drift-defense-v2-repro --phase evaluation --version 2
```
