# Defense against a grip challenger

The frozen evaluation produced two clean winner reversals at the 44.4 m gate. Neither met the strict faster-challenger criterion. The challenger was faster than the grip-constrained ego in both cases but slower than the drift-enabled ego in matched solo runs. The challenger also exceeded the 7° envelope by 0.035° and 0.050° when racing the drift-enabled ego. At 47.4 m, the challenger qualified as faster than both ego configurations from the same pose in both cases. All four duels in those cases ended at a road boundary.

## Protocol

Each pair shares two starting poses, the 1.50 m lkarting geometry, the dry surface instance, rival policy, common gate, measurement rules and candidate rollout budget. The challenger and the grip-constrained ego use the common sideslip execution guard. The grip-constrained ego also filters candidates using predicted peak sideslip. Actual measured sideslip determines envelope compliance. Both cars are integrated by the same nonlinear model.

The outside policy moves to the outside when it closes on the leader. The cutback policy starts with that move. While still behind, it switches inward when the leader's lateral position and direction leave sufficient inside room and the challenger has established its outside approach. During longitudinal overlap, the challenger holds its observed side and requests lateral clearance. When it closes on the leader without sufficient lateral separation, it limits its speed.

Each case has six unobstructed runs. Three use the same station, pose and speed for the challenger and both ego configurations. Three use each car's respective race-grid starting pose. Gate times are interpolated from consecutive sampled stations. Positive solo advantage means the challenger crossed earlier. The same grip limits and road footprints apply in solo validation.

A strict witness requires a solo advantage above 0.03 s over both ego configurations at equal pose, clean gate finishes with the drift-enabled ego first and the challenger first against the grip-constrained ego, retention without a confirmed rival pass in the drift-enabled duel, and at least 0.12 s of drift with the challenger within 1.25 m at some point in that interval. The drift check requires at least 8° absolute sideslip, 0.45 rad/s absolute yaw rate and 0.82 rear tire utilization. The challenger in both duels and the grip-constrained ego must stay at or below 7°.

## Frozen evaluation

Signed gate lead is the ego's station minus the challenger's at the first crossing. A dash indicates a missing clean crossing or an invalid solo pace comparison.

| Case | Gate (m) | Drift-enabled ego | Grip-constrained ego | Solo advantage vs full / grip (s) |
| --- | ---: | --- | --- | ---: |
| Outside 92 | 44.4 | Ego first, +3.262 m | Challenger first, −2.067 m | −0.265 / +0.410 |
| Outside 85 | 44.4 | Challenger road exit | Ego first, +2.341 m | −0.334 / +0.477 |
| Cutback policy 94 | 44.4 | Ego first, +3.293 m | Challenger first, −1.978 m | −0.262 / +0.412 |
| Cutback policy 76 | 44.4 | Ego road exit | Ego road exit | — / — |
| Outside 90 | 47.4 | Challenger road exit | Challenger road exit | +0.513 / +0.711 |
| Cutback policy 78 | 47.4 | Ego road exit | Ego road exit | +0.365 / +0.428 |

The Outside 92 leader drifted for 0.310 s beginning 0.53 s after launch, with the challenger 1.171 m away at the closest sample in that interval. Against the grip-constrained ego, the challenger spent 0.99 s alongside, maintained 0.0877 m minimum footprint separation and confirmed a pass before winning. The race-grid solo advantage over grip ego was 0.103 s. The cutback policy did not activate in case 94. In case 76, the challenger moved 0.625 m inward while still behind the drift-enabled ego after activating the cutback at 1.28 s. In case 78, it moved inward by 0.397 m and 0.337 m in the two arms. Both cases ended with ego road exits.

The [protocol](protocol.json) records the frozen starts, source checksums and scoring thresholds. The [summary](summary.json) and paired NPZ files preserve the complete results, including the solo pace traces.

## Reproduce

From the repository root:

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/drift-defense-repro-cache \
  .conda/sgtp-racer/bin/python \
  workshop/release/experiments/drift_window/agent_racing/defense.py \
  /tmp/drift-defense-repro --phase evaluation
```

## Engineering follow-up

A separate engineering batch screened 72 starts at three ego pace scales. The challenger qualified against grip ego in 55 cases and against both ego controllers in 31. The full arm reached the gate in three cases and the grip arm in 14. No case produced a clean winner reversal. Both arms had 94 road exits in 144 duels and 13 contacts. These starts informed the corridor-control revision. The engineering data remain outside the frozen evaluation counts. [Engineering batch totals](engineering/summary.json) · [Traces and protocols](engineering/engineering_traces.tar.gz) · [Second-version evaluation](../defense_v2/REPORT.md)
