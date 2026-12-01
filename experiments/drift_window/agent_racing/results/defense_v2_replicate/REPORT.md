# Defense replication at two pilot lineups

The drift-enabled ego retained position in all eight runs. Six met the near-rival drift, faster-challenger and seven-degree challenger criteria. The grip-constrained ego reached the gate first in three runs and met the sustained retention criterion in two. Three grip-constrained duels ended in contact and two ended when the challenger left the road. No challenger won a clean gate finish, so the replication establishes clean drift retention in these lineups without a strict winner reversal.

The same two pilot-derived lineups were tested at four previously unused dry-surface and observation seeds. Both lineups start near 33.8 m, hold the 44.4 m gate fixed and share the controller and scoring protocol from the second-version evaluation. The starts are repeated to check sensitivity to seeds. They provide no independent test of new geometry. Three clean drift holds used the cutback policy, which did not activate its inward switch in those drift-enabled runs.

| Lineup | Seed | Drift-enabled ego | Grip-constrained ego | Qualified drift hold |
| --- | ---: | --- | --- | --- |
| Outside | 5013 | Ego held | Ego held | No |
| Outside | 5041 | Ego held | Contact | No |
| Outside | 5067 | Ego held | Ego held | Yes |
| Outside | 5099 | Ego held | Contact | Yes |
| Cutback policy | 5013 | Ego held | Challenger road exit | Yes |
| Cutback policy | 5041 | Ego held | Ego first, +0.301 m | Yes |
| Cutback policy | 5067 | Ego held | Challenger road exit | Yes |
| Cutback policy | 5099 | Ego held | Contact | Yes |

## Outside, seed 5067

The equal-pose challenger covered the sector in 3.213 s, compared with 3.363 s for drift-enabled ego and 3.527 s for grip-constrained ego. The challenger was 0.151 s faster than drift-enabled ego and 0.315 s faster than grip-constrained ego. Its peak absolute sideslip was 6.08° in the solo run. From the actual staggered grid, the challenger started 0.91 m behind and was 0.143 s slower than drift-enabled ego in their unobstructed runs. It was 0.021 s faster than grip-constrained ego from the staggered grid.

In the matched duels, the drift-enabled ego reached the 44.4 m gate first with a 4.044 m lead. It drifted from 0.68 to 0.80 s, with the challenger as close as 0.907 m in station. A later drift interval lasted 0.170 s. Its minimum footprint clearance from the challenger was 0.258 m, minimum road margin across the two cars was 0.102 m, and the challenger peaked at 6.06° sideslip. The grip-constrained ego held with a 0.791 m lead. It spent 1.93 s alongside the challenger and maintained at least 0.0716 m footprint separation. The challenger peaked at 4.64° in that duel.

The cutback policy executed an outside-to-inside switch in the grip-constrained runs at seeds 5013 and 5067. In both, it moved about 0.476 m inward while still behind. Both ended when the challenger left the road.

[Protocol](protocol.json) · [Complete results and solo qualification](summary.json) · [Second-version evaluation](../defense_v2/REPORT.md)

From the repository root:

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/drift-defense-replicate-cache \
  .conda/sgtp-racer/bin/python \
  workshop/release/experiments/drift_window/agent_racing/defense_replicate.py \
  /tmp/drift-defense-replicate
```
