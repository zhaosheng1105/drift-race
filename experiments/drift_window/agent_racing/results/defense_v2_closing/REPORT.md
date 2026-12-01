# Closing-speed defense check

The drift-enabled ego recorded three compliant drift holds in eight closing-speed cases. The challenger was faster than both ego controllers from equal pose in all eight. It also beat the grip-constrained ego in all eight staggered-grid solo comparisons by 0.067–0.153 s. The initial lead offset the challenger's pace against the drift-enabled ego, which was 0.011–0.097 s faster from the actual grid. None met the stronger criterion of a challenger faster than the drift-enabled ego from the actual stagger.

## Protocol

The check kept the corridor controller and scoring thresholds fixed. It started from the Outside seed-replication lineup and crossed two legal initial gaps (0.58 and 0.73 m), two challenger-to-ego initial speed ratios (1.12 and 1.22), and both challenger policies. Each case uses an unused dry-surface seed. Both ego arms share the same starting states and 44.4 m gate. Initial footprint clearances were 0.093 and 0.244 m for the two gaps, with a minimum road margin of 0.180 m across all starts.

| Initial gap (m) | Speed ratio | Policy | Drift-enabled ego | Grip-constrained ego |
| ---: | ---: | --- | --- | --- |
| 0.58 | 1.12 | Outside | Qualified drift hold | Ego first, above 7° |
| 0.58 | 1.12 | Cutback | Qualified drift hold | Ego road exit |
| 0.58 | 1.22 | Outside | Challenger road exit | Ego road exit |
| 0.58 | 1.22 | Cutback | Qualified drift hold | Ego road exit |
| 0.73 | 1.12 | Outside | Challenger road exit | Ego held |
| 0.73 | 1.12 | Cutback | Challenger road exit | Ego held |
| 0.73 | 1.22 | Outside | Challenger road exit | Ego road exit |
| 0.73 | 1.22 | Cutback | Challenger road exit | Ego road exit |

No run activated an inside switch in this check. There were no clean challenger wins or strict winner reversals.

## Closest clean contest

At a 0.58 m initial gap and 1.22 speed ratio, the challenger with the cutback policy closed to a minimum center gap of 0.424 m. The cars were longitudinally alongside for 1.60 s, with at least 0.024 m of oriented-footprint separation during those samples. The drift-enabled ego drifted for 0.18 s between 0.88 and 1.06 s. The challenger was as close as 0.590 m during that interval and reached at most 5.23° sideslip before the gate. The two cars maintained at least 0.041 m of road margin. The ego remained ahead by 2.519 m at first gate crossing.

In equal-pose solo runs the challenger was 0.143 s faster than drift-enabled ego and 0.307 s faster than grip-constrained ego. From the actual grid it was 0.012 s slower than drift-enabled ego and 0.152 s faster than grip-constrained ego. The grip-constrained duel ended at a road boundary after ego sideslip exceeded 7°. The matched result supports a clean drift-enabled hold with a pace-qualified challenger and sustained side-by-side running.

[Protocol and source checksums](protocol.json) · [All results](summary.json) · [Seed replication](../defense_v2_replicate/REPORT.md)

From the repository root:

```sh
OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/drift-defense-closing-cache \
  .conda/sgtp-racer/bin/python \
  workshop/release/experiments/drift_window/agent_racing/defense_closing.py \
  /tmp/drift-defense-closing
```
