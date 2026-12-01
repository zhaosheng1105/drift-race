# Drift2Race defense results

The closing-speed check produced a clean drift-enabled hold with 1.60 s of side-by-side running against a challenger that covered the sector faster from an equal starting pose. Two earlier runs reversed the gate winner under the grip ablation. Neither qualified as a strict reversal against a faster challenger with both cars respecting their recorded grip limits.

## Evidence across four declared sets

The two ego arms start from the same states within each pair and use the same action bank, forecast budget and nonlinear physical model. The grip-constrained arm adds a 7° forecast filter and execution guard. The challenger uses a grip execution guard in both arms. Recorded motion determines whether the runs satisfy the 7° envelope. The chassis footprints, road boundaries and first clean center-gate crossing determine race order.

| Set | Matched cases | Challenger faster than both at equal pose | Full / grip ego retained position | Qualified drift holds | Clean / strict winner reversals |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Initial evaluation](defense/REPORT.md) | 6 | 2 | 2 / 1 | 0 | 2 / 0 |
| [Corridor-control evaluation](defense_v2/REPORT.md) | 8 | 3 | 6 / 5 | 0 | 0 / 0 |
| [Pilot-lineup seed replication](defense_v2_replicate/REPORT.md) | 8 | 8 | 8 / 2 | 6 | 0 / 0 |
| [Closing-speed check](defense_v2_closing/REPORT.md) | 8 | 8 | 3 / 3 | 3 | 0 / 0 |

Retained position requires a clean ego-first crossing, full-body clearance and a 0.52 m center lead held for at least 0.40 s at the gate, settled ego sideslip and no earlier confirmed challenger pass. A qualified drift hold also requires the challenger to cover the sector at least 0.03 s faster than either ego controller from equal pose, stay at or below 7° absolute sideslip in the duel and come within 1.25 m in station during at least one qualifying drift interval of 0.12 s or longer. A strict winner reversal adds a clean challenger win against the grip-constrained ego with both cars within the 7° envelope. Geometric retention counts in the table include grip-limit exceedances. Reported qualified drift holds and strict reversals apply the recorded limits.

## Closing-speed hold

With a 0.58 m initial gap and a challenger speed 1.22 times the ego speed, the challenger remained within projected longitudinal footprint overlap for 1.60 s. Minimum oriented-footprint separation during overlap was 0.024 m and the minimum road margin across both vehicles was 0.041 m. The drift-enabled ego drifted for 0.18 s, with the challenger as close as 0.590 m in station during drift. The challenger stayed below 5.23° sideslip, and the ego reached 44.4 m ahead by 2.519 m. The challenger was configured for a cutback, and the inward switch did not activate. The grip-constrained duel ended at a road boundary after the ego exceeded its grip envelope.

The challenger was 0.143 s faster than drift-enabled ego and 0.307 s faster than grip-constrained ego from a common pose and speed. From the actual staggered grid it was 0.012 s slower than drift-enabled ego and 0.152 s faster than grip-constrained ego. The closing-speed batch therefore measures a faster equal-pose challenger with sustained pressure, while the initial grid still gives the drift-enabled ego a small unobstructed time advantage.

## Clean matched hold

In the Outside replication at seed 5067, both ego arms held their positions and both challenger traces stayed within the grip limit. The drift-enabled ego led by 4.044 m at the 44.4 m gate and the grip-constrained ego by 0.791 m. The drift-enabled ego had a 0.12 s measured drift interval with the challenger as close as 0.907 m. The minimum body clearance was 0.258 m with drift enabled and 0.0716 m with grip constrained. The challenger was faster in both equal-pose trials and slower than the drift-enabled ego from the staggered grid.

The first version produced two clean winner reversals at 44.4 m. In both, the challenger was faster from equal pose than the grip-constrained ego and slower than the drift-enabled ego, and exceeded 7° sideslip in the drift-enabled duel. The later stage improved finish rates and demonstrated retention with stronger pace qualification. It did not reproduce a clean winner reversal under the stricter criteria.
