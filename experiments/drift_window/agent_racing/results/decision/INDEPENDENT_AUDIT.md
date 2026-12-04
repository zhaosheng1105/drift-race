# Independent audit of entry and exit decisions

The frozen selector changed its response to the rival's observed state in the original lkarting bend. It retained four of 16 passes in fixed-exit execution, and nine of 16 when followed by the common rolling planner. Every fixed-exit episode on both tracks had zero qualifying pre-handoff drift duration. All eight Moscow Raceway cases terminated before the handoff. The measured evidence supports state-dependent exit selection and a retention versus completion tradeoff on lkarting.

## Independent geometry

Moscow Raceway is a distinct MIT-licensed MapZoo circuit. The packaged source slice keeps the original rows at source 52.0–79.0 m as well as the original copyright and license. Its 1.50 m analysis corridor lies inside the source road. The adapter changes station labels by a constant 25 m. It regenerates the single-car references with the same nonlinear vehicle model and spatial optimizer, with nominal reference peaks of 24.64° for the drift seed and 6.86° for the grip seed. The exact centerline and its first and second derivatives were unchanged by packaging the slice. A clean standalone tree with bundled plant assets regenerated the geometry and reference tables. [Geometry provenance](../../decision_geometry/README.md)

## Causality, budget, and scoring

- Each fixed evaluation case supplied one shared 58-entry by 14-exit by four-scenario tensor to both unconstrained selectors. The 3,248 candidate rollouts represent a shared computation. Conditional ranking grouped scenarios by the same observed handoff bin and selected one common exit per bin, with a single fallback. Independent ranking from the saved tensor reproduced each selected entry, exit map and fallback.
- At the same wet lane and seed, the two hidden rival preferences produced exactly the same initial observed maps, launch states, forecast matrix and frozen policies. The different physical rival responses could produce different bins at the 1.40 s handoff. The recovery-aware selector used different actual exits in six of eight such comparisons on lkarting. The conventional selector did so in one.
- The audit checked common starting identity, prescribed handoff timing, matching controls for identical entries before the handoff, and one selected exit per observed bin. The finite-scenario predictor uses an approximate 0.60 m gap to hold a pass. The execution requires oriented whole-body clearance, a 0.52 m station lead held for at least 0.40 s and settled sideslip at the common 47.4 m gate.
- Every selected policy failed the common 0.025 m minimum all-scenario forecast clearance requirement. In each lkarting case, exactly one of four forecast scenarios supported the recovery-aware selector's joint stable-and-retained objective. Rankings describe the behavior under partially supporting forecasts.
- A drift-directed family changes the reference available to the controller. Drift classification uses absolute sideslip, yaw rate and rear tire utilization reconstructed from the executed plant. All 120 fixed evaluation replays had zero qualifying pre-handoff duration. Three of the four fixed recovery-aware retained runs were already in the stable state at handoff. The fourth reached that state at 1.50 s. Counts of stable retained passes carry no requirement for prior drift.
- The grip restriction in the family ablation applies to the entry. The shared exit bank includes a brief drift-reference transition. The physical command guard can also exceed a requested transient envelope. The two whole-episode rolling references use a different planning budget.

## Recomputed results

I checked all 120 fixed-exit episodes and 168 rolling-tail or rolling-reference episodes. The independent checks recomputed oriented footprint separation, road margins, first termination, retained-pass criteria and the Cartesian RK4 state update on both cars. The fixed-exit checks also reconstructed tire utilization, physical grip, completed recovery windows, and observed-bin selection.

| Lkarting policy | Fixed gate completions | Fixed retained passes | Rolling-tail gate completions | Rolling-tail retained passes |
| --- | ---: | ---: | ---: | ---: |
| Recovery-aware | 4/16 | 4/16 | 9/16 | 9/16 |
| Conventional | 14/16 | 0/16 | 16/16 | 0/16 |
| Drift-directed entry | 6/16 | 4/16 | 10/16 | 9/16 |
| Grip-directed entry | 6/16 | 6/16 | 11/16 | 11/16 |
| Wait entry | 15/16 | 0/16 | 16/16 | 1/16 |
| Rolling reference from launch | — | — | 16/16 | 8/16 |
| Grip-restricted rolling reference from launch | — | — | 16/16 | 7/16 |

The rolling-tail runs preserve the fixed controls and states before 2.10 s. The first rolling action uses the state at 2.10 s. The five frozen arms made 80, 213, 95, 93 and 208 rolling forecast calls across their respective batches, in table order. Earlier episodes that had already terminated made no later calls.

In Moscow, recovery-aware, conventional and drift-directed entries all made contact at 0.25 s. Grip-directed entries made contact at 0.32 s. The wait entries ended when the rival left the corridor at 0.35 s. These outcomes occurred in all eight cases for the respective arms. No frozen episode reached its exit choice or rolling continuation. The unrestricted rolling reference from launch ended on rival boundary exits in all eight cases. The grip-restricted rolling reference ended in contact in all eight cases. These are entry-stage transfer results.

[Frozen lkarting data](evaluation/summary.json) · [Frozen Moscow data](moscow_evaluation/summary.json) · [Lkarting continuation](evaluation_mpc/summary.json) · [Moscow continuation](moscow_evaluation_mpc/summary.json) · [Protocol](PROTOCOL.md)
