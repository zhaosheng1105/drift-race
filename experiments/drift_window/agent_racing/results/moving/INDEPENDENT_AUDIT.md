# Independent audit of the moving fork

The selected policy finished with a stable retained pass in **3/16 formal cases**, compared with **2/16** for forced grip and **1/16** for ordinary ranking. The formal grid yielded **0/16** cases in which the selected policy started behind, completed a newly qualified drift before the first confirmed pass, and finished with a stable retained pass. The pilot’s inner/inside seed 301 demonstrated this sequence.

## Causality and scoring

I regenerated all 20 approach stops and matched their recorded states, observed friction maps, rival odds and two inferred rival-model states. The selector uses the current two-car state, observations through the decision tick and the accumulated lead hold. Its four forecasts cross estimated mean/lower grip with both rival-style hypotheses. True grip and actual rival style influence the physical observations. Their labels and the exact friction map are unavailable to the selector. The physical rival inherits its simulation state at the fork, while the forecasts initialize their own inferred rival response states.

The three branches share exact states through the fork frame and exact applied inputs through the preceding frame. Forecast hypotheses that share the same observable gap, sideslip and rival-lane bin receive the same exit at **0.65 s after the fork**. Unseen bins use one fallback. Physical arms that choose the same entry preserve identical states and reach the same bin at handoff, or share the same early termination. The independent verifier reconstructed each ranking from the common **52 × 12 × 4 = 2,496** rollout tensor and each observed handoff bin and exit choice. The guarded arm chooses from the grip subset of that common bank. Forecasts approximate the longitudinal footprint in Frenet coordinates. Physical scoring uses oriented rectangles and the raw road boundary.

A stable pass requires a clean gate, full-body clearance and at least a 0.52 m lead held for the final 0.40 s, terminal sideslip within 7.25°, and continuous stability through the final 0.15 s. The last condition checks sideslip ≤7°, yaw-rate error ≤0.65 rad/s and velocity-heading error ≤0.22 rad. The verifier recomputed body margins, first held pass and the drift and terminal stability intervals from all 60 physical branch traces. It distinguished drift that starts before a pass from a window that completes its 0.12 s qualification before the pass.

## Formal grid

| Policy | Clean gate | Held pass at gate | Stable retained pass | Selected W/T/L versus policy |
| --- | ---: | ---: | ---: | ---: |
| Selected | 15/16 | 6/16 | 3/16 | — |
| Forced grip | 13/16 | 5/16 | 2/16 | 2/14/0 |
| Ordinary same-bank ranking | 12/16 | 4/16 | 1/16 | 5/10/1 |
| Forced drift | 3/16 | 1/16 | 1/16 | — |

Wins use the declared value of +1 for a stable pass, 0 for another clean gate and −1 for failure. Strict predicted drift-versus-grip value ordering agreed with the physical ordering in 14/16 cases. The prediction favored grip, but the branches tied, in inner_outside_8803 (forecast drift-minus-grip −0.000335, physical 0) and outer_outside_9151 (forecast −1, physical 0). The latter was also the only selected loss against ordinary, which scored 0 while both forced branches scored −1. Treating absolute predicted differences up to 0.05 as ties gives 15/16 agreement.

The selector chose drift twice. In inner_inside_8543 it predicted 0.15 s of drift, but the executed drift branch never met the joint duration criterion. It reached a clean gate with value 0 while grip and ordinary failed. In inner_inside_8803, the ego was already **0.907 m ahead at the 2.80 s fork** with **10.84°** sideslip. Rear utilization was 0.63 in the drift branch at the fork, below the joint drift threshold. The pass was confirmed at **2.99 s**, before the qualified drift interval at **3.56–3.80 s**. Both drift and ordinary finished with stable passes. The two selected grip branches that finished with stable passes had already confirmed their passes before the fork. Across the formal grid, five cases began the fork at least 0.52 m ahead and four had already confirmed a pass. One exceeded 8° sideslip at the fork and none met the full instantaneous joint drift test under the drift branch's first command.

The drift branch forecast qualified drift in 13 cases and produced it in 12. The false positive was inner_inside_8543. Agreement in race-value ordering does not establish that drift created the lead.

## Pilot sequence

Inner_inside_301 reached the fork at 3.36 s while **0.612 m behind** and at **3.15°** sideslip. It drifted from **4.16 to 4.29 s**, confirmed its first pass at **4.42 s**, and maintained **0.26 s** of final stability. Forced grip reached a clean gate without final stability and ordinary failed. In the four-case pilot, selected W/T/L was 1/3/0 against grip and 1/2/1 against ordinary. The ordinary loss was inner_outside_301, which began the fork at 9.37° sideslip.

[Verifier](verify_moving.py) · [Pilot cases](pilot/cases.csv) · [Formal cases](evaluation/cases.csv)

Run the verifier with the project Python. The optional --regenerate flag reruns the approaches and compares their causal decision inputs with the archives.
