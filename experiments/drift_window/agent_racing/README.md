# Drift2Race on a partly wet race track

[When to drift from a moving state](results/moving/README.md) · [Paired decisions and outcomes](results/moving/evaluation/cases.csv) · [Track transfer at launch](results/decision/INDEPENDENT_AUDIT.md) · [Replay sources](MEDIA_SOURCES.md)

[English experiment films](https://drift-race.cozynutmeg2.chatgpt.site/#experiments) · [Experiment protocol](PROTOCOL.md) · [Defense results and qualifications](results/DEFENSE_REPORT.md)

The same ego policy evaluates grip, drift-oriented and waiting maneuvers under two friction hypotheses. Its score rewards safe progress and sustained position at corner exit. It updates an onboard map from forward appearance and measured vehicle response, then compares possible rival lines using the recent motion of both cars. The role changes who starts ahead and how the physical opponent responds. No term in the score rewards drifting. A planned drift reference is labeled separately from measured drift, which requires simultaneous thresholds on sideslip, yaw rate and rear tire utilization.

| Experiment | Paired evidence | Result |
| --- | --- | --- |
| [Forward perception](results/perception/heldout_summary.json) | Independent dry/wet physical calibration and 48 held-out scenes with simulated appearance, finite view and opponent shadows | 30/32 wet patches confirmed upstream of entry. No confirmed patch alerts on 16 dry scenes. Visible wet-core friction MAE 0.059 versus 0.290 using nominal grip. |
| [Two-car attack](results/attack/episodes.csv) | Six surface draws × two wet lanes × two defender preferences, five arms per condition | Gate retention out of 24 is 13 full, 7 grip-limited, 9 contact-only, 5 fixed opponent forecast and 16 exact-map. Six full-only wins relative to the cap include two runs with measured drift. |
| [Early](results/reveal_early/summary.json) and [late](results/reveal/summary.json) sensor reveal | Release forward observations at 0.28 or 0.56 s in otherwise identical duels | At both times the applied command changes before the upstream patch boundary in 12/24 pairs. Gate retention is 10/24 early, 7/24 late and 9/24 with contact alone. |
| [Cross-role control revision](results/attack_v2/episodes.csv) | The revised bank adds geometric corridor tracking, scores smaller road margins more heavily and replans twice as often. Repeat the original attack grid. | 11/24 retained full, 0 grip-limited, 16 contact-only, 1 fixed forecast and 17 exact-map. The full arm has one contact. |
| [Slower leader under pressure](results/DEFENSE_REPORT.md) | Separate same-start and staggered-grid solo times, two-car races against an outside attack or a possible cutback, and a 7°-guarded ego comparison | Qualified drift holds occur in 6/8 pilot-lineup repeats and 3/8 tighter closing-speed cases. The independently varied revised grid has 0/8 qualified drift holds and 6/8 position holds. No pair among the 30 shows a clean winner reversal meeting all pace and grip requirements. |
| [Same-agent recovery after a pass](results/recovery_race/summary.json) | On two recorded nominal trajectories, four paired impulses are applied 0.04 s after confirmation. Compare continued racing feedback, immediate grip restriction and nominal ego command replay. | Gate retention is 7/8, 6/8 and 2/8. Sustained return to nominal motion is 2/8, 5/8 and 1/8. These are development diagnostics using two fixed overtaking trajectories. |

In the 0.58 m, 1.22-speed-ratio defensive race, the follower is 0.143 s faster than the full leader over the unobstructed sector when launched from the same state. From their staggered grid the follower would arrive 0.012 s later in free running. In the duel the cars spend 1.60 s in projected longitudinal overlap. The leader sustains measured drift for 0.18 s and finishes 2.52 m ahead. The physical challenger stays within 5.23° sideslip. Six of the eight restricted ego runs in the tight-start grid exceed the requested 7° cap; such runs do not qualify as compliant winner-reversal evidence.

## Reproduce

Use the repository simulation environment with Python 3.9, NumPy, SciPy, Numba, CasADi and Matplotlib. The renderer uses Pillow and FFmpeg. These commands run from this directory. The frozen calibration shipped in results/perception is the default map calibration used by the racing experiments.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python verify.py --replay-observer
python plot_study.py
python calibrate_surface.py --output /tmp/drift2race-calibration
python attack.py --version 1 --workers 4 --output /tmp/drift2race-attack
python reveal.py --delay 0.28 --workers 4 --output /tmp/drift2race-early
python reveal.py --delay 0.56 --workers 4 --output /tmp/drift2race-late
python attack.py --version 2 --workers 4 --output /tmp/drift2race-attack-corridor
python defense.py /tmp/drift2race-defense --phase evaluation --version 1
python defense.py /tmp/drift2race-defense-corridor --phase evaluation --version 2
python defense_replicate.py /tmp/drift2race-defense-repeat
python defense_closing.py /tmp/drift2race-defense-closing
python recovery_race.py --output /tmp/drift2race-race-recovery
python render_films.py --help
```

Each racing episode has physical states, actuator commands, grip at the tires and oriented-body clearance at 100 Hz in NPZ, plus the candidate decisions and outcome in JSON. The files also record spatial estimates and visibility masks at the replanning instants. The exact friction map is available to the plant, evaluator and oracle arm. The appearance estimator takes a synthetic appearance score; this experiment does not train or test an image-based camera model. The engineering grids, frozen evaluation sets, seed replications and fixed-profile recovery diagnostics are identified separately in their protocols.
