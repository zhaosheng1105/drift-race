# Sources for the short race replays

The camera, vehicle footprints and trails use archived Cartesian poses. The side-by-side views share the same simulation clock and map scale. At a marked event the playback briefly holds the corresponding recorded frame.

From the release directory, run the renderer with the racing environment's Python and FFmpeg:

```sh
python experiments/drift_window/agent_racing/render_simple_race.py preset decision-drift docs/media/decision-drift.mp4
```

Replace `decision-drift` with any stem below. The renderer saves the matching JPG beside the MP4. Source paths are relative to `experiments/drift_window`. In grouped archives, the named arms are NPZ prefixes.

| Media stems | Recorded source and arms |
|---|---|
| `passing` | `study_results/final/s32.15_gap1.70.npz`, drift_race / open_nlp |
| `perception` | `agent_racing/results/attack/inner_inside_4441_full.npz`, one race shown with road truth and onboard map |
| `reveal` | `agent_racing/results/reveal_early/inner_outside_4651_{full,contact}.npz` |
| `attack` | `agent_racing/results/attack/{inner,outer}_inside_4021_full.npz` |
| `agent-defense` | `agent_racing/results/defense_v2_replicate/defense_rep_outside_5067_{full,grip}.npz` |
| `recovery-agent` | `agent_racing/results/recovery_race/attack_v2_inner_outside_4229_full_recovery_01_{feedback,immediate_grip,open}.npz` |
| `recovery` | `study_results/recovery/recovery_01.npz`, feedback / immediate_grip / open |
| `envelope` | `grip_ablation_results/wet.npz`, both / grip_envelope |
| `defense` | `closed_loop_results/wet.npz`, both / neither |
| `preview` | `study_results/perception/surface_00.npz`, informed / stale |
| `exit-check` | `agent_racing/results/decision/evaluation/outer_outside_6727/{recovery_aware,conventional}.npz` |
| `decision-grip` | `agent_racing/results/moving/evaluation/inner_inside_8219/{grip,drift}.npz`, fork at 3.36 s |
| `decision-drift` | `agent_racing/results/moving/evaluation/inner_inside_8803/{drift,grip}.npz`, fork at 2.80 s |
| `decision-entry` | `agent_racing/results/moving/pilot/inner_inside_301/{drift,grip}.npz`, fork at 3.36 s |

The moving-run cases have matching ego and rival poses and controls before the fork. In the `decision-drift` example both runs first confirm the pass at 2.99 s. The managed slide occurs afterward. The development example in `decision-entry` records two retained passes.

The `compare` command accepts one to three NPZ archives with `t`, `ego`, `rival`, `q_ego`, and `q_rival`. Global states begin with `x`, `y`, and heading in radians. Local states begin with station in meters. An optional `truth_grid` colors low-grip cells. For an onboard-map view, include `sensor_t`, `sensor_mean`, and `sensor_visible`. A JSON sidecar can supply `track` and `gate_station`. Pass one `--label` and, optionally, one `--result` for each archive. Set `--event TIME CAPTION` to hold a record frame at an annotated event.
