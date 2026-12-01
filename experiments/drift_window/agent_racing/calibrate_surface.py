"""Fit appearance-class grip priors using isolated single-car probes and test held-out scenes."""
import argparse
import json
from pathlib import Path

import numpy as np

from surface import (CALIBRATION, CONTACT_GRID, LATERALS, STATIONS,
                     SurfaceField, SurfaceObserver, contact_likelihood,
                     default_bend, project, wet_clusters)
from closed_loop_dynamics import FIRST, STEP
from model import CarParams
from race_rollout import rk4
from spatial import geometry_at


def track_geometry(bend):
    s = np.arange(FIRST, 53. + STEP / 2, STEP)
    return np.column_stack([geometry_at(bend, s).T, bend.center(s).T,
                            np.arctan2(bend.center(s, 1)[1], bend.center(s, 1)[0])])


def physical_probes(output, bend, track):
    rng = np.random.default_rng(471601)
    columns = []
    classes = {}
    for label, limits in (("dry", (.728, .772)), ("wet", (.392, .508))):
        estimates = []
        fit_errors = []
        quiet_accepted = 0
        for probe_index in range(120):
            grip = rng.uniform(*limits)
            excited = probe_index % 5 != 0
            s, n = 34.4, rng.uniform(-.20, .20)
            steering = rng.uniform(.27, .37) if excited else rng.uniform(0., .015)
            if probe_index % 2:
                steering *= -1.
            v = rng.uniform(3.5, 4.9)
            q = np.array([s, n, 0., v, 0., rng.uniform(-.025, .025), steering])
            xy, direction = project(bend, s, n)
            world = np.r_[xy, np.arctan2(direction[1], direction[0]), q[3:]]
            u = np.array([rng.uniform(-3.6, .8) if excited else 0., 0.])
            dt = .05
            # The numerical plant advances Cartesian pose and tire response.
            for _ in range(10):
                world = rk4(world, u, .005, CarParams(friction_coeff=grip))
            measured = world[3:6] + rng.normal(0., [.007, .025, .004])
            next_q = q.copy()
            next_q[3:6] = measured
            likelihood = contact_likelihood(q, next_q, u, dt, track)
            estimate = float(CONTACT_GRID[np.argmax(likelihood)]) if likelihood is not None else np.nan
            if np.isfinite(estimate):
                estimates.append(estimate)
                fit_errors.append(estimate - grip)
                quiet_accepted += not excited
            columns.append([label == "wet", probe_index, excited, grip, *q, *u, dt,
                            *measured, estimate])
        # Predictive spread includes heterogeneity across independent physical trials.
        classes[label] = dict(mean=float(np.mean(estimates)),
                              std=float(np.hypot(np.std(estimates, ddof=1), .021)),
                              accepted=len(estimates), total=120,
                              quiet_accepted=quiet_accepted, quiet_total=24,
                              probe_fit_mae=float(np.mean(np.abs(fit_errors))))
    np.savez_compressed(output / "physical_probes.npz", rows=np.array(columns), columns=(
        "wet", "probe", "excited", "plant_mu", "s", "n", "e", "v", "r", "beta", "delta",
        "accel", "steer_rate", "dt", "measured_v", "measured_r", "measured_beta", "mu_fit"))
    report = dict(seed=471601, simulation="single car using race_rollout.rk4",
                  sample_dt_s=.05, classes=classes)
    (output / CALIBRATION.name).write_text(json.dumps(report, indent=2) + "\n")
    return report


def heldout(output, bend):
    records = []
    frames = []
    for scene in range(48):
        kind = ("dry", "inner", "outer")[scene % 3]
        field_seed, sensor_seed = 720021 + scene, 810001 + scene
        rng = np.random.default_rng(910001 + scene)
        field = SurfaceField(kind, field_seed)
        sensor = SurfaceObserver(field, seed=sensor_seed, bend=bend)
        gap, rival_lateral = rng.uniform(.48, 1.5), rng.uniform(-.4, .4)
        ego_lateral = rng.uniform(-.28, .28)
        array_rows = []
        detected = None
        visible_wet = None
        false_frames = 0
        false_patch_frames = 0
        detected_patch = None
        for tick, station in enumerate(np.arange(31.8, 41.2, .40)):
            q = np.array([station, ego_lateral, rng.normal(0., .07), 3.6, 0., 0., 0.])
            rival = None if scene % 4 == 0 else np.r_[station + gap, rival_lateral, 0.]
            mean, lower, _ = sensor.snapshot(q, rival, tick)
            wet_true = sensor.sensor.moisture >= .65
            dry_true = sensor.sensor.moisture <= .10
            wet_seen = sensor.visible & wet_true
            predicted_wet = sensor.wet_probability >= .5
            match = predicted_wet & wet_seen
            if wet_seen.any() and visible_wet is None:
                visible_wet = dict(station=float(station),
                                   distance=float(sensor.last_distance[wet_seen].max()))
            if match.any() and detected is None:
                detected = dict(station=float(station),
                                distance=float(sensor.last_distance[match].max()),
                                lead_to_patch_start_m=float(field.properties["start"]-station))
            patch = wet_clusters(sensor.visible & (sensor.wet_probability >= .8))
            match_patch = patch & wet_seen
            if match_patch.any() and detected_patch is None:
                detected_patch = dict(station=float(station),
                                      distance=float(sensor.last_distance[match_patch].max()),
                                      lead_to_patch_start_m=float(field.properties["start"]-station))
            false_patch_frames += bool((patch & dry_true).any())
            false_frames += bool((predicted_wet & sensor.visible & dry_true).any())
            array_rows.append(dict(ego_station=station, ego=q, rival=np.full(3, np.nan) if rival is None else rival,
                                   mean=mean, lower=lower, wet_probability=sensor.wet_probability,
                                   visible=sensor.visible, occluded=sensor.blocked, score=sensor.last_scores,
                                   distance=sensor.last_distance))
        logs = {key: np.array([row[key] for row in array_rows]) for key in array_rows[0]}
        records.append(dict(scene=scene, kind=kind, field_seed=field_seed, sensor_seed=sensor_seed,
                            pose_seed=910001 + scene, rival_present=scene % 4 != 0,
                            first_wet_visible=visible_wet, first_true_wet_detection=detected,
                            first_true_wet_patch_detection=detected_patch,
                            frames_with_false_alarm=false_frames, frames_with_false_patch_alarm=false_patch_frames,
                            frames=len(array_rows)))
        frames.append({**logs, "truth": field.grid, "wet_truth": wet_true, "dry_truth": dry_true})
    raw = {key: np.stack([scene[key] for scene in frames]) for key in frames[0]}
    stored = {key: value.astype(np.float32) if value.dtype.kind == "f" else value
              for key, value in raw.items()}
    np.savez_compressed(output / "heldout_frames.npz", stations=STATIONS, laterals=LATERALS, **stored)
    visible, blocked = raw["visible"], raw["occluded"]
    truth = np.broadcast_to(raw["truth"][:, None], visible.shape)
    wet_core = np.broadcast_to(raw["wet_truth"][:, None], visible.shape)
    dry_core = np.broadcast_to(raw["dry_truth"][:, None], visible.shape)
    p_wet = raw["wet_probability"]
    predicted_wet = p_wet >= .5
    classified = visible & (wet_core | dry_core)
    errors = abs(raw["mean"] - truth)
    distances = [r["first_true_wet_detection"]["distance"] for r in records
                 if r["first_true_wet_detection"] is not None]
    leads = [r["first_true_wet_detection"]["lead_to_patch_start_m"] for r in records
             if r["first_true_wet_detection"] is not None]
    patch_detections = [r["first_true_wet_patch_detection"] for r in records
                        if r["first_true_wet_patch_detection"] is not None]
    lower_valid = truth >= raw["lower"]
    reliability = []
    bounds = np.linspace(0., 1., 6)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        bin_cells = classified & (p_wet >= lo) & (p_wet < hi)
        if bin_cells.any():
            reliability.append(dict(lower=float(lo), upper=float(hi), n=int(bin_cells.sum()),
                                    predicted=float(p_wet[bin_cells].mean()),
                                    empirical=float(wet_core[bin_cells].mean())))
    result = dict(heldout_scenes=len(records), wet_scenes=32, dry_scenes=16,
                  scenes_with_true_wet_detection=len(distances),
                  first_wet_detection_range_m=dict(median=float(np.median(distances)),
                                                   minimum=float(min(distances)), maximum=float(max(distances))),
                  median_station_lead_to_patch_m=float(np.median(leads)),
                  wet_scenes_detected_before_patch=sum(lead > 0 for lead in leads),
                  confirmed_patch_rule="At least three four-connected visible cells with wet probability >= 0.8",
                  scenes_with_true_wet_patch_detection=len(patch_detections),
                  wet_scenes_with_patch_detection_before_entry=sum(x["lead_to_patch_start_m"] > 0
                                                                  for x in patch_detections),
                  first_wet_patch_detection_median_range_m=float(np.median([x["distance"] for x in patch_detections])),
                  first_wet_patch_detection_median_station_lead_m=float(np.median(
                      [x["lead_to_patch_start_m"] for x in patch_detections])),
                  dry_scenes_with_false_patch_alarm=sum(r["frames_with_false_patch_alarm"] > 0 for r in records
                                                        if r["kind"] == "dry"),
                  dry_scene_false_patch_alarm_frame_rate=(sum(r["frames_with_false_patch_alarm"] for r in records
                                                             if r["kind"] == "dry") /
                                                          sum(r["frames"] for r in records if r["kind"] == "dry")),
                  dry_scenes_with_false_alarm=sum(r["frames_with_false_alarm"] > 0 for r in records
                                                  if r["kind"] == "dry"),
                  dry_scene_false_alarm_frame_rate=(sum(r["frames_with_false_alarm"] for r in records
                                                       if r["kind"] == "dry") /
                                                   sum(r["frames"] for r in records if r["kind"] == "dry")),
                  visible_dry_core_cell_false_alarm_rate=float(predicted_wet[visible & dry_core].mean()),
                  visible_wet_core_cell_recall=float(predicted_wet[visible & wet_core].mean()),
                  visible_cells=int(visible.sum()), occluded_cells=int(blocked.sum()),
                  visible_fraction_of_in_fov=float(visible.sum() / (visible | blocked).sum()),
                  wet_core_visible_fraction_of_in_fov=float((visible & wet_core).sum()
                                                               / ((visible | blocked) & wet_core).sum()),
                  visible_nominal_mu_mae=float(abs(.75-truth[visible]).mean()),
                  visible_wet_core_nominal_mu_mae=float(abs(.75-truth[visible & wet_core]).mean()),
                  visible_mu_mae=float(errors[visible].mean()),
                  visible_wet_core_mu_mae=float(errors[visible & wet_core].mean()),
                  visible_dry_core_mu_mae=float(errors[visible & dry_core].mean()),
                  visible_mu_lower_bound_coverage=float(lower_valid[visible].mean()),
                  visible_wet_core_lower_bound_coverage=float(lower_valid[visible & wet_core].mean()),
                  visible_dry_core_lower_bound_coverage=float(lower_valid[visible & dry_core].mean()),
                  visible_semantic_brier_score=float(np.mean((p_wet[classified]-wet_core[classified])**2)),
                  semantic_reliability=reliability, scenes=records)
    (output / "heldout_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CALIBRATION.parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    bend = default_bend()
    report = physical_probes(args.output, bend, track_geometry(bend))
    # Alternate output folders use the newly fitted calibrator for the same run.
    import surface
    surface.CALIBRATION = args.output / CALIBRATION.name
    surface.calibration.cache_clear()
    scores = heldout(args.output, bend)
    print(json.dumps({"calibration": report, "heldout": {k: v for k, v in scores.items() if k != "scenes"}},
                     indent=2))


if __name__ == "__main__":
    main()
