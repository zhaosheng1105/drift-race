"""Re-score released episodes from trajectory and sensor arrays."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from surface import ForwardAppearance, SurfaceField, SurfaceObserver, default_bend, wet_clusters
from model import CarParams, rectangle_margin, road_margin, tire_forces
from race_rollout import car_corners

HERE = Path(__file__).resolve().parent
SEEDS = (4021, 4229, 4441, 4651, 4871, 5101)
ARMS = ("full", "grip", "contact", "fixed_rival", "oracle")


def read(path):
    return json.loads(path.read_text())


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def same(actual, recorded, label):
    if actual is None or recorded is None or isinstance(actual, (str, bool)):
        require(actual == recorded, f"{label}: {actual!r} != {recorded!r}")
    else:
        np.testing.assert_allclose(actual, recorded, atol=2e-7, rtol=0., err_msg=label)


def intervals(t, condition):
    hit = np.flatnonzero(condition)
    groups = np.split(hit, np.flatnonzero(np.diff(hit) != 1) + 1)
    return [(float(t[g[0]]), float(t[g[-1]])) for g in groups if len(g)]


def first_held(runs):
    return next((round(start + .4, 10) for start, end in runs
                 if end - start >= .4 - 1e-8), None)


def crossing(t, station, gate):
    hits = np.flatnonzero(station >= gate)
    if not len(hits):
        return None
    i = hits[0]
    if not i:
        return float(t[0])
    return float(t[i-1] + (t[i]-t[i-1]) * (gate-station[i-1]) / (station[i]-station[i-1]))


def rescore(path, bend, replay=False):
    m = read(path.with_suffix(".json"))
    with np.load(path.with_suffix(".npz")) as data:
        a = dict(data)
    t, x, y = (a[k] for k in ("t", "ego", "rival"))
    q, p = a["q_ego"], a["q_rival"]
    label = path.name
    same(np.diff(t), np.full(len(t)-1, .01), label + " step")
    same(np.rad2deg(np.max(abs(y[:, 5]))), m["rival_peak_beta_deg"], label + " rival slip")
    body = rectangle_margin(x, y)
    road = road_margin(bend, np.vstack((x, y)), 1.5).reshape(2, -1).T
    same(body, a["body_gap"], label + " body")
    same(road, a["road"], label + " road")
    stations = []
    for state, frenet in ((x, q), (y, p)):
        corners = np.concatenate([car_corners(row) for row in state])
        stations.append(bend.project(corners, initial=np.repeat(frenet[:, 0], 4))[0].reshape(-1, 4))
    clear = stations[0].min(axis=1) - stations[1].max(axis=1)
    back = stations[1].min(axis=1) - stations[0].max(axis=1)
    same(clear, a["full_clearance"], label + " clearance")
    same(back, a["rival_clearance"], label + " rival clearance")
    clean = (body >= 0.) & (road.min(axis=1) >= 0.)
    lead = q[:, 0] - p[:, 0]
    runs = intervals(t, clean & (lead >= .52) & (clear > 0.))
    rival_runs = intervals(t, clean & (lead <= -.52) & (back > 0.))
    hold = runs[-1][1] - runs[-1][0] if runs and runs[-1][1] == t[-1] else 0.
    gate = m["gate_station"]
    arrivals = [crossing(t, row[:, 0], gate) for row in (q, p)]
    if body[-1] < 0:
        status = "contact"
    elif road[-1, 0] < 0:
        status = "ego_road"
    elif road[-1, 1] < 0:
        status = "rival_road"
    elif m["role"] == "defense" and arrivals[1] is not None and (
            arrivals[0] is None or arrivals[1] < arrivals[0]):
        status = "rival_gate"
    elif arrivals[0] is not None:
        status = "gate"
    else:
        status = "timeout"
        same(t[-1], 8., label + " timeout")
    beta = np.rad2deg(x[:, 5])
    drift = (abs(beta) >= 8.) & (abs(x[:, 4]) >= .45) & (a["rear"] >= .82)
    drift_runs = intervals(t, drift)
    first = first_held(runs)
    gate_lead = bool(status == "gate" and hold >= .4 - 1e-8 and abs(beta[-1]) <= 7.25)
    rebuilt = dict(status=status, gate_lead=gate_lead, first_pass_s=first,
                   rival_first_clear_s=first_held(rival_runs), finish_lead_m=lead[-1],
                   hold_at_gate_s=hold, peak_beta_deg=abs(beta).max(), final_beta_deg=beta[-1],
                   longest_drift_s=max((end-start for start, end in drift_runs), default=0.),
                   drift_intervals=[[start, end] for start, end in drift_runs if end > start],
                   min_body_m=body.min(), min_road_m=road.min())
    for key, value in rebuilt.items():
        same(value, m[key], label + " " + key)
    field = SurfaceField(m["surface"], m["seed"])
    same(field.grid, a["truth_grid"], label + " truth map")
    same(field(np.stack([q[:, 0], p[:, 0]], axis=1),
               np.stack([q[:, 1], p[:, 1]], axis=1)), a["mu"], label + " physical grip")
    if replay:
        params = CarParams()
        rear = []
        for pose, control, mu in zip(x, a["ego_control"], a["mu"][:, 0]):
            params.friction_coeff = mu
            rear.append(tire_forces(pose[:6], [control[0], pose[6]], params)["utilization_rear"])
        same(rear, a["rear"], label + " rear tire utilization")
        rebuilt["observer"] = observer_check(m, a, field, bend)
    return m, a, rebuilt, arrivals


def observer_check(m, a, field, bend):
    """Replay eligibility, sensors and contact updates from actions and proprioception."""
    from engine import load_track
    if not hasattr(observer_check, "track"):
        observer_check.track = load_track()[1]
    arm = m["arm"]
    mode = {"oracle": "oracle", "contact": "contact"}.get(arm, "observed")
    config = dict(seed=m["seed"] + 17001, bend=bend)
    observer = SurfaceObserver(field, mode, **config)
    pre_reveal = SurfaceObserver(field, "contact", **config)
    no_contact = SurfaceObserver(field, mode, **config)
    snapshots = {round(float(t)/.01): j for j, t in enumerate(a["sensor_t"])}
    totals = np.zeros((3, 3))
    q = a["q_ego"]
    for i, pose in enumerate(q):
        t = a["t"][i]
        forward = t >= m.get("reveal_s", 0.)
        if i:
            previous = q[i-1]
            control = a["ego_control"][i-1]
            observer.update_contact(previous, pose, control, .01, observer_check.track)
            if mode == "oracle" and t <= m.get("reveal_s", 0.):
                pre_reveal.update_contact(previous, pose, control, .01, observer_check.track)
        if i not in snapshots:
            continue
        j = snapshots[i]
        active = pre_reveal if mode == "oracle" and not forward else observer
        base = SurfaceObserver(field, "contact", **config) if active is pre_reveal else no_contact
        estimate, lo, diag = active.snapshot(pose, a["q_rival"][i], i, forward_available=forward)
        bare, _, _ = base.snapshot(pose, a["q_rival"][i], i, forward_available=forward)
        same(estimate.astype("f4"), a["sensor_mean"][j], f"{arm} observer mean at {t}")
        same(lo.astype("f4"), a["sensor_lower"][j], f"{arm} observer lower at {t}")
        require(np.array_equal(observer.visible, a["sensor_visible"][j]),
                f"{arm} observer visibility at {t}")
        require(np.array_equal(observer.blocked, a["sensor_blocked"][j]),
                f"{arm} observer occlusion at {t}")
        same(diag["contact_updates"], m["decisions"][j]["sensor"]["contact_updates"],
             f"{arm} observer contact updates at {t}")
        updated = active.contact_precision > 0.
        for region, mask in enumerate((updated, updated & (field.grid <= .55),
                                        updated & (field.grid >= .70))):
            truth = field.grid[mask]
            totals[region] += [np.sum(abs(estimate[mask]-truth)), np.sum(abs(bare[mask]-truth)), mask.sum()]
    same(observer.contact_count, m["contact_updates"], f"{arm} final contact count")
    return totals


def compare_pairs(pairs, arms, baseline="full", key="gate_lead"):
    result = {}
    for other in arms:
        if other == baseline:
            continue
        pairs_present = [g for g in pairs if {baseline, other} <= g.keys()]
        wins = sum(bool(g[baseline][2][key]) and not bool(g[other][2][key]) for g in pairs_present)
        losses = sum(bool(g[other][2][key]) and not bool(g[baseline][2][key]) for g in pairs_present)
        result[other] = dict(pairs=len(pairs_present), wins=wins, losses=losses,
                             ties=len(pairs_present)-wins-losses)
    return result


def summarize(pairs, arms):
    return {arm: dict(episodes=len(rows), gate_retained=sum(row[2]["gate_lead"] for row in rows),
                      first_pass=sum(row[2]["first_pass_s"] is not None for row in rows),
                      outcomes=dict(Counter(row[2]["status"] for row in rows)),
                      max_ego_sideslip_deg=max((row[2]["peak_beta_deg"] for row in rows), default=None),
                      max_rival_sideslip_deg=max((row[0]["rival_peak_beta_deg"] for row in rows), default=None),
                      sustained_drift=sum(row[2]["longest_drift_s"] >= .12-1e-8 for row in rows),
                      contact_update_median=(float(np.median([row[0]["contact_updates"] for row in rows]))
                                             if rows else None))
            for arm in arms for rows in [[g[arm] for g in pairs if arm in g]]}


def drift_detail(name, row):
    _, a, outcome, _ = row
    measured = []
    for start, end in outcome["drift_intervals"]:
        if end-start < .12-1e-8:
            continue
        span = (a["t"] >= start) & (a["t"] <= end)
        yaw = abs(a["ego"][span, 4])
        beta = a["ego"][span, 5]
        measured.append(dict(start_s=start, end_s=end,
                             signed_peak_beta_deg=float(np.rad2deg(beta[np.argmax(abs(beta))])),
                             min_rear_utilization=float(a["rear"][span].min()),
                             min_abs_yaw_rate_rad_s=float(yaw.min())))
    return dict(condition=name, retained=outcome["gate_lead"], intervals=measured)


def paired_grid(root, bend, reveal, replay):
    arms = ("full", "contact", "oracle") if reveal else ARMS
    names = ("inside", "outside")
    data = {}
    for seed in SEEDS:
        for side in names:
            for wet in ("inner", "outer"):
                stem = f"{wet}_{side}_{seed}"
                data[stem] = {arm: rescore(root / f"{stem}_{arm}", bend, replay)
                              for arm in arms if (root / f"{stem}_{arm}.json").exists()}
    csv_path = root / "episodes.csv"
    if not reveal and csv_path.exists():
        with csv_path.open() as stream:
            for recorded in csv.DictReader(stream):
                stem, arm = recorded["episode"].rsplit("_", 1)
                if arm == "rival":
                    stem, arm = recorded["episode"].removesuffix("_fixed_rival"), "fixed_rival"
                m, _, _, _ = data[stem][arm]
                for key in ("status", "gate_lead", "first_pass_s", "finish_lead_m", "longest_drift_s",
                            "min_body_m", "min_road_m", "final_beta_deg", "peak_beta_deg"):
                    require(str(m[key] if m[key] is not None else "") == recorded[key],
                            f"{csv_path.name} {stem} {arm} {key}")
    report = dict(arms=summarize(list(data.values()), arms),
                  full_pairs=compare_pairs(list(data.values()), arms),
                  full_first_pass_pairs=compare_pairs(list(data.values()), arms, key="first_pass_s"))
    for name, group in data.items():
        if not group:
            continue
        reference = next(iter(group.values()))[1]
        for arm, (_, a, _, _) in group.items():
            np.testing.assert_array_equal(a["start_world"], reference["start_world"],
                                          err_msg=f"{name} {arm} matched start")
            np.testing.assert_array_equal(a["truth_grid"], reference["truth_grid"],
                                          err_msg=f"{name} {arm} matched truth field")
    complete = sum(len(g) == len(arms) for g in data.values())
    report["conditions_complete"] = complete
    report["conditions_expected"] = len(data)
    report["episodes_with_sustained_drift"] = {
        f"{name}_{arm}": row[2]["drift_intervals"]
        for name, group in data.items() for arm, row in group.items()
        if row[2]["longest_drift_s"] >= .12-1e-8}
    report["full_sustained_drift_details"] = [
        record for name, group in data.items() if "full" in group
        for record in [drift_detail(name, group["full"])] if record["intervals"]]
    if replay:
        report["contact_cell_replay"] = {}
        for arm in arms:
            arm_rows = [g[arm][2]["observer"] for g in data.values() if arm in g]
            totals = np.sum(arm_rows, axis=0) if arm_rows else np.zeros((3, 3))
            report["contact_cell_replay"][arm] = {
                region: dict(cell_snapshots=int(n), updated_mae=e/n if n else None,
                             no_contact_mae=b/n if n else None)
                for region, (e, b, n) in zip(("all", "wet_le_055", "dry_ge_070"), totals)}
    changes = []
    if reveal:
        saved = {(row["surface"], row["seed"], row.get("opponent", "inside")): row for row in read(root / "summary.json")} \
            if (root / "summary.json").exists() else {}
        for name, g in data.items():
            if len(g) < len(arms):
                continue
            ref = g["contact"][1]
            h = int(round(g["full"][0]["reveal_s"] / .01))
            for arm in ("full", "oracle"):
                m, a, _, _ = g[arm]
                for key in ("t", "ego", "rival", "q_ego", "q_rival"):
                    np.testing.assert_array_equal(ref[key][:h+1], a[key][:h+1], err_msg=name + arm)
                for key in ("choice", "ego_control", "rival_control"):
                    np.testing.assert_array_equal(ref[key][:h], a[key][:h], err_msg=name + arm)
                n = min(len(ref["choice"]), len(a["choice"]))
                i = next(iter(np.flatnonzero(ref["choice"][:n] != a["choice"][:n])), None)
                distance = None if i is None else m["true_patch"]["start"] - float(a["q_ego"][i, 0])
                time = None if i is None else float(a["t"][i])
                control_delta = np.max(abs(ref["ego_control"][:n] - a["ego_control"][:n]), axis=1)
                j = next(iter(np.flatnonzero(control_delta > 1e-5)), None)
                ctrl_t = None if j is None else float(a["t"][j])
                ctrl_dist = None if j is None else m["true_patch"]["start"] - float(a["q_ego"][j, 0])
                s = saved.get((m["surface"], m["seed"], "inside" if m["style"] < 0 else "outside"))
                if s:
                    same(distance, s["differences"][arm]["meters_before_patch"], name)
                    same(time, s["differences"][arm]["first_choice_difference_s"], name)
                    if "first_control_difference_s" in s["differences"][arm]:
                        same(ctrl_t, s["differences"][arm]["first_control_difference_s"], name)
                    same(g[arm][2]["gate_lead"], s["arms"][arm]["gate"], name + " reveal gate")
                changes.append(dict(condition=name, arm=arm, t=time, meters_before_patch=distance,
                                    first_control_t=ctrl_t, control_meters_before_patch=ctrl_dist))
    else:
        for seed in SEEDS:
            for side in names:
                inner, outer = (data[f"{lane}_{side}_{seed}"] for lane in ("inner", "outer"))
                for arm in arms:
                    if arm not in inner or arm not in outer:
                        continue
                    m, a, _, _ = inner[arm]
                    n, b, _, _ = outer[arm]
                    np.testing.assert_array_equal(a["start_world"], b["start_world"])
                    M = min(len(a["choice"]), len(b["choice"]))
                    i = next(iter(np.flatnonzero(a["choice"][:M] != b["choice"][:M])), None)
                    distance = None if i is None else m["true_patch"]["start"] - float(a["q_ego"][i, 0])
                    control_delta = np.max(abs(a["ego_control"][:M]-b["ego_control"][:M]), axis=1)
                    j = next(iter(np.flatnonzero(control_delta > 1.e-5)), None)
                    ctrl_t = None if j is None else float(a["t"][j])
                    ctrl_dist = None if j is None else m["true_patch"]["start"]-float(a["q_ego"][j, 0])
                    changes.append(dict(seed=seed, rival_line=side, arm=arm,
                                        first_control_t=ctrl_t, control_meters_before_patch=ctrl_dist,
                                        initial_mode_changed=m["decisions"][0]["mode"] != n["decisions"][0]["mode"],
                                        initial_candidate_changed=bool(a["choice"][0] != b["choice"][0]),
                                        t=None if i is None else float(a["t"][i]), meters_before_patch=distance))
        report["initial_mode_changes"] = dict(Counter(row["arm"] for row in changes
                                                       if row["initial_mode_changed"]))
    report["action_divergence"] = changes
    report["action_before_patch"] = {}
    for arm in arms:
        rows = [row for row in changes if row["arm"] == arm]
        before = [row["meters_before_patch"] for row in rows if (row["meters_before_patch"] or 0.) > 0.]
        controls = [row["control_meters_before_patch"] for row in rows
                    if (row.get("control_meters_before_patch") or 0.) > 0.]
        report["action_before_patch"][arm] = dict(
            pairs=len(rows), changed_choice=len(before),
            choice_distance_range_m=[min(before), max(before)] if before else None,
            changed_control=len(controls),
            control_distance_range_m=[min(controls), max(controls)] if controls else None)
    return report


def defense_check(root, bend, replay):
    if not (root / "protocol.json").exists():
        return {"status": "pending"}
    protocol = read(root / "protocol.json")
    summary = read(root / "summary.json") if (root / "summary.json").exists() else {}
    cases = {}
    for case in protocol["cases"]:
        name, gate = case["name"], case["gate"]
        prefix = root / ("defense_" + name)
        arms = {}
        race_starts = {}
        for arm in ("full", "grip"):
            path = prefix.with_name(prefix.name + "_" + arm)
            if not path.with_suffix(".json").exists():
                continue
            m, a, score, arrivals = rescore(path, bend, replay)
            race_starts[arm] = (a["q_ego"][0], a["q_rival"][0])
            first = sorted((arrival, actor) for arrival, actor in zip(arrivals, ("ego", "rival"))
                           if arrival is not None)
            lead = a["q_ego"][:, 0] - a["q_rival"][:, 0]
            gap = float(np.interp(first[0][0], a["t"], lead)) if first else None
            winner = (first[0][1] if first and abs(gap) >= protocol["gate_order_tolerance_m"]
                      and (len(first) == 1 or first[0][0] != first[1][0]) else None)
            for key, value in zip(("ego_gate_s", "rival_gate_s", "gate_gap_m", "gate_winner"),
                                  (*arrivals, gap, winner)):
                same(value, m[key], f"{name} {arm} {key}")
            drift_gaps = [min(abs(lead[(a["t"] >= start) & (a["t"] <= end)]))
                          for start, end in score["drift_intervals"]
                          if end - start >= protocol["minimum_drift_duration_s"]]
            nearest = float(min(drift_gaps)) if drift_gaps else None
            same(nearest, m["closest_rival_during_drift_m"], name + " gap during drift")
            overlap = np.maximum(a["full_clearance"], a["rival_clearance"]) <= 0.
            overlap_s = float(np.diff(a["t"])[overlap[:-1]].sum())
            min_overlap_body = float(a["body_gap"][overlap].min()) if overlap.any() else None
            same(overlap_s, m["overlap_seconds"], name + " overlap")
            same(min_overlap_body, m["overlap_body_min_m"], name + " overlap clearance")
            switches = np.flatnonzero(a["rival_block"] > 1.5)
            switched_at = float(a["t"][switches[0]]) if len(switches) else None
            same(switched_at, m["cutback"]["t_s"] if m["cutback"] else None, name + " cutback")
            arms[arm] = dict(winner=winner, gate_s=arrivals, gate_gap_m=gap, status=score["status"],
                             rival_first_clear_s=score["rival_first_clear_s"],
                             gate_retained=score["gate_lead"],
                             nearest_rival_during_drift_m=nearest,
                             ego_beta_peak_deg=score["peak_beta_deg"],
                             rival_beta_peak_deg=m["rival_peak_beta_deg"],
                             longest_drift_s=score["longest_drift_s"],
                             cutback_s=switched_at, overlap_s=overlap_s,
                             min_overlap_body_m=min_overlap_body)
        if {"full", "grip"} <= race_starts.keys():
            np.testing.assert_array_equal(race_starts["full"], race_starts["grip"],
                                          err_msg=name + " paired defense starts")
        solo_path = prefix.with_name(prefix.name + "_solo.npz")
        solo = {}
        for lineup in ("equal_pose", "race_grid"):
            if not solo_path.exists():
                continue
            with np.load(solo_path) as archive:
                trials = {}
                for actor in ("challenger", "ego_full", "ego_grip"):
                    def key(column):
                        return f"{lineup}_{actor}_{column}"
                    t, q, road = (archive[key(k)] for k in ("t", "state", "road"))
                    if "full" in race_starts:
                        ego_start, rival_start = race_starts["full"]
                        if lineup == "equal_pose" and protocol.get("equal_pose_basis") == "ego_race_grid":
                            same(q[0], ego_start, name + " equal pose")
                        if lineup == "race_grid":
                            same(q[0], rival_start if actor == "challenger" else ego_start,
                                 name + " solo race-grid pose")
                    arrival = crossing(t, q[:, 0], gate)
                    measured_beta = float(np.rad2deg(abs(q[:, 5]).max()))
                    trials[actor] = dict(gate_s=arrival, beta_peak_deg=measured_beta,
                                         min_road_m=float(road.min()),
                                         status="ego_road" if road.min() < 0. else (
                                             "gate" if arrival is not None else "timeout"))
                    if name in summary:
                        for k, value in trials[actor].items():
                            same(value, summary[name]["solo"][lineup][actor][k], name + " solo " + k)
                for actor in ("ego_full", "ego_grip"):
                    comp, chal = trials[actor], trials["challenger"]
                    valid = (comp["status"] == chal["status"] == "gate"
                             and chal["beta_peak_deg"] <= protocol["beta_limit_deg"]
                             and (actor == "ego_full" or comp["beta_peak_deg"] <= protocol["beta_limit_deg"]))
                    advantage = comp["gate_s"] - chal["gate_s"] if valid else None
                    key_name = f"challenger_advantage_vs_{actor}_s"
                    trials[key_name] = advantage
                    if name in summary:
                        same(advantage, summary[name]["solo"][lineup][key_name], name + " pace")
            solo[lineup] = trials
        matched, clean_flip, qualification, strict_hold = None, None, None, None
        if {"full", "grip"} <= arms.keys() and "equal_pose" in solo:
            clean_flip = (arms["full"]["winner"] == "ego" and arms["grip"]["winner"] == "rival"
                          and all(a["status"] in ("gate", "rival_gate") for a in arms.values()))
            qualification = {actor: (solo["equal_pose"][f"challenger_advantage_vs_{actor}_s"] or 0.)
                             > protocol["minimum_pace_advantage_s"] for actor in ("ego_full", "ego_grip")}
            strict_hold = bool(all(qualification.values()) and arms["full"]["status"] == "gate"
                               and arms["full"]["winner"] == "ego"
                               and (not protocol.get("require_retained_position", False)
                                    or arms["full"]["gate_retained"])
                               and arms["full"]["rival_first_clear_s"] is None
                               and arms["full"]["longest_drift_s"] >= protocol["minimum_drift_duration_s"]
                               and arms["full"]["nearest_rival_during_drift_m"] is not None
                               and arms["full"]["nearest_rival_during_drift_m"] <= protocol["maximum_rival_gap_during_drift_m"]
                               and arms["full"]["rival_beta_peak_deg"] <= protocol["beta_limit_deg"])
            if "faster_challenger_clean_drift_hold" in summary.get(name, {}):
                same(strict_hold, summary[name]["faster_challenger_clean_drift_hold"], name + " strict drift hold")
            matched = bool(clean_flip and strict_hold
                           and arms["grip"]["ego_beta_peak_deg"] <= protocol["beta_limit_deg"]
                           and arms["grip"]["rival_beta_peak_deg"] <= protocol["beta_limit_deg"])
            if name in summary:
                same(matched, summary[name]["matched_drift_win"], name + " matched drift win")
        cases[name] = dict(arms=arms, solo=solo, clean_flip=clean_flip,
                           qualified_advantage=qualification, drift_hold=strict_hold, matched_drift_win=matched)
    return {"cases": cases, "clean_flips": sum(c["clean_flip"] is True for c in cases.values()),
            "strict_drift_holds": sum(c["drift_hold"] is True for c in cases.values()),
            "matched_wins": sum(c["matched_drift_win"] is True for c in cases.values()),
            "cases_complete": sum(c["matched_drift_win"] is not None for c in cases.values())}


def optics_source_boundary():
    class SemanticOnly:
        moisture = SurfaceField("inner", SEEDS[0]).moisture

        @property
        def grid(self):
            raise AssertionError("Non-oracle opened true grip grid")

        def __call__(self, *args):
            raise AssertionError("Non-oracle queried true grip at a cell")

    field, bend = SemanticOnly(), default_bend()
    q = np.array([33., 0., 0., 4., 0., 0., 0.])
    rival = np.array([33.75, .1, 0.])
    for mode in ("observed", "contact"):
        SurfaceObserver(field, mode, 13, bend).snapshot(q, rival, 0)
    unobstructed = ForwardAppearance(field, 13, bend)
    with_shadow = ForwardAppearance(field, 13, bend)
    for _ in range(2):
        scores, _, visible, _ = unobstructed.capture(q, None)
        shadow, _, clear, blocked = with_shadow.capture(q, rival)
        require(blocked.any(), "Paired camera check needs an occluded cell")
        np.testing.assert_array_equal(scores[visible & clear], shadow[visible & clear])


def optics_check(root):
    if not (root / "heldout_summary.json").exists():
        return {"status": "pending"}
    optics_source_boundary()
    s = read(root / "heldout_summary.json")
    with np.load(root / "heldout_frames.npz") as z:
        visible, occluded = z["visible"], z["occluded"]
        wet, dry = z["wet_truth"][:, None], z["dry_truth"][:, None]
        truth = z["truth"][:, None]
        error = abs(z["mean"] - truth)
        p = z["wet_probability"]
        scores, distances = z["score"], z["distance"]
        same(int(visible.sum()), s["visible_cells"], "visible")
        same(int(occluded.sum()), s["occluded_cells"], "occluded")
        require(not (visible & occluded).any(), "visible and occluded masks overlap")
        require(np.array_equal(np.isfinite(scores), visible), "raw appearance leaked outside visible mask")
        results = {}
        for key, mask in (("visible", visible), ("visible_wet_core", visible & wet),
                          ("visible_dry_core", visible & dry)):
            results[f"{key}_mu_mae"] = float(error[mask].mean())
            same(results[f"{key}_mu_mae"], s[f"{key}_mu_mae"], key + " MAE")
        details = []
        ranges = []
        for i, scene in enumerate(s["scenes"]):
            field = SurfaceField(scene["kind"], scene["field_seed"])
            same(field.grid, z["truth"][i], "held-out field")
            confirmed = np.array([wet_clusters((prob >= .8) & vis) for prob, vis in zip(p[i], visible[i])])
            observed = np.flatnonzero((confirmed & wet[i]).any(axis=(1, 2)))
            alert = int(observed[0]) if len(observed) else None
            false = int((confirmed & dry[i]).any(axis=(1, 2)).sum())
            same(false, scene["frames_with_false_patch_alarm"], "false patch alerts")
            saved = scene["first_true_wet_patch_detection"]
            require((alert is None) == (saved is None), "first confirmed wet patch mismatch")
            if alert is not None:
                np.testing.assert_allclose(z["ego_station"][i, alert], saved["station"], atol=3e-6, rtol=0.)
                distance = float(distances[i, alert][confirmed[alert] & wet[i, 0]].max())
                np.testing.assert_allclose(distance, saved["distance"], atol=3e-6, rtol=0.)
                ranges.append(distance)
            details.append((saved, false, scene["kind"]))
        results.update(confirmed=sum(d is not None for d, _, _ in details),
                       before_patch=sum(d is not None and d["lead_to_patch_start_m"] > 0 for d, _, _ in details),
                       dry_scenes_false_alerts=sum(f > 0 for _, f, kind in details if kind == "dry"))
        results["confirmation_median_distance_m"] = float(np.median(ranges))
        same(results["confirmation_median_distance_m"], s["first_wet_patch_detection_median_range_m"],
             "median optical range")
        same(results["confirmed"], s["scenes_with_true_wet_patch_detection"], "confirmed patches")
        same(results["before_patch"], s["wet_scenes_with_patch_detection_before_entry"], "early patches")
        same(results["dry_scenes_false_alerts"], s["dry_scenes_with_false_patch_alarm"], "dry alerts")
    with np.load(root / "physical_probes.npz") as z:
        names = {k: i for i, k in enumerate(z["columns"])}
        rows = z["rows"]
    calibration = read(root / "physical_calibration.json")
    for kind in ("wet", "dry"):
        samples = rows[rows[:, names["wet"]] == (kind == "wet")]
        fit = samples[:, names["mu_fit"]]
        good = np.isfinite(fit)
        c = calibration["classes"][kind]
        same(int(good.sum()), c["accepted"], kind + " accepted probes")
        same(int((good & (samples[:, names["excited"]] == 0)).sum()),
             c["quiet_accepted"], kind + " quiet probes")
        same(float(fit[good].mean()), c["mean"], kind + " contact prior mean")
        same(float(np.hypot(np.std(fit[good], ddof=1), .021)), c["std"], kind + " contact prior std")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--defense", type=Path, help="Alternate path for the defense evaluation")
    parser.add_argument("--replay-observer", action="store_true", help="Also replay all contact and appearance estimates")
    args = parser.parse_args()
    root, bend = args.results, default_bend()
    defense_dirs = ([args.defense] if args.defense else sorted(
        d for d in root.glob("defense*") if d.is_dir()))
    report = dict(attack=paired_grid(root / "attack", bend, False, args.replay_observer),
                  reveal=paired_grid(root / "reveal", bend, True, args.replay_observer),
                  reveal_early=paired_grid(root / "reveal_early", bend, True, args.replay_observer),
                  defense={d.name: defense_check(d, bend, args.replay_observer) for d in defense_dirs},
                  optics=optics_check(root / "perception"))
    for extra in sorted(root.glob("attack_*")):
        if extra.is_dir():
            report[extra.name] = paired_grid(extra, bend, False, args.replay_observer)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
