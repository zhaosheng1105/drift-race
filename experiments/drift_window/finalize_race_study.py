"""Merge the corrected starting poses and check the three experiments end to end."""

import argparse
import json
from pathlib import Path

import numpy as np

from race_benchmark import METHODS, MIN_SPAWN_SEPARATION, write_results
from race_strong_baselines import EXTRA_METHODS
from race_rollout import PASS_GAP, PASS_HOLD


def read(path):
    return json.loads(path.read_text())


def check_rollouts(row, saved):
    first_ego, first_rival = None, None
    for method, result in row["methods"].items():
        ns = lambda name: saved[f"{method}_{name}"]
        first_ego = ns("ego")[0] if first_ego is None else first_ego
        first_rival = ns("rival")[0] if first_rival is None else first_rival
        np.testing.assert_allclose(ns("ego")[0], first_ego, rtol=0, atol=1e-8)
        np.testing.assert_allclose(ns("rival")[0], first_rival, rtol=0, atol=1e-8)
        assert float(ns("body_gap")[0]) >= MIN_SPAWN_SEPARATION - 1e-6
        assert float(ns("road_margin")[0]) >= 0.
        t = ns("t")
        np.testing.assert_allclose(t[-1], result["elapsed"], rtol=0, atol=1e-8)
        if result["success"]:
            gap=ns("stations")[:,0]-ns("stations")[:,1]
            ready=(gap>=PASS_GAP)&(ns("clear_gap")>0.)
            start=np.flatnonzero(~ready)[-1]+1
            assert t[-1]-t[start]>=PASS_HOLD-1e-8
            assert t[-2]-t[start]<PASS_HOLD+1e-8
            assert min(ns("body_gap"))>=0. and min(ns("road_margin"))>=0.
            np.testing.assert_allclose(t[-1], result["pass_time"], rtol=0, atol=1e-8)


def verify_embodiment(root, report):
    stages = [("perception","surface_00",("informed","stale"),"notice_s"),
              ("recovery","recovery_01",("feedback","open"),"shock_time")]
    for folder,case,modes,event in stages:
        row=read(root/folder/f"{case}.json")
        t0=row[event]
        with np.load(root/folder/f"{case}.npz") as z:
            a,b=modes
            ta,tb=z[f"{a}_t"],z[f"{b}_t"]
            left,right=ta<t0-1e-8,tb<t0-1e-8
            np.testing.assert_allclose(ta[left],tb[right],rtol=0,atol=1e-9)
            for field in ("ego","rival","controls","mu"):
                np.testing.assert_allclose(z[f"{a}_{field}"][left],z[f"{b}_{field}"][right],
                                           rtol=0,atol=1e-9)
            if folder=="perception":
                at=[np.flatnonzero(np.isclose(t,t0,atol=1e-9))[0] for t in (ta,tb)]
                np.testing.assert_allclose(z[f"{a}_ego"][at[0]],z[f"{b}_ego"][at[1]],rtol=0,atol=1e-9)
                assert row["informed"]["success"] and row["stale"]["status"]=="road"
                assert min(z[f"{a}_road_margin"])>=0 and min(z[f"{a}_body_gap"])>=0
            else:
                made=row["branches"]["feedback"]
                assert row["reference_pass_s"]<t0
                assert made["drift_hold_s"]>=.30 and made["recovery_s"] is not None
                assert min(z[f"{a}_road_margin"])>=0 and min(z[f"{a}_body_gap"])>=0
                assert row["branches"]["open"]["status"]=="road"
            report[folder]=dict(case=case,common_prefix_samples=int(left.sum()))


def finalize(root):
    source=root/"main"
    repair=root/"spawn_repair"
    output=root/"final"
    output.mkdir(parents=True,exist_ok=True)
    other=root/"comparison"
    second=root/"spawn_repair_comparison"
    cases=[]
    repaired=[]
    for path in sorted(source.glob("s[0-9]*.json")):
        altered=(repair/path.name).exists()
        base_dir=repair if altered else source
        comparison_dir=second if altered else other
        row=read(comparison_dir/path.name)
        if altered:
            repaired.append(dict(id=row["id"],**row["spawn"]))
        with np.load((base_dir/path.name).with_suffix(".npz")) as base, np.load(
                (comparison_dir/path.name).with_suffix(".npz")) as extra:
            arrays={**dict(base),**dict(extra)}
        check_rollouts(row,arrays)
        np.savez_compressed(output/path.with_suffix(".npz").name,**arrays)
        (output/path.name).write_text(json.dumps(row,indent=2)+"\n")
        cases.append(row)
    assert len(cases)==24
    manifest=read(source/"manifest.json")
    (output/"manifest.json").write_text(json.dumps(
        dict(**manifest,geometric_spawn_repairs=repaired,baseline_methods=METHODS+EXTRA_METHODS),
        indent=2)+"\n")
    write_results(output,cases,METHODS+EXTRA_METHODS)
    audit=dict(main_cases=len(cases),method_rows=len(cases)*(len(METHODS)+len(EXTRA_METHODS)),
               repaired_scenarios=repaired)
    verify_embodiment(root,audit)
    (output/"validation.json").write_text(json.dumps(audit,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    args=parser.parse_args()
    finalize(args.results)
