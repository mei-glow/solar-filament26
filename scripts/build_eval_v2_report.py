"""Collect evaluator-v2 results into reports/magfilo_v1_eval_v2 (summary.csv + per-seed JSONs).

Sources (not versioned): outputs/results_v2/baseline_magfilo_v1_{method}_s{seed}/{val,test}_best.json
and outputs/ssh/mask_rcnn/seed{seed}/ssh_runs/final_mlp_soft/result.json.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
OUT = R / "reports/magfilo_v1_eval_v2"
SEEDS = range(3020, 3025)
METHODS = ["mask_rcnn", "cascade_mask_rcnn", "htc", "solov2", "condinst", "queryinst", "mask2former"]
# Locally trained baselines, re-scored in place (outputs/results/...) by jobs/reeval_local_v2_task.sh.
LOCAL = {
    "yolov8l": "outputs/results/magfilo_v1_yolov8l_s{s}",
    "fullres_unet": "outputs/results/baseline_magfilo_v1_fullres_unet_s{s}",
    "edgeattnet": "outputs/results/baseline_magfilo_v1_edgeattnet_s{s}",
    "maskrcnn_consensus": "outputs/results/baseline_magfilo_v1_maskrcnn_consensus_s{s}",
    "detr_crop_unet": "outputs/results/baseline_magfilo_v1_detr_crop_unet_s{s}",
}


def stats(values):
    a = np.asarray(values, float)
    return a.mean(), (a.std(ddof=1) if len(a) > 1 else 0.0)


def main():
    rows, runs = [], []
    sources = {m: f"outputs/results_v2/baseline_magfilo_v1_{m}_s{{s}}" for m in METHODS} | LOCAL
    for m, pattern in sources.items():
        per = []
        for s in SEEDS:
            src = R / pattern.format(s=s)
            if not (src / "test_best.json").is_file():
                src = OUT / "individual" / m / f"seed{s}"  # fall back to the already archived copy
            if not (src / "test_best.json").is_file():
                continue
            if "legacy_global_pq" not in json.loads((src / "test_best.json").read_text()):
                continue  # still an old-evaluator result
            dst = OUT / "individual" / m / f"seed{s}"; dst.mkdir(parents=True, exist_ok=True)
            if src.resolve() != dst.resolve():
                for f in ("val_best.json", "test_best.json"):
                    shutil.copy(src / f, dst / f)
            v, t = json.loads((src / "val_best.json").read_text()), json.loads((src / "test_best.json").read_text())
            per.append((v["global_pq"], t["global_pq"], t["sq"], t["rq"], t["legacy_global_pq"]))
            runs.append(dict(method=m, seed=s, val_global_pq=v["global_pq"], test_global_pq=t["global_pq"],
                             test_sq=t["sq"], test_rq=t["rq"], test_legacy_global_pq=t["legacy_global_pq"],
                             score_threshold=t.get("score_threshold", t.get("threshold")), min_area=t.get("min_area")))
        if per:
            rows.append((m, per))
    per = []
    for s in SEEDS:
        f = R / f"outputs/ssh/mask_rcnn/seed{s}/ssh_runs/final_mlp_soft/result.json"
        dst = OUT / "individual" / "ssh_mask_rcnn" / f"seed{s}"
        if f.is_file():
            r = json.loads(f.read_text())
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "result.json").write_text(json.dumps({"val_best": r["val_best"], "test": r["test"],
                                                         "head": {k: r["args"][k] for k in ("feats", "model", "label", "epochs", "lr", "wd", "bs", "train_seed")}},
                                                        indent=2, default=float) + "\n")
        elif (dst / "result.json").is_file():
            r = json.loads((dst / "result.json").read_text())  # archived copy
        else:
            continue
        t = r["test"]
        per.append((r["val_best"]["gPQ"], t["global_pq"], t["sq"], t["rq"], t["legacy_global_pq"]))
        runs.append(dict(method="ssh_mask_rcnn", seed=s, val_global_pq=r["val_best"]["gPQ"], test_global_pq=t["global_pq"],
                         test_sq=t["sq"], test_rq=t["rq"], test_legacy_global_pq=t["legacy_global_pq"],
                         score_threshold=r["val_best"]["tau"], min_area=r["val_best"]["min_area"]))
    if per:
        rows.append(("ssh_mask_rcnn", per))
    summary = []
    for m, per in rows:
        a = np.array(per)
        vm, vs = stats(a[:, 0]); tm, ts = stats(a[:, 1])
        summary.append(dict(method=m, n_seeds=len(a), val_global_pq=vm, val_std=vs, test_global_pq=tm, test_std=ts,
                            test_sq=a[:, 2].mean(), test_rq=a[:, 3].mean(), test_legacy_global_pq=a[:, 4].mean()))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).sort_values("test_global_pq", ascending=False).to_csv(OUT / "summary.csv", index=False, float_format="%.6f")
    pd.DataFrame(runs).to_csv(OUT / "completed_runs.csv", index=False, float_format="%.6f")
    print(pd.DataFrame(summary).sort_values("test_global_pq", ascending=False).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
