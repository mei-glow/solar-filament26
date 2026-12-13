"""Where is PQ lost? Oracle headroom on cached predictions (val only).
usage: python scripts/headroom_analysis.py METHOD SEED"""
import gzip, json, pickle, sys
from collections import defaultdict
import numpy as np, pandas as pd
from pycocotools import mask as mu
from filament.postprocess import (accumulate_metric_record, finalize_metric_totals, metric_totals,
                                  polygon_to_rle, pq_stats_rle)
M, S = sys.argv[1], sys.argv[2]
R = "/mnt/users/u24vylt/ml26"
cache = pickle.load(gzip.open(f"{R}/outputs/prediction_cache/{M}/seed{S}/val.pkl.gz"))
man = pd.read_csv(f"{R}/splits/magfilo_v1/manifest.csv"); rec = man[man.split == "val"]
coco = json.load(open("/mnt/users/u24vylt/datasets/magfilo_v1/magfilo_2024_v1.0.json"))
img = {str(i["id"]): i for i in coco["images"]}; ann = defaultdict(list)
for a in coco["annotations"]: ann[str(a["image_id"])].append(a)
GT = {}
for name, g in rec.groupby("file_name"):
    GT[name] = [[polygon_to_rle(a["segmentation"], img[str(r.image_id)]["height"], img[str(r.image_id)]["width"])
                 for a in ann[str(r.image_id)]] for r in g.itertuples(index=False)]

def score(select):
    t = metric_totals()
    for name, sets in GT.items():
        p = select(name)
        for gt in sets: accumulate_metric_record(t, pq_stats_rle(gt, p), 1 / len(sets))
    o = finalize_metric_totals(t); return o["global_pq"], o["sq"], o["rq"], o["tp"], o["fp"], o["fn"]

def thr(name, s, a=200): return [r for r, sc, ar in cache[name] if sc >= s and ar >= a]

def nms(items, iou=0.5):
    items = sorted(items, key=lambda x: -x[1]); keep = []
    for r, sc, ar in items:
        if keep and (mu.iou([r], [k for k in keep], [0] * len(keep)) > iou).any(): continue
        keep.append(r)
    return keep

rows = []
best = max(((s, a) for s in (.05, .1, .2, .3, .4, .5) for a in (100, 200, 300)), key=lambda c: score(lambda n: thr(n, *c))[0])
rows.append(("(a) as reported: val-best threshold", *score(lambda n: thr(n, *best)), str(best)))
bn = max(((s, a, i) for s in (.05, .1, .2, .3, .4, .5) for a in (100, 200, 300) for i in (.3, .5)),
         key=lambda c: score(lambda n: nms([x for x in cache[n] if x[1] >= c[0] and x[2] >= c[1]], c[2]))[0])
rows.append(("(b) + mask-NMS (val-tuned)", *score(lambda n: nms([x for x in cache[n] if x[1] >= bn[0] and x[2] >= bn[1]], bn[2])), str(bn)))
# (c) perfect selector over all proposals at score>=0.05: keep a proposal iff it matches (IoU>.5) a GT of
# some annotator, then mask-NMS so one proposal per object (upper bound for any scoring/selection stage)
def oracle(name):
    cand = [x for x in cache[name] if x[1] >= 0.05]
    if not cand: return []
    allgt = [g for s in GT[name] for g in s]
    if not allgt: return []
    io = mu.iou([c[0] for c in cand], allgt, [0] * len(allgt))
    good = [(c[0], float(io[i].max()), c[2]) for i, c in enumerate(cand) if io[i].max() > 0.5]
    return nms(good, 0.5)
rows.append(("(c) oracle selection (perfect scorer)", *score(oracle), "score>=0.05"))
# (d) proposal recall: fraction of GT instances with any proposal IoU>.5 (score>=0.05)
hit = tot = 0
for name, sets in GT.items():
    cand = [x[0] for x in cache[name] if x[1] >= 0.05]
    for gt in sets:
        w = 1 / len(sets); tot += w * len(gt)
        if gt and cand: hit += w * int((mu.iou(cand, gt, [0] * len(gt)).max(0) > 0.5).sum())
print(f"== {M} seed {S} (val, evaluator v2)")
print(pd.DataFrame(rows, columns=["setting", "gPQ", "SQ", "RQ", "TP", "FP", "FN", "params"]).round(3).to_string(index=False))
print(f"(d) proposal recall @score>=0.05: {hit / tot:.3f}  (GT reachable by any proposal)")
