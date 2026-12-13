"""Inter-annotator agreement under evaluator v2: on every image with >=2 annotation records,
score each record against each other record (ordered pairs), image-weighted. Gives a human
reference ceiling for PQ/SQ/RQ. Usage: python scripts/inter_annotator_pq.py [split ...]"""
import itertools, json, sys
from collections import defaultdict
import pandas as pd
from filament.postprocess import (accumulate_metric_record, finalize_metric_totals, metric_totals,
                                  polygon_to_rle, pq_stats_rle)

ROOT = "/mnt/users/u24vylt/ml26"
ANN = "/mnt/users/u24vylt/datasets/magfilo_v1/magfilo_2024_v1.0.json"
manifest = pd.read_csv(f"{ROOT}/splits/magfilo_v1/manifest.csv")
coco = json.load(open(ANN))
images = {str(i["id"]): i for i in coco["images"]}
anns = defaultdict(list)
for a in coco["annotations"]:
    anns[str(a["image_id"])].append(a)
rows = []
for split in (sys.argv[1:] or ["train", "val", "test"]):
    recs = manifest[manifest.split == split]
    tot = metric_totals(); n_img = 0
    for name, group in recs.groupby("file_name"):
        if len(group) < 2:
            continue
        n_img += 1
        sets = []
        for r in group.itertuples(index=False):
            info = images[str(r.image_id)]
            sets.append([polygon_to_rle(a["segmentation"], info["height"], info["width"]) for a in anns[str(r.image_id)]])
        pairs = list(itertools.permutations(range(len(sets)), 2))
        for i, j in pairs:
            accumulate_metric_record(tot, pq_stats_rle(sets[i], sets[j]), 1.0 / len(pairs))
    out = finalize_metric_totals(tot)
    rows.append({"split": split, "multi_annotated_images": n_img,
                 **{k: round(out[k], 4) for k in ("global_pq", "sq", "rq", "semantic_dice", "mean_pq")}})
print(pd.DataFrame(rows).to_string(index=False))
