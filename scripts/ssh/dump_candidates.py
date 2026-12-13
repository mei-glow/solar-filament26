"""Set Selection Head (SSH), diagnostic steps 1-4: dump the frozen Mask R-CNN's test-time detections.

For every image of a split, run the unchanged mmdet inference path (same config, same test_cfg
as the baseline) and store, per detection:
  * the binary mask (RLE), score, box
  * mask-head statistics (sigmoid of the 28x28 mask logits)
  * a 256-d appearance embedding (mean/max pooled output of the last mask-head conv)
  * per annotation record of the image: whether the detection is the one-to-one (Hungarian,
    IoU > 0.5) match of some GT of that record, and its IoU.  Duplicates of a matched GT get 0.
Labels use the same matching rule as the PQ evaluator, so the head learns what PQ rewards.

Output: gzip pickle {file_name: dict(...)} under --output.
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pycocotools import mask as mask_utils
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

from filament.config import Paths, discover_data
from filament.data.annotators import select_annotation_records
from filament.postprocess import mask_to_rle_object, polygon_to_rle


def match_labels(pred_rles, gt_rles, threshold=0.5):
    """One-to-one (Hungarian on IoU) match like the evaluator. Returns (matched[bool], iou_of_match)."""
    n = len(pred_rles)
    matched = np.zeros(n, bool)
    matched_iou = np.zeros(n, np.float32)
    best_iou = np.zeros(n, np.float32)
    if not n or not gt_rles:
        return matched, matched_iou, best_iou
    ious = mask_utils.iou(pred_rles, gt_rles, [0] * len(gt_rles))  # (pred, gt)
    best_iou[:] = ious.max(1)
    hits = ious > threshold
    if hits.any():
        sub = np.where(hits, ious, 0.0)
        r, c = linear_sum_assignment(sub, maximize=True)
        ok = sub[r, c] > threshold
        matched[r[ok]] = True
        matched_iou[r[ok]] = sub[r, c][ok]
    return matched, matched_iou, best_iou


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("splits/magfilo_v1/manifest.csv"))
    p.add_argument("--split", choices=("train", "val", "test"), required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--artifact-root", type=Path, default=Path("outputs"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--score-thr", type=float, default=None, help="override test_cfg.rcnn.score_thr")
    p.add_argument("--max-per-img", type=int, default=None, help="override test_cfg.rcnn.max_per_img")
    p.add_argument("--nms-iou", type=float, default=None, help="override test_cfg.rcnn.nms.iou_threshold")
    args = p.parse_args()

    from mmdet.apis import inference_detector, init_detector

    annotation_path, image_root, _ = discover_data(Paths(args.data_root.resolve(), args.artifact_root.resolve()))
    coco = json.loads(annotation_path.read_text())
    images = {str(i["id"]): i for i in coco["images"]}
    anns = defaultdict(list)
    for a in coco["annotations"]:
        anns[str(a["image_id"])].append(a)
    manifest = pd.read_csv(args.manifest)
    records = manifest[manifest["split"] == args.split]
    medoid_ids = set(select_annotation_records(records, coco, "medoid", 3020)["image_id"].astype(str))

    from mmengine.config import Config
    cfg = Config.fromfile(str(args.config))
    rcnn = cfg.model.test_cfg.rcnn
    if args.score_thr is not None:
        rcnn.score_thr = args.score_thr
    if args.max_per_img is not None:
        rcnn.max_per_img = args.max_per_img
    if args.nms_iou is not None:
        rcnn.nms.iou_threshold = args.nms_iou
    print(f"test_cfg.rcnn = {rcnn}")
    model = init_detector(cfg, str(args.checkpoint), device=args.device)
    # Generic over Mask R-CNN / Cascade / HTC: hook every FCN-style mask head. Mask probabilities are
    # averaged over all mask-head calls (Cascade/HTC average stages at test time); the embedding is the
    # last conv output of the last call (= final stage).
    from mmdet.models.roi_heads.mask_heads import FCNMaskHead
    stash = {"probs": [], "conv": None}

    def on_mask(module, inputs, output):
        logits = output[0] if isinstance(output, (tuple, list)) else output
        stash["probs"].append(logits.detach().float().sigmoid())

    heads = [m for m in model.modules() if isinstance(m, FCNMaskHead)]
    for head in heads:
        head.register_forward_hook(on_mask)
        head.convs[-1].register_forward_hook(lambda m, i, o: stash.__setitem__("conv", o.detach()))
    print(f"hooked {len(heads)} mask head(s)")

    out = {}
    for file_name, group in tqdm(records.groupby("file_name"), desc=f"dump {args.split}"):
        stash["probs"].clear(); stash["conv"] = None
        sample = inference_detector(model, str(image_root / file_name)).pred_instances
        n = len(sample)
        if n:
            probs = [q for q in stash["probs"] if q.shape[0] == n and q.shape[1] == 1]
            prob = torch.stack(probs).mean(0)[:, 0].flatten(1)
            fg = prob > 0.5
            fg_n = fg.sum(1).clamp(min=1)
            mstats = torch.stack([
                (prob * fg).sum(1) / fg_n,                       # mean prob inside mask
                ((prob > 0.3) & (prob < 0.7)).float().mean(1),   # ambiguous fraction
                fg.float().mean(1),                               # fill in 28x28 box
                prob.max(1).values,
            ], 1).cpu().numpy().astype(np.float32)
            conv = stash["conv"]
            emb = torch.cat([conv.mean((2, 3)), conv.amax((2, 3))], 1).cpu().numpy().astype(np.float16)
            masks = sample.masks.cpu().numpy()
            rles = [mask_to_rle_object(m) for m in masks]
        else:
            mstats = np.zeros((0, 4), np.float32)
            emb = np.zeros((0, 512), np.float16)
            rles = []
        rec = {
            "rles": rles,
            "scores": sample.scores.cpu().numpy().astype(np.float32),
            "bboxes": sample.bboxes.cpu().numpy().astype(np.float32),
            "areas": np.array([mask_utils.area(r) for r in rles], np.float32),
            "mstats": mstats,
            "emb": emb,
            "records": [],
        }
        for row in group.itertuples(index=False):
            info = images[str(row.image_id)]
            gt = [polygon_to_rle(a["segmentation"], info["height"], info["width"]) for a in anns[str(row.image_id)]]
            matched, miou, biou = match_labels(rles, gt)
            rec["records"].append({"image_id": str(row.image_id), "medoid": str(row.image_id) in medoid_ids,
                                   "n_gt": len(gt), "matched": matched, "matched_iou": miou, "best_iou": biou})
        out[file_name] = rec
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    with gzip.open(tmp, "wb") as h:
        pickle.dump(out, h)
    tmp.replace(args.output)
    n_det = sum(len(v["rles"]) for v in out.values())
    print(f"DONE dump {args.split}: {len(out)} images, {n_det} detections -> {args.output}")


if __name__ == "__main__":
    main()
