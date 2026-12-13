"""Set Selection Head (SSH) on a frozen detector: diagnostic steps 1-4.

Reads the candidate dumps of scripts/ssh/dump_candidates.py, trains a small head that predicts
p(keep) for every detection of an image, tunes the keep threshold on val, and reports val PQ
(evaluator v2) next to the baseline selectors (score threshold, score threshold + mask-NMS).
The test split is only read with --final, using the val-frozen setting.

  --feats geo        step 1: score, mask statistics, geometry, solar-disk position, overlap context
  --feats geo+emb    step 2: + 512-d mask-head appearance embedding
  --model attn       step 3: proposals attend to each other, with a pairwise mask-IoU attention bias
  --label soft       step 4: target = fraction of annotators whose GT the detection matches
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
import torch.nn as nn
import torch.nn.functional as F
from pycocotools import mask as mu

from filament.postprocess import (accumulate_metric_record, finalize_metric_totals, metric_totals,
                                  polygon_to_rle, pq_stats_rle)

R = Path("/mnt/users/u24vylt/ml26")
COCO = Path("/mnt/users/u24vylt/datasets/magfilo_v1/magfilo_2024_v1.0.json")
N_GEO = 23


def load(path):
    with gzip.open(path, "rb") as h:
        return pickle.load(h)


def image_tensors(rec):
    """Per-image features (n, N_GEO), embedding (n, 512), pairwise IoU (n, n), labels."""
    n = len(rec["rles"])
    s = rec["scores"]
    if n == 0:
        return None
    iou = mu.iou(rec["rles"], rec["rles"], [0] * n).astype(np.float32)
    np.fill_diagonal(iou, 0.0)
    order = np.argsort(-s, kind="stable")
    rank = np.empty(n); rank[order] = np.arange(n)
    higher = s[None, :] > s[:, None]                       # [i, j]: j scores higher than i
    iou_hi = np.where(higher, iou, 0.0)
    max_iou_hi = iou_hi.max(1)
    partner_score = np.where(max_iou_hi > 0, s[iou_hi.argmax(1)], 0.0)
    x1, y1, x2, y2 = rec["bboxes"].T
    w, h = np.maximum(x2 - x1, 1), np.maximum(y2 - y1, 1)
    cx, cy = (x1 + x2) / 2 - 1024, (y1 + y2) / 2 - 1024
    area = np.maximum(rec["areas"], 1)
    geo = np.stack([
        s, np.log(s / (1 - s + 1e-6) + 1e-6), rank / max(n - 1, 1), np.full(n, np.log1p(n)),
        np.log(area), np.log(w), np.log(h), np.log(np.maximum(w, h) / np.minimum(w, h)),
        area / (w * h), np.log(np.maximum(w, h)) - 0.5 * np.log(area),          # elongation proxy
        np.hypot(cx, cy) / 1024, cx / 1024, cy / 1024,
        max_iou_hi, partner_score, s - partner_score, iou.max(1),
        (iou > 0.3).sum(1), (iou * s[None, :]).sum(1), *rec["mstats"].T,
    ], 1).astype(np.float32)
    assert geo.shape[1] == N_GEO, geo.shape
    recs = rec["records"]
    hard = next((r for r in recs if r["medoid"]), recs[0])["matched"].astype(np.float32)
    soft = np.mean([r["matched"] for r in recs], 0).astype(np.float32)
    return dict(geo=geo, emb=rec["emb"].astype(np.float32), iou=iou, hard=hard, soft=soft)


class Head(nn.Module):
    def __init__(self, use_emb: bool, attn: bool, d: int = 128, layers: int = 2, heads: int = 4, drop: float = 0.1):
        super().__init__()
        self.use_emb, self.attn, self.heads = use_emb, attn, heads
        self.geo = nn.Sequential(nn.Linear(N_GEO, d), nn.GELU(), nn.Linear(d, d))
        if use_emb:
            self.emb = nn.Sequential(nn.LayerNorm(512), nn.Dropout(drop), nn.Linear(512, d))
        if attn:
            self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True,
                                                                   norm_first=True) for _ in range(layers))
            self.iou_bias = nn.Parameter(torch.zeros(layers, heads, 2))   # bias = a*IoU + b*(IoU>0.5)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, 1))

    def forward(self, geo, emb, iou, pad):
        # geo (B,n,F) emb (B,n,512) iou (B,n,n) pad (B,n) True = padding
        h = self.geo(geo)
        if self.use_emb:
            h = h + self.emb(emb)
        if self.attn:
            B, n, _ = geo.shape
            for l, block in enumerate(self.blocks):
                a, b = self.iou_bias[l, :, 0], self.iou_bias[l, :, 1]
                bias = a[None, :, None, None] * iou[:, None] + b[None, :, None, None] * (iou[:, None] > 0.5).float()
                bias = bias.masked_fill(pad[:, None, None, :], float("-inf")).reshape(B * self.heads, n, n)
                h = block(h, src_mask=bias)
        return self.out(h).squeeze(-1)


def batchify(items, device):
    n = max(len(t["geo"]) for t in items)
    B = len(items)
    geo = torch.zeros(B, n, N_GEO); emb = torch.zeros(B, n, 512); iou = torch.zeros(B, n, n)
    pad = torch.ones(B, n, dtype=torch.bool); y_h = torch.zeros(B, n); y_s = torch.zeros(B, n)
    for i, t in enumerate(items):
        k = len(t["geo"])
        geo[i, :k] = torch.from_numpy(t["geo"]); emb[i, :k] = torch.from_numpy(t["emb"])
        iou[i, :k, :k] = torch.from_numpy(t["iou"]); pad[i, :k] = False
        y_h[i, :k] = torch.from_numpy(t["hard"]); y_s[i, :k] = torch.from_numpy(t["soft"])
    return [v.to(device) for v in (geo, emb, iou, pad, y_h, y_s)]


def predict(model, items, mu_, sd_, device, bs=16):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(items), bs):
            chunk = items[i:i + bs]
            geo, emb, iou, pad, _, _ = batchify(chunk, device)
            logit = model((geo - mu_) / sd_, emb, iou, pad)
            for j, t in enumerate(chunk):
                out.append(torch.sigmoid(logit[j, :len(t["geo"])]).cpu().numpy())
    return out


def gt_sets(split):
    man = pd.read_csv(R / "splits/magfilo_v1/manifest.csv"); rec = man[man.split == split]
    coco = json.loads(COCO.read_text())
    img = {str(i["id"]): i for i in coco["images"]}; ann = defaultdict(list)
    for a in coco["annotations"]:
        ann[str(a["image_id"])].append(a)
    out = {}
    for name, g in rec.groupby("file_name"):
        out[name] = [[polygon_to_rle(a["segmentation"], img[str(r.image_id)]["height"], img[str(r.image_id)]["width"])
                      for a in ann[str(r.image_id)]] for r in g.itertuples(index=False)]
    return out


def select(rec, keep_score, tau, min_area, nms_iou):
    idx = [i for i in np.argsort(-keep_score, kind="stable") if keep_score[i] >= tau and rec["areas"][i] >= min_area]
    if nms_iou is None:
        return [rec["rles"][i] for i in idx]
    kept = []
    for i in idx:
        if kept and (mu.iou([rec["rles"][i]], [rec["rles"][k] for k in kept], [0] * len(kept)) > nms_iou).any():
            continue
        kept.append(i)
    return [rec["rles"][i] for i in kept]


def evaluate(cands, scores, gts, tau, min_area, nms_iou):
    t = metric_totals()
    for name, sets in gts.items():
        rec = cands[name]
        p = select(rec, scores[name], tau, min_area, nms_iou) if len(rec["rles"]) else []
        for gt in sets:
            accumulate_metric_record(t, pq_stats_rle(gt, p), 1 / len(sets))
    return finalize_metric_totals(t)


def sweep(cands, scores, gts, taus, nms_opts=(None, 0.5, 0.3), areas=(100, 200, 300)):
    rows = []
    for nms_iou in nms_opts:
        for a in areas:
            for tau in taus:
                o = evaluate(cands, scores, gts, tau, a, nms_iou)
                rows.append(dict(tau=tau, min_area=a, nms=nms_iou, gPQ=o["global_pq"], SQ=o["sq"], RQ=o["rq"],
                                 TP=o["tp"], FP=o["fp"], FN=o["fn"]))
    return pd.DataFrame(rows).sort_values("gPQ", ascending=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="mask_rcnn"); p.add_argument("--seed", type=int, default=3020)
    p.add_argument("--feats", choices=("geo", "geo+emb"), default="geo")
    p.add_argument("--model", choices=("mlp", "attn"), default="mlp")
    p.add_argument("--label", choices=("hard", "soft"), default="hard")
    p.add_argument("--epochs", type=int, default=30); p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05); p.add_argument("--bs", type=int, default=8)
    p.add_argument("--train-seed", type=int, default=0)
    p.add_argument("--baselines", action="store_true", help="also report score-threshold selectors on val")
    p.add_argument("--final", action="store_true", help="score test with the val-frozen setting")
    p.add_argument("--tag", default=None)
    p.add_argument("--cand", default="cand", help="candidate dump prefix, e.g. cand_lo")
    args = p.parse_args()
    torch.manual_seed(args.train_seed); np.random.seed(args.train_seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = R / f"outputs/ssh/{args.method}/seed{args.seed}"
    tag = args.tag or f"{args.cand}_{args.feats}_{args.model}_{args.label}"
    cand = {s: load(base / f"{args.cand}_{s}.pkl.gz") for s in (["train", "val"] + (["test"] if args.final else []))}
    tens = {s: {k: image_tensors(v) for k, v in c.items()} for s, c in cand.items()}

    # train-vs-val calibration check (the frozen detector has seen the train images)
    for s in ("train", "val"):
        sc = np.concatenate([t["geo"][:, 0] for t in tens[s].values() if t]); y = np.concatenate([t["hard"] for t in tens[s].values() if t])
        print(f"[{s}] detections={len(sc)}  matched(medoid)={y.mean():.3f}  "
              f"precision@0.5={y[sc >= .5].mean():.3f}  precision@<0.5={y[sc < .5].mean():.3f}")

    train_items = [t for t in tens["train"].values() if t]
    allgeo = torch.from_numpy(np.concatenate([t["geo"] for t in train_items]))
    mu_, sd_ = allgeo.mean(0).to(device), allgeo.std(0).clamp(min=1e-3).to(device)
    model = Head(args.feats == "geo+emb", args.model == "attn").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * ((len(train_items) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1)
    for ep in range(args.epochs):
        model.train(); perm = np.random.permutation(len(train_items)); tot = 0.0
        for i in range(0, len(perm), args.bs):
            geo, emb, iou, pad, y_h, y_s = batchify([train_items[j] for j in perm[i:i + args.bs]], device)
            y = y_h if args.label == "hard" else y_s
            logit = model((geo - mu_) / sd_, emb, iou, pad)
            loss = F.binary_cross_entropy_with_logits(logit[~pad], y[~pad])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item()
        if ep % 5 == 4 or ep == args.epochs - 1:
            print(f"epoch {ep + 1} train_bce {tot / ((len(perm) + args.bs - 1) // args.bs):.4f}")

    gts = {"val": gt_sets("val")}
    names = sorted(cand["val"])
    probs = dict(zip([n for n in names if tens["val"][n]], predict(model, [tens["val"][n] for n in names if tens["val"][n]], mu_, sd_, device)))
    val_scores = {n: probs.get(n, np.zeros(0)) for n in names}
    taus = [round(x, 2) for x in np.arange(0.1, 0.71, 0.05)]
    res = sweep(cand["val"], val_scores, gts["val"], taus)
    best = res.iloc[0].to_dict()
    print(f"== SSH {tag}  val (evaluator v2)\n" + res.head(5).round(3).to_string(index=False))
    out_dir = base / "ssh_runs" / tag; out_dir.mkdir(parents=True, exist_ok=True)
    if args.baselines:
        raw = {n: cand["val"][n]["scores"] for n in names}
        b = sweep(cand["val"], raw, gts["val"], [.05, .1, .2, .3, .4, .5], nms_opts=(None, 0.5, 0.3))
        print("== baseline score selectors, val\n" + b[b.nms.isna()].head(1).round(3).to_string(index=False)
              + "\n" + b.head(1).round(3).to_string(index=False))
    result = {"tag": tag, "args": vars(args), "val_best": best}
    if args.final:
        gts["test"] = gt_sets("test")
        tn = sorted(cand["test"])
        tp_ = dict(zip([n for n in tn if tens["test"][n]], predict(model, [tens["test"][n] for n in tn if tens["test"][n]], mu_, sd_, device)))
        test_scores = {n: tp_.get(n, np.zeros(0)) for n in tn}
        nms = None if pd.isna(best["nms"]) else best["nms"]
        o = evaluate(cand["test"], test_scores, gts["test"], best["tau"], best["min_area"], nms)
        result["test"] = o
        print(f"== SSH {tag} TEST (val-frozen): gPQ {o['global_pq']:.4f} SQ {o['sq']:.4f} RQ {o['rq']:.4f}")
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    torch.save(model.state_dict(), out_dir / "head.pt")
    print(f"DONE ssh {tag}")


if __name__ == "__main__":
    main()
