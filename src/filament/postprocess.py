from __future__ import annotations

import numpy as np
from pycocotools import mask as mask_utils
def polygon_to_mask(polygons, height: int = 2048, width: int = 2048) -> np.ndarray:
    return mask_utils.decode(mask_utils.merge(mask_utils.frPyObjects(polygons, height, width))).astype(bool)


def polygon_to_rle(polygons, height: int = 2048, width: int = 2048) -> dict:
    return mask_utils.merge(mask_utils.frPyObjects(polygons, height, width))


def mask_to_rle_object(mask: np.ndarray) -> dict:
    return mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))


def mask_to_rle(mask: np.ndarray) -> str:
    encoded = mask_to_rle_object(mask)
    return encoded["counts"].decode("utf-8")


def pairwise_iou(gt_masks: list[np.ndarray], pred_masks: list[np.ndarray]) -> np.ndarray:
    if not gt_masks or not pred_masks:
        return np.zeros((len(gt_masks), len(pred_masks)), dtype=np.float32)
    gt = np.stack(gt_masks).reshape(len(gt_masks), -1)
    pred = np.stack(pred_masks).reshape(len(pred_masks), -1)
    intersection = gt.astype(np.uint32) @ pred.astype(np.uint32).T
    union = gt.sum(1)[:, None] + pred.sum(1)[None, :] - intersection
    return intersection / np.maximum(union, 1)


def _match_one_to_one(ious: np.ndarray, threshold: float):
    """Standard PQ matching: each GT and each prediction is used at most once.

    Among pairs with IoU > threshold, choose the assignment that maximises the summed IoU
    (Hungarian). For non-overlapping masks this equals the usual unique-match rule; for
    overlapping predictions it stops several duplicates from all counting as TP for one GT.
    Returns (tp, iou_sum, fp, fn).
    """
    n_gt, n_pred = ious.shape
    hits = ious > threshold
    if not hits.any():
        return 0, 0.0, n_pred, n_gt
    from scipy.optimize import linear_sum_assignment
    rows_any, cols_any = np.where(hits.any(1))[0], np.where(hits.any(0))[0]
    sub = np.where(hits[np.ix_(rows_any, cols_any)], ious[np.ix_(rows_any, cols_any)], 0.0)
    r, c = linear_sum_assignment(sub, maximize=True)
    keep = sub[r, c] > threshold
    tp = int(keep.sum())
    iou_sum = float(sub[r, c][keep].sum())
    return tp, iou_sum, n_pred - tp, n_gt - tp


def _legacy_counts(ious: np.ndarray, threshold: float):
    """Historical counting (kept only for leaderboard parity): every pair with IoU > threshold
    is a TP, so overlapping duplicates of one GT each count as TP and never as FP."""
    hits = ious > threshold
    return (int(hits.sum()), float(ious[hits].sum()),
            int((hits.sum(axis=0) == 0).sum()), int((hits.sum(axis=1) == 0).sum()))


def pq_one(gt_masks: list[np.ndarray], pred_masks: list[np.ndarray], threshold: float = 0.5):
    ious = pairwise_iou(gt_masks, pred_masks)
    if ious.size:
        tp, iou_sum, fp, fn = _match_one_to_one(ious, threshold)
    else:
        tp, iou_sum = 0, 0.0
        fp, fn = len(pred_masks), len(gt_masks)
    denominator = tp + 0.5 * fp + 0.5 * fn
    return (iou_sum / denominator if denominator else 0.0), tp, fp, fn


def pq_one_rle(gt_rles: list[dict], pred_rles: list[dict], threshold: float = 0.5):
    stats = pq_stats_rle(gt_rles, pred_rles, threshold)
    return stats["pq"], stats["tp"], stats["fp"], stats["fn"]


def pq_stats_rle(gt_rles: list[dict], pred_rles: list[dict], threshold: float = 0.5) -> dict:
    if gt_rles and pred_rles:
        # pycocotools returns rows=detections and columns=ground truth.
        ious = mask_utils.iou(pred_rles, gt_rles, [0] * len(gt_rles)).T
        tp, iou_sum, fp, fn = _match_one_to_one(ious, threshold)
        legacy = _legacy_counts(ious, threshold)
    else:
        tp, iou_sum = 0, 0.0
        fp, fn = len(pred_rles), len(gt_rles)
        legacy = (tp, iou_sum, fp, fn)
    denominator = tp + 0.5 * fp + 0.5 * fn
    pq = iou_sum / denominator if denominator else 0.0
    sq = iou_sum / tp if tp else 0.0
    rq = tp / denominator if denominator else 0.0
    gt_union = mask_utils.merge(gt_rles) if gt_rles else None
    pred_union = mask_utils.merge(pred_rles) if pred_rles else None
    gt_area = float(mask_utils.area(gt_union)) if gt_union is not None else 0.0
    pred_area = float(mask_utils.area(pred_union)) if pred_union is not None else 0.0
    if gt_union is not None and pred_union is not None:
        intersection = float(mask_utils.area(mask_utils.merge([gt_union, pred_union], intersect=True)))
    else:
        intersection = 0.0
    semantic_union = gt_area + pred_area - intersection
    semantic_denominator = gt_area + pred_area
    return {
        "pq": pq, "sq": sq, "rq": rq, "iou_sum": iou_sum,
        "tp": tp, "fp": fp, "fn": fn,
        "legacy_tp": legacy[0], "legacy_iou_sum": legacy[1], "legacy_fp": legacy[2], "legacy_fn": legacy[3],
        "semantic_intersection": intersection,
        "semantic_union": semantic_union,
        "semantic_denominator": semantic_denominator,
        "semantic_iou": intersection / semantic_union if semantic_union else 0.0,
        "semantic_dice": 2.0 * intersection / semantic_denominator if semantic_denominator else 0.0,
    }


_WEIGHTED_KEYS = ("iou_sum", "tp", "fp", "fn", "semantic_intersection", "semantic_union", "semantic_denominator")


def metric_totals() -> dict:
    total = {key: 0.0 for key in _WEIGHTED_KEYS}
    total.update({
        "pq_sum": 0.0, "records": 0.0, "semantic_iou_sum": 0.0, "semantic_dice_sum": 0.0,
        "n_records": 0,
        "rec_iou_sum": 0.0, "rec_tp": 0, "rec_fp": 0, "rec_fn": 0,
        "legacy_iou_sum": 0.0, "legacy_tp": 0, "legacy_fp": 0, "legacy_fn": 0,
    })
    return total


def accumulate_metric_record(total: dict, record: dict, weight: float = 1.0) -> None:
    """Add one annotation record.

    weight = 1 / (number of annotation records of that physical image) makes every image count
    once, whatever its number of annotators (primary metric). The unweighted record-pooled
    numbers (rec_*) and the historical many-to-many counts (legacy_*) are kept alongside.
    """
    for key in _WEIGHTED_KEYS:
        total[key] = total.get(key, 0.0) + weight * record[key]
    total["pq_sum"] = total.get("pq_sum", 0.0) + weight * record["pq"]
    total["semantic_iou_sum"] = total.get("semantic_iou_sum", 0.0) + weight * record["semantic_iou"]
    total["semantic_dice_sum"] = total.get("semantic_dice_sum", 0.0) + weight * record["semantic_dice"]
    total["records"] = total.get("records", 0.0) + weight
    total["n_records"] = total.get("n_records", 0) + 1
    for key in ("iou_sum", "tp", "fp", "fn"):
        total[f"rec_{key}"] = total.get(f"rec_{key}", 0) + record[key]
        total[f"legacy_{key}"] = total.get(f"legacy_{key}", 0) + record.get(f"legacy_{key}", record[key])


def _pq(iou_sum, tp, fp, fn) -> float:
    denominator = tp + 0.5 * fp + 0.5 * fn
    return iou_sum / denominator if denominator else 0.0


def finalize_metric_totals(total: dict) -> dict:
    denominator = total["tp"] + 0.5 * total["fp"] + 0.5 * total["fn"]
    images = max(total["records"], 1e-12)
    return {
        # primary: one-to-one matching, every physical image weighted once
        "global_pq": total["iou_sum"] / denominator if denominator else 0.0,
        "mean_pq": total["pq_sum"] / images,
        "sq": total["iou_sum"] / max(total["tp"], 1e-12) if total["tp"] else 0.0,
        "rq": total["tp"] / denominator if denominator else 0.0,
        "semantic_iou": total["semantic_intersection"] / total["semantic_union"]
        if total["semantic_union"] else 0.0,
        "semantic_dice": 2.0 * total["semantic_intersection"] / total["semantic_denominator"]
        if total["semantic_denominator"] else 0.0,
        "mean_semantic_iou": total["semantic_iou_sum"] / images,
        "mean_semantic_dice": total["semantic_dice_sum"] / images,
        "tp": round(float(total["tp"]), 3), "fp": round(float(total["fp"]), 3), "fn": round(float(total["fn"]), 3),
        "n_images": round(float(total["records"]), 3), "n_records": int(total["n_records"]),
        # secondary: one-to-one matching, every annotation record counted (multi-annotated images weigh more)
        "record_global_pq": _pq(total["rec_iou_sum"], total["rec_tp"], total["rec_fp"], total["rec_fn"]),
        # historical: many-to-many counting, record-pooled (leaderboard parity only)
        "legacy_global_pq": _pq(total["legacy_iou_sum"], total["legacy_tp"], total["legacy_fp"], total["legacy_fn"]),
        "legacy_tp": int(total["legacy_tp"]), "legacy_fp": int(total["legacy_fp"]), "legacy_fn": int(total["legacy_fn"]),
    }


def rle_to_json(rle: dict) -> dict:
    counts = rle["counts"]
    return {"size": list(rle["size"]), "counts": counts.decode("utf-8") if isinstance(counts, bytes) else counts}


def rle_from_json(payload: dict) -> dict:
    counts = payload["counts"]
    return {"size": payload["size"], "counts": counts.encode("utf-8") if isinstance(counts, str) else counts}


def resolve_instances(
    masks: np.ndarray,
    scores: np.ndarray,
    conf: float = 0.30,
    min_area: int = 25,
    duplicate_iou: float = 0.80,
) -> list[np.ndarray]:
    return [mask for mask, _ in resolve_instances_scored(masks, scores, conf, min_area, duplicate_iou)]


def resolve_instances_scored(
    masks: np.ndarray,
    scores: np.ndarray,
    conf: float = 0.30,
    min_area: int = 25,
    duplicate_iou: float = 0.80,
) -> list[tuple[np.ndarray, float]]:
    """Resolve masks once while retaining confidence for cheap threshold sweeps.

    Since candidates are processed from high to low confidence, a lower-score
    candidate never changes an already accepted higher-score mask. Therefore a
    result resolved at the minimum confidence can be filtered at any higher
    confidence without repeating full-resolution overlap operations.
    """
    keep = np.flatnonzero(scores >= conf)
    keep = keep[np.argsort(scores[keep])[::-1]]
    accepted: list[tuple[np.ndarray, float]] = []
    occupied = None
    for idx in keep:
        mask = masks[idx].astype(bool)
        if mask.sum() < min_area:
            continue
        if any(
            (lambda union, inter: bool(union and inter / union >= duplicate_iou))(
                np.logical_or(mask, old).sum(), np.logical_and(mask, old).sum()
            )
            for old, _ in accepted
        ):
            continue
        if occupied is not None:
            mask = np.logical_and(mask, ~occupied)
        if mask.sum() < min_area:
            continue
        accepted.append((mask, float(scores[idx])))
        occupied = mask.copy() if occupied is None else np.logical_or(occupied, mask)
    return accepted

