import numpy as np

from filament.postprocess import (accumulate_metric_record, finalize_metric_totals, mask_to_rle_object,
                                  metric_totals, pq_one, pq_stats_rle)


def _rect(y0, y1, x0, x1, shape=(20, 20)):
    m = np.zeros(shape, bool); m[y0:y1, x0:x1] = True
    return m


def test_overlapping_duplicates_match_one_gt_only():
    gt = _rect(0, 10, 0, 10)
    dup_a, dup_b = _rect(0, 10, 0, 9), _rect(0, 10, 1, 10)  # both IoU 0.9 with gt
    pq, tp, fp, fn = pq_one([gt], [dup_a, dup_b])
    assert (tp, fp, fn) == (1, 1, 0)
    stats = pq_stats_rle([mask_to_rle_object(gt)], [mask_to_rle_object(dup_a), mask_to_rle_object(dup_b)])
    assert (stats["tp"], stats["fp"], stats["fn"]) == (1, 1, 0)
    assert (stats["legacy_tp"], stats["legacy_fp"], stats["legacy_fn"]) == (2, 0, 0)  # historical double count


def test_assignment_maximises_total_iou():
    g1, g2 = _rect(0, 10, 0, 10), _rect(0, 10, 6, 16)
    p = _rect(0, 10, 1, 11)  # IoU .82 with g1, .43 with g2
    q = _rect(0, 10, 5, 15)  # IoU .54 with g1, .82 with g2
    _, tp, fp, fn = pq_one([g1, g2], [p, q])
    assert (tp, fp, fn) == (2, 0, 0)


def test_multi_annotated_image_counts_once():
    gt = mask_to_rle_object(_rect(0, 10, 0, 10))
    perfect = pq_stats_rle([gt], [gt])
    empty = pq_stats_rle([gt], [])
    weighted = metric_totals()
    # image A: three annotators, all perfect; image B: one annotator, missed
    for _ in range(3):
        accumulate_metric_record(weighted, perfect, 1 / 3)
    accumulate_metric_record(weighted, empty, 1.0)
    out = finalize_metric_totals(weighted)
    assert out["n_images"] == 2 and out["n_records"] == 4
    assert abs(out["global_pq"] - 1 / 1.5) < 1e-9          # TP 1, FN 1 → 1/(1+0.5)
    assert abs(out["record_global_pq"] - 3 / 3.5) < 1e-9   # TP 3, FN 1
    assert abs(out["mean_pq"] - 0.5) < 1e-9
