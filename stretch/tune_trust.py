"""ST1 · python -m stretch.tune_trust [--data data/my_data]"""
import argparse
import json
from pathlib import Path

from starter import label_trust
from stretch.sweep import curated_pool, load_experiment, mix_sweep


def tune_thresholds(gen, minimum_precision=0.98):
    best = None
    best_key = None
    for iou_pct in range(5, 96, 5):
        for score_pct in range(5, 96, 5):
            iou, score = iou_pct / 100, score_pct / 100
            keep, stats = label_trust.filter_label_trust(gen, min_iou=iou, min_score=score)
            audit = label_trust.audit_filter_quality(keep, gen["audit_mask"], gen["audit_is_clean"])
            if audit["kept_in_audit"] == 0 or audit["clean_precision_kept"] < minimum_precision:
                continue
            key = (audit["kept_in_audit"], audit["clean_precision_kept"], stats["kept"], iou, score)
            if best_key is None or key > best_key:
                best_key = key
                best = (keep, {"min_iou": iou, "min_score": score, "filter": stats, "audit": audit})
    if best is None:
        raise ValueError("Không có cặp ngưỡng giữ mẫu kiểm tay và đạt precision yêu cầu")
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/my_data"))
    args = parser.parse_args()
    gen, train, validation, sim = load_experiment(args.data)
    fixed_keep, fixed_filter = label_trust.filter_label_trust(gen)
    tuned_keep, tuned = tune_thresholds(gen)
    fixed = {"min_iou": 0.60, "min_score": 0.55, "filter": fixed_filter,
             "audit": label_trust.audit_filter_quality(fixed_keep, gen["audit_mask"], gen["audit_is_clean"])}
    for keep, result in ((fixed_keep, fixed), (tuned_keep, tuned)):
        pool, result["curation"] = curated_pool(gen, keep, validation[0], sim)
        result.update(mix_sweep(train, validation, pool))
    gain = tuned["selection"]["selected_night_rain_recall"] - fixed["selection"]["selected_night_rain_recall"]
    print(json.dumps({"fixed": fixed, "tuned": tuned, "recall_delta": gain}, indent=2))


if __name__ == "__main__":
    main()
