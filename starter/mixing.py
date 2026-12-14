"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        count = int(m.sum())
        if count:
            ece += count / n * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return ece


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not 0.0 <= alpha <= 0.95:
        raise ValueError("alpha phải thuộc [0.0, 0.95]")
    budget = len(real_y)
    if alpha == 0 or len(synth_y) == 0:
        return real_X.copy(), real_y.copy(), np.ones(budget)
    weights = np.concatenate((np.full(budget, 1 - alpha), np.full(len(synth_y), alpha * budget / len(synth_y))))
    return np.concatenate((real_X, synth_X)), np.concatenate((real_y, synth_y)), weights


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    def guard(row):
        return row.get("day_clear_f1", row["day_clear_recall"])

    baseline = min(sweep_rows, key=lambda row: row["alpha"])
    min_f1 = guard(baseline) - max_day_drop
    min_recall = baseline["day_clear_recall"] - max_day_drop
    eligible, rejected = [], []
    for row in sweep_rows:
        target = eligible if guard(row) + 1e-12 >= min_f1 and row["day_clear_recall"] + 1e-12 >= min_recall else rejected
        target.append(row)
    best_recall = max(row["night_rain_recall"] for row in eligible)
    best = min((row for row in eligible if row["night_rain_recall"] >= best_recall - 1e-9),
               key=lambda row: row["alpha"])
    return {"selected_alpha": best["alpha"], "baseline_day_clear_f1": guard(baseline),
            "min_allowed_day_clear_f1": min_f1, "selected_night_rain_recall": best["night_rain_recall"],
            "selected_day_clear_f1": guard(best), "selected_day_clear_recall": best["day_clear_recall"],
            "eligible_alphas": sorted(row["alpha"] for row in eligible),
            "rejected_alphas": sorted(row["alpha"] for row in rejected)}


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    from .audit import _binary_prf

    y_true, y_prob, slice_ids = map(np.asarray, (y_true, y_prob, slice_ids))
    day_negative = (slice_ids == 0) & (y_true == 0)
    night = slice_ids == 3
    rows = []
    for percent in range(15, 86, 5):
        threshold = percent / 100
        predicted = y_prob >= threshold
        score = _binary_prf(y_true[night], predicted[night])
        fpr = float(predicted[day_negative].mean()) if day_negative.any() else 0.0
        rows.append({"threshold": threshold, "night_rain_f1": score["f1"],
                     "night_rain_recall": score["recall"], "day_clear_fpr": fpr})
    feasible = [r for r in rows if r["day_clear_fpr"] <= max_day_fpr + 1e-12]
    if not feasible:
        minimum_fpr = min(r["day_clear_fpr"] for r in rows)
        feasible = [r for r in rows if r["day_clear_fpr"] == minimum_fpr]
    best_f1 = max(r["night_rain_f1"] for r in feasible)
    return min((r for r in feasible if r["night_rain_f1"] >= best_f1 - 1e-9),
               key=lambda r: (round(abs(r["threshold"] - 0.5), 12), r["threshold"]))


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    from lib.model import DetectorHead, train_detector_head

    from .audit import _binary_prf
    from .curation import dedup_and_decontaminate
    from .label_trust import filter_label_trust
    from .sim_adapt import apply_targeted_dr, estimate_real_gap, sanitize_sim_pool

    baseline = train_detector_head(real_train_X, real_train_y)
    candidates = [baseline]
    keep, _ = filter_label_trust(gen_pack)
    keep &= np.isfinite(gen_pack["emb"]).all(axis=1)
    keep, _ = dedup_and_decontaminate(gen_pack["emb"], keep, real_val_X)
    gen_x, gen_y = gen_pack["emb"][keep], gen_pack["label"][keep]
    sim_x, sim_y, _ = sanitize_sim_pool(sim_embs, sim_labels)
    if len(sim_x) and len(real_unlabeled_nr):
        gap = estimate_real_gap(sim_x, real_unlabeled_nr)
        sim_x = apply_targeted_dr(sim_x, gap, seed=12)
    else:
        sim_x, sim_y = sim_x[:0], sim_y[:0]

    # Balance usable sources so a large pool or an extreme class prior cannot
    # take over the update budget. Include single-source candidates when domains disagree.
    sources = [(x, y) for x, y in ((gen_x, gen_y), (sim_x, sim_y)) if len(y)]
    groups = [[source] for source in sources]
    if len(sources) > 1:
        groups.append(sources)
    rain = np.asarray(real_train_slices) == 3
    budget = len(real_train_y)
    for rain_weight in (1.0, 3.0, 8.0):
        real_weights = np.where(rain, rain_weight, 1.0)
        if not budget:
            break
        real_weights *= budget / real_weights.sum()
        if rain_weight != 1.0:
            candidates.append(train_detector_head(real_train_X, real_train_y, real_weights))
        for group in groups:
            features = np.concatenate([real_train_X, *(x for x, _ in group)])
            labels = np.concatenate([real_train_y, *(y for _, y in group)])
            weights = []
            for _, y in group:
                _, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
                weights.append(1.0 / (len(group) * len(counts) * counts[inverse]))
            synth_weights = np.concatenate(weights)
            for alpha in (0.10, 0.25, 0.45, 0.65):
                combined = np.concatenate(((1 - alpha) * real_weights, alpha * budget * synth_weights))
                candidates.append(train_detector_head(features, labels, combined))

    day = np.asarray(real_val_slices) == 0
    night = np.asarray(real_val_slices) == 3
    y_val = np.asarray(real_val_y)
    day_base = _binary_prf(y_val[day], baseline.predict(real_val_X[day]))["f1"]
    best_key = (-np.inf,)
    best = {"w": baseline.w, "b": baseline.b, "threshold": 0.5}
    for head in candidates:
        # Positive temperature preserves ranking; moderate adjustment avoids
        # fitting a second flexible model on the small validation set.
        raw = real_val_X @ head.w + head.b
        p = head.predict_proba(real_val_X)
        variants = [(head, p)]
        if len(np.unique(y_val)) == 2:
            calibration = train_detector_head(raw[:, None], y_val, l2_reg=2.0)
            slope = float(np.clip(calibration.w[0], 0.5, 2.0))
            shift = float(np.clip(calibration.b, -0.75, 0.75))
            calibrated = DetectorHead(head.w * slope, head.b * slope + shift)
            variants.append((calibrated, calibrated.predict_proba(real_val_X)))
        for model, probabilities in variants:
            ece = expected_calibration_error(y_val, probabilities)
            for threshold in np.linspace(0.15, 0.85, 29):
                predicted = probabilities >= threshold
                day_score = _binary_prf(y_val[day], predicted[day])
                night_score = _binary_prf(y_val[night], predicted[night])
                day_loss = max(0.0, day_base - 0.015 - day_score["f1"])
                score = night_score["f1"] - 4.0 * day_loss - 1.5 * max(0.0, ece - 0.04)
                key = (score, day_score["f1"], -ece, -abs(threshold - 0.5))
                if key > best_key:
                    best_key = key
                    best = {"w": model.w, "b": model.b, "threshold": float(threshold)}
    return best
