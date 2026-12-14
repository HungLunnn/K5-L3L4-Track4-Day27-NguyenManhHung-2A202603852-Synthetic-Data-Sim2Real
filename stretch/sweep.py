"""Helpers for the two same-budget comparisons in the stretch experiments."""
from pathlib import Path

import numpy as np

from lib.io import load_pack
from lib.model import train_detector_head
from run import ALPHAS, MAX_DAY_DROP
from starter import audit, curation, mixing, sim_adapt


def load_experiment(data_path: Path):
    pack = load_pack(data_path)
    real = pack.real
    val = real["honest_val_mask"].astype(bool)
    train = real["emb"][~val], real["label"][~val]
    validation = real["emb"][val], real["label"][val], real["slice_id"][val]
    sim_x, sim_y, _ = sim_adapt.sanitize_sim_pool(pack.sim["emb"], pack.sim["label"])
    gap = sim_adapt.estimate_real_gap(sim_x, real["unlabeled_night_rain_emb"])
    adapted = sim_adapt.apply_targeted_dr(sim_x, gap, seed=12)
    return pack.gen, train, validation, (adapted, sim_y)


def curated_pool(gen, keep, validation_x, sim):
    keep, stats = curation.dedup_and_decontaminate(gen["emb"], keep, validation_x)
    return (np.concatenate((gen["emb"][keep], sim[0])), np.concatenate((gen["label"][keep], sim[1]))), stats


def mix_sweep(train, validation, synth):
    rows = []
    for alpha in ALPHAS:
        model = train_detector_head(*mixing.make_same_budget_mix(*train, *synth, alpha))
        metrics = audit.slice_metrics(validation[1], model.predict_proba(validation[0]), validation[2])
        day, night = metrics["per_slice"]["day_clear"], metrics["per_slice"]["night_rain"]
        rows.append({"alpha": alpha, "night_rain_recall": night["recall"],
                     "day_clear_recall": day["recall"], "day_clear_f1": day["f1"]})
    return {"sweep": rows, "selection": mixing.select_mix_ratio(rows, max_day_drop=MAX_DAY_DROP)}
