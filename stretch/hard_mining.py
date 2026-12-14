"""ST2 · python -m stretch.hard_mining [--data data/my_data] [--seed 27]"""
import argparse
import json
from pathlib import Path

import numpy as np

from lib.model import train_detector_head
from starter import label_trust
from stretch.sweep import curated_pool, load_experiment, mix_sweep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/my_data"))
    parser.add_argument("--seed", type=int, default=27)
    args = parser.parse_args()
    gen, train, validation, sim = load_experiment(args.data)
    keep, _ = label_trust.filter_label_trust(gen)
    (features, labels), stats = curated_pool(gen, keep, validation[0], sim)
    n_half = len(labels) // 2
    model = train_detector_head(*train)
    distance = np.abs(model.predict_proba(features) - 0.5)
    hard = np.argsort(distance, kind="stable")[:n_half]
    random = np.random.default_rng(args.seed).choice(len(labels), size=n_half, replace=False)
    report = {"pool_size": len(labels), "selected_per_method": n_half,
              "real_training_budget": len(train[1]), "seed": args.seed, "curation": stats}
    for name, indices in (("random", random), ("hard_mining", hard)):
        report[name] = {"positive_count": int(labels[indices].sum()),
                        "mean_distance_to_boundary": float(distance[indices].mean()) if len(indices) else None,
                        **mix_sweep(train, validation, (features[indices], labels[indices]))}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
