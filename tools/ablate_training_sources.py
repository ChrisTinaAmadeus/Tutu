"""Measure how each training source and LaSCo sample size affect the frozen recipe."""
import argparse
from pathlib import Path

import numpy as np

from tools.train_composition import external_report, fit_arrays, load_split, ridge_residual, sufficient_statistics
from tutu.circo import save
from tutu.clip import ClipEncoder
from tutu.trained_fusion import TrainedFusion, sha256_file


def prefix_sample(split, count):
    if not 0 < count < len(split.targets):
        raise ValueError("The prefix sample must be smaller than the full training set")
    rows = np.arange(len(split.targets)) < count
    images = np.zeros(len(split.images), dtype=bool)
    images[split.references[rows]] = True
    images[split.targets[rows]] = True
    return split.restrict(images, rows)


def measure(data, model_path, output, small_lasco):
    model = TrainedFusion.load(model_path)
    train, val = {}, {}
    for key in ("lasco", "fashioniq"):
        train_path = data / key / "train.npz"
        if sha256_file(train_path) != model.training["sources"][key]["train_sha256"]:
            raise ValueError(f"{key} differs from the data used for the frozen adapter")
        train[key] = load_split(train_path)
        val[key] = load_split(data / key / "val.npz")
        if set(train[key].image_ids) & set(val[key].image_ids):
            raise ValueError(f"{key} includes validation images in training")
    neutral = ClipEncoder().text("a photo")
    experiments = {
        "lasco_only": {"lasco": train["lasco"]},
        "fashioniq_only": {"fashioniq": train["fashioniq"]},
        "smaller_lasco_and_fashioniq": {"lasco": prefix_sample(train["lasco"], small_lasco),
                                        "fashioniq": train["fashioniq"]},
        "both_full": train,
    }
    results = {}
    for name, splits in experiments.items():
        residual = ridge_residual(sufficient_statistics(fit_arrays(splits, neutral)), model.training["ridge"])
        adapter = TrainedFusion(residual, model.blend, model.training)
        if name == "both_full" and not np.allclose(residual, model.residual, atol=2e-6, rtol=0):
            raise ValueError("Failed to reproduce full-data adapter")
        results[name] = {
            "train_counts": {k: len(s.targets) for k, s in splits.items()},
            "validation": {k: external_report(s, neutral, adapter)["trained"] for k, s in val.items()},
        }
    save({"model_sha256": sha256_file(model_path), "ridge": model.training["ridge"], "blend": model.blend,
          "protocol": "Fixed full-model hyperparameters; retrain on each designated subset, with equal weight per "
                      "included source. Same validation queries and candidate images in every condition.",
          "results": results}, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="parent of lasco/ and fashioniq/ feature directories")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--small-lasco", type=int, default=3200)
    args = parser.parse_args()
    measure(args.data, args.model, args.output, args.small_lasco)
