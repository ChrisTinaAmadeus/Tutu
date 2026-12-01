"""Train and evaluate a composition adapter from frozen CLIP triplet feature archives."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tutu.circo import save
from tutu.clip import ClipEncoder, MODEL, REVISION, unit
from tutu.clip_ranking import calibrated_mix, combined_clip_scores, ranker_for_text
from tutu.trained_fusion import DIMENSION, FORMAT, TrainedFusion, features, prior, sha256_file

SEED = 29031
RIDGES = (0.5, 2.0, 8.0)
BLENDS = (0.25, 0.5, 0.75, 1.0)


@dataclass
class Split:
    image_ids: np.ndarray
    images: np.ndarray
    references: np.ndarray
    targets: np.ndarray
    text: np.ndarray
    prompted: np.ndarray
    categories: np.ndarray | None = None
    english_route: np.ndarray | None = None

    def restrict(self, gallery_mask, row_mask=None):
        rows = gallery_mask[self.references] & gallery_mask[self.targets]
        if row_mask is not None:
            rows &= row_mask
        remap = np.cumsum(gallery_mask) - 1
        return Split(self.image_ids[gallery_mask], self.images[gallery_mask], remap[self.references[rows]],
                     remap[self.targets[rows]], self.text[rows], self.prompted[rows],
                     self.categories[rows] if self.categories is not None else None,
                     self.english_route[rows] if self.english_route is not None else None)

    def base_queries(self, neutral):
        return unit(unit(self.text + self.prompted) - 0.5 * neutral - 0.25 * self.images.mean(axis=0))


def vectors(data, field, rows):
    result = np.asarray(data[field], dtype=np.float32)
    if result.shape != (rows, DIMENSION) or not np.isfinite(result).all():
        raise ValueError(f"Invalid {field} embeddings")
    if not np.allclose(np.linalg.norm(result, axis=1), 1.0, atol=.003):
        raise ValueError(f"{field} must be unit normalized CLIP embeddings")
    return result


def load_split(path):
    with np.load(path, allow_pickle=False) as data:
        if ("model" not in data or "revision" not in data
                or str(data["model"]) != MODEL or str(data["revision"]) != REVISION):
            raise ValueError(f"{path} must identify the matching Tutu CLIP model and revision")
        ids = np.asarray(data["image_ids"]).astype(str)
        if ids.ndim != 1 or len(set(ids)) != len(ids) or not len(ids) or "" in ids:
            raise ValueError(f"{path} has invalid image IDs")
        positions = {key: i for i, key in enumerate(ids)}
        texts = data["texts"].astype(str)
        if texts.ndim != 1 or not len(texts):
            raise ValueError(f"{path} has no queries")
        if any(not any(ch.isalpha() for ch in s) for s in texts):
            raise ValueError(f"{path} contains queries without any letters")
        english = np.array([ranker_for_text("auto", s) == "contrastive-v2" for s in texts])
        ref_ids, target_ids = (data[k].astype(str) for k in ("ref_ids", "target_ids"))
        if (ref_ids.shape != texts.shape or target_ids.shape != texts.shape
                or np.any(ref_ids == target_ids)):
            raise ValueError(f"{path} has incomplete or self-matching triplets")
        try:
            references = np.array([positions[x] for x in ref_ids], dtype=int)
            targets = np.array([positions[x] for x in target_ids], dtype=int)
        except KeyError as exc:
            raise ValueError(f"{path} has an unknown image ID") from exc
        categories = data["categories"].astype(str) if "categories" in data else None
        if categories is not None and categories.shape != texts.shape:
            raise ValueError(f"{path} categories must have one entry per triplet")
        return Split(ids, vectors(data, "image_vectors", len(ids)), references, targets,
                     vectors(data, "text_vectors", len(texts)), vectors(data, "prompt_vectors", len(texts)), categories, english)


def calibration_partition(name, split):
    """Pairs crossing the image partition only reappear during the final refit."""
    def digest(image):
        return int.from_bytes(hashlib.sha256(f"{SEED}:{name}:{image}".encode()).digest()[:8], "big")

    mask = np.array([digest(i) < (1 << 64) // 4 for i in split.image_ids])
    fit, calibration = split.restrict(~mask), split.restrict(mask)
    if not len(fit.targets) or not len(calibration.targets):
        raise ValueError(f"{name}: image-disjoint calibration requires more training images/triplets")
    return fit, calibration


def fit_arrays(splits, neutral):
    by_source = {}
    for name, split in splits.items():
        mean = split.images.mean(axis=0)
        x = features(split.images[split.references], split.base_queries(neutral), mean)
        y = unit(split.images[split.targets] - mean)
        by_source[name] = (x, y)
    return by_source


def sufficient_statistics(arrays):
    """Give each source equal total weight, independent of its triplet count."""
    xtx = np.zeros((2 * DIMENSION, 2 * DIMENSION), dtype=np.float64)
    xtr = np.zeros((2 * DIMENSION, DIMENSION), dtype=np.float64)
    for x, y in arrays.values():
        x = x.astype(np.float64)
        residual = y - prior(x)
        xtx += (x.T @ x) / len(x)
        xtr += (x.T @ residual) / len(x)
    return xtx / len(arrays), xtr / len(arrays)


def ridge_residual(stats, ridge):
    xtx, xtr = stats
    system = xtx.copy()
    # Scale relative to the feature covariance so the same grid applies at any sample count.
    system.flat[::system.shape[0] + 1] += ridge * np.mean(np.diag(xtx))
    return np.linalg.solve(system, xtr).astype(np.float32)


def baseline_scores(split, base):
    queries = base if split.english_route is None else np.where(split.english_route[:, None], base, split.text)
    return [combined_clip_scores(split.images, split.images[ref], q, ref) for q, ref in zip(queries, split.references)]


def target_rank(scores, target, reference):
    """Exclude the reference, and preserve original gallery order on equal scores."""
    value = scores[target]
    ahead = np.count_nonzero(scores > value) + np.count_nonzero(scores[:target] == value)
    if scores[reference] > value or (scores[reference] == value and reference < target):
        ahead -= 1
    return 1 + int(ahead)


def metrics(ranks):
    r = np.asarray(ranks)
    return {**{f"R@{k}": float(np.mean(r <= k)) for k in (1, 5, 10)}, "MRR": float(np.mean(1 / r))}


def evaluate(split, neutral, residual, blends, base=None, baselines=None):
    base = split.base_queries(neutral) if base is None else base
    baselines = baseline_scores(split, base) if baselines is None else baselines
    model = TrainedFusion(residual, 1, {"sources": ["evaluation"]})
    predictions = model.query(split.images[split.references], base, split.images.mean(axis=0))
    ranks = {weight: [] for weight in blends}
    for i, (ref, target) in enumerate(zip(split.references, split.targets)):
        scores = split.images @ predictions[i]
        use_adapter = split.english_route is None or split.english_route[i]
        for weight in blends:
            if weight == 0 or not use_adapter:
                combined = baselines[i]
            elif weight == 1:
                combined = scores
            else:
                combined = calibrated_mix(baselines[i], scores, weight)
            ranks[weight].append(target_rank(combined, target, ref))
    return ranks


def external_report(split, neutral, model):
    ranks = evaluate(split, neutral, model.residual, (0, model.blend))
    old, trained = (np.asarray(ranks[k]) for k in (0, model.blend))
    delta = (trained <= 10).astype(float) - (old <= 10)
    rng = np.random.default_rng(SEED)
    boot = rng.choice(delta, (5000, len(delta))).mean(axis=1)
    return {"queries": len(split.targets), "gallery_images_including_references": len(split.image_ids),
            "english_route_queries": len(split.targets) if split.english_route is None else int(split.english_route.sum()),
            "contrastive-v2": metrics(old), "trained": metrics(trained),
            "paired_R@10_difference": float(delta.mean()),
            "paired_R@10_95pct_query_bootstrap": np.quantile(boot, [.025, .975]).tolist()}


def train(source_paths, output, report):
    train_splits, inner_fit, calibration, provenance = {}, {}, {}, {}
    neutral = ClipEncoder().text("a photo")
    for name, directory in source_paths.items():
        train_path = directory / "train.npz"
        split = load_split(train_path)
        train_splits[name] = split
        inner_fit[name], calibration[name] = calibration_partition(name, split)
        provenance[name] = {"train_sha256": sha256_file(train_path), "train_triplets": len(split.targets),
                            "train_images": len(split.image_ids), "inner_fit_triplets": len(inner_fit[name].targets),
                            "inner_calibration_triplets": len(calibration[name].targets),
                            "inner_calibration_images": len(calibration[name].image_ids)}
    stats = sufficient_statistics(fit_arrays(inner_fit, neutral))
    grid = []
    cached = {}
    calibration_baseline = {}
    for name, split in calibration.items():
        base = split.base_queries(neutral)
        old_scores = baseline_scores(split, base)
        cached[name] = (base, old_scores)
        calibration_baseline[name] = metrics([target_rank(scores, t, r)
                                              for scores, t, r in zip(old_scores, split.targets, split.references)])
    for ridge in RIDGES:
        residual = ridge_residual(stats, ridge)
        domain_results = {name: evaluate(split, neutral, residual, BLENDS, *cached[name])
                          for name, split in calibration.items()}
        for blend in BLENDS:
            mrrs = {name: metrics(values[blend])["MRR"] for name, values in domain_results.items()}
            grid.append({"ridge": ridge, "blend": blend, "MRR_per_source": mrrs,
                         "mean_source_MRR": float(np.mean(list(mrrs.values())))})
    best = max(grid, key=lambda row: (row["mean_source_MRR"], row["ridge"], -row["blend"]))
    arrays = fit_arrays(train_splits, neutral)
    residual = ridge_residual(sufficient_statistics(arrays), best["ridge"])
    meta = {"sources": provenance, "ridge": best["ridge"], "seed": SEED, "model": MODEL, "revision": REVISION}
    model = TrainedFusion(residual, best["blend"], meta)
    losses = {}
    for name, (x, y) in arrays.items():
        target_delta = y - prior(x)
        losses[name] = {"before": float(np.mean((target_delta ** 2).sum(axis=1))),
                        "after": float(np.mean(((target_delta - x @ residual) ** 2).sum(axis=1)))}

    # External validation enters only after the parameters are frozen.
    external = {}
    for name, directory in source_paths.items():
        path = directory / "val.npz"
        split = load_split(path)
        if set(split.image_ids) & set(train_splits[name].image_ids):
            raise ValueError(f"{name}: external validation image IDs appear in training")
        domain = external_report(split, neutral, model)
        domain.update(val_sha256=sha256_file(path), train_val_image_overlap=0)
        if split.categories is not None:
            by_category = {}
            for category in np.unique(split.categories):
                queries = split.categories == category
                in_category = np.zeros(len(split.image_ids), dtype=bool)
                in_category[split.references[queries]] = True
                in_category[split.targets[queries]] = True
                by_category[str(category)] = external_report(split.restrict(in_category, queries), neutral, model)
            domain["within_sampled_category"] = by_category
        external[name] = domain
    model.save(output)
    save({"format": FORMAT, "vision_model": MODEL, "revision": REVISION, "seed": SEED,
          "sources": provenance, "loss": "mean squared embedding distance to unit centered annotated target",
          "full_train_loss": losses, "source_weighting": "equal per source, uniform within each source",
          "selection": "macro-average MRR on train-only image-disjoint calibration; refit on all train triplets",
          "calibration_image_partition": "First 64 bits of SHA256('29031:<source>:<image_id>') < 2^62 "
                                         "assign an image to calibration. Inner fit/calibration use only pairs "
                                         "with both images on their side; the final refit uses every training pair.",
          "inner_calibration_contrastive_v2": calibration_baseline,
          "calibration_grid": grid, "selected": best, "trainable_parameters": residual.size,
          "external_protocol": "Rank each annotated target against all images supplied in that validation archive; "
                               "exclude only the query reference. Each arm uses the production v1 fallback for "
                               "non-English-routed queries. Metrics are fractions with one labeled target per query.",
          "external": external, "model_sha256": sha256_file(output),
          "training_program_sha256": sha256_file(__file__),
          "adapter_module_sha256": sha256_file(Path(__file__).resolve().parents[1] / "tutu/trained_fusion.py"),
          "environment": {"python": platform.python_version(), "numpy": np.__version__}}, report)
    print(json.dumps({"selected": best, "training_loss": losses, "external": external}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True, metavar="NAME=DIRECTORY")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    sources = {}
    for spec in args.source:
        name, sep, directory = spec.partition("=")
        if not sep or not directory or not name or name in sources:
            parser.error("Each source must have a unique NAME=DIRECTORY")
        sources[name] = Path(directory).expanduser()
    train(sources, args.output, args.report)


if __name__ == "__main__":
    main()
