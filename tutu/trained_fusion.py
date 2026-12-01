"""A supervised residual ridge adapter for frozen CLIP composition embeddings."""
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from .clip import MODEL, REVISION, unit
from .clip_ranking import calibrated_mix, combined_clip_scores

DIMENSION = 512
FORMAT = "tutu-composition-ridge-v1"
PRIOR_REFERENCE = 0.35


def features(reference, base_query, gallery_mean):
    """Reference images and supervision use the same gallery-centered CLIP space."""
    return np.concatenate((base_query, unit(reference - gallery_mean)), axis=-1)


def prior(inputs):
    return inputs[..., :DIMENSION] + PRIOR_REFERENCE * inputs[..., DIMENSION:]


class TrainedFusion:
    def __init__(self, residual, blend, training):
        residual = np.asarray(residual)
        if (residual.shape != (2 * DIMENSION, DIMENSION) or residual.dtype != np.float32
                or not np.isfinite(residual).all()):
            raise ValueError("Invalid 1024 × 512 float32 composition adapter")
        if not np.isfinite(blend) or not 0 < blend <= 1:
            raise ValueError("Composition score weight must be in (0, 1]")
        if not isinstance(training, dict) or not training.get("sources"):
            raise ValueError("Missing composition adapter training provenance")
        self.residual = residual
        self.blend = float(blend)
        self.training = training

    def query(self, reference, base_query, gallery_mean):
        inputs = features(reference, base_query, gallery_mean)
        return unit(prior(inputs) + inputs @ self.residual)

    def scores(self, gallery, reference, base_query, gallery_mean, reference_position=None):
        predicted = gallery @ self.query(reference, base_query, gallery_mean)
        if self.blend == 1:
            return predicted
        baseline = combined_clip_scores(gallery, reference, base_query, reference_position)
        return calibrated_mix(baseline, predicted, self.blend)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = json.dumps(self.training, sort_keys=True, ensure_ascii=False, allow_nan=False)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            try:
                np.savez_compressed(stream, format=FORMAT, model=MODEL, revision=REVISION,
                                    residual=self.residual, blend=self.blend, training=metadata)
            except BaseException:
                temp.unlink(missing_ok=True)
                raise
        try:
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        archived = np.load(path, allow_pickle=False)
        if not isinstance(archived, np.lib.npyio.NpzFile):
            raise ValueError("Composition adapter must be an NPZ archive")
        with archived as model:
            expected = {"format", "model", "revision", "residual", "blend", "training"}
            if not expected.issubset(model.files):
                raise ValueError("Incomplete composition adapter archive")
            if any(model[name].shape != () for name in expected - {"residual"}):
                raise ValueError("Composition adapter metadata must contain scalar fields")
            if str(model["format"]) != FORMAT or str(model["model"]) != MODEL or str(model["revision"]) != REVISION:
                raise ValueError("Composition adapter requires the matching format and CLIP checkpoint")
            return cls(model["residual"], float(model["blend"]), json.loads(str(model["training"])))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
