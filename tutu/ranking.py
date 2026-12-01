"""Select the highest scores, breaking ties by original gallery order."""
import numpy as np


def top_indices(scores, limit):
    size = len(scores)
    if limit <= 0:
        return np.empty(0, dtype=np.intp)
    if limit >= size or size <= 256:
        return np.argsort(-scores, kind="stable")[:limit]

    # Partition gives the cutoff but makes no promises about equal scores.
    # Re-select ties in index order so pagination and historical rankings agree.
    cutoff = np.partition(scores, size - limit)[size - limit]
    higher = np.flatnonzero(scores > cutoff)
    tied = np.flatnonzero(scores == cutoff)[:limit - len(higher)]
    return np.concatenate((higher[np.argsort(-scores[higher], kind="stable")], tied))
