"""Serve a fitted Spark MLlib pipeline without a JVM.

The pipeline is HashingTF -> IDF -> multinomial LogisticRegression. After fitting, its weights are
exported to a small .npz file. This module hashes terms exactly as Spark does (MurmurHash3 x86 32,
seed 42), so predictions can be compared one to one with Spark's own output.
"""
from pathlib import Path

import numpy as np

from .text import LABELS, features

SEED = 42
MASK = 0xFFFFFFFF


def _rotate(value, bits):
    return ((value << bits) | (value >> (32 - bits))) & MASK


def murmur3(data: bytes, seed=SEED):
    """MurmurHash3 x86 32 as a signed 32-bit integer, matching Spark's hashUnsafeBytes2."""
    h = seed
    aligned = len(data) - len(data) % 4
    for start in range(0, aligned, 4):
        k = int.from_bytes(data[start:start + 4], "little")
        k = _rotate((k * 0xCC9E2D51) & MASK, 15) * 0x1B873593 & MASK
        h = (_rotate(h ^ k, 13) * 5 + 0xE6546B64) & MASK
    k = 0
    for shift, byte in enumerate(data[aligned:]):
        k ^= byte << (8 * shift)
    h ^= _rotate((k * 0xCC9E2D51) & MASK, 15) * 0x1B873593 & MASK
    h ^= len(data)
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & MASK
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & MASK
    h ^= h >> 16
    return h - (1 << 32) if h >= 1 << 31 else h


def export(fitted, path):
    """Write the weights of a fitted pipeline (HashingTF, IDF, LogisticRegression stages)."""
    hashing, idf, regression = fitted.stages
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, num_features=np.int64(hashing.getNumFeatures()), idf=idf.idf.toArray(),
        coefficients=regression.coefficientMatrix.toArray(), intercepts=regression.interceptVector.toArray(),
    )
    return path


class SparkLinearModel:
    def __init__(self, path):
        data = np.load(path)
        self.num_features = int(data["num_features"])
        self.idf = data["idf"]
        self.coefficients = data["coefficients"]
        self.intercepts = data["intercepts"]

    def scores(self, text):
        counts = {}
        for term in features(text):
            index = murmur3(term.encode("utf-8")) % self.num_features
            counts[index] = counts.get(index, 0) + 1
        if not counts:
            return self.intercepts.copy()
        indices = np.fromiter(counts, dtype=np.int64)
        values = np.fromiter(counts.values(), dtype=np.float64) * self.idf[indices]
        return self.coefficients[:, indices] @ values + self.intercepts

    def predict(self, text):
        return LABELS[int(np.argmax(self.scores(text)))]

    def probabilities(self, text):
        raw = self.scores(text)
        weights = np.exp(raw - raw.max())
        return dict(zip(LABELS, (weights / weights.sum()).tolist()))
