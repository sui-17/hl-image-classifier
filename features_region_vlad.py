"""Region-aware VLAD: separate local dictionaries/encodings for top/mid/bottom bands."""
from __future__ import annotations

from pathlib import Path

import numpy as np

import model_baseline as mb
import model_vlad as mv

ZONES = ((0, 3), (3, 5), (5, 8))  # cell rows out of the 8x8 grid
K = 16
DESC_DIM = mv.DESC_DIM


def _zone_desc(desc: np.ndarray, zone: int) -> np.ndarray:
    r0, r1 = ZONES[zone]
    cells = desc.reshape(8, 8, DESC_DIM)
    return cells[r0:r1].reshape(-1, DESC_DIM)


def fit_region_vlad(descs: np.ndarray):
    models = []
    rng = np.random.default_rng(mv.RNG_SEED)
    for z in range(3):
        allz = np.concatenate([_zone_desc(d, z) for d in descs], axis=0).astype(np.float32)
        idx = rng.choice(len(allz), size=min(6000, len(allz)), replace=False)
        sample = allz[idx]
        dmean = sample.mean(0); dstd = sample.std(0); dstd[dstd < 1e-6] = 1.0
        cent = mv._kmeans((sample - dmean) / dstd, K, 15, rng)
        models.append((cent.astype(np.float32), dmean.astype(np.float32), dstd.astype(np.float32)))
    return models


def encode_region_vlad(desc: np.ndarray, models) -> np.ndarray:
    parts = []
    for z, (cent, dmean, dstd) in enumerate(models):
        d = _zone_desc(desc, z)
        zz = (d - dmean) / dstd
        d2 = (zz * zz).sum(1, keepdims=True) - 2.0 * (zz @ cent.T) + (cent * cent).sum(1)[None, :]
        assign = d2.argmin(1)
        v = np.zeros((K, DESC_DIM), dtype=np.float32)
        for c in range(K):
            mask = assign == c
            if mask.any():
                v[c] = (zz[mask] - cent[c]).sum(0)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        v = v / (norms + 1e-8)
        v = v.reshape(-1)
        v = np.sign(v) * np.sqrt(np.abs(v))
        v = v / (np.linalg.norm(v) + 1e-8)
        hist = np.bincount(assign, minlength=K).astype(np.float32) / len(assign)
        parts.append(np.concatenate([v, hist]).astype(np.float32))
    return np.concatenate(parts).astype(np.float32)


def region_vlad_features(path: Path, models, view: str = "letterbox128") -> np.ndarray:
    arr = mb._load_square(path, view)
    return encode_region_vlad(mv.local_descriptors(arr), models)
