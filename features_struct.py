"""3B structural features: top/mid/bottom zones + spatial HOG + rotation-invariant LBP
+ local high-frequency texture ratios. Input is always the fixed 128x128 view; no
original resolution/aspect/size is used.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import model_baseline as mb

SIZE = 128
GRID = 8
CELL = 16
HOG_BINS = 8


def _ri_table():
    vals = []
    for c in range(256):
        best = 255
        for r in range(8):
            rot = ((c << r) | (c >> (8 - r))) & 255
            best = min(best, rot)
        vals.append(best)
    uniq = sorted(set(vals))
    mapping = {v: i for i, v in enumerate(uniq)}
    table = np.asarray([mapping[v] for v in vals], dtype=np.int32)
    return table, len(uniq)


RI_TABLE, RI_BINS = _ri_table()


def _lbp_ri(gray: np.ndarray) -> np.ndarray:
    c = gray[1:-1, 1:-1]
    code = np.zeros_like(c, dtype=np.uint8)
    offs = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for k, (dy, dx) in enumerate(offs):
        nb = gray[1 + dy:127 + dy, 1 + dx:127 + dx]
        code |= ((nb >= c).astype(np.uint8) << k)
    return RI_TABLE[code]


def _cell_hist(mag: np.ndarray, ang: np.ndarray, r0: int, r1: int,
               c0: int, c1: int, bins: int = HOG_BINS) -> np.ndarray:
    m = mag[r0:r1, c0:c1].ravel()
    a = ang[r0:r1, c0:c1].ravel()
    o = (a % math.pi) / math.pi
    b = np.minimum((o * bins).astype(np.int32), bins - 1)
    h = np.bincount(b, weights=m, minlength=bins).astype(np.float32)
    s = h.sum()
    return h / s if s > 0 else h


def _zone_stats(zone_rgb, zone_gray, zone_sat, zone_hc, zone_hs,
                zone_mag, zone_lap, zone_hf):
    parts = [
        zone_rgb.mean(axis=(0, 1)), zone_rgb.std(axis=(0, 1)),
        np.array([zone_gray.mean(), zone_gray.std()], dtype=np.float32),
        np.array([zone_sat.mean(), zone_sat.std()], dtype=np.float32),
        np.array([zone_hc.mean(), zone_hs.mean()], dtype=np.float32),
        np.array([zone_mag.mean(), zone_mag.std(), np.percentile(zone_mag, 90)], dtype=np.float32),
        np.array([zone_lap.mean(), zone_lap.std(), np.percentile(zone_lap, 90)], dtype=np.float32),
        zone_hf,
    ]
    return np.concatenate([np.asarray(p, dtype=np.float32).ravel() for p in parts])


def struct_features_from_arr(arr: np.ndarray) -> np.ndarray:
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    gmean, gstd = float(gray.mean()), float(gray.std())
    gn = (gray - gmean) / (gstd + 1e-6)

    gx = np.zeros_like(gray); gy = np.zeros_like(gray)
    gx[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
    gy[1:-1, :] = (gray[2:, :] - gray[:-2, :]) * 0.5
    mag = np.sqrt(gx * gx + gy * gy)
    ang = np.arctan2(gy, gx)
    lap = np.zeros_like(gray)
    lap[1:-1, 1:-1] = np.abs(4.0 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1]
                             - gray[1:-1, :-2] - gray[1:-1, 2:])

    maxc = arr.max(-1); minc = arr.min(-1); delta = maxc - minc
    sat = np.zeros_like(maxc)
    np.divide(delta, maxc, out=sat, where=maxc > 1e-6)
    hue = (np.arctan2(np.sqrt(3.0) * (g - b), 2.0 * r - g - b) / (2.0 * math.pi)) % 1.0
    hc = np.cos(2.0 * math.pi * hue) * sat
    hs = np.sin(2.0 * math.pi * hue) * sat

    # 8x8 local cell statistics (illumination-normalized gray).
    cells_gn = gn.reshape(GRID, CELL, GRID, CELL).transpose(0, 2, 1, 3).reshape(GRID * GRID, CELL * CELL)
    cell_std = cells_gn.std(axis=1)
    cell_mag = mag.reshape(GRID, CELL, GRID, CELL).transpose(0, 2, 1, 3).reshape(GRID * GRID, CELL * CELL).mean(axis=1)
    cell_lap = lap.reshape(GRID, CELL, GRID, CELL).transpose(0, 2, 1, 3).reshape(GRID * GRID, CELL * CELL).mean(axis=1)

    # Top / middle / bottom pixel zones.
    zones = [(0, 43), (43, 85), (85, SIZE)]
    cell_zones = [(0, 24), (24, 40), (40, 64)]
    parts = []
    for (r0, r1), (c0, c1) in zip(zones, cell_zones):
        hf = np.array([
            (lap[r0:r1] > 0.08).mean(), (lap[r0:r1] > 0.15).mean(),
            (mag[r0:r1] > 0.08).mean(), (mag[r0:r1] > 0.15).mean(),
        ], dtype=np.float32)
        parts.append(_zone_stats(arr[r0:r1], gray[r0:r1], sat[r0:r1], hc[r0:r1], hs[r0:r1],
                                 mag[r0:r1], lap[r0:r1], hf))
        cs = cell_std[c0:c1]
        parts.append(np.array([
            cs.mean(), cs.std(),
            *np.percentile(cs, (10, 25, 50, 75, 90)),
            (cs < 0.5).mean(), (cs > 1.5).mean(),
        ], dtype=np.float32))
        hist = np.histogram(cs, bins=8, range=(0, 2))[0].astype(np.float32) / max(len(cs), 1)
        parts.append(hist)

    # Rotation-invariant LBP histograms per zone (interior 126 rows split into thirds).
    ri = _lbp_ri(gray)
    for z0, z1 in ((0, 42), (42, 84), (84, 126)):
        h = np.bincount(ri[z0:z1].ravel(), minlength=RI_BINS).astype(np.float32)
        s = h.sum()
        parts.append(h / s if s > 0 else h)

    # Zone HOG + 4x4 spatial HOG.
    for r0, r1 in zones:
        parts.append(_cell_hist(mag, ang, r0, r1, 0, SIZE))
    for iy in range(4):
        for ix in range(4):
            parts.append(_cell_hist(mag, ang, iy * 32, (iy + 1) * 32, ix * 32, (ix + 1) * 32))

    return np.concatenate([np.asarray(p, dtype=np.float32).ravel() for p in parts]).astype(np.float32)


def struct_features(path: Path, view: str = "center") -> np.ndarray:
    return struct_features_from_arr(mb._load_square(path, view))
