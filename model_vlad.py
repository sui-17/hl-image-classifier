"""HL classifier v2: dense local patch dictionary (k-means) + VLAD + spatial pyramid + closed-form ridge.

No neural networks, no gradient descent. Only numpy + Pillow + stdlib.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

CLASSES = ("normal", "zentai")
SIZE = 128
GRID = 8
CELL = SIZE // GRID
K = 32
DESC_DIM = 24
LAM = 1.0
RNG_SEED = 0

_MODEL_CACHE: dict[tuple[str, int, int], dict] = {}


def _load_square(path: Path, view: str = "center") -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        if view == "center":
            scale = SIZE / min(w, h)
            nw, nh = max(SIZE, int(round(w * scale))), max(SIZE, int(round(h * scale)))
            im = im.resize((nw, nh), Image.BILINEAR)
            left, top = (nw - SIZE) // 2, (nh - SIZE) // 2
            im = im.crop((left, top, left + SIZE, top + SIZE))
            return np.asarray(im, dtype=np.float32) / 255.0
        if view == "full96x128":
            im = im.resize((96, SIZE), Image.BILINEAR)
            canvas = np.full((SIZE, SIZE, 3), 0.5, dtype=np.float32)
            canvas[:, 16:112] = np.asarray(im, dtype=np.float32) / 255.0
            return canvas
        if view == "letterbox128":
            scale = SIZE / max(w, h)
            nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            im = im.resize((nw, nh), Image.BILINEAR)
            canvas = np.full((SIZE, SIZE, 3), 0.5, dtype=np.float32)
            left, top = (SIZE - nw) // 2, (SIZE - nh) // 2
            canvas[top:top + nh, left:left + nw] = np.asarray(im, dtype=np.float32) / 255.0
            return canvas
        raise ValueError(f"Unknown view: {view}")


def _to_grid(a: np.ndarray) -> np.ndarray:
    """(128,128[,C]) -> (64,16,16[,C]) in row-major cell order."""
    if a.ndim == 2:
        return a.reshape(GRID, CELL, GRID, CELL).transpose(0, 2, 1, 3).reshape(GRID * GRID, CELL, CELL)
    return a.reshape(GRID, CELL, GRID, CELL, a.shape[-1]).transpose(0, 2, 1, 3, 4).reshape(GRID * GRID, CELL, CELL, a.shape[-1])


def local_descriptors(arr: np.ndarray) -> np.ndarray:
    """Return (64, 24) local descriptors for one 128x128 RGB image."""
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    maxc = arr.max(axis=-1)
    minc = arr.min(axis=-1)
    delta = maxc - minc
    sat = np.zeros_like(maxc)
    np.divide(delta, maxc, out=sat, where=maxc > 1e-6)
    hue = (np.arctan2(np.sqrt(3.0) * (g - b), 2.0 * r - g - b) / (2.0 * math.pi)) % 1.0
    hcos = np.cos(2.0 * math.pi * hue) * sat
    hsin = np.sin(2.0 * math.pi * hue) * sat

    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
    gy[1:-1, :] = (gray[2:, :] - gray[:-2, :]) * 0.5
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + math.pi) / (2.0 * math.pi)
    ang_bin = np.clip((ang * 8.0).astype(np.int32), 0, 7)
    lap = np.zeros_like(gray)
    lap[1:-1, 1:-1] = np.abs(4.0 * gray[1:-1, 1:-1] - gray[:-2, 1:-1]
                             - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:])

    rgb_cells = _to_grid(arr)                       # (64,16,16,3)
    rgb_mean = rgb_cells.mean(axis=(1, 2))          # (64,3)
    rgb_std = rgb_cells.std(axis=(1, 2))            # (64,3)
    g_cells = _to_grid(gray)
    s_cells = _to_grid(sat)
    hc_cells = _to_grid(hcos)
    hs_cells = _to_grid(hsin)
    m_cells = _to_grid(mag)
    l_cells = _to_grid(lap)
    ab_cells = _to_grid(ang_bin).astype(np.int32).reshape(GRID * GRID, -1)
    m_flat = m_cells.reshape(GRID * GRID, -1)

    edge_hist = np.empty((GRID * GRID, 8), dtype=np.float32)
    for i in range(GRID * GRID):
        h = np.bincount(ab_cells[i], weights=m_flat[i], minlength=8).astype(np.float32)
        s = h.sum()
        edge_hist[i] = h / s if s > 0 else h

    feats = np.column_stack([
        rgb_mean, rgb_std,
        g_cells.mean(axis=(1, 2)), g_cells.std(axis=(1, 2)),
        s_cells.mean(axis=(1, 2)), s_cells.std(axis=(1, 2)),
        hc_cells.mean(axis=(1, 2)), hs_cells.mean(axis=(1, 2)),
        edge_hist,
        m_cells.mean(axis=(1, 2)), m_cells.std(axis=(1, 2)),
        l_cells.mean(axis=(1, 2)), l_cells.std(axis=(1, 2)),
    ]).astype(np.float32)
    return feats


def _image_descriptors(path: Path, view: str = "center") -> np.ndarray:
    return local_descriptors(_load_square(path, view))


def _kmeans(x: np.ndarray, k: int, iters: int, rng: np.random.Generator) -> np.ndarray:
    n = len(x)
    idx = rng.choice(n, size=k, replace=False)
    cent = x[idx].copy()
    for _ in range(iters):
        d2 = (x * x).sum(1, keepdims=True) - 2.0 * (x @ cent.T) + (cent * cent).sum(1)[None, :]
        assign = d2.argmin(1)
        new = cent.copy()
        for c in range(k):
            mask = assign == c
            if mask.any():
                new[c] = x[mask].mean(0)
            else:
                new[c] = x[rng.integers(0, n)]
        if np.allclose(new, cent, atol=1e-6):
            cent = new
            break
        cent = new
    return cent.astype(np.float32)


def _encode(desc: np.ndarray, cent: np.ndarray, desc_mean: np.ndarray, desc_std: np.ndarray) -> np.ndarray:
    z = (desc - desc_mean) / desc_std
    d2 = (z * z).sum(1, keepdims=True) - 2.0 * (z @ cent.T) + (cent * cent).sum(1)[None, :]
    assign = d2.argmin(1)
    v = np.zeros((K, DESC_DIM), dtype=np.float32)
    for c in range(K):
        mask = assign == c
        if mask.any():
            v[c] = (z[mask] - cent[c]).sum(0)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    v = v / (norms + 1e-8)
    v = v.reshape(-1)
    v = np.sign(v) * np.sqrt(np.abs(v))
    v = v / (np.linalg.norm(v) + 1e-8)

    a2 = assign.reshape(GRID, GRID)
    hist = np.zeros((2, 2, K), dtype=np.float32)
    for ry in range(2):
        for rx in range(2):
            counts = np.bincount(a2[ry * 4:(ry + 1) * 4, rx * 4:(rx + 1) * 4].ravel(), minlength=K)
            hist[ry, rx] = counts / 16.0
    hist = hist.reshape(-1)
    return np.concatenate([v, hist]).astype(np.float32)


def _list_class_dir(train_dir: Path) -> tuple[list[Path], np.ndarray, list[str]]:
    classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    if not classes:
        raise ValueError(f"No class directories in {train_dir}")
    paths: list[Path] = []
    labels: list[int] = []
    for ci, cname in enumerate(classes):
        files = sorted(p for p in (train_dir / cname).iterdir()
                       if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
        for p in files:
            paths.append(p)
            labels.append(ci)
    return paths, np.asarray(labels, dtype=np.int64), classes


def fit(train_dir: str | Path, model_path: str | Path) -> dict:
    train_dir = Path(train_dir)
    model_path = Path(model_path)
    paths, y, classes = _list_class_dir(train_dir)

    # 1) Local descriptors for every fit image.
    all_desc = np.stack([_image_descriptors(p) for p in paths], axis=0)  # (n,64,24)
    flat = all_desc.reshape(-1, DESC_DIM)
    rng = np.random.default_rng(RNG_SEED)
    sample_idx = rng.choice(len(flat), size=min(6000, len(flat)), replace=False)
    sample = flat[sample_idx]
    desc_mean = sample.mean(0)
    desc_std = sample.std(0)
    desc_std[desc_std < 1e-6] = 1.0
    sample_z = (sample - desc_mean) / desc_std

    # 2) k-means visual dictionary.
    cent = _kmeans(sample_z, K, 15, rng)

    # 3) VLAD + spatial histogram encoding for all fit images.
    X = np.stack([_encode(d, cent, desc_mean, desc_std) for d in all_desc], axis=0)
    feat_mean = X.mean(0)
    feat_std = X.std(0)
    feat_std[feat_std < 1e-6] = 1.0
    Z = (X - feat_mean) / feat_std
    Z = np.concatenate([Z, np.ones((len(Z), 1), dtype=np.float32)], axis=1)
    Y = np.eye(len(classes), dtype=np.float32)[y]
    A = Z.T @ Z
    A[:-1, :-1] += LAM * np.eye(A.shape[0] - 1, dtype=np.float32)
    W = np.linalg.solve(A, Z.T @ Y)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(model_path, W=W.astype(np.float32), feat_mean=feat_mean.astype(np.float32),
             feat_std=feat_std.astype(np.float32), cent=cent.astype(np.float32),
             desc_mean=desc_mean.astype(np.float32), desc_std=desc_std.astype(np.float32),
             classes=np.asarray(classes))
    info = {"n_train": int(len(paths)), "dim": int(X.shape[1]), "classes": classes,
            "model_bytes": model_path.stat().st_size}
    print("fit:", info)
    return info


def _load_model(model_path: str | Path) -> dict:
    p = Path(model_path)
    st = p.stat()
    key = (str(p.resolve()), st.st_mtime_ns, st.st_size)
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached
    with np.load(p, allow_pickle=False) as data:
        model = {k: data[k] for k in data.files}
    model["classes"] = [str(c) for c in model["classes"]]
    _MODEL_CACHE.clear()
    _MODEL_CACHE[key] = model
    return model


def predict_one(img_path: str | Path, model_path: str | Path) -> tuple[int, float]:
    model = _load_model(model_path)
    desc = _image_descriptors(Path(img_path))
    x = _encode(desc, model["cent"], model["desc_mean"], model["desc_std"])
    z = (x - model["feat_mean"]) / model["feat_std"]
    z = np.concatenate([z, np.ones(1, dtype=np.float32)])
    scores = z @ model["W"]
    label = int(np.argmax(scores))
    score = float(scores[1] - scores[0]) if len(scores) > 1 else float(scores[0])
    return label, score
