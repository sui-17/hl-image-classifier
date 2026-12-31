"""Baseline HL classifier: multi-scale color / brightness / edge histograms + closed-form ridge.

No neural networks, no gradients. Only numpy + Pillow + stdlib.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

CLASSES = ("normal", "zentai")
SIZE = 128
LAM = 1.0

_MODEL_CACHE: dict[tuple[str, int, int], dict] = {}


def _load_square(path: Path, view: str = "center") -> np.ndarray:
    """Return a fixed 128x128 RGB array; never expose original size/aspect as a feature.

    view:
      center       - old behavior: scale short side to 128, center-crop 128x128
      full96x128   - full image resized (stretched) to 96x128, constant gray pad to 128x128
      letterbox128 - full image aspect-preserving fit, constant gray pad to 128x128
    """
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


def _hist(v: np.ndarray, bins: int, lo: float, hi: float, weights: np.ndarray | None = None) -> np.ndarray:
    h, _ = np.histogram(v, bins=bins, range=(lo, hi), weights=weights)
    total = h.sum()
    if total > 0:
        h = h / total
    return h.astype(np.float32)


def features(path: Path, view: str = "center") -> np.ndarray:
    arr = _load_square(path, view)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    maxc = arr.max(axis=-1)
    minc = arr.min(axis=-1)
    delta = maxc - minc
    sat = np.zeros_like(maxc)
    np.divide(delta, maxc, out=sat, where=maxc > 1e-6)
    hue = (np.arctan2(np.sqrt(3.0) * (g - b), 2.0 * r - g - b) / (2.0 * math.pi)) % 1.0

    parts: list[np.ndarray] = []

    # Global color / brightness / saturation / hue histograms.
    for ch in (r, g, b):
        parts.append(_hist(ch, 16, 0.0, 1.0))
    parts.append(_hist(gray, 16, 0.0, 1.0))
    parts.append(_hist(hue, 12, 0.0, 1.0, weights=sat))
    parts.append(np.array([
        r.mean(), g.mean(), b.mean(), gray.mean(), sat.mean(),
        r.std(), g.std(), b.std(), gray.std(), sat.std(),
        delta.mean(), delta.std(),
    ], dtype=np.float32))

    # 2x2 spatial color moments.
    for iy in range(2):
        for ix in range(2):
            cell = arr[iy * 64:(iy + 1) * 64, ix * 64:(ix + 1) * 64]
            cg = gray[iy * 64:(iy + 1) * 64, ix * 64:(ix + 1) * 64]
            parts.append(cell.mean(axis=(0, 1)))
            parts.append(cell.std(axis=(0, 1)))
            parts.append(np.array([cg.mean()], dtype=np.float32))

    # 3x3 spatial mean color.
    for iy in range(3):
        for ix in range(3):
            y0, y1 = iy * SIZE // 3, (iy + 1) * SIZE // 3
            x0, x1 = ix * SIZE // 3, (ix + 1) * SIZE // 3
            parts.append(arr[y0:y1, x0:x1].mean(axis=(0, 1)))

    # Edge orientation / gradient statistics.
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
    gy[1:-1, :] = (gray[2:, :] - gray[:-2, :]) * 0.5
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + math.pi) / (2.0 * math.pi)
    parts.append(_hist(ang, 8, 0.0, 1.0, weights=mag))
    parts.append(np.array([
        mag.mean(), mag.std(), np.percentile(mag, 90), np.percentile(mag, 99),
    ], dtype=np.float32))
    for iy in range(2):
        for ix in range(2):
            m = mag[iy * 64:(iy + 1) * 64, ix * 64:(ix + 1) * 64]
            parts.append(np.array([m.mean(), m.std()], dtype=np.float32))

    # Texture / Laplacian energy.
    lap = np.abs(4.0 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1]
                 - gray[1:-1, :-2] - gray[1:-1, 2:])
    parts.append(np.array([lap.mean(), lap.std(), np.percentile(lap, 90)], dtype=np.float32))

    return np.concatenate(parts).astype(np.float32)


def _feature_matrix(paths: list[Path]) -> np.ndarray:
    return np.stack([features(p) for p in paths], axis=0)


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
    X = _feature_matrix(paths)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-6] = 1.0
    Z = (X - mean) / std
    Z = np.concatenate([Z, np.ones((len(Z), 1), dtype=np.float32)], axis=1)
    Y = np.eye(len(classes), dtype=np.float32)[y]
    A = Z.T @ Z
    A[:-1, :-1] += LAM * np.eye(A.shape[0] - 1, dtype=np.float32)
    W = np.linalg.solve(A, Z.T @ Y)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(model_path, W=W.astype(np.float32), mean=mean.astype(np.float32),
             std=std.astype(np.float32), classes=np.asarray(classes))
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
    x = features(Path(img_path))
    z = (x - model["mean"]) / model["std"]
    z = np.concatenate([z, np.ones(1, dtype=np.float32)])
    scores = z @ model["W"]
    label = int(np.argmax(scores))
    # Score: margin of class 1 over class 0 (higher means more zentai).
    score = float(scores[1] - scores[0]) if len(scores) > 1 else float(scores[0])
    return label, score
