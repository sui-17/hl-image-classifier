"""HL classifier v5: full-field letterbox view + Baseline / region-VLAD / spatial-structure
features, group-L2 normalized, closed-form RBF kernel ridge regression.

No neural networks, no gradient descent. Only numpy + Pillow + stdlib.
Original resolution / file size / aspect ratio are never used as features; every
image is converted to a fixed 128x128 view first.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import features_region_vlad as frv
import features_struct as fs
import model_baseline as mb
import model_vlad as mv

CLASSES = ("normal", "zentai")
VIEW = "letterbox128"
LAMS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
SEED = 42

_MODEL_CACHE: dict[tuple[str, int, int], dict] = {}


def _list_class_dir(train_dir: Path) -> tuple[list[Path], np.ndarray, list[str]]:
    classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    paths, labels = [], []
    for ci, cname in enumerate(classes):
        for p in sorted(x for x in (train_dir / cname).iterdir() if x.is_file()):
            paths.append(p); labels.append(ci)
    return paths, np.asarray(labels, dtype=np.int64), classes


def _stratified_folds(y: np.ndarray, k: int = 5) -> list[np.ndarray]:
    rng = np.random.default_rng(SEED)
    folds = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = np.where(y == c)[0].copy(); rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[j % k].append(int(i))
    return [np.asarray(sorted(f), dtype=np.int64) for f in folds]


def _stats(X: np.ndarray):
    m = X.mean(0)
    s = X.std(0)
    s[s < 1e-6] = 1.0
    return m.astype(np.float32), s.astype(np.float32)


def _transform(groups, stats):
    out = []
    for g, (m, s) in zip(groups, stats):
        z = (g - m) / s
        n = np.linalg.norm(z, axis=1, keepdims=True)
        out.append((z / (n + 1e-8)).astype(np.float64))
    return np.concatenate(out, axis=1)


def _median_sqdist(Z: np.ndarray) -> float:
    sq = (Z * Z).sum(1)
    D2 = sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T)
    np.maximum(D2, 0.0, out=D2)
    return max(float(np.median(D2[np.triu_indices(len(Z), 1)])), 1e-12)


def _krr_eig(Ztr: np.ndarray, ytr: np.ndarray, n_classes: int):
    gamma = 1.0 / _median_sqdist(Ztr)
    sq = (Ztr * Ztr).sum(1)
    D2 = sq[:, None] + sq[None, :] - 2.0 * (Ztr @ Ztr.T)
    np.maximum(D2, 0.0, out=D2)
    K = np.exp(-gamma * D2)
    Y = np.eye(n_classes, dtype=np.float64)[ytr]
    ymean = Y.mean(0)
    Yc = Y - ymean
    eigval, eigvec = np.linalg.eigh(K)
    return eigval, eigvec, Yc, gamma, ymean


def _krr_scores(Zte: np.ndarray, Ztr: np.ndarray, eigval, eigvec, Yc, gamma, ymean, lam):
    alpha = eigvec @ ((eigvec.T @ Yc) / (eigval[:, None] + lam))
    sq_te = (Zte * Zte).sum(1); sq_tr = (Ztr * Ztr).sum(1)
    D2 = sq_te[:, None] + sq_tr[None, :] - 2.0 * (Zte @ Ztr.T)
    np.maximum(D2, 0.0, out=D2)
    return np.exp(-gamma * D2) @ alpha + ymean


def _groups_one(path: Path, rv_models):
    xb = mb.features(path, VIEW)
    desc = mv.local_descriptors(mb._load_square(path, VIEW))
    xrv = frv.encode_region_vlad(desc, rv_models)
    xs = fs.struct_features(path, VIEW)
    return xb, xrv, xs


def _groups_matrix(paths: list[Path], rv_models):
    rows = [_groups_one(p, rv_models) for p in paths]
    return tuple(np.stack([r[i] for r in rows]).astype(np.float32) for i in range(3))


def fit(train_dir: str | Path, model_path: str | Path) -> dict:
    train_dir = Path(train_dir); model_path = Path(model_path)
    paths, y, classes = _list_class_dir(train_dir)

    # Region VLAD dictionaries are fit only on data/fit, using the same fixed view.
    descs = np.stack([mv.local_descriptors(mb._load_square(p, VIEW)) for p in paths]).astype(np.float32)
    rv_models = frv.fit_region_vlad(descs)
    groups = _groups_matrix(paths, rv_models)

    folds = _stratified_folds(y)
    cv = {lam: [] for lam in LAMS}
    for va in folds:
        mask = np.ones(len(y), dtype=bool); mask[va] = False
        tr = np.where(mask)[0]
        stats = [_stats(g[tr]) for g in groups]
        Ztr = _transform([g[tr] for g in groups], stats)
        Zva = _transform([g[va] for g in groups], stats)
        eigval, eigvec, Yc, gamma, ymean = _krr_eig(Ztr, y[tr], len(classes))
        for lam in LAMS:
            scores = _krr_scores(Zva, Ztr, eigval, eigvec, Yc, gamma, ymean, lam)
            cv[lam].append(float((scores.argmax(1) == y[va]).mean()))
    cv_mean = {lam: float(np.mean(v)) for lam, v in cv.items()}
    for lam in LAMS:
        print(f"cv lam={lam:g} acc={cv_mean[lam]:.4f}")
    best_lam = max(LAMS, key=lambda l: (cv_mean[l], -l))
    print(f"chosen lam={best_lam} cv={cv_mean[best_lam]:.4f}")

    stats = [_stats(g) for g in groups]
    Z = _transform(groups, stats)
    eigval, eigvec, Yc, gamma, ymean = _krr_eig(Z, y, len(classes))
    scores_fit = _krr_scores(Z, Z, eigval, eigvec, Yc, gamma, ymean, best_lam)
    fit_acc = float((scores_fit.argmax(1) == y).mean())

    model_path.parent.mkdir(parents=True, exist_ok=True)
    rv_cent = np.stack([m[0] for m in rv_models])
    rv_dmean = np.stack([m[1] for m in rv_models])
    rv_dstd = np.stack([m[2] for m in rv_models])
    np.savez(model_path, Ztr=Z.astype(np.float32),
             alpha=(eigvec @ ((eigvec.T @ Yc) / (eigval[:, None] + best_lam))).astype(np.float32),
             gamma=np.float32(gamma), ymean=ymean.astype(np.float32),
             b_mean=stats[0][0], b_std=stats[0][1],
             r_mean=stats[1][0], r_std=stats[1][1],
             s_mean=stats[2][0], s_std=stats[2][1],
             rv_cent=rv_cent, rv_dmean=rv_dmean, rv_dstd=rv_dstd,
             classes=np.asarray(classes), lam=np.float32(best_lam), view=np.asarray(VIEW))
    info = {"n_train": int(len(paths)), "dim": int(Z.shape[1]), "classes": classes,
            "lam": best_lam, "cv": cv_mean[best_lam], "fit_acc": fit_acc,
            "model_bytes": model_path.stat().st_size}
    print("fit:", info)
    return info


def _load_model(model_path: str | Path) -> dict:
    p = Path(model_path); st = p.stat()
    key = (str(p.resolve()), st.st_mtime_ns, st.st_size)
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached
    with np.load(p, allow_pickle=False) as data:
        model = {k: data[k] for k in data.files}
    model["classes"] = [str(c) for c in model["classes"]]
    _MODEL_CACHE.clear(); _MODEL_CACHE[key] = model
    return model


def predict_one(img_path: str | Path, model_path: str | Path) -> tuple[int, float]:
    model = _load_model(model_path)
    rv_models = [(model["rv_cent"][z], model["rv_dmean"][z], model["rv_dstd"][z]) for z in range(3)]
    groups = _groups_one(Path(img_path), rv_models)
    groups = tuple(np.asarray(g, dtype=np.float32)[None, :] for g in groups)
    stats = [(model["b_mean"], model["b_std"]), (model["r_mean"], model["r_std"]),
             (model["s_mean"], model["s_std"])]
    z = _transform(groups, stats)
    alpha = model["alpha"].astype(np.float64)
    gamma = float(model["gamma"])
    ymean = model["ymean"].astype(np.float64)
    Ztr = model["Ztr"].astype(np.float64)
    sq_te = (z * z).sum(1); sq_tr = (Ztr * Ztr).sum(1)
    D2 = sq_te[:, None] + sq_tr[None, :] - 2.0 * (z @ Ztr.T)
    np.maximum(D2, 0.0, out=D2)
    scores = np.exp(-gamma * D2) @ alpha + ymean
    scores = scores[0]
    label = int(np.argmax(scores))
    score = float(scores[1] - scores[0]) if len(scores) > 1 else float(scores[0])
    return label, score
