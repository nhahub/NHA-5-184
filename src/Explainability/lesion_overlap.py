from __future__ import annotations

import cv2
import numpy as np

TYPES = ("MA", "HE", "EX", "SE")
KS = (5, 10, 20)
BACKGROUND_MAX = 12.0


def retina_mask(image_0_255: np.ndarray) -> np.ndarray:
    brightness = np.clip(np.asarray(image_0_255, np.float32), 0, 255).astype(np.uint8).max(axis=2)
    size = brightness.shape[0]

    smooth = cv2.medianBlur(brightness, 7)

    c = size // 16
    corners = [smooth[:c, :c], smooth[:c, -c:], smooth[-c:, :c], smooth[-c:, -c:]]
    darkest_corner = min(float(np.median(corner)) for corner in corners)
    centre = float(np.median(smooth[size // 4:size - size // 4, size // 4:size - size // 4]))
    level = max(BACKGROUND_MAX, darkest_corner + 0.15 * (centre - darkest_corner))
    mask = (smooth > level).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    retina = np.zeros(brightness.shape, np.uint8)
    if contours:
        cv2.drawContours(retina, [max(contours, key=cv2.contourArea)], -1, 1, -1)
    return retina.astype(bool)


def dilate(mask: np.ndarray, tol: int) -> np.ndarray:
    if tol <= 0:
        return mask.astype(bool)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


def top_k_region(heat: np.ndarray, retina: np.ndarray, k: float) -> np.ndarray:
    idx = np.flatnonzero(retina)
    n = max(1, int(round(len(idx) * k / 100)))
    order = np.argsort(-heat.ravel()[idx], kind="stable")
    out = np.zeros(heat.size, bool)
    out[idx[order[:n]]] = True
    return out.reshape(heat.shape)


def metrics(heat: np.ndarray, lesion: np.ndarray, retina: np.ndarray, tol: int = 16) -> dict:
    heat = np.where(retina, np.maximum(heat, 0), 0).astype(np.float64)
    lesion = lesion & retina
    big = dilate(lesion, tol) & retina
    frac = big.sum() / retina.sum()
    out = {"lesion_fraction": float(frac)}
    if heat.max() > 0 and lesion.any():
        peak = np.unravel_index(np.argmax(heat), heat.shape)
        out["pointing"] = float(big[peak])
        out["energy"] = float(heat[big].sum() / heat.sum())
    else:
        out["pointing"] = out["energy"] = 0.0
    for k in KS:
        region = top_k_region(heat, retina, k)
        out[f"precision@{k}"] = float(big[region].mean())
        out[f"recall@{k}"] = float(region[lesion].mean()) if lesion.any() else np.nan
        out[f"enrichment@{k}"] = out[f"precision@{k}"] / frac if frac > 0 else np.nan
    return out


def random_expectation(lesion: np.ndarray, retina: np.ndarray, tol: int = 16) -> dict:
    big = dilate(lesion & retina, tol) & retina
    f = float(big.sum() / retina.sum())
    out = {"lesion_fraction": f, "pointing": f, "energy": f}
    for k in KS:
        out[f"precision@{k}"] = f
        out[f"recall@{k}"] = k / 100
        out[f"enrichment@{k}"] = 1.0
    return out


def gaussian_map(shape, centre, sigma) -> np.ndarray:
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return np.exp(-((yy - centre[0]) ** 2 + (xx - centre[1]) ** 2) / (2 * sigma ** 2))


def baseline_map(kind: str, retina: np.ndarray, optic_disc: np.ndarray | None = None) -> np.ndarray:
    ys, xs = np.nonzero(retina)
    c, r = (ys.mean(), xs.mean()), (retina.sum() / np.pi) ** 0.5
    sigma = 0.25 * r
    if kind == "optic_disc" and optic_disc is not None and optic_disc.any():
        oy, ox = np.nonzero(optic_disc)
        c, sigma = (oy.mean(), ox.mean()), 2 * (optic_disc.sum() / np.pi) ** 0.5
    return gaussian_map(retina.shape, c, sigma)


def bootstrap_mean_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0):
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(d))