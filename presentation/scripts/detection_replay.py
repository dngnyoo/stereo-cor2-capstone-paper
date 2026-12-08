"""Replay of the D4 detector's per-image patch maps, verified against saved outputs.

The detection stage saves only the final P4 state, and stores -1 for every image that
is not VALID (for example GLOBAL_ACTIVATION). To show the preliminary maps, this module
recomputes them from the saved RD, validity mask and the saved 24-hour thresholds
(T24_p16, T24_p08, T24_p04) and effective P4 threshold, using code copied from
cme_pipeline/live_detection.py (stereo_cor2_beacon). `verify` must pass before any
replayed map is drawn: it checks the saved active_fraction_pre and, for VALID images,
the saved P4 state, so a replayed map is shown only when it reproduces the run.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.ndimage import gaussian_filter

SCALES = (16, 8, 4)


def smooth_and_z(rd, valid):
    """live_detection._smooth_and_z with denoiser='gaussian'."""
    numerator = gaussian_filter(np.where(valid, rd, 0.), 1., mode="constant", cval=0.)
    denominator = gaussian_filter(valid.astype(float), 1., mode="constant", cval=0.)
    smoothed = np.full(rd.shape, np.nan, dtype=np.float64)
    usable = valid & (denominator > 0)
    smoothed[usable] = numerator[usable] / denominator[usable]
    values = smoothed[usable & np.isfinite(smoothed)]
    if not len(values) or not np.isfinite(values).all() or float(np.std(values)) <= 0:
        return None, smoothed
    mean, std = float(values.mean()), float(values.std())
    z = np.full(rd.shape, np.nan)
    z[usable] = (smoothed[usable] - mean) / std
    return z, smoothed


def scores(z, valid, size, score_mode="abs"):
    """live_detection._scores."""
    n = 256 // size
    activity = np.abs(z) if score_mode == "abs" else np.maximum(z, 0.)
    blocks = np.where(valid, activity, np.nan).reshape(
        n, size, n, size).transpose(0, 2, 1, 3).reshape(n, n, size * size)
    fractions = valid.reshape(n, size, n, size).mean(axis=(1, 3))
    accepted = (fractions >= .5) & (np.isfinite(blocks).sum(axis=2) > 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p95 = np.nanpercentile(blocks, 95., axis=2)
    return p95, accepted & np.isfinite(p95)


def up(a):
    return np.repeat(np.repeat(a, 2, axis=0), 2, axis=1)


def replay(rd, valid, t24, score_mode="abs"):
    """Return dict with smoothed image, z, scores/accepted per scale and the
    preliminary hierarchy p16, p08, p04 (pure C3/D4 gating)."""
    rd = np.asarray(rd, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    z, smoothed = smooth_and_z(rd, valid)
    if z is None:
        return None
    sc, acc, flat = {}, {}, {}
    for s in SCALES:
        sc[s], acc[s] = scores(z, valid, s, score_mode)
        flat[s] = acc[s] & (sc[s] > t24[s])
    p16 = flat[16]
    p08 = flat[8] & up(p16)
    p04 = flat[4] & up(p08)
    frac = float((p04 & acc[4]).sum() / acc[4].sum()) if acc[4].sum() else float("nan")
    return dict(smoothed=smoothed, z=z, scores=sc, accepted=acc,
                p16=p16, p08=p08, p04=p04, active_fraction_pre=frac)


def final_p04(r, effective):
    """P4 after the effective threshold (24 h, outer-ring floor, 0.5), parent-gated by P8."""
    return r["accepted"][4] & (r["scores"][4] > effective) & up(r["p08"])


def verify(r, row, saved_state):
    """Raise AssertionError unless the replay reproduces the saved outputs of this image."""
    assert r is not None, "no data"
    a = float(row["active_fraction_pre"])
    assert abs(r["active_fraction_pre"] - a) < 1e-9, (r["active_fraction_pre"], a)
    if row["status"] == "VALID":
        f = final_p04(r, float(row["effective_threshold_p04"]))
        s = np.asarray(saved_state).astype(np.int8)
        assert np.array_equal(f.astype(np.int8), s), int((f.astype(np.int8) != s).sum())
