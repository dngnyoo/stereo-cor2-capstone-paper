from pathlib import Path
import json
import colorsys

import numpy as np
import pandas as pd
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HOME = Path.home()
OUT = HOME / "stereo_cor2_presentation"
ANIM = OUT / "animations"

BASE = (
    HOME / "stereo_cor2_scalability/runs/"
    "cpe_e09_2011_full_001/stage_runs"
)

R1 = (
    HOME / "stereo_cor2_cpe_recovery/runs/"
    "cpe_e11_r1_2011_full_001/stage_runs"
)

PRE = (
    BASE / "01_02_preprocessing_detection/"
    "01_preprocessing/data/acquisition/preprocessed"
)

TRACK = (
    BASE / "03_05_tracking_association_gates/"
    "03_tracking/data/arrays"
)

SEG_BASE = (
    BASE / "07_segmentation/"
    "07_segmentation/data/arrays"
)

SEG_R1 = (
    R1 / "07_segmentation/"
    "07_segmentation/data/arrays"
)

ANIM.mkdir(parents=True, exist_ok=True)

# Read large arrays without loading the entire year.
rd = np.load(
    PRE / "north_up_RD_DNs_per_second.npy",
    mmap_mode="r"
)

valid = np.load(
    PRE / "north_up_pair_valid_masks.npy",
    mmap_mode="r"
)

owners = np.load(
    TRACK / "track_ownership_masks.npy",
    mmap_mode="r"
)

seg0 = np.load(
    SEG_BASE / "final_pixel_segmentation_union.npy",
    mmap_mode="r"
)

seg1 = np.load(
    SEG_R1 / "final_pixel_segmentation_union.npy",
    mmap_mode="r"
)

manifest = pd.read_csv(PRE / "01_rd_manifest.csv")
timestamps = pd.to_datetime(manifest["end_time"], format="ISO8601", utc=True)

arrays = {
    "RD": rd,
    "Validity": valid,
    "Ownership": owners,
    "Identity segmentation": seg0,
    "R1 segmentation": seg1,
}

print("=== ARRAY SHAPES ===", flush=True)

for name, arr in arrays.items():
    print(name, arr.shape, arr.dtype, flush=True)
    assert len(arr) == len(manifest), name

assert rd.shape[1:] == (256, 256)
assert valid.shape == rd.shape
assert seg0.shape == rd.shape
assert seg1.shape == rd.shape
assert owners.shape[1:] == (64, 64)

# Verify the indexing against the published figure audit.
assert int(manifest.iloc[10987]["pair_index"]) == 10988
assert timestamps.iloc[10987].strftime(
    "%Y-%m-%d %H:%M"
) == "2011-10-05 04:54"

indices = np.flatnonzero(
    timestamps.dt.strftime("%Y%m%d").to_numpy()
    == "20111005"
)

assert len(indices) > 0

print("Selected frames:", len(indices), flush=True)

COLORS = {
    2872: "#e08a00",
    2877: "#33b816",
    2878: "#b81662",
}

def track_color(track_id):
    if track_id in COLORS:
        return matplotlib.colors.to_rgb(COLORS[track_id])

    hue = (track_id * 0.61803398875) % 1.0
    return colorsys.hsv_to_rgb(hue, 0.75, 0.95)

def rd_image(i):
    image = np.clip(
        (np.asarray(rd[i]) + 600.0) / 1200.0,
        0.0, 1.0
    )

    image = np.nan_to_num(image)
    image[~np.asarray(valid[i], dtype=bool)] = 0

    return np.repeat(image[..., None], 3, axis=-1)

def tracking_overlay(i):
    image = rd_image(i)
    ownership = np.asarray(owners[i])

    for tid in np.unique(ownership):
        tid = int(tid)

        if tid <= 0:
            continue

        mask = np.repeat(
            np.repeat(ownership == tid, 4, axis=0),
            4, axis=1
        )

        mask &= np.asarray(valid[i], dtype=bool)
        color = np.asarray(track_color(tid))

        image[mask] = (
            0.48 * image[mask] + 0.52 * color
        )

    return image

def segmentation_overlay(i, mask):
    image = rd_image(i)
    mask = np.asarray(mask, dtype=bool)
    mask &= np.asarray(valid[i], dtype=bool)

    color = np.array([0.20, 0.85, 0.40])
    image[mask] = (
        0.45 * image[mask] + 0.55 * color
    )

    return image

def render(i, panels):
    fig, axes = plt.subplots(
        1, len(panels),
        figsize=(4.1 * len(panels), 4.6),
        dpi=120,
        facecolor="#101820",
        squeeze=False
    )

    for ax, (title, image) in zip(axes[0], panels):
        ax.imshow(image, origin="lower",
                  interpolation="nearest")
        ax.set_title(title, color="white", fontsize=13)
        ax.axis("off")

    stamp = timestamps.iloc[i].strftime(
        "%Y-%m-%d %H:%M UTC"
    )

    fig.suptitle(
        f"STEREO-A COR2 | {stamp}",
        fontsize=14,
        color="white",
        y=0.97
    )

    fig.subplots_adjust(
        left=0.02, right=0.98,
        top=0.86, bottom=0.03,
        wspace=0.06
    )

    fig.canvas.draw()

    pixels = np.asarray(
        fig.canvas.buffer_rgba()
    )[..., :3].copy()

    plt.close(fig)

    return Image.fromarray(pixels)

def save_gif(name, panel_builder):
    frames = []

    for i in indices:
        frames.append(
            render(i, panel_builder(i))
        )

    path = ANIM / name

    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=500,
        loop=0,
        optimize=True
    )

    print(
        f"Saved: {path} ({path.stat().st_size:,} bytes)",
        flush=True
    )

save_gif(
    "01_running_difference_20111005.gif",
    lambda i: [
        ("Running difference", rd_image(i))
    ]
)

save_gif(
    "05_patch_tracking_20111005.gif",
    lambda i: [
        ("Running difference", rd_image(i)),
        ("Tracked patches", tracking_overlay(i))
    ]
)

save_gif(
    "08_segmentation_comparison_20111005.gif",
    lambda i: [
        ("Running difference", rd_image(i)),
        ("Without recovery", segmentation_overlay(i, seg0[i].copy())),
        ("With recovery", segmentation_overlay(i, seg1[i].copy()))
    ]
)

audit = {
    "date": "2011-10-05",
    "baseline": str(BASE),
    "recovery": str(R1),
    "frame_count": len(indices),
    "first_timestamp": str(timestamps.iloc[indices[0]]),
    "last_timestamp": str(timestamps.iloc[indices[-1]]),
    "array_indices": indices.tolist(),
    "rd_limits": [-600, 600],
    "duration_ms": 500,
    "track_colors": COLORS,
    "array_shapes": {
        k: list(v.shape) for k, v in arrays.items()
    }
}

(OUT / "manifests/first_animations.json").write_text(
    json.dumps(audit, indent=2)
)

print("=== COMPLETE ===", flush=True)
