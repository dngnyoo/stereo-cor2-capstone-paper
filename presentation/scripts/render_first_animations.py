from pathlib import Path
import json
import colorsys

import numpy as np
import pandas as pd
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.collections import PatchCollection

# Canonical pipeline visualization: c3d09be
VMIN_RD = -600.0
VMAX_RD = 600.0

RD_CMAP = plt.get_cmap("coolwarm").copy()
RD_CMAP.set_bad("black")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
})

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
    data = np.asarray(rd[i], dtype=float)
    good = np.asarray(valid[i], dtype=bool).copy()
    good &= np.isfinite(data)

    return np.ma.masked_where(~good, data)


def draw_rd(ax, i):
    ax.imshow(
        rd_image(i),
        origin="lower",
        extent=(0, 256, 0, 256),
        cmap=RD_CMAP,
        vmin=VMIN_RD,
        vmax=VMAX_RD,
        interpolation="nearest"
    )


def draw_tracking(ax, i):
    ownership = np.asarray(owners[i])

    for tid in np.unique(ownership):
        tid = int(tid)

        if tid <= 0:
            continue

        yy, xx = np.nonzero(ownership == tid)

        boxes = [
            Rectangle((x * 4, y * 4), 4, 4)
            for y, x in zip(yy, xx)
        ]

        ax.add_collection(
            PatchCollection(
                boxes,
                facecolor="none",
                edgecolor=track_color(tid),
                linewidth=0.58,
                zorder=4
            )
        )


def draw_segmentation(ax, i, mask):
    mask = np.asarray(mask, dtype=bool).copy()
    mask &= np.asarray(valid[i], dtype=bool)
    mask &= np.isfinite(rd[i])

    overlay = np.zeros((256, 256, 4))
    overlay[mask] = (1.0, 1.0, 0.0, 0.8)

    ax.imshow(
        overlay,
        origin="lower",
        extent=(0, 256, 0, 256),
        interpolation="nearest",
        zorder=3
    )


def render(i, panels):
    fig, axes = plt.subplots(
        1, len(panels),
        figsize=(4.1 * len(panels), 4.6),
        dpi=120,
        facecolor="white",
        squeeze=False
    )

    for j, (ax, mode) in enumerate(
        zip(axes[0], panels)
    ):
        draw_rd(ax, i)

        if mode == "tracking":
            draw_tracking(ax, i)

        elif mode == "seg0":
            draw_segmentation(ax, i, seg0[i])

        elif mode == "seg1":
            draw_segmentation(ax, i, seg1[i])

        if len(panels) > 1:
            ax.set_title(
                f"({chr(97 + j)})",
                fontsize=11,
                pad=5
            )

        ax.set(
            xlim=(0, 256),
            ylim=(0, 256),
            aspect="equal",
            xticks=[],
            yticks=[]
        )

        ax.set_facecolor("black")

        for spine in ax.spines.values():
            spine.set_visible(False)

    stamp = timestamps.iloc[i].strftime(
        "%Y-%m-%d %H:%M UTC"
    )

    fig.suptitle(
        f"STEREO-A COR2 | {stamp}",
        fontsize=12,
        color="black",
        y=0.97
    )

    fig.subplots_adjust(
        left=0.02,
        right=0.98,
        top=0.88,
        bottom=0.03,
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
    lambda i: ["rd"]
)

save_gif(
    "05_patch_tracking_20111005.gif",
    lambda i: ["rd", "tracking"]
)

save_gif(
    "08_segmentation_comparison_20111005.gif",
    lambda i: ["rd", "seg0", "seg1"]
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
    "rd_colormap": "coolwarm",
    "rd_colormap_source_commit": "c3d09be",
    "rd_colormap_implementation": "matplotlib coolwarm copy; bad=black",
    "invalid_region_color": "black",
    "full_frame": True,
    "tracking_style": "colored_patch_boxes",
    "segmentation_style": "yellow_pixel_overlay",
    "panel_labels": "alphabetical",
    "visualization_revision": 2,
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
