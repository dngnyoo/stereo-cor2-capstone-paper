from pathlib import Path
from PIL import Image, ImageDraw
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[1]
ANIM = ROOT / "assets" / "animations"

N_SAMPLES = 8
COLS = 4
MAX_WIDTH = 480
MAX_HEIGHT = 360
LABEL_H = 24
PAD = 8

manifest = []

for path in sorted(ANIM.glob("*.gif")):
    with Image.open(path) as gif:
        n = gif.n_frames
        count = min(N_SAMPLES, n)

        indices = [
            round(i * (n - 1) / max(count - 1, 1))
            for i in range(count)
        ]

        frames = []

        for idx in indices:
            gif.seek(idx)
            frame = gif.convert("RGB")
            frame.thumbnail(
                (MAX_WIDTH, MAX_HEIGHT),
                Image.Resampling.LANCZOS
            )
            frames.append(frame)

        w = max(f.width for f in frames)
        h = max(f.height for f in frames)
        rows = math.ceil(count / COLS)

        sheet = Image.new(
            "RGB",
            (
                COLS * (w + 2 * PAD),
                rows * (h + LABEL_H + 2 * PAD)
            ),
            "white"
        )

        draw = ImageDraw.Draw(sheet)

        for k, (idx, frame) in enumerate(
            zip(indices, frames)
        ):
            row, col = divmod(k, COLS)
            x = col * (w + 2 * PAD) + PAD
            y = row * (h + LABEL_H + 2 * PAD) + PAD

            draw.text(
                (x, y),
                f"Frame {idx + 1}/{n}",
                fill="black"
            )

            sheet.paste(
                frame,
                (
                    x + (w - frame.width) // 2,
                    y + LABEL_H + (h - frame.height) // 2
                )
            )

        out = path.with_name(
            path.stem + "_contact.png"
        )

        sheet.save(out, optimize=True)

        manifest.append({
            "source_gif": path.name,
            "source_sha256": hashlib.sha256(
                path.read_bytes()
            ).hexdigest(),
            "total_frames": n,
            "sample_indices_zero_based": indices,
            "contact_sheet": out.name,
            "size_bytes": out.stat().st_size,
            "dimensions": list(sheet.size)
        })

        print(
            f"{out.name}: "
            f"{count}/{n} frames, "
            f"{sheet.size}, "
            f"{out.stat().st_size / 1024:.1f} KB"
        )

(ANIM / "contact_sheets.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)
