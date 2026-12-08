#!/usr/bin/env python
"""Convert NASA SVS #20297 'CME impacting Earth' (Earth only) to a GIF for slide 3.

Source page : https://science.nasa.gov/svs/magnetospheres-of-our-solar-system/
Source file : H_0219_VC_Animation_Earth_Only.mp4 (3840x2160)
Credit      : NASA GSFC/CIL/Bailee DesRocher

Downloads the MP4, converts with ffmpeg (system ffmpeg, else imageio-ffmpeg) to a
looping GIF (width WIDTH px, FPS frames/s, two-pass palette), and records provenance.
No scientific data is involved; this is an external illustration.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

URL = ("https://assets.science.nasa.gov/content/dam/science/cds/svs/a020000/a020200/"
       "a020297/H_0219_VC_Animation_Earth_Only.mp4")
PAGE = "https://science.nasa.gov/svs/magnetospheres-of-our-solar-system/"
CREDIT = "NASA GSFC/CIL/Bailee DesRocher"
WIDTH, FPS = 720, 12
REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "presentation/assets/external"
WORK = Path.home() / "stereo_cor2_presentation/external"
NAME = "svs20297_cme_impacting_earth"


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        sys.exit("ffmpeg not found: install ffmpeg or `pip install imageio-ffmpeg` in this env")


def main():
    WORK.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    mp4 = WORK / Path(URL).name
    if not mp4.exists():
        print("downloading", URL)
        urllib.request.urlretrieve(URL, mp4)
    ff = ffmpeg_exe()
    pal = WORK / "palette.png"
    gif = OUT / f"{NAME}.gif"
    vf = f"fps={FPS},scale={WIDTH}:-1:flags=lanczos"
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(mp4), "-vf", vf + ",palettegen=stats_mode=diff", str(pal)], check=True)
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(mp4), "-i", str(pal), "-lavfi",
                    vf + " [x]; [x][1:v] paletteuse=dither=sierra2_4a", "-loop", "0", str(gif)], check=True)
    from PIL import Image
    with Image.open(gif) as im:
        size, n = im.size, im.n_frames
    meta = dict(name=NAME, source_page=PAGE, source_url=URL, credit=CREDIT,
                source_sha256=hashlib.sha256(mp4.read_bytes()).hexdigest(),
                width=WIDTH, fps=FPS, gif_size=list(size), frame_count=n,
                gif_sha256=hashlib.sha256(gif.read_bytes()).hexdigest(),
                note="External NASA illustration for slide 3; not pipeline output.")
    (OUT / f"{NAME}.json").write_text(json.dumps(meta, indent=2))
    print("Saved", gif, gif.stat().st_size, "bytes", size, n, "frames")
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
