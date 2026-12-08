#!/usr/bin/env python
"""Slide 4 example: the same hours seen by LASCO C2, LASCO C3 and STEREO-A COR2.

Fetches Helioviewer.org screenshots (no API key) for 2011-10-05 16:24-22:24 UTC every
30 min, records the actual observation time Helioviewer used for each instrument
(getClosestImage), and assembles a 3-panel looping GIF. External illustration, not
pipeline output. Credit: Helioviewer.org; SOHO (ESA/NASA); STEREO (NASA).
"""
import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

API = "https://api.helioviewer.org/v2"
REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "presentation/assets/external"
WORK = Path.home() / "stereo_cor2_presentation/external/helioviewer_20111005"
NAME = "04_coronagraph_examples_20111005"
RSUN_ARCSEC = 960.0
PANEL_PX = 400
START, STOP, STEP = datetime(2011, 10, 5, 16, 24), datetime(2011, 10, 5, 22, 24), timedelta(minutes=30)
DURATION_MS = 500
# label, helioviewer path (observatory, instrument, detector, measurement), outer FOV edge (Rsun)
INSTR = [
    ("LASCO C2 (SOHO)", ("SOHO", "LASCO", "C2", "white-light"), 6.0),
    ("LASCO C3 (SOHO)", ("SOHO", "LASCO", "C3", "white-light"), 30.0),
    ("COR2 (STEREO-A)", ("STEREO_A", "SECCHI", "COR2", "white-light"), 15.0),
]


def source_id(path):
    """Resolve the Helioviewer sourceId from getDataSources (no hard-coded ids)."""
    node = json.loads(get(f"{API}/getDataSources/"))
    for key in path:
        node = node[key]
    return int(node["sourceId"])


def get(url, tries=3):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception as e:  # network hiccup
            if k == tries - 1:
                raise
            time.sleep(3)


def main():
    WORK.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    times, t = [], START
    while t <= STOP:
        times.append(t); t += STEP
    global SIDS
    SIDS = {label: source_id(path) for label, path, _ in INSTR}
    print("sourceIds:", SIDS)
    log, frames = [], []
    def _font(size):
        import matplotlib
        for f in ("DejaVuSans.ttf", str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf")):
            try:
                return ImageFont.truetype(f, size)
            except OSError:
                pass
        return ImageFont.load_default()
    font, small = _font(26), _font(20)
    for t in times:
        iso = t.strftime("%Y-%m-%dT%H:%M:%SZ")
        panels = []
        for label, path, rmax in INSTR:
            sid = SIDS[label]
            layer = "[" + ",".join(path) + ",1,100]"
            closest = json.loads(get(f"{API}/getClosestImage/?" + urllib.parse.urlencode(
                dict(date=iso, sourceId=sid))))
            scale = 2 * rmax * 1.05 * RSUN_ARCSEC / PANEL_PX
            q = dict(date=iso, imageScale=f"{scale:.3f}", layers=layer, x0=0, y0=0,
                     width=PANEL_PX, height=PANEL_PX, display="true", watermark="false")
            cache = WORK / f"{sid}_{t:%H%M}.png"
            if not cache.exists():
                cache.write_bytes(get(f"{API}/takeScreenshot/?" + urllib.parse.urlencode(q)))
            img = Image.open(cache).convert("RGB")
            assert img.size == (PANEL_PX, PANEL_PX), (label, img.size)
            panels.append((label, img, closest.get("date"), rmax))
            log.append(dict(requested=iso, instrument=label, source_id=sid,
                            observed=closest.get("date"), image_scale_arcsec=round(scale, 3)))
        W, H = 3 * PANEL_PX + 40, PANEL_PX + 104
        canvas = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(canvas)
        for k, (label, img, obs, rmax) in enumerate(panels):
            x = 10 + k * (PANEL_PX + 10)
            canvas.paste(img, (x, 68))
            d.text((x, 4), label, fill="black", font=font)
            d.text((x, 36), f"up to {rmax:g} solar radii", fill="#555555", font=small)
        d.text((10, H - 30), f"{t:%Y-%m-%d %H:%M} UTC    Source: Helioviewer.org", fill="#555555", font=small)
        frames.append(canvas)
    gif = OUT / f"{NAME}.gif"
    pal = [f.quantize(colors=256, method=Image.MEDIANCUT) for f in frames]
    pal[0].save(gif, save_all=True, append_images=pal[1:], duration=DURATION_MS, loop=0)
    frames[len(frames) // 2].save(OUT / f"{NAME}_mid.png")
    meta = dict(name=NAME, source="Helioviewer.org API v2 (takeScreenshot, getClosestImage)",
                credit="Helioviewer.org; SOHO (ESA/NASA); STEREO (NASA)", frames=log,
                panel_px=PANEL_PX, gif_size=list(frames[0].size), frame_count=len(frames),
                gif_sha256=hashlib.sha256(gif.read_bytes()).hexdigest(),
                note="External illustration for slide 4; Helioviewer's own processing and colour tables.")
    (OUT / f"{NAME}.json").write_text(json.dumps(meta, indent=2))
    for r in log[:6]:
        print(r)
    print("Saved", gif, gif.stat().st_size, "bytes", frames[0].size, len(frames), "frames")
    print("=== COMPLETE ===")


if __name__ == "__main__":
    main()
