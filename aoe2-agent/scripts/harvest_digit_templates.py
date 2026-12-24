"""Build HUD digit templates for a resolution from live frames, labelled by RapidOCR.

The template reader (milliseconds) needs `templates/<W>x<H>/0.png..9.png` and
`slash.png`; without them every bar read falls back to RapidOCR (2-4 s under game
load), and the actor's post-input refresh times out. This script reads each
resource field of each frame with RapidOCR, cuts the field into glyphs exactly as
`_read_field` does, and keeps a glyph only when the glyph count matches the text.
It writes `<d>.png` plus extra samples `<d>_<n>.png` (white on black), and reports
which characters are still missing so more frames can be captured.

Usage:
  python scripts/harvest_digit_templates.py --frames 'logs/screenshots/*.jpg' [--max-samples 4]
"""

from __future__ import annotations

import argparse
import glob
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from gameplay_agent import resource_ocr as r

FIELDS = ("wood", "food", "gold", "stone", "population")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--max-samples", type=int, default=4)
    args = ap.parse_args()
    paths = sorted(glob.glob(args.frames))
    if not paths:
        print("no frames")
        return 1
    w, h = Image.open(paths[0]).size
    cal = r.calibration_for(w, h)
    if cal is None:
        print(f"no calibration for {w}x{h}")
        return 1
    out = cal.template_dir
    out.mkdir(parents=True, exist_ok=True)
    samples: dict[str, list[np.ndarray]] = defaultdict(list)
    for p in paths:
        img = Image.open(p).convert("RGB")
        if img.size != (w, h):
            continue
        gray = np.asarray(img.convert("L"))
        for name in FIELDS:
            box = cal.fields.get(name)
            if box is None:
                continue
            crop = box.crop(gray)
            whitelist = "0123456789/" if name == "population" else "0123456789"
            text = r._read_field_rapidocr(crop, whitelist=whitelist, binarize=False)
            glyphs = r._field_components(r._binarize_digits(crop))
            if not text or len(glyphs) != len(text):
                continue
            for ch, g in zip(text, glyphs, strict=True):
                key = "slash" if ch == "/" else ch
                if len(samples[key]) < args.max_samples:
                    samples[key].append(r._trim(g))
    for key, glyphs in samples.items():
        for i, g in enumerate(glyphs):
            name = f"{key}.png" if i == 0 else f"{key}_{i}.png"
            Image.fromarray(np.where(g > 0, 255, 0).astype(np.uint8)).save(out / name)
    have = sorted(samples)
    missing = [c for c in [*map(str, range(10)), "slash"] if c not in samples]
    print(f"{len(paths)} frames -> {out}")
    print("have:", have, "missing:", missing)
    return 0 if not missing else 2


if __name__ == "__main__":
    raise SystemExit(main())
