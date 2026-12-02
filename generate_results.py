"""
generate_results.py — assemble the Module 7 web-demo assets from data/.
========================================================================

The pipeline scripts write their outputs into ``data/``:

    synthetic_data.py -> object stereo pairs + room video + ground truth
    measure_objects.py -> object_measurements.json + object_<shape>.png
    measure_room.py     -> room_measurements.json + room figures

This script collects those outputs into ``static/`` (figures, a small looping
GIF preview of the room walk) and builds ``static/results.json`` so the Flask
app can serve everything with no heavy compute in the pod.

Run from the module directory:

    python generate_results.py              # assemble from an existing data/
    python generate_results.py --regenerate # re-run the whole pipeline first

The pipeline needs numpy / opencv-python (requirements-dev.txt); the deployed
app itself only needs Flask (requirements.txt).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
STATIC = BASE / "static"

GIF_N_FRAMES = 24
GIF_WIDTH = 360
GIF_DURATION = 80

FIGURES = ("object_rectangle.png", "object_circle.png", "object_pentagon.png",
           "room_trajectory.png", "room_frame.png")


def run_pipeline() -> None:
    for script in ("synthetic_data.py", "measure_objects.py", "measure_room.py"):
        print(f"running {script} ...")
        subprocess.run([sys.executable, str(BASE / script)], check=True)


def copy_assets() -> None:
    STATIC.mkdir(exist_ok=True)
    for name in FIGURES:
        src = DATA / name
        if src.exists():
            shutil.copy2(src, STATIC / name)
        else:
            print(f"warning: {name} missing from data/; run the pipeline first")


def make_room_gif() -> None:
    """A small looping preview of the room walk (left view)."""
    cap = cv2.VideoCapture(str(DATA / "room_left.avi"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:
        cap.release()
        return
    idxs = np.linspace(0, n - 1, GIF_N_FRAMES).astype(int)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        scale = GIF_WIDTH / w
        frame = cv2.resize(frame, (GIF_WIDTH, int(round(h * scale))))
        frames.append(Image.fromarray(frame))
    cap.release()
    if frames:
        out = STATIC / "room_preview.gif"
        frames[0].save(out, save_all=True, append_images=frames[1:],
                       duration=GIF_DURATION, loop=0, optimize=True)
        print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


def build_results() -> dict:
    with open(DATA / "object_measurements.json") as fh:
        objects = json.load(fh)
    with open(DATA / "room_measurements.json") as fh:
        room = json.load(fh)

    return dict(
        rig=dict(f=600.0, cx=320.0, cy=240.0, B_mm=60.0, B_m=0.4),
        objects=objects,
        room=room["summary"],
        room_frames=room["frames"],
        figures=dict(
            rectangle="/static/object_rectangle.png",
            circle="/static/object_circle.png",
            pentagon="/static/object_pentagon.png",
            trajectory="/static/room_trajectory.png",
            frame="/static/room_frame.png",
            preview="/static/room_preview.gif",
        ),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regenerate", action="store_true",
                    help="re-run the full pipeline before assembling")
    args = ap.parse_args()

    if args.regenerate:
        run_pipeline()

    copy_assets()
    make_room_gif()

    results = build_results()
    with open(STATIC / "results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"wrote {STATIC / 'results.json'}")


if __name__ == "__main__":
    main()
