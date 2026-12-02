"""
measure_room.py — Task 2: room dimensions from a stereo walk-through
=====================================================================

Reads the rectified stereo video of the room (``room_left.avi`` /
``room_right.avi`` rendered by ``synthetic_data.py``) and, for every frame,
triangulates the distance to the far wall and measures the room's width,
height and length with ``stereo_core.measure_room_frame``.

The room is a 4.0 m x 2.5 m x 6.0 m box and the rig walks straight down its
length, so the only *fronto-parallel* surface — the only one the block matcher
matches as a pure shift — is the far wall.  Its sub-pixel disparity gives the
depth to that wall, its pixel extent gives the width and height, and the rig's
own position along the optical axis is added back to give the full room length.

Outputs (written into ``data/``)
--------------------------------
  room_measurements.json   per-frame width/height/length + summary error stats
  room_trajectory.png      W/H/L vs walk position, against the ground truth
  room_frame.png           a mid-walk stereo pair + far-wall mask + disparity

Run:  python measure_room.py
"""

from __future__ import annotations

import json
import os

import cv2
import numpy as np

import stereo_core as sc
from synthetic_data import (ROOM_B, ROOM_CX, ROOM_CY, ROOM_D, ROOM_DMAX,
                            ROOM_F, ROOM_H, ROOM_W)

DATA = "data"


def read_videos():
    """Yield (cz, left, right) for every frame of the room walk."""
    with open(f"{DATA}/room_meta.json") as fh:
        meta = json.load(fh)
    capL = cv2.VideoCapture(f"{DATA}/room_left.avi")
    capR = cv2.VideoCapture(f"{DATA}/room_right.avi")
    try:
        i = 0
        while True:
            okL, left = capL.read()
            okR, right = capR.read()
            if not (okL and okR):
                break
            left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
            yield meta["cam_z"][i], left, right
            i += 1
    finally:
        capL.release()
        capR.release()


def measure_walk():
    """Measure every frame and collect per-frame + summary results."""
    frames = []
    for cz, left, right in read_videos():
        r = sc.measure_room_frame(left, right, ROOM_F, ROOM_B, ROOM_CX,
                                  ROOM_CY, cz, dmax=ROOM_DMAX)
        frames.append(dict(cz=cz, width=r["width"], height=r["height"],
                           length=r["length"], disparity=r["disparity"],
                           Z_far=r["Z_far"]))

    width = np.array([f["width"] for f in frames])
    height = np.array([f["height"] for f in frames])
    length = np.array([f["length"] for f in frames])

    def err_stats(meas, gt):
        e = np.abs(meas - gt)
        return dict(mean=float(e.mean()), max=float(e.max()))

    summary = dict(
        gt=dict(width=ROOM_W, height=ROOM_H, length=ROOM_D),
        width=err_stats(width, ROOM_W),
        height=err_stats(height, ROOM_H),
        length=err_stats(length, ROOM_D),
    )
    return frames, summary


def trajectory_figure(frames, summary):
    """W/H/L vs walk position, with the ground truth as dashed lines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cz = [f["cz"] for f in frames]
    W = [f["width"] for f in frames]
    H = [f["height"] for f in frames]
    L = [f["length"] for f in frames]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(cz, W, color="#4f8cff", lw=2, label=f"width  (gt {ROOM_W} m)")
    ax.plot(cz, H, color="#37d1a8", lw=2, label=f"height (gt {ROOM_H} m)")
    ax.plot(cz, L, color="#ff6b6b", lw=2, label=f"length (gt {ROOM_D} m)")
    ax.axhline(ROOM_W, color="#4f8cff", ls="--", lw=1, alpha=0.6)
    ax.axhline(ROOM_H, color="#37d1a8", ls="--", lw=1, alpha=0.6)
    ax.axhline(ROOM_D, color="#ff6b6b", ls="--", lw=1, alpha=0.6)
    ax.set_xlabel("rig distance from near wall (m)")
    ax.set_ylabel("measured dimension (m)")
    ax.set_title("Room dimensions over the 60-frame walk (calibrated stereo)")
    ax.legend(loc="center right")
    ax.grid(alpha=0.25)
    ax.set_ylim(0, 6.6)
    fig.tight_layout()
    fig.savefig(f"{DATA}/room_trajectory.png", dpi=110)
    plt.close(fig)


def frame_figure():
    """A mid-walk stereo pair + far-wall mask + colourised disparity."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Re-derive the mid frame (cz = 0.6 m) and its measurement.
    with open(f"{DATA}/room_meta.json") as fh:
        meta = json.load(fh)
    target = min(meta["cam_z"], key=lambda z: abs(z - 0.6))
    for cz, left, right in read_videos():
        if abs(cz - target) < 1e-9:
            r = sc.measure_room_frame(left, right, ROOM_F, ROOM_B, ROOM_CX,
                                      ROOM_CY, cz, dmax=ROOM_DMAX)
            disp, _ = sc.block_match(left, right, dmax=ROOM_DMAX, win=9)
            break

    far_overlay = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
    far_overlay[r["far_mask"] > 0] = (0, 165, 255)          # orange far wall
    disp_viz = sc.colorize(disp, vmax=ROOM_DMAX)

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, img, title in (
        (axes[0], left, "left"),
        (axes[1], right, "right"),
        (axes[2], far_overlay[..., ::-1], "detected far wall"),
        (axes[3], disp_viz[..., ::-1], "disparity (turbo)"),
    ):
        ax.imshow(img, cmap="gray")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(
        f"Room frame (cz={cz:.2f} m):  W={r['width']:.2f} m  H={r['height']:.2f} m  "
        f"L={r['length']:.2f} m   (gt 4.0 x 2.5 x 6.0 m)",
        fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{DATA}/room_frame.png", dpi=110)
    plt.close(fig)


def main():
    os.makedirs(DATA, exist_ok=True)
    print("measuring room dimensions over the walk ...")
    frames, summary = measure_walk()
    trajectory_figure(frames, summary)
    frame_figure()
    print("  wrote data/room_trajectory.png + data/room_frame.png")
    with open(f"{DATA}/room_measurements.json", "w") as fh:
        json.dump(dict(frames=frames, summary=summary), fh, indent=2)
    print("  wrote data/room_measurements.json")
    print("  summary errors (m):")
    for k in ("width", "height", "length"):
        print(f"    {k:6s} mean {summary[k]['mean']:.4f}  max {summary[k]['max']:.4f}")


if __name__ == "__main__":
    main()
