"""
measure_objects.py — Task 1: object-size estimation from calibrated stereo
===========================================================================

Re-implements the Assignment 1 size method  L = (dx / f) * Z  but with the depth
Z *triangulated from a calibrated stereo pair* instead of measured by hand.  For
a rectified rig, disparity  d = f * B / Z,  so  Z = f * B / d,  and every pixel
extent converts to a world size at that depth.

Three fronto-parallel textured objects (a rectangle, a circle and a pentagon)
are rendered by ``synthetic_data.py`` at known depths; here each one is measured
and the result compared against its exact ground truth:

  * rectangle  -> width & height (rotated-rectangle extent, sub-pixel);
  * circle     -> diameter (minimum enclosing circle);
  * pentagon   -> every edge length (sub-pixel corners, world distance).

Outputs (written into ``data/``)
--------------------------------
  object_measurements.json   per-shape measured values + ground truth
  object_<shape>.png         left/right stereo pair + measured overlay

Run:  python measure_objects.py
"""

from __future__ import annotations

import json
import os

import cv2
import numpy as np

import stereo_core as sc
from synthetic_data import B_MM, CX, CY, F

DATA = "data"

SHAPES = ("rectangle", "circle", "pentagon")


def measure_all():
    """Measure every rendered object and collect the results."""
    with open(f"{DATA}/object_scenes.json") as fh:
        scenes = json.load(fh)

    results = {}
    for name in SHAPES:
        left = cv2.imread(f"{DATA}/object_{name}_left.png", cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(f"{DATA}/object_{name}_right.png", cv2.IMREAD_GRAYSCALE)
        gt = scenes[name]["gt"]
        if name == "rectangle":
            r = sc.measure_rectangle(left, right, F, B_MM, CX, CY)
            keys = ("width", "height")
        elif name == "circle":
            r = sc.measure_circle(left, right, F, B_MM, CX, CY)
            keys = ("diameter",)
        else:
            r = sc.measure_polygon(left, right, F, B_MM, CX, CY)
            keys = ("edges",)
        results[name] = dict(
            Z_gt=scenes[name]["Z"], Z=r["Z"], disparity=round(r["disparity"], 4),
            measured={k: r[k] if k != "edges" else [round(e, 3) for e in r[k]]
                      for k in keys},
            gt=gt,
        )
    return results


def figure_for(name, results):
    """A left/right stereo pair with the measured size annotated on the left."""
    left = cv2.imread(f"{DATA}/object_{name}_left.png", cv2.IMREAD_GRAYSCALE)
    right = cv2.imread(f"{DATA}/object_{name}_right.png", cv2.IMREAD_GRAYSCALE)

    # Measurement overlay (coloured) on the left view.
    disp, _ = sc.block_match(left, right, dmax=64, win=9)
    mask, contour = sc.detect_object_mask(left)
    overlay = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)

    if name == "rectangle":
        box = cv2.boxPoints(cv2.minAreaRect(contour)).astype(int)
        cv2.drawContours(overlay, [box], 0, (0, 255, 0), 2)
        w, h = results["measured"]["width"], results["measured"]["height"]
        label = f"{w:.1f} x {h:.1f} mm"
    elif name == "circle":
        (cx0, cy0), rad = cv2.minEnclosingCircle(contour)
        cv2.circle(overlay, (int(cx0), int(cy0)), int(rad), (0, 255, 0), 2)
        label = f"dia {results['measured']['diameter']:.1f} mm"
    else:
        corners = np.array(sc.polygon_corners_subpixel(contour)).astype(int)
        cv2.polylines(overlay, [corners], True, (0, 255, 0), 2)
        e = results["measured"]["edges"]
        label = " / ".join(f"{x:.1f}" for x in e) + " mm"

    cv2.putText(overlay, f"Z = {results['Z']:.1f} mm  |  {label}",
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    right_bgr = cv2.cvtColor(right, cv2.COLOR_GRAY2BGR)
    panel = np.hstack([overlay, right_bgr])
    cv2.putText(panel, "left (measured)", (10, panel.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    cv2.putText(panel, "right", (left.shape[1] + 10, panel.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    cv2.imwrite(f"{DATA}/object_{name}.png", panel)
    return panel


def main():
    os.makedirs(DATA, exist_ok=True)
    print("measuring objects from calibrated stereo ...")
    results = measure_all()
    for name in SHAPES:
        figure_for(name, results[name])
        print(f"  {name}: wrote data/object_{name}.png")
    with open(f"{DATA}/object_measurements.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print("  wrote data/object_measurements.json")


if __name__ == "__main__":
    main()
