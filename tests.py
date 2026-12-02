"""
tests.py — test cases for Assignment 7 (calibrated-stereo measurement)
======================================================================

Every measurement in this module has an exact, known ground truth (the data is
synthetic), so the tests assert the *numbers*:

  * the stereo geometry is internally consistent (disparity <-> depth, back-
    projection, world distance);
  * Task 1 recovers each object's size to sub-millimetre accuracy;
  * Task 2 recovers the room's width / height / length across a 60-frame walk.

Run with:

    python tests.py        # plain asserts, prints a summary

(or  python -m pytest tests.py  — the functions are pytest-compatible too).
"""

from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

import stereo_core as sc
import synthetic_data as sd

F, B_MM, CX, CY = 600.0, 60.0, 320.0, 240.0


# ----------------------------------------------------------------------------
# Geometry round-trips
# ----------------------------------------------------------------------------
def test_disparity_depth_roundtrip():
    for Z in (500.0, 1000.0, 1200.0, 6000.0):
        d = sc.disparity_from_depth(Z, F, B_MM)
        assert abs(sc.depth_from_disparity(d, F, B_MM) - Z) < 1e-9


def test_backproject_and_world_distance():
    # A point 200 mm to the right at 1000 mm depth: X = 200 * 1000/600 = 333.33.
    uv = np.array([[CX + 120.0, CY]])   # 120 px right of principal point
    p = sc.backproject_pts(uv, 1000.0, F, CX, CY)[0]
    assert abs(p[0] - 200.0) < 1e-6 and abs(p[2] - 1000.0) < 1e-6
    # Two points 100 mm apart in the world plane, 60 px apart in the image.
    q = sc.backproject_pts(uv + [60.0, 0.0], 1000.0, F, CX, CY)[0]
    assert abs(sc.world_distance(p, q) - 100.0) < 1e-6


def test_shift_and_cost():
    # A fronto-parallel plane at disparity d has right[x] = left[x + d]; the SSD
    # cost at that disparity is exactly zero in the interior (away from the
    # zero-padded borders).
    rng = np.random.default_rng(0)
    left = rng.integers(0, 255, (60, 80), dtype=np.uint8)
    d = 5
    right = np.zeros_like(left)
    right[:, : left.shape[1] - d] = left[:, d:]
    cost = sc.ssd_cost(left, right, d, win=9)
    assert cost[20:40, 20:60].max() == 0.0


# ----------------------------------------------------------------------------
# Task 1 — object size from stereo
# ----------------------------------------------------------------------------
def _load(name):
    left = cv2.imread(f"data/object_{name}_left.png", cv2.IMREAD_GRAYSCALE)
    right = cv2.imread(f"data/object_{name}_right.png", cv2.IMREAD_GRAYSCALE)
    return left, right


def test_rectangle_size():
    left, right = _load("rectangle")
    r = sc.measure_rectangle(left, right, F, B_MM, CX, CY)
    assert abs(r["Z"] - 1000.0) < 0.5
    assert abs(r["width"] - 200.0) < 0.5
    assert abs(r["height"] - 120.0) < 0.5


def test_circle_diameter():
    left, right = _load("circle")
    r = sc.measure_circle(left, right, F, B_MM, CX, CY)
    assert abs(r["Z"] - 1200.0) < 0.5
    assert abs(r["diameter"] - 180.0) < 0.5


def test_polygon_edges():
    left, right = _load("pentagon")
    r = sc.measure_polygon(left, right, F, B_MM, CX, CY)
    assert abs(r["Z"] - 800.0) < 0.5
    assert len(r["edges"]) == 5
    for e, gt in zip(sorted(r["edges"]), sorted([160.0, 60.0, 100.0, 100.0, 60.0])):
        assert abs(e - gt) < 0.5


# ----------------------------------------------------------------------------
# Task 2 — room dimensions
# ----------------------------------------------------------------------------
def test_room_dimensions():
    errs = []
    for cz, left, right in _room_walk():
        r = sc.measure_room_frame(left, right, sd.ROOM_F, sd.ROOM_B, sd.ROOM_CX,
                                  sd.ROOM_CY, cz, dmax=sd.ROOM_DMAX)
        errs.append((abs(r["width"] - sd.ROOM_W),
                     abs(r["height"] - sd.ROOM_H),
                     abs(r["length"] - sd.ROOM_D)))
    e = np.array(errs)
    # Length is exact; width/height stay within a few cm across the whole walk.
    assert e[:, 2].max() < 0.01      # length within 1 cm
    assert e[:, 0].max() < 0.08      # width  within 8 cm
    assert e[:, 1].max() < 0.06      # height within 6 cm
    assert e[:, 0].mean() < 0.02     # and, on average, ~1 cm


def _room_walk():
    with open("data/room_meta.json") as fh:
        meta = json.load(fh)
    capL = cv2.VideoCapture("data/room_left.avi")
    capR = cv2.VideoCapture("data/room_right.avi")
    try:
        i = 0
        while True:
            okL, left = capL.read()
            okR, right = capR.read()
            if not (okL and okR):
                break
            yield meta["cam_z"][i], \
                cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), \
                cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
            i += 1
    finally:
        capL.release()
        capR.release()


# ----------------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------------
def main():
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as ex:
            failed += 1
            print(f"  FAIL  {name}: {ex}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
