"""
stereo_core.py — calibrated-stereo geometry, matching and measurement
=========================================================================

The shared, importable core used by every part of Assignment 7.  It contains:

  * the stereo geometry (disparity <-> depth, back-projection, world distance);
  * a from-scratch block matcher (sum-of-squared-differences over a window)
    with sub-pixel parabola refinement;
  * object-size measurement from a rectified stereo pair (rectangle width/height,
    circle diameter, polygon edge lengths) — the Assignment 1 method re-done with
    stereo, i.e.  Z is triangulated (not measured by hand), then  L = (dx / f) * Z;
  * room-dimension measurement from a stereo pair (width, height, length).

There is no I/O here: ``synthetic_data.py`` renders the data, ``measure_objects.py``
and ``measure_room.py`` run the demonstrations, and ``tests.py`` asserts the
numbers.  Every function is pure so it can be unit-tested directly.
"""

from __future__ import annotations

import numpy as np
import cv2


# ----------------------------------------------------------------------------
# Stereo geometry
# ----------------------------------------------------------------------------
def disparity_from_depth(Z, f, B):
    """Disparity (px) of a fronto-parallel point at depth Z (same units as B)."""
    return f * B / Z


def depth_from_disparity(d, f, B):
    """Depth Z (same units as B) from disparity d (px):  Z = f * B / d."""
    return f * B / d


def backproject_pts(uv, Z, f, cx, cy):
    """Back-project image points (N x 2, px) at depth Z to 3-D camera coords.

    Uses the pinhole model  X = (u - cx) * Z / f,  Y = (v - cy) * Z / f,  Z = Z.
    The result has the same physical units as Z.
    """
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    X = (uv[:, 0] - cx) * Z / f
    Y = (uv[:, 1] - cy) * Z / f
    return np.column_stack([X, Y, np.full(len(uv), float(Z))])


def world_distance(p, q):
    """Euclidean distance between two 3-D points."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    return float(np.linalg.norm(p - q))


# ----------------------------------------------------------------------------
# Block matching (from-scratch SSD) + sub-pixel refinement
# ----------------------------------------------------------------------------
def _shift_right(img, d):
    """Return ``img`` shifted right by ``d`` px (zero-filled on the left).

    The result C satisfies  C[x] = img[x - d], which aligns a right-image pixel
    at (x - d) with the left-image pixel at x (disparity d = x_L - x_R).
    """
    if d <= 0:
        return img.copy()
    out = np.zeros_like(img)
    out[:, d:] = img[:, : img.shape[1] - d]
    return out


def ssd_cost(left, right, d, win):
    """Windowed sum-of-squared-differences for disparity ``d``.

    cost(x) = sum over the (win x win) window of (left(x) - right(x - d))^2.
    Uses cv2.boxFilter purely as a box-summation primitive (the SSD cost and
    the disparity search are implemented here).
    """
    L = left.astype(np.float32)
    R = right.astype(np.float32)
    diff = L - _shift_right(R, d)
    sq = diff * diff
    return cv2.boxFilter(sq, ddepth=-1, ksize=(win, win), normalize=False)


def block_match(left, right, dmax, win=9):
    """Winner-take-all block matching.

    Returns ``(disparity, cost)`` — the integer disparity (px) that minimises
    the windowed SSD for each pixel, and the corresponding cost.  Ties keep the
    smallest disparity, so texture-less regions collapse to d = 0.
    """
    H, W = left.shape
    best_cost = np.full((H, W), np.inf, dtype=np.float32)
    best_d = np.zeros((H, W), dtype=np.int32)
    for d in range(int(dmax) + 1):
        cost = ssd_cost(left, right, d, win)
        better = cost < best_cost
        best_cost[better] = cost[better]
        best_d[better] = d
    return best_d.astype(np.float32), best_cost


def subpixel_refine_fixed(left, right, d0, win=9):
    """Sub-pixel disparity via a parabola through the cost at d0-1, d0, d0+1.

    ``d0`` is a single integer disparity (the region of interest must share one
    disparity — a fronto-parallel plane).  The parabola minimum is

        delta = 0.5 (c_{-1} - c_{+1}) / (c_{-1} - 2 c_0 + c_{+1})

    clipped to [-0.5, 0.5], so the refined disparity is ``d0 + delta``.
    """
    d0 = int(round(d0))
    c_m = ssd_cost(left, right, max(d0 - 1, 0), win)
    c_0 = ssd_cost(left, right, d0, win)
    c_p = ssd_cost(left, right, d0 + 1, win)
    denom = c_m - 2.0 * c_0 + c_p
    delta = np.zeros_like(denom, dtype=np.float32)
    ok = np.abs(denom) > 1e-6
    delta[ok] = 0.5 * (c_m[ok] - c_p[ok]) / denom[ok]
    delta = np.clip(delta, -0.5, 0.5)
    return d0 + delta


# ----------------------------------------------------------------------------
# Object detection (a textured object on a dark, uniform background)
# ----------------------------------------------------------------------------
def detect_object_mask(left):
    """Segment the object from a uniform background (Otsu threshold).

    Returns the object mask (uint8, 0/255) and the largest contour.  No
    morphology is applied, so the mask follows the object boundary exactly —
    important for the size measurement (morphology would shrink or fatten it).
    """
    _, bw = cv2.threshold(left, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Otsu may put the background in the bright class; force object = bright.
    if int(bw.mean()) > 127:
        bw = cv2.bitwise_not(bw)
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None
    c = max(cnts, key=cv2.contourArea)
    mask = np.zeros_like(bw)
    cv2.drawContours(mask, [c], -1, 255, -1)
    return mask, c


def object_depth(disparity, mask, win=9):
    """Robust object depth disparity: median over the eroded object interior."""
    interior = cv2.erode(mask, np.ones((win, win), np.uint8))
    vals = disparity[interior > 0]
    if vals.size == 0:
        raise ValueError("no interior pixels for object depth")
    return float(np.median(vals))


# ----------------------------------------------------------------------------
# Task 1 — object size from stereo
# ----------------------------------------------------------------------------
def measure_rectangle(left, right, f, B, cx, cy, dmax=64, win=9):
    """Width and height of a fronto-parallel rectangle via stereo depth.

    The extent is taken from the rotated rectangle fitted to the contour
    (continuous, sub-pixel), so  width = width_px * Z / f  exactly.
    """
    mask, c = detect_object_mask(left)
    disp, _ = block_match(left, right, dmax=dmax, win=win)
    d = object_depth(disp, mask, win=win)
    Z = depth_from_disparity(d, f, B)
    box = cv2.boxPoints(cv2.minAreaRect(c))
    width_px = float(box[:, 0].max() - box[:, 0].min())
    height_px = float(box[:, 1].max() - box[:, 1].min())
    return dict(disparity=d, Z=Z,
                width=width_px * Z / f, height=height_px * Z / f,
                width_px=width_px, height_px=height_px)


def measure_circle(left, right, f, B, cx, cy, dmax=64, win=9):
    """Diameter of a circle via stereo depth (minimum enclosing circle)."""
    mask, c = detect_object_mask(left)
    disp, _ = block_match(left, right, dmax=dmax, win=win)
    d = object_depth(disp, mask, win=win)
    Z = depth_from_disparity(d, f, B)
    (_, _), radius = cv2.minEnclosingCircle(c)
    diam_px = 2.0 * float(radius)
    return dict(disparity=d, Z=Z, diameter=diam_px * Z / f, diameter_px=diam_px)


def _point_seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def _line_intersect(l1, l2):
    """Intersection of two lines given as (vx, vy, x0, y0) from cv2.fitLine."""
    vx1, vy1, x01, y01 = l1
    vx2, vy2, x02, y02 = l2
    A = np.array([[vx1, -vx2], [vy1, -vy2]], dtype=np.float64)
    rhs = np.array([x02 - x01, y02 - y01], dtype=np.float64)
    s, _ = np.linalg.solve(A, rhs)
    return np.array([x01 + s * vx1, y01 + s * vy1])


def polygon_corners_subpixel(contour, epsilon_frac=0.01):
    """Sub-pixel polygon corners: fit a line to each edge, intersect neighbours.

    Returns an ordered N x 2 array of corners in pixel coordinates.
    """
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, epsilon_frac * peri, True)
    approx = approx.reshape(-1, 2).astype(np.float64)
    n = len(approx)
    pts = hull.reshape(-1, 2).astype(np.float64)

    # Assign each boundary point to its nearest edge, then fit a line per edge.
    edges_pts = [[] for _ in range(n)]
    for p in pts:
        best, bestd = 0, np.inf
        for i in range(n):
            d = _point_seg_dist(p, approx[i], approx[(i + 1) % n])
            if d < bestd:
                bestd, best = d, i
        edges_pts[best].append(p)

    lines = []
    for i in range(n):
        ep = np.asarray(edges_pts[i], dtype=np.float64)
        if len(ep) < 2:
            ep = np.array([approx[i], approx[(i + 1) % n]])
        lines.append(tuple(float(v) for v in
                           cv2.fitLine(ep, cv2.DIST_L2, 0, 0.01, 0.01).ravel()))
    return np.array([_line_intersect(lines[(i - 1) % n], lines[i]) for i in range(n)])


def measure_polygon(left, right, f, B, cx, cy, dmax=64, win=9, eps_frac=0.01):
    """All edge lengths of a polygonal object via stereo depth.

    Each corner is refined to sub-pixel accuracy by fitting a line to every edge
    and intersecting neighbouring lines; every corner is then back-projected at
    the triangulated depth and the consecutive world distances are reported.
    """
    mask, c = detect_object_mask(left)
    disp, _ = block_match(left, right, dmax=dmax, win=win)
    d = object_depth(disp, mask, win=win)
    Z = depth_from_disparity(d, f, B)

    corners = polygon_corners_subpixel(c, eps_frac)
    pts3 = backproject_pts(corners, Z, f, cx, cy)
    edges = [world_distance(pts3[i], pts3[(i + 1) % len(pts3)]) for i in range(len(pts3))]
    return dict(disparity=d, Z=Z, edges=sorted(edges), corners=corners.tolist())


# ----------------------------------------------------------------------------
# Task 2 — room dimensions from stereo
# ----------------------------------------------------------------------------
def measure_room_frame(left, right, f, B, cx, cy, cz, dmax=64, win=9,
                       subpix_band=0.15, erode_dilate=2):
    """Room width, height and length from a stereo pair of the far wall.

    ``cz`` is the rig's distance from the near (camera-side) wall along the
    optical axis, so room length = triangulated distance to the far wall + cz.

    Only the far wall is *fronto-parallel*; every other surface (floor, ceiling,
    side walls) is seen obliquely, so its texture is a projective warp between
    the two cameras, not a pure shift, and the block matcher only matches it
    approximately.  The far wall is therefore the single flat region whose
    sub-pixel disparity is a constant, and that constant is the *minimum*
    disparity in the scene (the far wall is the farthest surface).

    Detection, step by step:

    1. The far wall dominates the integer-disparity histogram -> its disparity
       ``d_far_int`` is the mode, and the far wall is the largest connected
       component of pixels at that disparity.
    2. The wall's disparity is refined to sub-pixel accuracy (parabola through
       the SSD cost at d_far_int - 1 / d_far_int / d_far_int + 1); the median
       over the component is the wall's true disparity ``d_far``.  This is only
       valid where the true disparity is within +-0.5 px of ``d_far_int`` — i.e.
       on the wall and the thin sliver of slanted surface that rounds to the
       same integer — so pixels whose refinement clipped to +-0.5 px are
       discarded.
    3. The wall's boundary pixels are eroded by window straddling (their 9x9
       window laps onto the slanted surface), so the component is dilated by
       ``erode_dilate`` px to recover them.
    4. The far wall is the dilated region whose sub-pixel disparity stays within
       ``subpix_band`` px of ``d_far`` — a tight band that excludes the slanted
       surfaces (which ramp away) and the clipped sliver.
    """
    disp, cost = block_match(left, right, dmax=dmax, win=win)

    valid = disp[disp > 0]
    if valid.size == 0:
        raise ValueError("no disparity found")
    vals, counts = np.unique(valid.astype(np.int64), return_counts=True)
    d_far_int = int(vals[int(np.argmax(counts))])

    plateau_int = (disp == d_far_int).astype(np.uint8) * 255
    n, labels, stats, _ = cv2.connectedComponentsWithStats(plateau_int, connectivity=8)
    if n <= 1:
        raise ValueError("far wall not found")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    plateau = labels == largest

    disp_sub = subpixel_refine_fixed(left, right, d_far_int, win=win)
    d_far = float(np.median(disp_sub[plateau]))
    Z_far = depth_from_disparity(d_far, f, B)

    # Recover the window-straddle erosion, then keep only pixels whose sub-pixel
    # disparity (a) is a genuine refinement (not clipped to +-0.5 px) and
    # (b) is pinned to the wall's constant value.
    if erode_dilate > 0:
        kernel = np.ones((2 * erode_dilate + 1, 2 * erode_dilate + 1), np.uint8)
        plateau = cv2.dilate(plateau.astype(np.uint8), kernel) > 0
    unclipped = np.abs(disp_sub - d_far_int) < 0.5
    far_wall = plateau & unclipped & (np.abs(disp_sub - d_far) < subpix_band)

    ys, xs = np.where(far_wall)
    if xs.size == 0:
        raise ValueError("far wall extent empty")
    width = float(xs.max() - xs.min() + 1) * Z_far / f
    height = float(ys.max() - ys.min() + 1) * Z_far / f
    length = Z_far + cz

    return dict(disparity=d_far, Z_far=Z_far, width=width, height=height,
                length=length, far_mask=(far_wall * 255).astype(np.uint8))


# ----------------------------------------------------------------------------
# Small visualisation helper (used by the pipeline scripts)
# ----------------------------------------------------------------------------
def colorize(disp, vmax, cmap=cv2.COLORMAP_TURBO):
    """Colourise a disparity/depth map in [0, vmax] for display (BGR uint8)."""
    d = np.clip(disp, 0, vmax) / vmax
    d = (d * 255).astype(np.uint8)
    return cv2.applyColorMap(d, cmap)
