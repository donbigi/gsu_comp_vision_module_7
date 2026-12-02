"""
synthetic_data.py — generate exact, ground-truthed data for Assignment 7
=========================================================================

Two synthetic scenes, both rendered with a *known* calibrated stereo rig so
every "measured" quantity has an exact ground truth:

  Task 1 objects  — a rectangle, a circle and a polygon, each a fronto-parallel
                    textured shape at a known depth, rendered as a rectified
                    stereo pair (left/right shifted by the analytic disparity
                    d = f*B/Z).

  Task 2 room     — a rectangular room (width, height, length) whose interior is
                    ray-marched from a calibrated stereo rig as it walks forward,
                    written out as a left/right video.

Outputs (written into ``data/``)
--------------------------------
  object_<shape>_left.png / _right.png   rectified stereo pairs
  object_scenes.json                      per-shape ground truth (size, depth)
  room_left.avi / room_right.avi          the room walk-through (MJPG, grayscale)
  room_meta.json                          room params + per-frame camera offset

Run:  python synthetic_data.py
"""

from __future__ import annotations

import json
import os

import numpy as np
import cv2

import stereo_core as sc

OUT_DIR = "data"

# ------------------------- Task 1 — object scenes (units: mm) ----------------
W, H = 640, 480
F, CX, CY = 600.0, 320.0, 240.0          # pinhole intrinsics (px)
B_MM = 60.0                              # stereo baseline (mm)
DMAX = 64                                # max search disparity (px)
BG = 20                                  # dark uniform background
TEX_LO, TEX_HI = 80, 220                 # object texture gray range

# Each object is a fronto-parallel shape at depth Z (mm); its pixel projection
# follows  u = cx + f*X/Z,  v = cy + f*Y/Z  (Y grows downward in the image).
OBJECTS = {
    "rectangle": dict(
        Z=1000.0,
        gt={"width": 200.0, "height": 120.0},          # mm
        verts_world=[(-100.0, -60.0), (100.0, -60.0), (100.0, 60.0), (-100.0, 60.0)],
        seed=11,
    ),
    "circle": dict(
        Z=1200.0,
        gt={"diameter": 180.0},                        # mm
        radius_world=90.0,
        seed=22,
    ),
    "pentagon": dict(
        Z=800.0,
        gt={"edges": [160.0, 60.0, 100.0, 100.0, 60.0]},  # mm, ordered
        verts_world=[(-80.0, -60.0), (80.0, -60.0), (80.0, 0.0), (0.0, 60.0), (-80.0, 0.0)],
        seed=33,
    ),
}

# ------------------------- Task 2 — room (units: metres) ----------------------
ROOM_W, ROOM_H, ROOM_D = 4.0, 2.5, 6.0       # width, height, length (m)
ROOM_F, ROOM_CX, ROOM_CY = 600.0, 320.0, 240.0
ROOM_B = 0.4                                # stereo baseline (m) -> f*B = 240 px*m
ROOM_DMAX = 64
ROOM_CELL = 0.08                            # texture cell size (m)
ROOM_FRAMES = 60
ROOM_STEP = 0.02                            # camera walk per frame (m)


# ----------------------------------------------------------------------------
# Object rendering
# ----------------------------------------------------------------------------
def project_xy(XY, Z, f=F, cx=CX, cy=CY):
    """World (X, Y) plane points at depth Z -> pixel (u, v)."""
    XY = np.asarray(XY, dtype=np.float64).reshape(-1, 2)
    u = cx + f * XY[:, 0] / Z
    v = cy + f * XY[:, 1] / Z
    return np.column_stack([u, v])


def object_mask(shape, Z, f=F, cx=CX, cy=CY):
    """Build the H x W boolean silhouette of an object at depth Z."""
    mask = np.zeros((H, W), dtype=np.uint8)
    if "verts_world" in shape:
        pts = project_xy(shape["verts_world"], Z, f, cx, cy)
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255)
    else:  # circle
        r_px = int(round(f * shape["radius_world"] / Z))
        cv2.circle(mask, (int(cx), int(cy)), r_px, 255, -1)
    return mask


def render_object_stereo(silhouette, disparity, seed, bg=BG,
                         tex_lo=TEX_LO, tex_hi=TEX_HI, dmax=DMAX):
    """Render a rectified stereo pair of a textured fronto-parallel object.

    A wide canvas holds the textured object at its left-frame position; the left
    image is the [0, W) crop and the right image the [d, d + W) crop, so the
    object appears shifted left by ``disparity`` in the right view (exact).
    """
    Wp = W + dmax
    rng = np.random.default_rng(seed)
    tex = rng.integers(tex_lo, tex_hi + 1, size=(H, Wp), dtype=np.uint8)
    canvas = np.full((H, Wp), bg, dtype=np.uint8)
    padded = np.zeros((H, Wp), dtype=bool)
    padded[:, :W] = silhouette.astype(bool)
    canvas[padded] = tex[padded]
    left = canvas[:, :W].copy()
    right = canvas[:, disparity:disparity + W].copy()
    return left, right


def generate_objects():
    """Render the three object stereo pairs and write their ground truth."""
    scenes = {}
    for name, shape in OBJECTS.items():
        Z = shape["Z"]
        disparity = int(round(sc.disparity_from_depth(Z, F, B_MM)))
        sil = object_mask(shape, Z)
        left, right = render_object_stereo(sil, disparity, shape["seed"])
        cv2.imwrite(f"{OUT_DIR}/object_{name}_left.png", left)
        cv2.imwrite(f"{OUT_DIR}/object_{name}_right.png", right)
        scenes[name] = dict(
            Z=Z, disparity=disparity, gt=shape["gt"],
            left=f"{OUT_DIR}/object_{name}_left.png",
            right=f"{OUT_DIR}/object_{name}_right.png",
        )
    with open(f"{OUT_DIR}/object_scenes.json", "w") as fh:
        json.dump(scenes, fh, indent=2)
    return scenes


# ----------------------------------------------------------------------------
# Room rendering (ray-marching the box interior)
# ----------------------------------------------------------------------------
def render_room(cam, Wm=ROOM_W, Hm=ROOM_H, Dm=ROOM_D, f=ROOM_F, cx=ROOM_CX,
                cy=ROOM_CY, Wp=W, Hp=H, cell=ROOM_CELL):
    """Ray-march a rectangular room interior for a camera at ``cam``.

    ``cam`` is the camera centre in room coords (x right, y down, z forward).
    Returns the grayscale image and the depth along the optical axis (metres).
    """
    cxw, cyw, czw = cam
    u = np.arange(Wp, dtype=np.float64)
    v = np.arange(Hp, dtype=np.float64)
    U, V = np.meshgrid(u, v)
    dx = (U - cx) / f
    dy = (V - cy) / f

    INF = np.inf
    t = np.full_like(dx, INF)
    t = np.minimum(t, Dm - czw)                                            # far wall z = D
    t = np.minimum(t, np.where(dy > 0, (Hm - cyw) / np.where(dy > 0, dy, 1.0), INF))   # floor y = H
    t = np.minimum(t, np.where(dy < 0, (0.0 - cyw) / np.where(dy < 0, dy, 1.0), INF))  # ceiling y = 0
    t = np.minimum(t, np.where(dx < 0, (0.0 - cxw) / np.where(dx < 0, dx, 1.0), INF))  # left wall x = 0
    t = np.minimum(t, np.where(dx > 0, (Wm - cxw) / np.where(dx > 0, dx, 1.0), INF))   # right wall x = W

    Px = cxw + t * dx
    Py = cyw + t * dy
    Pz = czw + t

    # Continuous, aperiodic, high-frequency texture (a product of sinusoids).
    # Unlike a cell-quantised texture, it has no hard boundaries, so a world
    # point never flips value between the left and right camera — the two views
    # are an exact shift of one another and block matching is unambiguous.
    s = 2.0 * np.pi / cell
    a = np.sin(s * (0.81 * Px + 0.43 * Py + 0.27 * Pz)) \
        * np.sin(s * (0.37 * Px - 0.71 * Py + 0.55 * Pz))
    b = np.sin(s * (0.65 * Px - 0.29 * Py - 0.49 * Pz)) \
        * np.sin(s * (0.23 * Px + 0.83 * Py - 0.19 * Pz))
    img = np.clip(127.0 + 70.0 * a + 50.0 * b, 0, 255).astype(np.uint8)
    return img, t


def render_room_stereo(cz, **kw):
    """Render left/right room views and the analytic depth map (metres)."""
    left_cam = (ROOM_W / 2.0, ROOM_H / 2.0, cz)
    right_cam = (ROOM_W / 2.0 + ROOM_B, ROOM_H / 2.0, cz)
    left, depth = render_room(left_cam, **kw)
    right, _ = render_room(right_cam, **kw)
    return left, right, depth


def generate_room():
    """Write the room walk-through as a left/right video + metadata.

    The video is written with the FFV1 lossless codec: the room texture is
    high-frequency, and any lossy compression (e.g. MJPG) smears it enough to
    break the exact-shift property the block matcher relies on for the far wall.
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    vwL = cv2.VideoWriter(f"{OUT_DIR}/room_left.avi",
                          cv2.VideoWriter_fourcc(*"FFV1"), 10, (W, H), isColor=False)
    vwR = cv2.VideoWriter(f"{OUT_DIR}/room_right.avi",
                          cv2.VideoWriter_fourcc(*"FFV1"), 10, (W, H), isColor=False)
    if not (vwL.isOpened() and vwR.isOpened()):
        raise RuntimeError(
            "FFV1 lossless video codec unavailable — room video cannot be written")
    cams = []
    for t in range(ROOM_FRAMES):
        cz = ROOM_STEP * t
        left, right, _ = render_room_stereo(cz)
        vwL.write(left)
        vwR.write(right)
        cams.append(cz)
    vwL.release()
    vwR.release()
    meta = dict(width=ROOM_W, height=ROOM_H, length=ROOM_D, f=ROOM_F,
                cx=ROOM_CX, cy=ROOM_CY, B=ROOM_B, frames=ROOM_FRAMES,
                step=ROOM_STEP, cam_z=cams)
    with open(f"{OUT_DIR}/room_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    return meta


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("generating object stereo pairs ...")
    generate_objects()
    print("  wrote data/object_<rectangle|circle|pentagon>_{left,right}.png")
    print("generating room walk-through video ...")
    generate_room()
    print("  wrote data/room_{left,right}.avi + data/room_meta.json")
    print("done.")


if __name__ == "__main__":
    main()
