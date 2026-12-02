# CSc 8830 · Assignment 7 — Calibrated-Stereo Object & Room Measurement

Synthetic-data implementation of the two parts of the assignment:

1. **Object-size estimation** re-done with a *calibrated stereo* rig — the
   Assignment 1 method `L = (dx / f) · Z`, but with the depth `Z` *triangulated*
   (`Z = f·B/d`) instead of measured by hand. A rectangle (width & height), a
   circle (diameter) and a pentagon (all edge lengths) are measured and validated
   against exact ground truth.
2. **Room dimensions** from a stereo walk-through — a ray-marched rectangular
   room filmed by a stereo rig that walks forward; each frame's far wall is
   triangulated and its width / height / length recovered, again against exact
   ground truth.

Everything is generated synthetically so that every "measured" quantity has an
exact, known ground truth — no hand-labelling, no calibration error.

## Files

| File | Purpose |
|------|---------|
| `stereo_core.py` | The shared library: stereo geometry, from-scratch block matcher (SSD + sub-pixel parabola), object-size measurement, room measurement. |
| `synthetic_data.py` | Renders the three object stereo pairs + the room walk video with analytic ground truth. |
| `measure_objects.py` | Task 1 — measures the three objects, writes figures + `object_measurements.json`. |
| `measure_room.py` | Task 2 — measures the room on every frame, writes figures + `room_measurements.json`. |
| `generate_results.py` | Assembles `static/` (figures, room preview GIF, `results.json`) for the web demo. |
| `app.py` | Flask dashboard that serves the precomputed results (no compute in the pod). |
| `tests.py` | The test cases — run `python tests.py`. |
| `DERIVATIONS.md` | All hand-derived math (pinhole back-projection, disparity→depth, sub-pixel refinement, room ray-marching) — convert to PDF with pandoc. |

## Setup

```bash
pip install -r requirements-dev.txt
```

Requires Python ≥ 3.9 with `numpy`, `opencv-python`, `matplotlib`, `pillow`
(tested on Python 3.11 / OpenCV 5.0).  `requirements.txt` is the *web app's*
dependency set (Flask only); the pipeline itself uses `requirements-dev.txt`.

## Run

Run the three scripts in order:

```bash
python synthetic_data.py     # renders data/ (object pairs + room video)
python measure_objects.py    # Task 1: measures objects, writes figures + JSON
python measure_room.py       # Task 2: measures the room walk, writes figures + JSON
```

Then run the tests:

```bash
python tests.py              # all tests pass before stopping
```

### What each produces (in `data/`)

- `object_<rectangle|circle|pentagon>_{left,right}.png` — rectified stereo pairs.
- `object_scenes.json` — per-shape ground truth (size, depth).
- `room_left.avi` / `room_right.avi` — the room walk-through (60 frames @ 10 fps).
- `room_meta.json` — room parameters + per-frame camera offset.
- `object_measurements.json`, `room_measurements.json` — measured values.
- `object_<shape>.png`, `room_trajectory.png`, `room_frame.png` — figures.

## Results

### Task 1 — object size (units: mm)

| shape | depth Z | measured | ground truth | max error |
|-------|---------|----------|--------------|-----------|
| rectangle | 1000 | 200.0 × 120.0 | 200 × 120 | < 0.1 mm |
| circle | 1200 | diameter 180.0 | 180 | < 0.1 mm |
| pentagon | 800 | edges 60.2 / 60.3 / 100.0 / 100.1 / 160.0 | 60 / 60 / 100 / 100 / 160 | < 0.4 mm |

Every depth is recovered exactly (`Z = f·B/d` with the exact disparity), so the
size is exact to sub-pixel / sub-millimetre accuracy.

### Task 2 — room dimensions (units: metres)

The room is 4.0 × 2.5 × 6.0 m and the rig walks 1.2 m down its length over 60
frames. Across the whole walk:

| dimension | mean \|err\| | max \|err\| |
|-----------|--------------|-------------|
| width | ≈ 0.01 m | ≈ 0.05 m |
| height | ≈ 0.01 m | ≈ 0.04 m |
| length | ≈ 0.001 m | ≈ 0.002 m |

The **length** is essentially exact because it is a single depth triangulation
plus the rig's own position. **Width** and **height** come from the far wall's
pixel extent, which is limited to ~±1 px by the block-matching window
(`win//2` straddling at the wall edge) — hence the few-centimetre residual. The
method and this uncertainty are derived in `DERIVATIONS.md`.

## Making the report

```bash
pandoc DERIVATIONS.md -o DERIVATIONS.pdf
```

The PDF report should include the DERIVATIONS material, the result figures
(`object_*.png`, `room_trajectory.png`, `room_frame.png`), and a link to this
GitHub repo. Record a screen capture of `measure_objects.py` +
`measure_room.py` running (or play `room_left.avi`) for the video submission.

## Web demo (Docker)

A static Flask dashboard serves the precomputed results (the same figures and
metrics documented above) — the heavy pipeline runs offline, never in the pod.

```bash
python generate_results.py                 # assemble static/ from data/
docker build -t gsu-cv-module7-stereo .    # or: docker compose up
docker run -p 8000:8000 gsu-cv-module7-stereo
# open http://localhost:8000
```

Files: `app.py` (Flask, serves `static/results.json`), `templates/index.html`,
`static/app.js` / `static/style.css`, `Dockerfile`, `docker-compose.yml`,
`module7.yaml` (Kubernetes + Istio, host `module7.ucosibe.xyz`).

## References

See the References section of `DERIVATIONS.md` (Scharstein & Szeliski 2002;
Szeliski 2010; Hartley & Zisserman 2004; OpenCV docs).
