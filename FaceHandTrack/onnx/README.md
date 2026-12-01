# FaceHandTrack · portable version (Python + ONNX Runtime)

The same features and rules as the Mac app, in plain Python + NumPy + ONNX Runtime, so one code
base runs on macOS, Linux and Windows, with a window or headless (browser stream + JSON lines for
other programs, e.g. on a robot). On first launch it measures which backend (CPU, Core ML, CUDA,
DirectML) is fastest for each model and remembers the choice.

Features: faces with stable IDs and saved names (YuNet + SFace), hands with 21 points, Left/Right
and 15 gestures, whose hand is whose (with body pose), who is talking to the camera, help requests
(Signal for Help twice within 6 s, both hands up 2 s) and waving to call the robot. Left out: the
robot's depth rules (no depth camera here; body pose decides whose hand instead). The pose model is
cut down at load to the two outputs used (3× faster), and runs only while hands are in view.

## Run with a window (Mac, Windows, Linux desktop)

Mac: double-click **`Start FaceTrack.command`**, or in Terminal:

```bash
cd FaceHandTrack/onnx
./start.sh                       # first run: sets up .venv (about a minute), asks for camera access
./start.sh --name Vignesh        # then press n while facing the camera to save your face
```

On Windows / Linux: `python -m venv .venv`, `.venv/bin/pip install -r requirements.txt`, then
`.venv/bin/python app/mac_viewer.py` (`.venv\Scripts\python` on Windows).

| Key | Action |
|---|---|
| `q` | quit |
| `a` | acknowledge help alerts |
| `n` | save the face of the person talking (else the largest face) under `--name` |
| `c` | next camera |
| `r` | reset tracks |
| `f` / `h` | faces / hands on or off |
| `m` | face outlines on or off (`--tracker edgetam`) |
| `s` | screenshot |

Options: `--camera realsense|builtin|<number>|<part of a name>`, `--no-mirror`, `--tracker edgetam`
(EdgeTAM outlines instead of the fast tracker), `--no-pose`, `--accel cpu|coreml|cuda|directml`,
`--video clip.mp4`, `--width 1280 --height 720`. Names are saved in
`~/.config/facehandtrack/known_faces.json`.

On macOS the RealSense D455f shows only its depth sensor to apps, so this viewer falls back to the
MacBook camera; the Mac app (`../mac_native`) reads the RealSense colour stream through Intel's SDK.

## Run headless (Linux PC, robot, container)

```bash
./setup_linux.sh                                            # once: .venv-linux
.venv-linux/bin/python app/headless_viewer.py --source realsense            # RealSense on this machine
.venv-linux/bin/python app/headless_viewer.py --source clip.mp4 --save out.mp4 --port 0   # a video file
```

Open **http://<machine>:8090** for the annotated picture; its button acknowledges help alerts.
`--json results.jsonl` writes one line per frame for other programs: faces (id, box, name, facing,
addressing, waving), hands (id, Left/Right, 21 points, gesture, owner), help alerts and the attention
target with its turn angles. `--mirror` only for a camera that faces you like a selfie.

**Live Mac camera into a Linux VM** (OrbStack): on the Mac run `.venv/bin/python app/camera_server.py`;
in the VM, `.venv-linux/bin/python app/headless_viewer.py --source http://host.orb.internal:8080/stream.mjpg --mirror`.

## Checks

```bash
.venv/bin/python tests/test_rules.py        # 21 rule checks: whose hand, pose, talking, help, waving
.venv/bin/python tests/test_gestures.py     # 17/17 labelled hand photos
.venv/bin/python tests/test_handedness.py   # Left/Right right in a mirrored view (23/23)
.venv/bin/python tests/test_engine.py --clip ../../FaceTrack_v1_iOS/conversion/eval/clip_selfie
```

`test_engine.py` pastes a moving hand into a face clip (one hand ID, "Open palm" then "Victory").
`tests/test_faces_vs_v1.py` (needs the `export/` environment) checks the EdgeTAM path against the
iPhone version's reference: identical track IDs on 136 frames, mask IoU 1.000. The hand photos in
`tests/hand_images` are crops from the HaGRID repository (github.com/hukenovs/hagrid, CC BY-SA 4.0
variant), used only as test data.

## Using the engine from code

```python
from facetrack import Engine
engine = Engine("models", tracker="fast")       # "edgetam" for face outlines
result = engine.process(bgr_frame, t_seconds)   # faces, hands, alerts, attention; result.to_dict() for JSON
```

## Files

```
facetrack/          the engine (no camera or window code)
  engine.py           per frame: face path || hand path, then pose, people, help, waves
  fast_faces.py       YuNet tracks + SFace fingerprints + saved names      faces.py   YuNet, EdgeTAM outlines
  hands.py            palm detector, hand landmarks, hand tracks           gestures.py   gesture rules
  pose.py             body pose from a crop around each face               people.py     whose hand, who is talking
  caregiver.py        help requests, waving, turn angle                    overlay.py    drawing
  runtime.py          ONNX Runtime sessions, fastest backend per model     types.py      results (to_dict for JSON)
app/                mac_viewer.py (window), headless_viewer.py (browser + JSON), camera_server.py, realsense.py, mjpeg.py
models/             every ONNX model + LICENSES/ (also used by ../ubuntu_native, ../jetson, ../mac_native/conversion)
export/             how the EdgeTAM and YuNet ONNX files were made from PyTorch (./setup.sh, export_onnx.py, validate_onnx.py)
tests/              checks
```
