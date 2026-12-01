# FaceHandTrack · Ubuntu app (Python + PyTorch)

The desktop version for an Ubuntu PC or laptop (for example the Ubuntu side of a dual-boot
laptop). Same features and rules as the Mac app: faces with stable IDs and saved names, hands
with 15 gestures, whose hand is whose (with body pose), who is talking to the camera, help
requests and waving. Models run in PyTorch, on the NVIDIA GPU (CUDA) when there is one,
otherwise on the CPU.

What is left out here, and why: the robot's depth rules (a laptop has no depth camera, so body
pose decides whose hand instead).

## Setup (once)

Needs Ubuntu 22.04 or 24.04 and the whole `FaceHandTrack` folder (this version reads the two
bigger models, SFace and pose, from `../onnx/models`).

```bash
git clone https://github.com/kinetrix/Track.git
cd Track/FaceHandTrack/ubuntu_native
./setup.sh
```

It asks for your password once, then installs a private Python environment (`.venv`), PyTorch
(the CUDA build if an NVIDIA driver works, else the CPU build; `--cpu` forces CPU), OpenCV, Intel's
RealSense SDK and the RealSense camera rules (`--no-udev` skips them; replug the camera after).
The last lines say whether the GPU is used and which cameras are seen.

NVIDIA GPU but "CUDA available: False": `sudo ubuntu-drivers install`, reboot, run `./setup.sh`
again (with Secure Boot on, accept the key enrolment during the driver install).

## Run

```bash
./run.sh                    # RealSense colour stream if plugged in, else the laptop webcam
./run.sh --name Vignesh     # then press n while facing the camera to save your face as "Vignesh"
```

| Key | Action |
|---|---|
| `q` | quit |
| `a` | acknowledge help alerts |
| `n` | save the face of the person talking (else the largest face) under `--name` |
| `r` | reset all tracks |
| `f` / `h` | faces / hands on or off |
| `m` | face outlines on or off (`--tracker edgetam`) |
| `s` | screenshot |

What you see: each person has a colour, their hands carry `#1 . Right: Thumbs up (1)` and a dashed
line to their face (`?` = no one in view); the person talking gets a yellow frame; a help request
shows a red banner until `a`; the cyan badge at the bottom says who the robot would turn to and
how far. The terminal prints every event (`face back #1`, `hand #2 (Left) -> face #1`, `HELP REQUESTED`).

Options:

```bash
./run.sh --list-cameras            # cameras this machine sees
./run.sh --camera realsense:1      # second RealSense (or realsense:<serial>), or --camera 0 for /dev/video0
./run.sh --no-mirror               # camera facing away from you (e.g. on a robot)
./run.sh --tracker edgetam         # EdgeTAM face outlines instead of the fast tracker
./run.sh --no-pose                 # skip the body pose model
./run.sh --accel cpu               # force CPU
./run.sh --video clip.mp4          # a video file or a folder of .jpg frames
```

Names are saved in `~/.config/facehandtrack/known_faces.json` (same file as the ONNX version).

## Checks

```bash
.venv/bin/python tests/test_rules.py        # 21 rule checks: whose hand, pose, talking, help, waving
.venv/bin/python tests/test_gestures.py     # 17/17 labelled hand photos
.venv/bin/python tests/test_handedness.py   # Left/Right right in a mirrored view (23/23)
.venv/bin/python tests/test_engine.py --clip ../../FaceTrack_v1_iOS/conversion/eval/clip_selfie
```

`test_engine.py` pastes a moving hand into a face clip and checks it keeps one ID and the right
gestures. The hand photos in `tests/hand_images` are crops from the HaGRID repository
(github.com/hukenovs/hagrid, CC BY-SA 4.0 variant), used only as test data.

## Files

```
facehand/            the engine (no camera or window code); people, caregiver, pose, fast_faces,
  engine.py            gestures and overlay are the same files as in ../onnx/facetrack
  fast_faces.py        YuNet tracks + SFace fingerprints + saved names
  hands.py             palm detector, hand landmarks, hand tracks      gestures.py   gesture rules
  pose.py              body pose from a crop around each face          people.py     whose hand, who is talking
  caregiver.py         help requests, waving, turn angle               overlay.py    drawing
  faces.py, edgetam_modules.py   YuNet + EdgeTAM outlines (Meta's code, downloaded by setup.sh)
  weights.py, backend.py         the published ONNX weights as PyTorch modules; CUDA / CPU choice
app/viewer.py        camera + window          app/realsense.py   RealSense colour stream (SDK or V4L2)
models/              YuNet + MediaPipe hand models, LICENSES/
tests/               checks
```
