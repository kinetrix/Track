# FaceHandTrack

Face tracking, hand gesture tracking and caregiver rules for a robot assistant, built only on
open-source models with published weights. Everything runs on the device; nothing goes to a server.

It started as an iPhone face tracker, became a face + hand tracker on the Mac, Ubuntu and any
computer, and now runs on a **Unitree G1 humanoid robot** (Jetson Orin NX, offline) as a caregiver
assistant: it knows **whose hand is whose**, **who is talking to it**, when someone **asks for help**,
and who **waved to call it**.

## The tools

| Folder | What it is | Runs on | Start here |
|---|---|---|---|
| [`FaceHandTrack/mac_native`](FaceHandTrack/mac_native) | Mac app (Swift + Core ML), the version every feature is built and tested on first | Apple silicon Mac, macOS 15+ | double-click `Build and Run.command` |
| [`FaceHandTrack/jetson`](FaceHandTrack/jetson) | Robot app (C++ + TensorRT), uses the head camera's depth | Unitree G1 (Jetson Orin NX, JetPack 5.1.1) | `./build.sh` then `./facehandtrack` |
| [`FaceHandTrack/ubuntu_native`](FaceHandTrack/ubuntu_native) | Desktop app (Python + PyTorch, NVIDIA GPU or CPU) | Ubuntu 22.04 / 24.04 PC or laptop | `./setup.sh` then `./run.sh` |
| [`FaceHandTrack/onnx`](FaceHandTrack/onnx) | Portable version (Python + ONNX Runtime); window, or headless with a browser stream and JSON output | macOS, Linux, Windows, robots | `./start.sh` |
| [`FaceTrack_v1_iOS`](FaceTrack_v1_iOS) | First version: iPhone face tracker (YuNet + EdgeTAM masks) | iPhone 17, iOS 18+ | open the Xcode project |
| [`RealSense`](RealSense) | Two small checks for an Intel RealSense camera | Mac | `./setup.sh` |

Each folder has one `README.md` with its setup, controls and checks.

## What it does

| Feature | How | Mac | Robot | Ubuntu / ONNX |
|---|---|:-:|:-:|:-:|
| Find and follow faces, stable IDs | YuNet every frame + motion tracking; SFace fingerprints give a returning person their old ID | ✓ | ✓ | ✓ |
| Saved names | a saved fingerprint shows as `#1 Vignesh` | ✓ | ✓ | ✓ |
| Face outlines (optional) | EdgeTAM pixel masks | ✓ | ✓ | ✓ |
| Hands: 21 points, Left/Right, 15 gestures | MediaPipe palm + hand landmarks, gesture rules | ✓ | ✓ | ✓ |
| Whose hand is whose | reach, size, side, body pose (Mac, Ubuntu, ONNX) or **depth** (robot) | ✓ | ✓ | ✓ |
| Who is talking to the robot | facing the camera + a gesture held 0.5 s | ✓ | ✓ | ✓ |
| Help requests | Signal for Help given twice within 6 s, or both hands up 2 s | ✓ | ✓ | ✓ |
| Waving to call the robot, where to turn | 3 side-to-side swings; turn angle from the camera's field of view | ✓ | ✓ | ✓ |

Gestures: Open palm, Fist, Thumbs up, Thumbs down, Pointing up / down / left / right, Victory,
Three, Rock, I love you, Call me, OK, Pinch.

## Models (all open)

| Model | Job | Licence |
|---|---|---|
| YuNet (OpenCV Zoo) | find faces + 5 face points | MIT |
| SFace (OpenCV Zoo) | face fingerprints (returning faces, names) | Apache-2.0 |
| MediaPipe palm detector (Google, via OpenCV Zoo) | find hands | Apache-2.0 |
| MediaPipe hand landmarks (Google, via OpenCV Zoo) | 21 points per hand + Left/Right | Apache-2.0 |
| MediaPipe pose landmarker (Google, via OpenCV Zoo) | body pose, for whose hand (not on the robot, which uses depth) | Apache-2.0 |
| EdgeTAM (Meta) | face outlines (optional) | Apache-2.0 |

Licence texts: [`FaceHandTrack/onnx/models/LICENSES`](FaceHandTrack/onnx/models/LICENSES).

## Results

| Milestone | Result |
|---|---|
| iPhone face tracker (Oct 9) | 10 → 30 FPS, 76 → 23 ms per frame (iPhone 17) |
| Mac app, faces + hands + all rules | 30 FPS (the camera's rate), about 7 ms per frame with two people |
| Robot (TensorRT fp16) | 3 faces + their hands at 30 FPS from the head camera |
| False help alarms | 12 in 7 minutes → none in the robot tests (the signal must be given twice) |
| Whose hand, robot with depth | 83% of a second person's hand links right (was: often given to the nearer person); owner flips 3× fewer after the Nov 20 changes |

## How one frame is processed

```
camera frame ─┬─ faces: YuNet → face tracks → SFace fingerprints (new / returning faces, names)
              └─ hands: palm detector (new hands only) → 21 points → gesture rules
                     ↓
              body pose (Mac / Ubuntu / ONNX) or depth (robot) → whose hand is whose
                     ↓
              who is talking · help requests · waving and where to turn
```

Faces and hands run in parallel; a frame that arrives while the last one is still being
processed is skipped, so the picture never lags.
