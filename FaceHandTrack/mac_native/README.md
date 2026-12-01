# FaceHandTrack · Mac app (Swift + Core ML)

A native macOS app: faces, hands, gestures and the caregiver rules from the MacBook camera (or an
Intel RealSense colour stream). Every model runs through Core ML on the Neural Engine / GPU; no
Python at run time. New features are built and tested here first, then moved to the robot
(`../jetson`).

## Run

Needs an Apple silicon Mac with macOS 15+ and Xcode 16+.

1. Double-click **`Build and Run.command`**. The first build also compiles the models (about a minute).
2. macOS asks once for camera access: click **Allow**.
3. Next time, just double-click **`FaceHandTrack.app`** in this folder.

Or open `FaceHandTrack.xcodeproj` in Xcode and press Run (⌘R).

**With the RealSense camera:** quit `realsense-viewer`, plug the camera into a USB 3 port and
double-click **`Run with RealSense.command`**. It asks for your Mac password (macOS lets Intel's
SDK open the camera only as administrator; `brew install librealsense` once). Quit the app (⌘Q)
to give the camera back.

## Controls

| Control | Action |
|---|---|
| Camera | pick the camera (a RealSense colour sensor first, when plugged in) |
| Face tracker | **Fast** (YuNet + SFace, default, up to 3 people) or **EdgeTAM** (pixel outlines, up to 4) |
| Mirror | selfie view (Left/Right always name the person's real hand) |
| Masks / Faces / Hands | face outlines (EdgeTAM only); turn the face or hand path off |
| Reset | forget all tracks |
| Name + **Save face** | saves the person talking to the camera (else the largest face) under that name; **Forget names** clears them |
| **Acknowledge** | clears help alerts |

## What you see

- Each person has a colour; their hands and arms use it, with a dashed line from hand to face.
  Hand label: `#2 · Right: Thumbs up (1)` = person, real hand, gesture, fingers up (`?` = no one in view).
- **Yellow frame** + `talking: Thumbs up`: that person is facing the camera and holding a gesture.
- **Red banner** `HELP REQUESTED: Signal for Help from Vignesh (#1)` with a sound, until Acknowledge.
  An **orange** banner after the first Signal for Help: give it once more.
- **Cyan badge** `Robot → #1 Vignesh (waved) · turn left 12°, up 3°`: who the robot attends to and where to turn.
- Top left: FPS, faces, hands, milliseconds per model. The console prints every event
  (`face back #1`, `hand #3 (Right) -> face #1`, `HELP REQUESTED: ...`).

## The rules (no model, `PersonLinker.swift`, `HelpDetector.swift`, `AttentionTracker.swift`)

| Rule | What it does |
|---|---|
| Same person, same ID | a lost face's fingerprint is kept 30 s; a face that matches it (cosine ≥ 0.55, 0.10 above any other) gets its ID back, checked for 3 s since first views are often blurred |
| Whose hand | within 5 face widths, hand ≈ 0.6 × face width, right hand on the person's right, one left + one right each, sticky; moves to another person only after 5 frames agree |
| Body pose | while hands are in view, MediaPipe pose from a crop around each face (2.6 MB, ~1 ms): a hand on the same-side wrist is that person's; a pose whose nose isn't on its face is ignored |
| Talking | facing the camera (nose between the eyes) + the same gesture held 0.5 s; stays 1 s after |
| Signal for Help | palm with the thumb tucked in, then a fist within 1 s, hand still, facing the camera; **twice within 6 s** (once was too easy to trigger: 12 false alarms in 7 minutes) |
| Both hands up | both hands open above the chin for 2 s |
| Wave | open hand, 3 side-to-side swings within 2 s at shoulder height; that person gets the robot's attention and the turn angle (70° field of view) |

Names are saved in `~/Library/Application Support/FaceHandTrack/known_faces.json`.

## Speed (MacBook Pro M5)

30 FPS (the camera's rate). Fast tracker with two people: about 6–7 ms per frame. Per model:
face detector 0.6 ms, palm detector 0.5 ms, hand landmarks 0.3 ms, pose ~1 ms per person;
EdgeTAM 2.6 ms + 7–8 ms per face.

## Checks

`tests/Run Self-Test.command` builds the app and runs its checks without a camera (it uses the
ONNX version's Python environment, `../onnx/.venv`): gestures and Left/Right on 24 labelled hand
photos (24/24 the same as the Python engine), the whole pipeline on a moving-hand clip (same IDs
and gestures on 40/40 frames) and a speed test of every model. Results in `logs/`.
`tests/Run With Log.command` runs the app with the console saved to `logs/run.txt`.

## Files

```
FaceHandTrack/                 the app (Swift)
  Pipeline.swift                 per frame: face path || hand path, then pose, person links, help, waves
  FaceDetector.swift             YuNet          FastFaceTracker.swift   face tracks + re-ID
  FaceEmbedder.swift             SFace          PoseEstimator.swift     body pose from a face crop
  HandTracker.swift              palm + landmarks + hand tracks          Gestures.swift   gesture rules
  PersonLinker.swift             whose hand, who is talking              HelpDetector.swift   help requests
  AttentionTracker.swift         waves, attention, turn angle            EdgeTAM.swift, TrackManager.swift   outlines (from v1)
  ContentView.swift              window and overlay   CameraController.swift, RealSenseColor.swift   cameras
  Models/                        Core ML models
conversion/convert_models.py   how YuNet, SFace, palm, landmark and pose models were converted from ../onnx/models
tests/                         self-test scripts
```
