# FaceTrack v1 · iPhone face tracker (Swift + Core ML)

The first version of the project (Sep–Oct 2026): an iPhone app that finds faces in the camera and
follows each one with its own ID and a pixel outline, using only open models, entirely on the phone.

* **YuNet** (OpenCV Zoo, MIT, 53 k parameters) finds faces, every 3rd frame (every frame when none
  is tracked), on the GPU.
* **EdgeTAM** (Meta, CVPR 2025, Apache-2.0), the on-device version of SAM 2, follows each face with
  a mask and keeps its ID, on the Neural Engine. The detector starts tracks and corrects drift;
  EdgeTAM keeps the ID through head turns and short blockages the detector misses.

**Result on iPhone 17 (one face): 10 → 30 FPS, 76 → 23 ms per frame** (Oct 9), with the same tracking
accuracy, from three changes: EdgeTAM at 512 × 512 instead of 1024 (76 → 43 ms), model outputs read
in one go (→ 37.5 ms), camera at 60 FPS so a finished frame never waits for the next (→ 23 ms).

## Build and run

Needs Xcode 16+ and an iPhone on iOS 18+. The converted models are already in `ios/FaceTrack/Models`.

1. Open `ios/FaceTrack.xcodeproj` in Xcode.
2. *Signing & Capabilities*: select your team.
3. Choose your iPhone as the destination and press Run. (On an Apple silicon Mac, **My Mac
   (Designed for iPhone)** runs the same app with the Mac's camera.)

The first launch compiles the models for the Neural Engine (a few seconds). In the app: the top
shows FPS and milliseconds per stage; **Flip** switches cameras; **Masks / Boxes** toggles the
overlay; **Reset** drops all tracks.

## How it works

Per frame: a new frame is dropped if the last one is still in flight (latency stays one frame);
YuNet (GPU) and EdgeTAM's image encoder (Neural Engine) run at the same time; the encoder is skipped
when no face is tracked. Then the track policy (`TrackManager.swift`):

| Step | Rule |
|---|---|
| Match | detections to tracks by box overlap (IoU ≥ 0.30) |
| Correct drift | re-prompt a track with the detection box when they disagree (IoU < 0.50) or EdgeTAM's own quality estimate is low (< 0.60), at most every 0.5 s |
| Start | a new track for a confident detection (score ≥ 0.80), up to 4 faces |
| Drop | hidden > 1 s; not confirmed by the detector for 5 s (30 s while EdgeTAM is confident: YuNet misses tilted and profile faces); duplicates |

To run as a real streaming tracker on Core ML, EdgeTAM was exported as four fixed-shape graphs
(image encoder, memory attention, mask decoder, memory encoder) with each face's memory kept in the
app. Memory attention is split into blocks of 512 queries so it fits the Neural Engine (22% faster,
same results). Checked against Meta's own `SAM2VideoPredictor`.

## Re-running the conversions (optional, on the Mac)

```bash
cd conversion
./setup.sh && source .venv/bin/activate        # dependencies + EdgeTAM code and checkpoint
python convert_yunet.py --width 384 --height 640
python export_edgetam.py                       # --image-size 512 (default) | 768 | 1024, --weights int8
python validate_edgetam.py --frames <jpg folder> --box x1 y1 x2 y2          # vs Meta's SAM2VideoPredictor
python verify_coreml_mac.py --frames <jpg folder> --box x1 y1 x2 y2 --compute-units CPU_AND_NE
python pipeline_reference.py --frames <jpg folder> --out annotated.mp4      # whole pipeline in Python
```

`conversion/eval/` holds the test clips used across the project (synthetic: real face photos moved,
scaled and hidden with known positions in `*_geom.json`) and the checks behind the 512 input:
`compare_sizes.py` (1024 vs 768 vs 512), `group_eval.py` (hit rate), `memory_eval.py` (memory sizes).

## What came next

Faces that left for more than 1 s came back with a new ID, and per-face cost grew with each face.
Both were solved later in `../FaceHandTrack`: SFace fingerprints give returning faces their old ID,
and a lighter tracker follows 3 faces at 30 FPS on the robot. Hands and gestures were added there too.
