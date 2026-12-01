# FaceHandTrack · robot app (Unitree G1, C++ + TensorRT)

Runs on the G1's development computer (Jetson Orin NX 16 GB, JetPack 5.1.1: CUDA 11.4, TensorRT
8.5.2, OpenCV 4.2) with nothing extra installed and no internet. Reads the head camera (RealSense
D435i: colour + depth) directly, runs every model as a TensorRT fp16 engine, applies the caregiver
rules, and serves a web page with the video, help alerts and name saving.

**Status (Nov 20):** 3 faces + their hands at 30 FPS. Same caregiver rules as the Mac app
(`../mac_native`), plus depth for whose hand. Not yet: ROS 2 messages, turning the head.

## Run on the robot

From the laptop, `ssh unitree@192.168.123.164`, then:

```bash
sudo pkill -f videohub_pc4      # Unitree's video service holds the head camera; a reboot starts it again
cd ~/facehandtrack/jetson
./build.sh                      # once, and after every code change
./facehandtrack                 # Ctrl+C stops it
```

Open **http://192.168.123.164:8090/** in the laptop's browser: the video, help alerts with an
**Acknowledge** button, who the robot is attending to and how far to turn, and a box to save the
face of the person talking to the robot under a name.

If the camera is busy, `sudo fuser -v /dev/video*` shows who holds it; if `videohub_pc4` comes back
at once, run both on one line: `sudo pkill -f videohub_pc4; ./facehandtrack`.

### First-time setup

Folders on the robot: `~/facehandtrack/jetson` (this folder), `~/facehandtrack/models` (ONNX files)
and `~/facehandtrack/engines` (TensorRT engines). Copy the ONNX files from `../onnx/models`
(`yunet_640x384`, `face_recognition_sface_2021dec`, `palm_detection_mediapipe_2023feb`,
`handpose_estimation_mediapipe_2023feb`) and build one engine per model on the robot:

```bash
/usr/src/tensorrt/bin/trtexec --onnx=../models/yunet_640x384.onnx --saveEngine=../engines/yunet_640x384.fp16.engine --fp16
# same for the other three; for --tracker edgetam also the graphs made by convert/make_trt85_onnx.py
```

`build.sh` finds librealsense (ROS Noetic's package provides it) and builds with depth; without it,
the app reads `/dev/video4` (colour only).

## What it does

```
head camera (colour + depth, 1280x720 @ 30) ─┬─ YuNet every frame → face tracks → SFace (returning faces, names)
                                             └─ palm detector (new hands) → 21 hand points → gestures
                                   → whose hand (with depth) → talking · help · wave → web page
```

| Rule | Robot version |
|---|---|
| Whose hand | within 5 face widths, hand ≈ 0.6 × face width, right hand on the person's right, one left + one right each, sticky |
| **Depth** | a hand can belong only to a face at about its distance: at most 0.45 m nearer the camera or 0.35 m farther (own hands measured at most 0.3 m nearer); plus an arm check along the line from wrist to shoulder. Depth is read only at the few points the rules need, so it costs no frame rate |
| Steadier | a hand moves to another person only after 5 frames agree; a hand lost and found again within 15 frames keeps its number, person and gesture; a face lost and back at the same place and distance within 3 s keeps its number |
| Same person, same ID | SFace fingerprint kept 30 s after a face is lost (cosine ≥ 0.55, 0.10 above any other); faces under 64 px get no fingerprint |
| Talking | facing the camera + the same gesture held 0.5 s |
| Help | Signal for Help **twice within 6 s** (the page shows "give it once more" after the first), from someone facing the robot; or both hands up 2 s |
| Wave | 3 side-to-side swings within 2 s, measured relative to the person's face (so the robot turning doesn't look like a wave); turn angle from the 69° camera |
| Names | saved in `~/facehandtrack/known_faces.txt` |

Speed: the frame is uploaded to the GPU once and every model input is made there by one CUDA
kernel (`preprocess.cu`); each model's GPU work is recorded once as a CUDA graph and replayed.

Options: `--camera realsense|/dev/video4|videohub` `--max-faces 3` `--tracker fast|edgetam`
(EdgeTAM outlines, ~20–25 ms per face) `--no-faces` `--no-hands` `--no-reid` `--port 8090`
`--stream-fps 15` `--mirrored` (selfie-style camera only) `--help` for the rest.

## Checks (on any Linux PC, no GPU)

Rule tests, constructed from situations seen in robot logs:

```bash
cd tests/desktop
g++ -std=c++17 -O2 -I../../src $(pkg-config --cflags opencv4) test_rules.cpp \
    ../../src/{person_linker,help_detector,attention_tracker,depth}.cpp -o test_rules $(pkg-config --libs opencv4)
./test_rules                    # 46 checks, ALL PASS
```

Whole pipeline vs the Python engine: `run_clip` builds the same face and hand paths on ONNX
Runtime (CPU) instead of TensorRT and prints every track per frame; `compare.py` checks it against
`../onnx` frame by frame. Last run: same track IDs, gestures and Left/Right on every frame of the
test clips, landmarks within 1.2 px. Needs the ONNX Runtime C++ release (1.20.1) and the TensorRT
8.5 + CUDA runtime headers:

```bash
INC="-isystem $TRT/include -isystem $CUDART/include -isystem $NVCC/include -isystem $ORT/include"
g++ -std=c++17 -O2 $INC -I../../src $(pkg-config --cflags opencv4) run_clip.cpp trt_model_ort.cpp preprocess_cpu.cpp \
    ../../src/{gpu_timer,face_pipeline,face_tracker,edgetam,face_detector,face_embedder,fast_face_tracker,depth,hands,gestures,hand_pipeline}.cpp \
    -o run_clip -L$ORT/lib -lonnxruntime -Wl,-rpath,$ORT/lib $(pkg-config --libs opencv4) -lpthread
CLIP=../../../../FaceTrack_v1_iOS/conversion/eval/clip_group
FHT_ONNX_DIR=/path/to/onnx_files ./run_clip $CLIP > cpp.txt      # add --fast for the default face path
python3 run_clip_python.py $CLIP > py.txt && python3 compare.py cpp.txt py.txt
```

## Files

```
src/            C++ app: camera (V4L2 / RealSense / videohub), depth, preprocess.cu (GPU input kernel),
                trt_model (TensorRT + CUDA graphs), face_detector (YuNet), fast_face_tracker, face_embedder (SFace),
                hands, gestures, hand_pipeline, person_linker, help_detector, attention_tracker,
                edgetam + face_tracker + face_pipeline (optional outlines), mjpeg_server (web page), main
tests/desktop/  rule tests and the ONNX Runtime comparison
convert/        makes the EdgeTAM ONNX graphs buildable with TensorRT 8.5
build.sh        compiles ./facehandtrack on the robot
```
