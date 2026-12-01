# RealSense checks (Mac)

Two small scripts to check an Intel RealSense camera (D455f here) on the Mac before using it with
the apps.

```bash
cd RealSense
./setup.sh                              # once: .venv with Intel's pyrealsense2 + OpenCV
sudo .venv/bin/python test_camera.py    # is it found, USB speed, distance at the image centre
sudo .venv/bin/python live_view.py      # colour + depth side by side; q quits, s saves a snapshot
```

macOS lets Intel's SDK open the camera only as administrator, hence `sudo`. Quit
`realsense-viewer` first (it holds the camera) and use a USB 3 port and cable (USB 2 limits the
streams; the scripts warn about it).
