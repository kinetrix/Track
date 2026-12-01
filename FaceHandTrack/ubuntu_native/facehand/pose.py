"""Body pose for one person, from a crop built around their face.

MediaPipe pose landmarker (OpenCV Zoo pose_estimation_mediapipe_2023mar, Apache-2.0):
33 body points + 6 helper points. No person detector: the face is already known
(YuNet), so each pose belongs to a known face from the start. Used only while hands
are in view, to join each hand to its own body (one camera has no depth). Same crop
and decoding as PoseEstimator.swift (../mac_native).

Only the landmarks and presence outputs are needed; the published graph also computes a
segmentation mask and heatmaps (3x the work), so prune_pose() keeps just those two.

    model input  (1, 256, 256, 3) RGB 0..1
    outputs      landmarks (1, 195) = 39 x (x, y, z, visibility, presence) in crop pixels,
                 presence (1, 1)
"""
import os
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

SIDE = 256
NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 0, 11, 12, 13, 14, 15, 16
ARM_POINTS = [L_SHOULDER, L_ELBOW, L_WRIST, R_SHOULDER, R_ELBOW, R_WRIST]  # drawn as two arms


def prune_pose(src: str, cache_dir: str) -> str:
    """Path of a copy of the pose graph that only computes landmarks + presence (made once; the full
    graph if the onnx package is missing)."""
    try:
        import onnx.utils
    except ImportError:
        return src
    os.makedirs(cache_dir, exist_ok=True)
    st = os.stat(src)
    dst = os.path.join(cache_dir, f"pose_landmarks_{st.st_size}_{int(st.st_mtime)}.onnx")
    if not os.path.exists(dst):
        onnx.utils.extract_model(src, dst + ".tmp", ["input_1"], ["Identity", "Identity_1"])
        os.replace(dst + ".tmp", dst)
    return dst


@dataclass
class BodyPose:
    face_id: int
    points: np.ndarray  # (39, 2) frame pixels (MediaPipe order: 0 nose, 11/12 shoulders, 13/14 elbows, 15/16 wrists)
    visibility: np.ndarray  # (39,) 0..1
    presence: float  # the model's confidence that a body is there


class PoseEstimator:
    """run(x) -> [landmarks, presence] for x of shape (1, 256, 256, 3) float32."""

    def __init__(self, run: Callable, hip_below: float = 3.0, half_size: float = 4.0):
        self.run = run
        self.hip_below = hip_below  # hip assumed this many face heights below the face centre
        self.half_size = half_size  # crop half-size in face heights (checked on a 2-person photo)

    def __call__(self, bgr: np.ndarray, face_box, face_id: int) -> BodyPose:
        x1, y1, x2, y2 = [float(v) for v in face_box]
        h = y2 - y1
        hip_x, hip_y = (x1 + x2) / 2, (y1 + y2) / 2 + self.hip_below * h
        k = 2 * self.half_size * h / SIDE  # frame pixels per crop pixel
        to_frame = np.array([[k, 0, hip_x - SIDE / 2 * k], [0, k, hip_y - SIDE / 2 * k]], np.float64)
        crop = cv2.warpAffine(bgr, to_frame, (SIDE, SIDE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        x = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)[None] / 255.0
        lm, presence = self.run(np.ascontiguousarray(x))[:2]
        lm = lm.reshape(39, 5)
        pts = lm[:, :2] * k + to_frame[:, 2]
        vis = 1 / (1 + np.exp(-lm[:, 3]))
        return BodyPose(face_id, pts.astype(np.float32), vis.astype(np.float32), float(np.ravel(presence)[0]))
