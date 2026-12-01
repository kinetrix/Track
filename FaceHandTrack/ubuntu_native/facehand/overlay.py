"""Draws a FrameResult onto a frame (OpenCV only, so every viewer shares it).

Each person (face) has a colour; their hands, arms and the dashed line from hand to face use
it. Hand label: "#2 . Right: Thumbs up (1)" (? = no one in view). The person talking to the
camera gets a yellow frame; help requests get a red banner (orange while a Signal for Help
waits for its confirming second); the robot's attention target gets a cyan badge at the bottom.
"""
from typing import List

import cv2
import numpy as np

from .types import HAND_CONNECTIONS, FrameResult

COLORS = [(245, 135, 66), (120, 200, 80), (66, 170, 245), (200, 80, 200), (80, 200, 200), (200, 200, 80)]
UNOWNED = (170, 170, 170)
YELLOW, RED, ORANGE, CYAN = (0, 220, 255), (40, 40, 220), (0, 140, 255), (230, 200, 40)


def color(face_id) -> tuple:
    return UNOWNED if face_id is None else COLORS[face_id % len(COLORS)]


def label(img, text, org, scale=0.6, fg=(255, 255, 255), bg=(0, 0, 0)):
    """Text on a filled box (readable on any background)."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x - 3, y - h - 4), (x + w + 3, y + base + 2), bg, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 1, cv2.LINE_AA)


def _dashed(img, a, b, c, dash=8):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(int(np.linalg.norm(b - a) / dash), 1)
    for i in range(0, n, 2):
        p, q = a + (b - a) * i / n, a + (b - a) * min(i + 1, n) / n
        cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), c, 1, cv2.LINE_AA)


def _banner(img, text, bg, y):
    W = img.shape[1]
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x = max(10, (W - w) // 2)
    cv2.rectangle(img, (x - 12, y - h - 12), (x + w + 12, y + 10), bg, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)


def draw_result(frame: np.ndarray, res: FrameResult, show_masks: bool = True, top: int = 80) -> np.ndarray:
    """Annotated copy of frame. top: y where banners start (below the viewer's own status lines)."""
    img = frame.copy()
    H, W = img.shape[:2]
    faces = {f.id: f for f in res.faces if f.visible}
    for f in faces.values():
        c = color(f.id)
        if show_masks and f.mask is not None:
            m = cv2.resize(f.mask, (W, H), interpolation=cv2.INTER_LINEAR) > 0
            img[m] = (0.55 * img[m] + 0.45 * np.array(c)).astype(np.uint8)
        if f.arms is not None:  # body pose: shoulder - elbow - wrist, both arms
            for arm in (f.arms[:3], f.arms[3:]):
                pts = [tuple(int(v) for v in p[:2]) if p[2] >= 0.5 else None for p in arm]
                for a, b in zip(pts, pts[1:]):
                    if a and b:
                        cv2.line(img, a, b, c, 3, cv2.LINE_AA)
        x1, y1, x2, y2 = f.box.astype(int)
        if f.addressing:
            cv2.rectangle(img, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), YELLOW, 3)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
        text = f"#{f.id}" + (f" {f.name}" if f.name else "") + (" waving" if f.waving else "")
        if f.facing is False:
            text += " (turned away)"
        label(img, text, (x1, max(18, y1 - 8)), 0.6, c)
        if f.addressing:
            label(img, f"talking: {f.addressing}", (x1, y2 + 22), 0.6, (0, 0, 0), YELLOW)
    for h in res.hands:
        c = color(h.owner)
        pts = h.landmarks[:, :2].astype(int)
        if h.owner in faces:
            fb = faces[h.owner].box
            _dashed(img, pts[0], ((fb[0] + fb[2]) / 2, fb[3]), c)
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, tuple(pts[a]), tuple(pts[b]), c, 2)
        for p in pts:
            cv2.circle(img, tuple(p), 3, (255, 255, 255), -1)
        who = f"#{h.owner}" if h.owner is not None else "?"
        label(img, f"{who} . {h.handedness}: {h.gesture or '-'} ({h.fingers})",
              (max(0, int(h.box[0])), max(22, int(h.box[1]) - 8)), 0.6, c)

    y = top + 30
    for a in res.alerts:
        _banner(img, f"HELP REQUESTED: {a.reason} - {a.who} at {a.clock}   [a] acknowledge", RED, y)
        y += 46
    if res.help_pending:
        _banner(img, "Help signal seen - give it once more to confirm", ORANGE, y)
    if res.attention is not None:
        t = res.attention
        f = faces.get(t.face_id)
        who = f"#{t.face_id}" + (f" {f.name}" if f and f.name else "")
        label(img, f"Robot -> {who} ({t.reason}) . {t.turn_text}", (10, H - 14), 0.65, (0, 0, 0), CYAN)
    return img


def status_lines(res: FrameResult) -> List[str]:
    """Per-stage milliseconds, for the viewers' top-left text."""
    t = res.timings
    keys = ["detect", "embed", "enc", "attn", "dec", "menc", "pose", "palm", "landmarks"]
    return ["ms  total {:.1f} | ".format(t.get("total", 0)) +
            " ".join(f"{k} {t[k]:.1f}" for k in keys if k in t)]
