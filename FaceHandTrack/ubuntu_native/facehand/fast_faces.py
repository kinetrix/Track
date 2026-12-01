"""Fast face path (default): YuNet on every frame + face tracks + SFace fingerprints.

Port of FastFaceTracker.swift / FaceEmbedder.swift (../mac_native) and
fast_face_tracker.cpp (../jetson), same rules and numbers (without the robot's depth relink).
Each detection is linked to the track whose predicted box (constant velocity) it overlaps
most; SFace fingerprints give a returning person their old ID back and recognise saved
names. About one YuNet run per frame plus a fingerprint only when a face appears or is
refreshed, so several faces cost little more than one (EdgeTAM costs a full tracker step
per face). EdgeTAM (faces.py) is still there for pixel masks (--tracker edgetam).

SFace (OpenCV Zoo face_recognition_sface_2021dec, Apache-2.0): 128 numbers per face, from
the face aligned to the standard 112 x 112 template with YuNet's 5 points (same template
and transform as OpenCV's FaceRecognizerSF). Model input (1, 3, 112, 112) RGB 0..255.
"""
import json
import os
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import cv2
import numpy as np

from .faces import iou

# eyes, nose tip, mouth corners in the 112 x 112 crop
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                     [41.5493, 92.3655], [70.7299, 92.2041]], np.float64)
NAMES_FILE = os.path.join(os.path.expanduser("~"), ".config", "facehandtrack", "known_faces.json")


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """2x3 rotation + uniform scale + shift mapping src points onto dst, least squares."""
    ms, md = src.mean(0), dst.mean(0)
    s, d = src - ms, dst - md
    v = (s ** 2).sum()
    a = (s[:, 0] * d[:, 0] + s[:, 1] * d[:, 1]).sum()
    b = (s[:, 0] * d[:, 1] - s[:, 1] * d[:, 0]).sum()
    c, sn = (a / v, b / v) if v > 0 else (1.0, 0.0)  # scale * cos, scale * sin
    return np.array([[c, -sn, md[0] - (c * ms[0] - sn * ms[1])],
                     [sn, c, md[1] - (sn * ms[0] + c * ms[1])]], np.float64)


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class FaceEmbedder:
    """run(x) -> [embedding] for x of shape (1, 3, 112, 112) float32."""

    def __init__(self, run: Callable):
        self.run = run

    def __call__(self, bgr: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        m = similarity_transform(np.asarray(landmarks, np.float64), TEMPLATE)
        crop = cv2.warpAffine(bgr, m, (112, 112), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        x = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32)
        return unit(self.run(np.ascontiguousarray(x))[0].reshape(-1).astype(np.float32))


# --------------------------------------------------------------------------- #
# Saved names
# --------------------------------------------------------------------------- #
def load_names(path: str = NAMES_FILE) -> list:
    """[(name, fingerprint), ...] from the names file (same JSON shape as the Mac app's)."""
    try:
        with open(path) as f:
            k = [(e["name"], unit(np.asarray(e["embedding"], np.float32))) for e in json.load(f)]
    except (OSError, ValueError, KeyError):
        return []
    if k:
        print(f"[names] loaded {len(k)} saved face(s): " + ", ".join(sorted({n for n, _ in k})))
    return k


def save_names(known: list, path: str = NAMES_FILE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump([{"name": n, "embedding": [round(float(v), 6) for v in e]} for n, e in known], f)


# --------------------------------------------------------------------------- #
# Tracker
# --------------------------------------------------------------------------- #
@dataclass
class FastFacePolicy:
    keep_score: float = 0.60  # detector confidence to keep following a face
    start_score: float = 0.80  # ... to start (or revive) a track
    nms_iou: float = 0.30
    min_face_px: float = 16  # in detector input pixels
    match_iou: float = 0.30  # detection <-> predicted track box
    max_missing: float = 1.0  # seconds without a detection -> track is lost (ID kept in the gallery)
    gallery_seconds: float = 30.0  # how long a lost ID can come back
    reid_similarity: float = 0.55  # fingerprint cosine needed to give a lost ID back (or a saved name)
    reid_margin: float = 0.10  # ... and this much above the next-best different candidate
    min_embed_px: float = 64  # smallest face side (frame pixels) worth a fingerprint
    refresh_seconds: float = 1.0  # re-fingerprint each visible track this often (one track per frame)
    embed_ema: float = 0.8  # weight of the old fingerprint when refreshing
    late_reid_seconds: float = 3.0  # a new track keeps checking lost faces this long after it starts ...
    late_reid_interval: float = 0.25  # ... with a fresh fingerprint this often (first views are often blurred)
    max_tracks: int = 3


@dataclass
class FastTrack:
    id: int
    born: float
    box: np.ndarray  # x1, y1, x2, y2 (last detection)
    landmarks: np.ndarray  # (5, 2)
    score: float
    last_seen: float
    vel_c: np.ndarray = field(default_factory=lambda: np.zeros(2))  # centre velocity, pixels / s
    vel_s: np.ndarray = field(default_factory=lambda: np.zeros(2))  # size velocity, pixels / s
    last_embed: float = -1e9
    visible: bool = True
    emb: Optional[np.ndarray] = None
    name: str = ""
    revived: bool = False  # got a lost face's ID back (no more late checks)
    late_best: Optional[tuple] = None  # (similarity, id) of the closest lost face seen by the late checks
    late_logged: bool = False

    def predict(self, now):
        dt = min(now - self.last_seen, 0.5)  # don't fling a box far away
        c = (self.box[:2] + self.box[2:]) / 2 + self.vel_c * dt
        s = np.maximum(4, (self.box[2:] - self.box[:2]) + self.vel_s * dt)
        return np.concatenate([c - s / 2, c + s / 2])

    def take(self, det, now, keep_velocity):
        box, score, lm = det
        dt = now - self.last_seen
        if keep_velocity and self.visible and dt > 1e-4:
            k = 0.5
            self.vel_c = self.vel_c * (1 - k) + ((box[:2] + box[2:]) / 2 - (self.box[:2] + self.box[2:]) / 2) / dt * k
            self.vel_s = self.vel_s * (1 - k) + ((box[2:] - box[:2]) - (self.box[2:] - self.box[:2])) / dt * k
        else:
            self.vel_c, self.vel_s = np.zeros(2), np.zeros(2)
        self.box, self.score, self.landmarks = np.asarray(box, np.float64), score, lm
        self.last_seen, self.visible = now, True


@dataclass
class LostFace:
    id: int
    emb: np.ndarray
    lost_at: float
    name: str


def _overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


class FastFaceTracker:
    def __init__(self, policy: Optional[FastFacePolicy] = None, known: Optional[list] = None):
        self.pol = policy or FastFacePolicy()
        self.known = known or []  # [(name, fingerprint)]
        self.reset()

    def reset(self):
        self.tracks: List[FastTrack] = []
        self.lost: List[LostFace] = []
        self._next, self._refresh_next = 1, 0
        self.events: List[str] = []

    def _embeddable(self, d) -> bool:
        box, score, lm = d
        return score >= self.pol.start_score and min(box[2] - box[0], box[3] - box[1]) >= self.pol.min_embed_px \
            and lm is not None and len(lm) == 5

    def known_name(self, e) -> str:
        """Saved name this fingerprint clearly matches, else ""."""
        best, second, best_name = -1.0, -1.0, ""
        for n, k in self.known:
            s = float(np.dot(e, k))
            if n == best_name:
                best = max(best, s)
                continue
            if s > best:
                if best_name:
                    second = max(second, best)
                best, best_name = s, n
            else:
                second = max(second, s)
        ok = best_name and best >= self.pol.reid_similarity and best - second >= self.pol.reid_margin
        return best_name if ok else ""

    def _lost_match(self, e):
        """(gallery index or None, best similarity, id of the closest lost face or None)."""
        best, second, bi = -1.0, -1.0, -1
        for i, l in enumerate(self.lost):
            s = float(np.dot(e, l.emb))
            if s > best:
                second, best, bi = best, s, i
            else:
                second = max(second, s)
        ok = bi >= 0 and best >= self.pol.reid_similarity and best - second >= self.pol.reid_margin
        return (bi if ok else None), best, (self.lost[bi].id if bi >= 0 else None)

    def _lose(self, i, now):
        t = self.tracks.pop(i)
        if t.emb is not None:
            # one gallery entry per person: a newer fingerprint replaces the older one
            self.lost = [l for l in self.lost if float(np.dot(l.emb, t.emb)) < self.pol.reid_similarity]
            self.lost.append(LostFace(t.id, t.emb, now, t.name))
        self.events.append(f"face drop #{t.id} lost")

    def update(self, dets: list, now: float, embed: Callable):
        """dets: [(box, score, landmarks)] (>= keep_score). embed(det) -> unit fingerprint or None."""
        p = self.pol
        self.events = []
        self.lost = [l for l in self.lost if now - l.lost_at <= p.gallery_seconds]

        # 1. link detections to tracks by overlap with each track's predicted box (best pairs first)
        pairs = []
        for ti, t in enumerate(self.tracks):
            pred = t.predict(now)
            for di, d in enumerate(dets):
                o = iou(pred, d[0])
                if o >= p.match_iou:
                    pairs.append((o, ti, di))
        pairs.sort(key=lambda x: -x[0])
        det_of, track_of = [-1] * len(self.tracks), [-1] * len(dets)
        for _, ti, di in pairs:
            if det_of[ti] < 0 and track_of[di] < 0:
                det_of[ti], track_of[di] = di, ti
        for ti, t in enumerate(self.tracks):
            if det_of[ti] < 0:
                t.visible = False
            else:
                t.take(dets[det_of[ti]], now, True)

        # 2. unclaimed detections: a returning face (fingerprint matches a missing track or a lost ID,
        #    clearly better than any other candidate) or a new face; most confident first
        fresh = sorted([i for i in range(len(dets)) if track_of[i] < 0 and dets[i][1] >= p.start_score],
                       key=lambda i: -dets[i][1])
        for di in fresh:
            d = dets[di]
            e = embed(d) if self._embeddable(d) else None
            best, second, b_track, b_lost = -1.0, -1.0, -1, -1
            if e is not None:
                cands = [(float(np.dot(e, t.emb)), ti, -1) for ti, t in enumerate(self.tracks)
                         if not t.visible and t.emb is not None]
                cands += [(float(np.dot(e, l.emb)), -1, li) for li, l in enumerate(self.lost)]
                for s, ti, li in cands:
                    if s > best:
                        second, best, b_track, b_lost = best, s, ti, li
                    else:
                        second = max(second, s)
            if best < p.reid_similarity or best - second < p.reid_margin:
                b_track = b_lost = -1
            if b_track >= 0:  # missing for a moment, then back where the prediction didn't expect
                t = self.tracks[b_track]
                t.take(d, now, False)
                det_of[b_track] = di
                self.events.append(f"face back #{t.id} (similarity {best:.2f})")
                continue
            if len(self.tracks) >= p.max_tracks:
                continue
            if b_lost >= 0:
                l = self.lost.pop(b_lost)
                t = FastTrack(l.id, now, np.asarray(d[0], np.float64), d[2], d[1], now, name=l.name, revived=True)
                self.events.append(f"face back #{t.id} after {now - l.lost_at:.1f}s (similarity {best:.2f})")
            else:
                t = FastTrack(self._next, now, np.asarray(d[0], np.float64), d[2], d[1], now)
                self._next += 1
                why = " (no fingerprint yet: face small, turned or unclear)"
                if e is not None:
                    _, b, bid = self._lost_match(e)
                    why = f" (closest lost face #{bid}, similarity {b:.2f})" if bid is not None else ""
                self.events.append(f"face new #{t.id}{why}")
            if e is not None:
                t.emb, t.last_embed = e, now
                t.name = self.known_name(e) or t.name
            self.tracks.append(t)
            det_of.append(di)

        # 3. tracks missing too long are lost; their fingerprint stays in the gallery
        for ti in reversed(range(len(self.tracks))):
            t = self.tracks[ti]
            if not t.visible and now - t.last_seen > p.max_missing:
                self._lose(ti, now)
                det_of.pop(ti)
        for t in self.tracks:  # say once why a new face kept its new ID
            if not t.revived and not t.late_logged and now - t.born > p.late_reid_seconds:
                t.late_logged = True
                if t.late_best:
                    self.events.append(f"face #{t.id} stays new (closest lost face in its first "
                                       f"{p.late_reid_seconds:.0f}s: #{t.late_best[1]}, similarity {t.late_best[0]:.2f})")

        # 4. refresh one visible track's fingerprint per frame (round robin), only from a clear,
        #    unobstructed view; a young track is refreshed more often and checked against lost faces
        n = len(self.tracks)
        for k in range(n):
            ti = (self._refresh_next + k) % n
            t = self.tracks[ti]
            young = not t.revived and now - t.born <= p.late_reid_seconds
            if not t.visible or det_of[ti] < 0 or \
                    now - t.last_embed < (p.late_reid_interval if young else p.refresh_seconds):
                continue
            d = dets[det_of[ti]]
            if not self._embeddable(d):
                continue
            if any(j != det_of[ti] and _overlap(d[0], dets[j][0]) for j in range(len(dets))):
                continue
            e = embed(d)
            if e is None:
                break
            if young:
                li, b, bid = self._lost_match(e)
                if bid is not None and (t.late_best is None or b > t.late_best[0]):
                    t.late_best = (b, bid)
                if li is not None:
                    l = self.lost.pop(li)
                    self.events.append(f"face #{t.id} is #{l.id} again (similarity {b:.2f})")
                    t.id, t.revived = l.id, True
                    t.name = t.name or l.name
            t.emb = e if t.emb is None else unit(p.embed_ema * t.emb + (1 - p.embed_ema) * e)
            t.last_embed = now
            t.name = self.known_name(t.emb) or t.name
            self._refresh_next = ti + 1
            break

    def apply_names(self):
        """After a name is saved: name every track whose fingerprint matches it."""
        for t in self.tracks:
            if t.emb is not None:
                t.name = self.known_name(t.emb) or t.name
