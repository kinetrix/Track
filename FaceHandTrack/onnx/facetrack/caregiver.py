"""Caregiver rules on top of the hand points and person links (no model).

Port of HelpDetector.swift / AttentionTracker.swift (../mac_native) and help_detector.cpp /
attention_tracker.cpp (../jetson), same rules and numbers.

Help requests
    Signal for Help  palm to the camera with the thumb tucked in (four fingers up), held about
                     0.4 s, then folded into a fist within 1 s, hand held still; given twice within
                     6 s by a person facing the camera (once was too easy to trigger by relaxing an
                     open hand: 12 false alarms in 7 minutes on the Mac)
    Both hands up    both of one person's hands open and raised above their chin, held 2 s
    An alert names the person and stays until acknowledged; the same person can't raise another
    for 10 s.

Waving to call the robot
    An open hand waved side to side (3 swings of at least half a hand size within 2 s, measured
    relative to that person's face, raised to about shoulder height or above) gives that person
    the robot's attention; someone who starts addressing the camera gets it when no one has it.
    The target gets the angles the robot should turn to face them.
"""
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .people import hand_size


# --------------------------------------------------------------------------- #
# Help requests
# --------------------------------------------------------------------------- #
@dataclass
class HelpPolicy:
    tucked_hold: float = 0.4  # palm-with-thumb-tucked shown at least this long ...
    fold_within: float = 1.0  # ... then a fist within this long after it ends
    tucked_gap: float = 0.3  # a break this long in the tucked palm restarts its hold
    still_fraction: float = 0.5  # the wrist may drift at most this x the hand size during the signal
    hands_up_hold: float = 2.0  # both hands open and raised this long
    cooldown: float = 10.0  # seconds before the same person can raise another alert
    repeats: int = 2  # Signals for Help needed ...
    repeat_within: float = 6.0  # ... within this many seconds


@dataclass
class HelpAlert:
    id: int
    face_id: Optional[int]  # None: the hand belonged to no visible face
    name: str
    reason: str  # "Signal for Help" / "Both hands up"
    time: float  # engine time (seconds)
    clock: str = field(default_factory=lambda: time.strftime("%H:%M:%S"))

    @property
    def who(self) -> str:
        if self.face_id is None:
            return "someone (face not seen)"
        return f"{self.name} (#{self.face_id})" if self.name else f"face #{self.face_id}"

    def to_dict(self):
        return {"id": self.id, "face": self.face_id, "name": self.name, "reason": self.reason,
                "time": round(self.time, 2), "clock": self.clock, "who": self.who}


@dataclass
class HelpHand:
    id: int
    owner: Optional[int]  # face id
    extended: List[bool]  # thumb, index, middle, ring, pinky
    gesture: str
    center: np.ndarray  # (2,) frame pixels
    wrist: np.ndarray  # (2,) frame pixels (barely moves when the fingers fold, unlike the centre)
    size: float  # wrist..middle knuckle, pixels


@dataclass
class HelpFace:
    id: int
    box: np.ndarray
    name: str = ""
    facing: Optional[bool] = None


class HelpDetector:
    def __init__(self, policy: Optional[HelpPolicy] = None):
        self.pol = policy or HelpPolicy()
        self.alerts: List[HelpAlert] = []  # unacknowledged, oldest first
        self._next = 1
        self.reset()

    def reset(self):
        self._tucked = {}  # hand id -> [since, last, start wrist, latest wrist]
        self._hands_up = {}  # face id -> since
        self._last_alert = {}  # person key -> time
        self._signals: Dict[str, List[float]] = {}  # person key -> times of unconfirmed signals
        self.new_alerts: List[HelpAlert] = []
        self.events: List[str] = []

    @property
    def pending(self) -> bool:
        """Someone gave one Signal for Help and the confirming second is awaited."""
        return bool(self._signals)

    def acknowledge_all(self):
        self.alerts = []

    def _raise(self, reason, face, face_id, hand_id, now):
        key = f"f{face_id}" if face_id is not None else f"h{hand_id}"
        if key in self._last_alert and now - self._last_alert[key] < self.pol.cooldown:
            return
        self._last_alert[key] = now
        a = HelpAlert(self._next, face_id, face.name if face else "", reason, now)
        self._next += 1
        self.alerts.append(a)
        self.new_alerts.append(a)

    def _signal(self, face, face_id, hand_id, now):
        key = f"f{face_id}" if face_id is not None else f"h{hand_id}"
        times = [t for t in self._signals.get(key, []) if now - t <= self.pol.repeat_within] + [now]
        if len(times) >= self.pol.repeats:
            self._signals.pop(key, None)
            self._raise("Signal for Help", face, face_id, hand_id, now)
        else:
            self._signals[key] = times
            who = "someone (face not seen)" if face_id is None else \
                (f"{face.name} (#{face_id})" if face and face.name else f"face #{face_id}")
            self.events.append(f"help signal {len(times)} of {self.pol.repeats} from {who} "
                               f"(repeat within {self.pol.repeat_within:.0f} s to confirm)")

    def update(self, faces: List[HelpFace], hands: List[HelpHand], now: float):
        p = self.pol
        self.new_alerts, self.events = [], []
        self._signals = {k: [t for t in v if now - t <= p.repeat_within] for k, v in self._signals.items()}
        self._signals = {k: v for k, v in self._signals.items() if v}
        face_by_id = {f.id: f for f in faces}
        live = {h.id for h in hands}
        self._tucked = {k: v for k, v in self._tucked.items() if k in live}

        # Signal for Help, per hand
        for h in hands:
            if len(h.extended) != 5:
                continue
            T, I, M, R, P = h.extended
            is_tucked = (not T) and I and M and R and P
            is_closed = not (I or M or R or P)
            still = lambda q: math.hypot(h.wrist[0] - q[0], h.wrist[1] - q[1]) <= p.still_fraction * max(h.size, 1)  # noqa: E731,B023
            t = self._tucked.get(h.id)
            if is_tucked:
                if t and now - t[1] <= p.tucked_gap and still(t[2]):
                    self._tucked[h.id] = [t[0], now, t[2], h.wrist]
                else:
                    self._tucked[h.id] = [now, now, h.wrist, h.wrist]  # (re)start: new, broken off, or moving
            elif t:
                if is_closed and t[1] - t[0] >= p.tucked_hold and now - t[1] <= p.fold_within and still(t[3]):
                    del self._tucked[h.id]
                    face = face_by_id.get(h.owner) if h.owner is not None else None
                    if face is not None and face.facing is False:
                        continue  # a signal is made toward the robot
                    self._signal(face, h.owner, h.id, now)
                elif now - t[1] > p.fold_within:
                    del self._tucked[h.id]

        # Both hands up, per person
        up_now = set()
        for f in faces:
            mine = [h for h in hands if h.owner == f.id]
            raised = [h for h in mine if h.gesture == "Open palm" and h.center[1] < f.box[3]]
            if len(mine) < 2 or len(raised) < 2:
                continue
            up_now.add(f.id)
            since = self._hands_up.setdefault(f.id, now)
            if now - since >= p.hands_up_hold:
                self._raise("Both hands up", f, f.id, raised[0].id, now)
                del self._hands_up[f.id]
                up_now.discard(f.id)
        self._hands_up = {k: v for k, v in self._hands_up.items() if k in up_now}


# --------------------------------------------------------------------------- #
# Waving to call the robot, and where it should turn
# --------------------------------------------------------------------------- #
@dataclass
class AttentionPolicy:
    window: float = 2.0  # a wave's swings must fit in this long
    min_swings: int = 3  # left-right-left (or right-left-right)
    swing_fraction: float = 0.5  # each swing at least this x the hand size (about 5 cm)
    raised_below_chin: float = 0.5  # hand centre at most this many face heights below the chin
    wave_cooldown: float = 3.0  # one wave per person per this long
    waving_shown: float = 1.5  # "waving" label stays this long
    lost_after: float = 2.0  # attention target out of sight this long -> no target
    idle_after: float = 30.0  # no wave / held gesture from the target this long -> no target
    horizontal_fov: float = 70.0  # degrees (RealSense D4xx colour ~69, laptop webcams ~70-80)


@dataclass
class AttentionHand:
    id: int
    owner: Optional[int]
    handedness: str
    extended: List[bool]
    points: np.ndarray  # (21, 2+) frame pixels


@dataclass
class AttentionFace:
    id: int
    box: np.ndarray
    addressing: bool


@dataclass
class AttentionTarget:
    face_id: int
    yaw: float  # degrees, + = robot should turn to its right
    pitch: float  # degrees, + = up
    reason: str  # "waved" / "addressing"

    @property
    def turn_text(self) -> str:
        h = "facing" if abs(self.yaw) < 5 else f"turn {'right' if self.yaw > 0 else 'left'} {abs(self.yaw):.0f}°"
        v = "" if abs(self.pitch) < 5 else f", {'up' if self.pitch > 0 else 'down'} {abs(self.pitch):.0f}°"
        return h + v

    def to_dict(self):
        return {"face": self.face_id, "yaw": round(self.yaw, 1), "pitch": round(self.pitch, 1), "reason": self.reason}


def count_swings(xs: List[float], amp: float) -> int:
    """Number of alternating side-to-side moves of at least `amp` in xs."""
    if not xs or amp <= 0:
        return 0
    lo = hi = ext = xs[0]
    d, n = 0, 0
    for x in xs[1:]:
        if d == 0:
            lo, hi = min(lo, x), max(hi, x)
            if x - lo >= amp:
                d, n, ext = 1, 1, x
            elif hi - x >= amp:
                d, n, ext = -1, 1, x
        elif d == 1:
            if x > ext:
                ext = x
            elif ext - x >= amp:
                d, n, ext = -1, n + 1, x
        else:
            if x < ext:
                ext = x
            elif x - ext >= amp:
                d, n, ext = 1, n + 1, x
    return n


class AttentionTracker:
    def __init__(self, policy: Optional[AttentionPolicy] = None, mirrored: bool = True):
        self.pol = policy or AttentionPolicy()
        self.mirrored = mirrored  # a selfie view shows the robot's right on the image's left
        self.reset()

    def reset(self):
        self._history: Dict[str, list] = {}  # person + hand side -> [(t, x, size)]
        self._last_wave: Dict[str, float] = {}
        self.waving_until: Dict[int, float] = {}
        self._target_id: Optional[int] = None
        self._reason = ""
        self._last_seen = self._last_active = 0.0
        self._was_addressing = set()
        self.target: Optional[AttentionTarget] = None
        self.events: List[str] = []

    def update(self, faces: List[AttentionFace], hands: List[AttentionHand], frame_w: int, frame_h: int, now: float):
        p = self.pol
        self.events = []
        face_by_id = {f.id: f for f in faces}
        self._history = {k: [s for s in v if now - s[0] <= p.window] for k, v in self._history.items()}
        self._history = {k: v for k, v in self._history.items() if v}

        # 1. waves, per person and hand side (open-hand frames only)
        for h in hands:
            if len(h.extended) != 5 or len(h.points) != 21 or not all(h.extended[1:]):
                continue
            series = (f"f{h.owner}" if h.owner is not None else f"h{h.id}") + "-" + h.handedness
            cx, cy = float(np.mean(h.points[:, 0])), float(np.mean(h.points[:, 1]))
            face = face_by_id.get(h.owner) if h.owner is not None else None
            x = cx - (face.box[0] + face.box[2]) / 2 if face else cx  # relative to the face: a turning robot moves both
            hist = self._history.setdefault(series, [])
            hist.append((now, x, hand_size(h.points)))
            size = sorted(s[2] for s in hist)[len(hist) // 2]  # median: robust to one bad frame
            if count_swings([s[1] for s in hist], p.swing_fraction * size) < p.min_swings:
                continue
            if face and cy > face.box[3] + p.raised_below_chin * (face.box[3] - face.box[1]):
                continue  # hand too low
            self._history[series] = []
            key = f"f{h.owner}" if h.owner is not None else f"h{h.id}"
            if key in self._last_wave and now - self._last_wave[key] < p.wave_cooldown:
                continue
            self._last_wave[key] = now
            if face:
                self.waving_until[face.id] = now + p.waving_shown
                self.events.append(f"face #{face.id} waved: calling the robot")
                if self._target_id != face.id:
                    self.events.append(f"robot attention -> face #{face.id} (waved)")
                self._target_id, self._reason, self._last_active = face.id, "waved", now
            else:
                self.events.append(f"hand #{h.id} waved (face not seen)")
        self.waving_until = {k: v for k, v in self.waving_until.items() if now <= v}

        # 2. someone starting to address the robot gets its attention if no one has it
        addressing_now = {f.id for f in faces if f.addressing}
        if self._target_id in addressing_now:
            self._last_active = now
        started = sorted(addressing_now - self._was_addressing)
        if self._target_id is None and started:
            self._target_id, self._reason, self._last_active = started[0], "addressing", now
            self.events.append(f"robot attention -> face #{started[0]} (addressing)")
        self._was_addressing = addressing_now

        # 3. keep or drop the target, and where to turn
        self.target = None
        tid = self._target_id
        if tid is None:
            return
        f = face_by_id.get(tid)
        if f is not None:
            self._last_seen = now
            focal = (frame_w / 2) / math.tan(math.radians(p.horizontal_fov / 2))
            cx, cy = (f.box[0] + f.box[2]) / 2, (f.box[1] + f.box[3]) / 2
            yaw_deg = math.degrees(math.atan((cx - frame_w / 2) / focal))  # + = image right
            if self.mirrored:
                yaw_deg = -yaw_deg
            pitch = -math.degrees(math.atan((cy - frame_h / 2) / focal))
            self.target = AttentionTarget(tid, yaw_deg, pitch, self._reason)
        gone, idle = now - self._last_seen > p.lost_after, now - self._last_active > p.idle_after
        if gone or idle:
            self.events.append(f"robot attention released (face #{tid} {'out of sight' if gone else 'idle'})")
            self._target_id, self.target = None, None
