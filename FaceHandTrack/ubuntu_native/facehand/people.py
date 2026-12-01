"""Whose hand is whose, and who is talking to the camera (robot).

Port of PersonLinker.swift (../mac_native) and person_linker.cpp (../jetson), same rules
and numbers, without the robot's depth rules (no depth camera here). No model: a few
comparisons per frame on the face and hand boxes the engine already has.

    reach   a hand belongs only to a face within 5 face widths
    size    a person's hand (wrist to middle knuckle) is about 0.6 x their face width
    side    a right hand is usually on the person's right of their face
    one     each person has at most one left and one right hand
    sticky  a hand keeps its person unless another fits clearly better; it moves only after
            5 frames in a row say so, and a hand missing for 0.5 s or less keeps its person
    pose    when body poses are known (pose.py, while hands are in view), a hand whose wrist
            sits on the same-side wrist of a person's pose belongs to that person; otherwise the
            farther that person's nearest wrist, the higher the cost, and a person whose two
            visible wrists are both very far can't own it. A pose whose nose is not on its own
            face is someone else's body and is ignored; when two poses claim a hand, only a
            clearly closer one counts
    facing  nose roughly between the eyes (YuNet's points) = turned to the camera
    addressing  facing + the same gesture held 0.5 s by that person's hand; stays 1 s after
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class LinkPolicy:
    max_reach: float = 5.0  # hand centre to face centre, in face widths
    hand_face_ratio: float = 0.6  # typical hand size (wrist..middle knuckle) / face box width
    min_ratio: float = 0.25  # outside [min_ratio, max_ratio]: never the same person
    max_ratio: float = 2.5
    size_weight: float = 2.0  # cost per unit of |ln(ratio / hand_face_ratio)|
    wrong_side_penalty: float = 1.0  # hand clearly on the other side of the face (crossed arm)
    above_head_penalty: float = 1.0  # hand far above the head
    sticky_bonus: float = 0.75  # previous owner's cost is lowered by this much
    switch_frames: int = 5  # a hand moves to another person only after this many frames in a row say so
    remember_seconds: float = 0.5  # a hand missing this long or less keeps its person if it comes back
    max_yaw: float = 0.35  # nose offset from the eye midpoint / eye distance: below = facing the camera
    hold_seconds: float = 0.5  # a gesture held this long while facing = addressing
    linger_seconds: float = 1.0  # keep "addressing" this long after the gesture ends
    pose_visible: float = 0.5  # pose wrist visibility needed to count
    pose_match: float = 1.0  # hand wrist within this many hand sizes of the same-side pose wrist: theirs
    pose_weight: float = 1.5  # otherwise cost per hand size from the person's wrist ...
    pose_cap: float = 6.0  # ... up to this; beyond it from both visible wrists: not that person's
    handedness_slack: float = 0.5  # the other wrist counts too, this much farther (Left/Right labels flip)
    pose_bonus: float = 10.0  # cost lowered by this for a pose match (decides over the other rules)
    pose_nose_reach: float = 1.0  # pose nose farther than this many face heights from its face: someone else's
    pose_clearly_closer: float = 0.6  # two poses claim a hand: one counts only if this much closer


@dataclass
class LinkFace:
    id: int
    box: np.ndarray  # x1, y1, x2, y2, frame pixels
    landmarks: Optional[np.ndarray]  # (5, 2) YuNet points, frame pixels (None if not known this frame)
    visible: bool = True


@dataclass
class LinkHand:
    id: int
    handedness: str  # the person's real hand: "Left" / "Right"
    points: np.ndarray  # (21, 2+) landmarks, frame pixels
    gesture: str = ""  # stable gesture, "" = none


@dataclass
class LinkPose:
    nose: np.ndarray  # (2,) frame pixels
    wrists: List[Tuple[np.ndarray, float]]  # [person's left, person's right]: (point, visibility)


@dataclass
class PersonState:
    face_id: int
    hand_ids: List[int] = field(default_factory=list)
    facing: Optional[bool] = None  # None: not known yet
    addressing: str = ""  # gesture this person is showing the camera ("" = none)


def hand_size(p: np.ndarray) -> float:
    """Wrist to middle knuckle, or the knuckle span (scaled to the same length) when the palm
    is foreshortened, in pixels."""
    if len(p) != 21:
        return 0.0
    d = lambda a, b: math.hypot(p[a][0] - p[b][0], p[a][1] - p[b][1])  # noqa: E731
    return max(d(0, 9), 1.3 * d(5, 17))


def yaw(lm) -> Optional[float]:
    """How far the face is turned, from YuNet's points (right eye, left eye, nose, mouth corners):
    nose offset along the eye line / eye distance (0 = frontal, ~0.5+ = profile)."""
    if lm is None or len(lm) < 3:
        return None
    e0, e1, nose = lm[0], lm[1], lm[2]
    eye = math.hypot(e1[0] - e0[0], e1[1] - e0[1])
    if eye <= 1:
        return None
    ux, uy = (e1[0] - e0[0]) / eye, (e1[1] - e0[1]) / eye
    mx, my = (e0[0] + e1[0]) / 2, (e0[1] + e1[1]) / 2
    return abs((nose[0] - mx) * ux + (nose[1] - my) * uy) / eye


def _centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


class PersonLinker:
    def __init__(self, policy: Optional[LinkPolicy] = None, mirrored: bool = True):
        self.pol = policy or LinkPolicy()
        self.mirrored = mirrored  # frames mirrored like a selfie view (which side of the face a right hand is on)
        self.reset()

    def reset(self):
        self.owner: Dict[int, int] = {}  # hand id -> face id
        self.people: Dict[int, PersonState] = {}  # face id -> state
        self._facing: Dict[int, bool] = {}
        self._held: Dict[int, Tuple[str, float]] = {}  # hand id -> (gesture, since)
        self._addressing: Dict[int, Tuple[str, float]] = {}  # face id -> (gesture, until)
        self._poses: Dict[int, LinkPose] = {}
        self._pose_ignored = set()
        self._pending: Dict[int, Tuple[int, int]] = {}  # hand id -> (face it may move to, frames)
        self._last_seen: Dict[int, float] = {}  # hand id -> time last seen
        self.events: List[str] = []

    # ---- measurements -------------------------------------------------------
    def pose_distances(self, hand: LinkHand, face_id: int):
        """Hand wrist to a face's pose wrists, in hand sizes: (same-side wrist or None if not
        visible, nearest visible wrist or None)."""
        p = self._poses.get(face_id)
        if p is None or len(hand.points) != 21:
            return None, None
        w0, hs = hand.points[0], max(hand_size(hand.points), 1.0)
        d = [math.hypot(w0[0] - pt[0], w0[1] - pt[1]) / hs if vis >= self.pol.pose_visible else None
             for pt, vis in p.wrists]
        same = d[0] if hand.handedness == "Left" else d[1]
        seen = [v for v in d if v is not None]
        return same, (min(seen) if seen else None)

    def measure(self, hand: LinkHand, face: LinkFace):
        """Reach (hand centre to face centre, in face widths) and hand / face size ratio."""
        fw = max(face.box[2] - face.box[0], 1.0)
        hx, hy = float(np.mean(hand.points[:, 0])), float(np.mean(hand.points[:, 1]))
        fx, fy = _centre(face.box)
        return math.hypot(hx - fx, hy - fy) / fw, hand_size(hand.points) / fw

    def cost(self, hand: LinkHand, face: LinkFace) -> Optional[float]:
        """Cost of `hand` belonging to `face` (lower is better), None if impossible."""
        p = self.pol
        fw = max(face.box[2] - face.box[0], 1.0)
        fx, fy = _centre(face.box)
        dx = (float(np.mean(hand.points[:, 0])) - fx) / fw
        dy = (float(np.mean(hand.points[:, 1])) - fy) / fw
        dist = math.hypot(dx, dy)
        if dist > p.max_reach:
            return None
        size = hand_size(hand.points)
        if size <= 0:
            return None
        ratio = size / fw
        if not p.min_ratio <= ratio <= p.max_ratio:
            return None
        c = dist + p.size_weight * abs(math.log(ratio / p.hand_face_ratio))
        # un-mirrored camera: the person's right hand appears on the image's left
        right_is_left_in_image = not self.mirrored
        on_left, on_right = dx < -0.5, dx > 0.5
        if hand.handedness == "Right" and (on_right if right_is_left_in_image else on_left):
            c += p.wrong_side_penalty
        if hand.handedness == "Left" and (on_left if right_is_left_in_image else on_right):
            c += p.wrong_side_penalty
        if dy < -1.5:
            c += p.above_head_penalty
        if self.owner.get(hand.id) == face.id:
            c -= p.sticky_bonus
        # body pose: the strongest evidence when it is there
        same, any_ = self.pose_distances(hand, face.id)
        pose = self._poses.get(face.id)
        if any_ is not None and any_ > p.pose_cap and pose and all(v >= p.pose_visible for _, v in pose.wrists):
            return None  # both wrists seen, both far away
        if same is not None and same <= p.pose_match:
            rivals = [self.pose_distances(hand, f)[0] for f in self._poses if f != face.id]
            rivals = [r for r in rivals if r is not None and r <= p.pose_match]
            if not rivals or same <= p.pose_clearly_closer * min(rivals):
                c -= p.pose_bonus
        else:
            cands = [v for v in (same, None if any_ is None else any_ + p.handedness_slack) if v is not None]
            if cands:
                c += p.pose_weight * min(min(cands), p.pose_cap)
        return c

    # ---- per frame ----------------------------------------------------------
    def update(self, faces: List[LinkFace], hands: List[LinkHand], now: float,
               poses: Optional[Dict[int, LinkPose]] = None):
        """poses: per face id, its body pose (only when computed this frame)."""
        p = self.pol
        self.events = []
        visible = [f for f in faces if f.visible]
        by_id = {f.id: f for f in visible}

        # a pose found from a crop around a face can latch onto another person in the crop
        self._poses = {}
        for f in visible:
            bp = (poses or {}).get(f.id)
            if bp is None:
                continue
            fx, fy = _centre(f.box)
            off = math.hypot(bp.nose[0] - fx, bp.nose[1] - fy) / max(f.box[3] - f.box[1], 1.0)
            if off <= p.pose_nose_reach:
                self._poses[f.id] = bp
                self._pose_ignored.discard(f.id)
            elif f.id not in self._pose_ignored:
                self._pose_ignored.add(f.id)
                self.events.append(f"pose for face #{f.id} ignored: its nose is {off:.1f} face heights from the "
                                   "face (someone else's body)")

        for f in faces:
            y = yaw(f.landmarks)
            if y is not None:
                self._facing[f.id] = bool(y <= p.max_yaw)

        # 1. hands -> people: cheapest pairs first, at most one Left and one Right per person
        pairs = []
        for hi, h in enumerate(hands):
            for f in visible:
                c = self.cost(h, f)
                if c is not None:
                    pairs.append((c, hi, f.id))
        pairs.sort(key=lambda t: t[0])
        new_owner: Dict[int, int] = {}
        taken = set()
        for _, hi, fid in pairs:
            h = hands[hi]
            if h.id in new_owner or (fid, h.handedness) in taken:
                continue
            new_owner[h.id] = fid
            taken.add((fid, h.handedness))
        # a hand keeps its person until the new one wins switch_frames frames in a row, unless its
        # person is gone, can no longer own it, or already has another hand on that side
        live = {h.id for h in hands}
        self._pending = {k: v for k, v in self._pending.items() if k in live}
        for h in hands:
            o, n = self.owner.get(h.id), new_owner.get(h.id)
            if o is None or n is None or n == o:
                self._pending.pop(h.id, None)
                continue
            fo = by_id.get(o)
            if fo is None or self.cost(h, fo) is None:
                self._pending.pop(h.id, None)
                continue
            face, frames = self._pending.get(h.id, (n, 0))
            if face != n:
                face, frames = n, 0
            frames += 1
            if frames >= p.switch_frames:
                self._pending.pop(h.id, None)
                continue
            self._pending[h.id] = (face, frames)
            side_taken = any(h2.id != h.id and new_owner.get(h2.id) == o and h2.handedness == h.handedness
                             for h2 in hands)
            if not side_taken:
                new_owner[h.id] = o
        for h in hands:
            fid = new_owner.get(h.id)
            if fid is None or fid == self.owner.get(h.id):
                continue
            reach, ratio = self.measure(h, by_id[fid])  # printed so the rules can be tuned on real people
            line = f"hand #{h.id} ({h.handedness}) -> face #{fid} (reach {reach:.1f}, size {ratio:.2f}"
            claims = [f"#{k} {d:.1f}" for k in sorted(self._poses)
                      for d in [self.pose_distances(h, k)[0]] if d is not None]
            if claims:
                line += ", pose wrist hand sizes away: " + ", ".join(claims)
            self.events.append(line + ")")
        prev_owner = self.owner
        # hands missing for a moment keep their person (and so their stickiness) if they come back
        for h in hands:
            self._last_seen[h.id] = now
        for hid in list(self._last_seen):
            if now - self._last_seen[hid] > p.remember_seconds:
                del self._last_seen[hid]
            elif hid not in live and hid in prev_owner:
                new_owner[hid] = prev_owner[hid]
        self.owner = new_owner

        # 2. held gestures (per hand), then who is addressing the camera (per person)
        self._held = {k: v for k, v in self._held.items() if k in live}
        for h in hands:
            if not h.gesture or new_owner.get(h.id) != prev_owner.get(h.id):
                self._held.pop(h.id, None)  # the hold restarts when the gesture ends or the hand changes person
            if h.gesture and self._held.get(h.id, ("",))[0] != h.gesture:
                self._held[h.id] = (h.gesture, now)
        state = {f.id: PersonState(f.id, facing=self._facing.get(f.id)) for f in visible}
        for h in hands:
            fid = self.owner.get(h.id)
            if fid in state:
                state[fid].hand_ids.append(h.id)
        for f in visible:
            shown = [self._held[i] for i in state[f.id].hand_ids if i in self._held and
                     now - self._held[i][1] >= p.hold_seconds]
            if shown and self._facing.get(f.id) is True:
                g = min(shown, key=lambda t: t[1])[0]  # the longest-held gesture
                a = self._addressing.get(f.id)
                if a is None or a[0] != g or now > a[1]:
                    self.events.append(f"face #{f.id} addressing: {g}")
                self._addressing[f.id] = (g, now + p.linger_seconds)
            a = self._addressing.get(f.id)
            if a is not None and now <= a[1]:
                state[f.id].addressing = a[0]
        self._addressing = {k: v for k, v in self._addressing.items() if k in by_id and now <= v[1]}
        ids = {f.id for f in faces}
        self._facing = {k: v for k, v in self._facing.items() if k in ids}
        self.people = state
