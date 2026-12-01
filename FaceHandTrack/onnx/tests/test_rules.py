#!/usr/bin/env python3
"""Checks of the no-model rules on constructed scenes (no camera, no models): whose hand,
the pose rule, steadier ownership, who is addressing the camera, help requests and waving.
Scenes like those in ../jetson/tests/desktop/test_rules.cpp (where the numbers were tuned on robot runs).

    python tests/test_rules.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
PKG = "facetrack" if os.path.isdir(os.path.join(ROOT, "facetrack")) else "facehand"
people = __import__(PKG + ".people", fromlist=["x"])
caregiver = __import__(PKG + ".caregiver", fromlist=["x"])
LinkFace, LinkHand, LinkPose, PersonLinker = people.LinkFace, people.LinkHand, people.LinkPose, people.PersonLinker


def face(fid, cx, cy, w=100, frontal=True):
    box = np.array([cx - w / 2, cy - w * 0.6, cx + w / 2, cy + w * 0.6], float)
    e = w * 0.2
    nose_dx = 0 if frontal else 0.6 * 2 * e  # profile: nose far off the eye midpoint
    lm = np.array([[cx - e, cy - 10], [cx + e, cy - 10], [cx + nose_dx, cy + 10], [cx - e, cy + 30], [cx + e, cy + 30]])
    return LinkFace(fid, box, lm, True)


def hand_points(cx, cy, size=60):
    """21 points: wrist below, knuckles above, fingers up (an open hand)."""
    p = np.zeros((21, 2))
    p[0] = (cx, cy + size / 2)
    knuckles = {5: -0.3, 9: -0.1, 13: 0.1, 17: 0.3}
    for k, dx in knuckles.items():
        for j in range(4):
            p[k + j] = (cx + dx * size, cy - size / 2 - j * size * 0.3)
    for j, t in enumerate((1, 2, 3, 4)):
        p[t] = (cx - 0.4 * size - j * 8, cy + size / 2 - j * 10)
    return p


def hand(hid, cx, cy, side="Right", size=60, gesture=""):
    return LinkHand(hid, side, hand_points(cx, cy, size), gesture)


def pose_at(nose, left_wrist, right_wrist, vis=0.9):
    return LinkPose(np.array(nose, float), [(np.array(left_wrist, float), vis), (np.array(right_wrist, float), vis)])


RESULTS = []


def check(name, ok):
    RESULTS.append(ok)
    print(("PASS " if ok else "FAIL ") + name)


def test_linker():
    # un-mirrored camera (robot): the person's right hand appears on the image's left
    L = PersonLinker(mirrored=False)
    me = face(1, 400, 300)
    L.update([me], [hand(1, 320, 420, "Right")], 0.0)
    check("one person: a hand near the face is theirs", L.owner.get(1) == 1)

    L = PersonLinker(mirrored=False)
    L.update([me], [hand(1, 1400, 300, "Right")], 0.0)
    check("reach: a hand 10 face widths away is no one's", 1 not in L.owner)

    L = PersonLinker(mirrored=False)
    L.update([me], [hand(1, 320, 420, "Right", size=10)], 0.0)
    check("size: a hand far too small for this face is no one's", 1 not in L.owner)

    # a friend behind and to the side: his hand is nearer my face than his (one camera, no depth)
    friend = face(2, 700, 250, w=60)
    h = hand(1, 520, 380, "Left", size=40)
    L = PersonLinker(mirrored=False)
    L.update([me, friend], [h], 0.0)
    no_pose = L.owner.get(1)
    L = PersonLinker(mirrored=False)
    poses = {1: pose_at((400, 300), (300, 600), (500, 600)), 2: pose_at((700, 250), (525, 400), (760, 450))}
    L.update([me, friend], [h], 0.0, poses)
    check(f"pose: the hand on the friend's same-side wrist is his (without pose: face #{no_pose})", L.owner.get(1) == 2)

    L = PersonLinker(mirrored=False)
    poses = {1: pose_at((700, 250), (520, 400), (900, 900))}  # my crop latched onto the friend's body
    L.update([me, friend], [h], 0.0, poses)
    check("pose: a pose whose nose is not on its face is ignored", any("ignored" in e for e in L.events))

    L = PersonLinker(mirrored=False)
    poses = {1: pose_at((400, 300), (1100, 700), (1200, 700))}  # both my wrists far from the hand
    L.update([me], [hand(1, 320, 420, "Right")], 0.0, poses)
    check("pose: both visible wrists far away = not that person's", 1 not in L.owner)

    # steadier: a hand moves to another person only after 5 frames in a row
    L = PersonLinker(mirrored=False)
    a, b = face(1, 300, 300), face(2, 600, 300)
    L.update([a, b], [hand(1, 250, 420, "Right")], 0.0)
    first = L.owner.get(1)
    owners = []
    for i in range(1, 7):
        L.update([a, b], [hand(1, 560, 420, "Right")], i / 30)
        owners.append(L.owner.get(1))
    check(f"switch: stays with #{first} for 4 frames, then moves ({owners})",
          first == 1 and owners[:4] == [1] * 4 and owners[4] == 2)

    L = PersonLinker(mirrored=False)
    L.update([me], [hand(1, 320, 420)], 0.0)
    L.update([me], [], 0.2)
    check("remember: a hand missing 0.2 s keeps its person", L.owner.get(1) == 1)
    L.update([me], [], 0.8)
    check("remember: ... but not after 0.8 s", 1 not in L.owner)

    # addressing: facing + the same gesture held 0.5 s
    L = PersonLinker(mirrored=False)
    for i in range(20):
        L.update([me], [hand(1, 320, 420, gesture="Thumbs up")], i / 30)
    check("addressing: facing + gesture held 0.5 s", L.people[1].addressing == "Thumbs up")
    L = PersonLinker(mirrored=False)
    away = face(1, 400, 300, frontal=False)
    for i in range(20):
        L.update([away], [hand(1, 320, 420, gesture="Thumbs up")], i / 30)
    check("addressing: not while turned away", L.people[1].addressing == "" and L.people[1].facing is False)


def help_hand(hid, ext, wrist=(300, 400), owner=1, gesture=""):
    return caregiver.HelpHand(hid, owner, ext, gesture, np.array(wrist, float) - (0, 40), np.array(wrist, float), 60.0)


TUCKED, FIST, OPEN = [False, True, True, True, True], [False] * 5, [True] * 5


def give_signal(H, faces, t0):
    t = t0
    for _ in range(18):  # 0.6 s tucked
        H.update(faces, [help_hand(1, TUCKED)], t)
        t += 1 / 30
    for _ in range(3):  # then a fist
        H.update(faces, [help_hand(1, FIST)], t)
        t += 1 / 30
    return t


def test_help():
    me = caregiver.HelpFace(1, np.array([250, 200, 350, 320.0]), "Vignesh", True)
    H = caregiver.HelpDetector()
    t = give_signal(H, [me], 0.0)
    check("help: one Signal for Help only waits for the second", not H.alerts and H.pending)
    give_signal(H, [me], t + 1.0)
    check("help: a second within 6 s raises the alert", len(H.alerts) == 1 and H.alerts[0].who == "Vignesh (#1)")

    H = caregiver.HelpDetector()
    t = give_signal(H, [me], 0.0)
    give_signal(H, [me], t + 7.0)
    check("help: two signals 7 s apart raise nothing", not H.alerts)

    H = caregiver.HelpDetector()
    away = caregiver.HelpFace(1, me.box, "", False)
    t = give_signal(H, [away], 0.0)
    give_signal(H, [away], t + 1.0)
    check("help: ignored from a person turned away", not H.alerts and not H.pending)

    H = caregiver.HelpDetector()
    t = 0.0
    for _ in range(18):
        H.update([me], [caregiver.HelpHand(1, 1, TUCKED, "", np.array([300.0, 360]), np.array([300 + 200 * t, 400]), 60)], t)
        t += 1 / 30
    H.update([me], [help_hand(1, FIST, wrist=(300 + 200 * t, 400))], t)
    check("help: a moving hand (wave) is not a signal", not H.pending)

    H = caregiver.HelpDetector()
    for i in range(70):
        hs = [caregiver.HelpHand(k, 1, OPEN, "Open palm", np.array([x, 180.0]), np.array([x, 220.0]), 60)
              for k, x in ((1, 200.0), (2, 400.0))]
        H.update([me], hs, i / 30)
    check("help: both hands up for 2 s", len(H.alerts) == 1 and H.alerts[0].reason == "Both hands up")


def test_attention():
    check("swings: left-right-left counted", caregiver.count_swings([0, 40, 0, 40, 0], 30) == 4)
    A = caregiver.AttentionTracker(mirrored=False)
    f = caregiver.AttentionFace(1, np.array([590, 300, 690, 420.0]), False)
    for i in range(30):
        x = 640 + (60 if (i // 4) % 2 else -60)
        A.update([f], [caregiver.AttentionHand(1, 1, "Right", OPEN, hand_points(x, 380))], 1280, 720, i / 30)
    check("wave: 3 swings give the waver the robot's attention", A.target is not None and A.target.face_id == 1)
    check("wave: a face at the centre needs no turn", A.target is not None and abs(A.target.yaw) < 5)
    A = caregiver.AttentionTracker(mirrored=False)
    right = caregiver.AttentionFace(2, np.array([1000, 300, 1100, 420.0]), True)
    A.update([right], [], 1280, 720, 0.0)
    check("attention: someone starting to address the robot gets it, turn right",
          A.target is not None and A.target.reason == "addressing" and A.target.yaw > 15)


if __name__ == "__main__":
    test_linker()
    test_help()
    test_attention()
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
    sys.exit(0 if all(RESULTS) else 1)
