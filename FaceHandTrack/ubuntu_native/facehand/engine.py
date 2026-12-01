"""The engine: one call per camera frame, returns faces, hands, gestures and who is who.

    engine = Engine("models")                        # EdgeTAM checkpoint only needed for tracker="edgetam"
    result = engine.process(bgr_frame, t_seconds)   # FrameResult

It knows nothing about cameras, windows or platforms. Any interface (the viewers in app/,
a web server, a robot node) feeds frames in and draws or forwards FrameResult. Per frame:

    face path (tracker="fast", default)         hand path (in parallel)
    -----------------------------------         -----------------------
    YuNet every frame -> face tracks            follow tracked hands from their last
    SFace fingerprints: returning faces get     landmarks (landmark model); palm detector
    their old ID back, saved names              for new hands (every 5th frame, every frame
    (tracker="edgetam": EdgeTAM pixel           if none or a hand was just lost)
     masks, YuNet every 3rd frame)              gesture rules + smoothing
                         \\                      /
            body pose per face (only while hands are in view)
            person linker: whose hand, who is facing / addressing the camera
            help requests (Signal for Help twice, both hands up)
            waving to call the robot, where it should turn

Same pipeline and rules as the ONNX version, on PyTorch (CUDA GPU when there is one). The two
paths run in parallel threads (PyTorch releases Python's GIL inside its kernels).
"""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np
import torch

from .caregiver import AttentionFace, AttentionHand, AttentionTracker, HelpDetector, HelpFace, HelpHand
from .faces import FaceDetector, FacePolicy, iou
from .fast_faces import NAMES_FILE, FaceEmbedder, FastFacePolicy, FastFaceTracker, load_names, save_names
from .gestures import GestureSmoother, classify, finger_states
from .hands import HandLandmarker, HandPolicy, HandTracker, PalmDetector
from .people import LinkFace, LinkHand, LinkPose, PersonLinker, hand_size
from .pose import ARM_POINTS, L_WRIST, NOSE, R_WRIST, PoseEstimator, prune_pose
from .backend import TorchModel, pick_device
from .types import Face, FrameResult
from .weights import load_onnx_as_torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CKPT = os.path.join(HERE, "third_party", "EdgeTAM", "checkpoints", "edgetam.pt")
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "facehandtrack")

KEEP_SMOOTHER_FRAMES = 15  # a lost hand's gesture history is kept this long (it may come back with its number)
FINGER_ORDER = ("thumb", "index", "middle", "ring", "pinky")


class Engine:
    def __init__(self, model_dir: str, edgetam_ckpt: str = DEFAULT_CKPT, accel: str = "auto", faces: bool = True,
                 hands: bool = True, mirrored_input: bool = True, tracker: str = "fast", pose: bool = True,
                 names_file: str = NAMES_FILE, face_policy: Optional[FacePolicy] = None,
                 hand_policy: Optional[HandPolicy] = None, verbose: bool = True):
        """accel: auto (CUDA GPU if available, else CPU) | cuda | cpu.
        tracker: "fast" (YuNet + SFace, up to 3 faces, default) or "edgetam" (pixel masks, up to 4).
        pose: run the body pose model while hands are in view (whose hand). mirrored_input: frames are
        mirrored like a selfie view (Left/Right and sides)."""
        with open(os.path.join(model_dir, "engine_config.json")) as f:
            self.cfg = json.load(f)
        self.device, self.device_name = pick_device(accel)
        if verbose:
            print(f"[torch] PyTorch {torch.__version__} on {self.device_name}")
        self.enable_faces, self.enable_hands, self.use_pose = faces, hands, pose
        self.tracker = tracker
        self.names_file = names_file
        p = lambda n: _model_path(model_dir, n)  # noqa: E731
        run = lambda path: TorchModel(load_onnx_as_torch(path), self.device)  # noqa: E731
        c = self.cfg
        if faces:
            if tracker == "edgetam":
                from .faces import EdgeTAM, FaceTracker
                if not os.path.exists(edgetam_ckpt):
                    raise SystemExit(f"EdgeTAM checkpoint not found at {edgetam_ckpt}. Run ./setup.sh first.")
                self.detector = FaceDetector(p(c["yunet"]), c["det_width"], c["det_height"], self.device)
                self.tam = EdgeTAM(edgetam_ckpt, c, self.device)
                self.faces = FaceTracker(self.tam, face_policy or FacePolicy())
            elif tracker == "fast":
                self.fast = FastFaceTracker(FastFacePolicy(), load_names(names_file))
                self.detector = FaceDetector(p(c["yunet"]), c["det_width"], c["det_height"], self.device)
                self.embedder = FaceEmbedder(run(p("face_recognition_sface_2021dec.onnx")))
            else:
                raise ValueError(f"tracker must be fast or edgetam, not {tracker!r}")
        if hands:
            palm = PalmDetector(p("palm_detection_mediapipe_2023feb.onnx"), self.device)
            lmk = HandLandmarker(p("handpose_estimation_mediapipe_2023feb.onnx"), self.device)
            pol = hand_policy or HandPolicy(max_hands=6 if faces and tracker == "fast" else 2)
            self.hands = HandTracker(palm, lmk, pol, mirrored_input)
            self.smoothers = {}  # hand id -> (GestureSmoother, last frame seen)
        if faces and hands and pose:
            pruned = prune_pose(p("pose_estimation_mediapipe_2023mar.onnx"), CACHE_DIR)
            import onnx
            from onnx2torch import convert  # the pose graph converts as is (no shape-node swaps needed)
            self.pose = PoseEstimator(TorchModel(convert(onnx.load(pruned)), self.device))
        self.mirrored = mirrored_input
        self.linker = PersonLinker(mirrored=mirrored_input)
        self.help = HelpDetector()
        self.attention = AttentionTracker(mirrored=mirrored_input)
        self.pool = ThreadPoolExecutor(max_workers=3)
        self.index = 0

    @property
    def backends(self):
        """Where the models run, e.g. {'all models': 'cuda (NVIDIA GeForce RTX 4060 Laptop GPU)'}."""
        return {"all models": self.device_name}

    def reset(self):
        if self.enable_faces:
            (self.fast if self.tracker == "fast" else self.faces).reset()
        if self.enable_hands:
            self.hands.reset()
            self.smoothers = {}
        self.linker.reset()
        self.help.reset()
        self.attention.reset()

    # ---- saved names (fast tracker) -----------------------------------------
    def save_face(self, name: str, result: FrameResult) -> str:
        """Saves the fingerprint of the person addressing the camera (else the largest face) under name."""
        name = name.strip()
        if self.tracker != "fast" or not self.enable_faces:
            return "Names need the fast face tracker."
        if not name:
            return "Give a name first (--name)."
        talking = {f.id for f in result.faces if f.addressing}
        cands = [t for t in self.fast.tracks if t.visible and t.emb is not None]
        if not cands:
            return f"No face close enough to save (needs a face at least {self.fast.pol.min_embed_px:.0f} px tall)."
        t = next((t for t in cands if t.id in talking), None) or max(cands, key=lambda t: t.box[2] - t.box[0])
        self.fast.known.append((name, t.emb.copy()))
        save_names(self.fast.known, self.names_file)
        t.name = name
        self.fast.apply_names()
        views = sum(1 for n, _ in self.fast.known if n == name)
        return f"Saved face #{t.id} as {name} ({views} view(s)) in {self.names_file}."

    def forget_names(self) -> str:
        if self.tracker != "fast" or not self.enable_faces:
            return "Names need the fast face tracker."
        self.fast.known = []
        save_names([], self.names_file)
        for t in self.fast.tracks:
            t.name = ""
        return "Forgot all saved names."

    # ---- face paths ---------------------------------------------------------
    def _fast_path(self, bgr, now, events):
        timings = {}
        fp = self.fast.pol
        t0 = time.perf_counter()
        dets = self.detector(bgr, fp.keep_score, fp.nms_iou, fp.min_face_px)
        timings["detect"] = (time.perf_counter() - t0) * 1000
        emb_ms = [0.0]

        def embed(d):
            t = time.perf_counter()
            try:
                return self.embedder(bgr, d[2])
            finally:
                emb_ms[0] += (time.perf_counter() - t) * 1000
        self.fast.update(dets, now, embed)
        timings["embed"] = emb_ms[0]
        events += self.fast.events
        out = [Face(t.id, t.box.astype(np.float32), t.visible, float(t.score),
                    landmarks=t.landmarks if t.visible else None, name=t.name) for t in self.fast.tracks]
        return out, timings

    def _edgetam_path(self, bgr, now, events):
        timings = {}
        H, W = bgr.shape[:2]
        pol = self.faces.pol
        self.tam.timings = {}
        det_future = None
        if self.faces.wants_detection(self.index):
            def det():
                t0 = time.perf_counter()
                d = self.detector(bgr, pol.det_score, pol.nms_iou, pol.min_face_px)
                timings["detect"] = (time.perf_counter() - t0) * 1000
                return d
            det_future = self.pool.submit(det)
        enc = self.tam.encode(bgr) if self.faces.tracks else None  # in parallel with YuNet
        dets = det_future.result() if det_future else []
        if enc is None and dets:
            enc = self.tam.encode(bgr)  # faces just appeared: encode now
        if enc is not None:
            self.faces.update(enc, dets, W, H, now, events)
        timings.update(self.tam.timings)
        out = self.faces.results()
        for f in out:  # face points (facing check) from the detection that matches each track
            best = max(dets, key=lambda d: iou(d[0], f.box), default=None)
            if f.visible and best is not None and iou(best[0], f.box) > 0.3:
                f.landmarks = best[2]
        return out, timings

    # ---- hand path ----------------------------------------------------------
    def _hand_path(self, bgr, events):
        self.hands.timings = {}
        self.hands.update(bgr, self.index, events)
        t0 = time.perf_counter()
        out = self.hands.results()
        worlds = {t.id: t.world for t in self.hands.tracks}
        for h in out:
            h.raw_gesture, h.fingers = classify(h.landmarks, worlds[h.id])
            st = finger_states(worlds[h.id])
            h.extended = [bool(st[k]) for k in FINGER_ORDER]
            sm = self.smoothers.get(h.id, (GestureSmoother(), 0))[0]
            self.smoothers[h.id] = (sm, self.index)
            h.gesture = sm(h.raw_gesture)
        self.smoothers = {k: v for k, v in self.smoothers.items() if self.index - v[1] <= KEEP_SMOOTHER_FRAMES}
        timings = dict(self.hands.timings)
        timings["gesture"] = (time.perf_counter() - t0) * 1000
        return out, timings

    # ---- people: whose hand, help, attention ---------------------------------
    def _people(self, bgr, res: FrameResult, events):
        H, W = bgr.shape[:2]
        visible = [f for f in res.faces if f.visible]
        poses = {}
        if getattr(self, "pose", None) is not None and visible and res.hands and self.use_pose:
            t0 = time.perf_counter()
            # the frame is mirrored like a selfie: the model's left wrist is then the person's right
            lw, rw = (R_WRIST, L_WRIST) if self.mirrored else (L_WRIST, R_WRIST)
            for f in visible:
                bp = self.pose(bgr, f.box, f.id)
                if bp.presence < 0.5:
                    continue
                poses[f.id] = LinkPose(bp.points[NOSE], [(bp.points[lw], float(bp.visibility[lw])),
                                                         (bp.points[rw], float(bp.visibility[rw]))])
                f.arms = np.concatenate([bp.points[ARM_POINTS], bp.visibility[ARM_POINTS, None]], 1)
            res.timings["pose"] = (time.perf_counter() - t0) * 1000
        link_faces = [LinkFace(f.id, f.box, f.landmarks, f.visible) for f in res.faces]
        link_hands = [LinkHand(h.id, h.handedness, h.landmarks[:, :2], h.gesture) for h in res.hands]
        self.linker.update(link_faces, link_hands, res.time, poses)
        events += self.linker.events
        for h in res.hands:
            h.owner = self.linker.owner.get(h.id)
        for f in res.faces:
            st = self.linker.people.get(f.id)
            if st:
                f.facing, f.addressing = st.facing, st.addressing

        help_hands = [HelpHand(h.id, h.owner, h.extended, h.gesture, h.landmarks[:, :2].mean(0), h.landmarks[0, :2],
                               hand_size(h.landmarks[:, :2])) for h in res.hands]
        help_faces = [HelpFace(f.id, f.box, f.name, f.facing) for f in visible]
        self.help.update(help_faces, help_hands, res.time)
        events += self.help.events + [f"HELP REQUESTED: {a.reason} from {a.who}" for a in self.help.new_alerts]
        res.alerts = list(self.help.alerts)
        res.help_pending = self.help.pending and not self.help.alerts

        att_faces = [AttentionFace(f.id, f.box, bool(f.addressing)) for f in visible]
        att_hands = [AttentionHand(h.id, h.owner, h.handedness, h.extended, h.landmarks[:, :2]) for h in res.hands]
        self.attention.update(att_faces, att_hands, W, H, res.time)
        events += self.attention.events
        res.attention = self.attention.target
        for f in res.faces:
            f.waving = f.id in self.attention.waving_until

    def acknowledge_alerts(self):
        """The caregiver has seen the help requests: clear them."""
        self.help.acknowledge_all()

    def process(self, bgr: np.ndarray, now: float) -> FrameResult:
        """bgr: HxWx3 uint8 frame. now: time in seconds (timeouts are in seconds, so they behave
        the same at any frame rate)."""
        t0 = time.perf_counter()
        res = FrameResult(self.index, now)
        face_events, hand_events, people_events = [], [], []
        hand_future = self.pool.submit(self._hand_path, bgr, hand_events) if self.enable_hands else None
        if self.enable_faces:
            path = self._fast_path if self.tracker == "fast" else self._edgetam_path
            res.faces, ft = path(bgr, now, face_events)
            res.timings.update(ft)
        if hand_future:
            res.hands, ht = hand_future.result()
            res.timings.update(ht)
        self._people(bgr, res, people_events)
        res.events = face_events + hand_events + people_events
        res.timings["total"] = (time.perf_counter() - t0) * 1000
        self.index += 1
        return res

    def close(self):
        self.pool.shutdown(wait=False)


def _model_path(model_dir: str, name: str) -> str:
    """models/<name>, else the ONNX version's copy (the two bigger models, SFace and pose, are shared
    with ../onnx/models; setup.sh copies them here)."""
    path = os.path.join(model_dir, name)
    if not os.path.exists(path):
        shared = os.path.join(HERE, "..", "onnx", "models", name)
        if os.path.exists(shared):
            return shared
    return path
