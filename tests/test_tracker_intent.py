"""Integração: rastreador + intenção + controlador, com detectores falsos."""
import os
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytest.importorskip("cv2")
pytest.importorskip("mediapipe")
import hand_mouse  # noqa: E402
from calibration import INTENT_STEPS, CalibrationRun  # noqa: E402
from controller import ACTIVE, IDLE, Controller, ControllerConfig, Rect  # noqa: E402
from gestures import READY  # noqa: E402
from intent import L_ELBOW, L_SHOULDER, R_ELBOW, R_SHOULDER, R_WRIST, IntentConfig, IntentGate  # noqa: E402

W, H = 320, 284
HAND_OFFSETS = np.array([(0, 0), (8, -6), (14, -14), (18, -22), (22, -28), (4, -30), (4, -44), (4, -52),
                         (4, -58), (-4, -32), (-4, -48), (-4, -56), (-4, -62), (-11, -30), (-11, -44),
                         (-11, -51), (-11, -56), (-17, -26), (-17, -36), (-17, -42), (-17, -46)], float)


def _lm(mx, my, vis=1.0):
    """Ponto em px da imagem ESPELHADA -> landmark normalizado da imagem original."""
    return SimpleNamespace(x=1 - mx / W, y=my / H, z=0.0, visibility=vis)


class Scene:
    """Postura atual: (ombro, cotovelo, pulso) do braço direito, em px espelhados."""

    def __init__(self):
        self.arm = ((203, 55), (250, 226), (115, 222))  # 1ª foto que você mandou
        self.lock = threading.Lock()

    def set(self, arm):
        with self.lock:
            self.arm = arm


class FakePose:
    def __init__(self, scene):
        self.scene = scene

    def detect_for_video(self, image, ts):
        with self.scene.lock:
            sh, el, wr = self.scene.arm
        pts = [_lm(0, 0, 0.0) for _ in range(33)]
        pts[R_SHOULDER], pts[R_ELBOW], pts[R_WRIST] = _lm(*sh), _lm(*el), _lm(*wr)
        pts[L_SHOULDER], pts[L_ELBOW] = _lm(20, 55), _lm(20, 200)
        return SimpleNamespace(pose_landmarks=[pts])


class FakeHands:
    def __init__(self, scene):
        self.scene = scene
        self.world = [SimpleNamespace(x=x, y=y, z=z) for x, y, z in np.random.default_rng(0).normal(0, .03, (21, 3))]

    def detect_for_video(self, image, ts):
        with self.scene.lock:
            wr = np.array(self.scene.arm[2], float)
        pts = [_lm(*(wr + o)) for o in HAND_OFFSETS]
        return SimpleNamespace(hand_landmarks=[pts], hand_world_landmarks=[self.world])


class FakeCap:
    def read(self):
        time.sleep(1 / 60)
        return True, np.zeros((H, W, 3), np.uint8)

    def release(self):
        pass


class AlwaysReady:
    name, thresholds = "roteiro", None

    def update(self, f):
        return READY

    def reset(self):
        pass


class Mouse:
    def move(self, x, y):
        pass

    def press(self, b):
        pass

    def release(self, b):
        pass


def _run(tracker, seconds, scene=None, script=()):
    worker = threading.Thread(target=tracker.run, daemon=True)
    worker.start()
    start = time.perf_counter()
    states = []
    for at, arm in script:
        while time.perf_counter() - start < at:
            states.append((round(time.perf_counter() - start, 2), tracker.ctrl.state))
            time.sleep(0.02)
        scene.set(arm)
    while time.perf_counter() - start < seconds:
        states.append((round(time.perf_counter() - start, 2), tracker.ctrl.state))
        time.sleep(0.02)
    tracker.stop.set()
    worker.join(timeout=5)
    assert tracker.error is None
    return states


def _tracker(scene, calib=None, classifier=None):
    ctrl = Controller(Mouse(), Rect(0, 0, 1920, 1080), (960, 540), W, ControllerConfig())
    args = SimpleNamespace(no_preview=False, debug=True, pose_every=1)
    gate = IntentGate(IntentConfig(side="right"), frame_width=W)
    return hand_mouse.Tracker(args, FakeCap(), FakeHands(scene), classifier or AlwaysReady(), ctrl, calib,
                              (W, H), FakePose(scene), gate)


def _wait_for(pred, timeout=5.0):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_enter_strict_continue_loose_exit_on_rest():
    # Orientado a eventos (não a horários fixos): robusto em máquina lenta.
    scene = Scene()
    tracker = _tracker(scene)
    worker = threading.Thread(target=tracker.run, daemon=True)
    worker.start()
    try:
        assert _wait_for(lambda: tracker.ctrl.state == ACTIVE), "não ativou na postura da foto"
        scene.set(((203, 55), (215, 200), (225, 245)))  # braço pendurado, mas mão ainda alta
        time.sleep(0.6)
        assert tracker.ctrl.state == ACTIVE, "desativou com o braço numa posição de uso"
        scene.set(((203, 55), (240, 230), (230, 320)))  # mão no colo
        t_lap = time.perf_counter()
        time.sleep(0.5)
        assert tracker.ctrl.state == ACTIVE, "desativou antes de 1 s em repouso"
        assert _wait_for(lambda: tracker.ctrl.state == IDLE, 5.0), "não desativou com a mão no colo"
        assert time.perf_counter() - t_lap >= 0.9
    finally:
        tracker.stop.set()
        worker.join(timeout=5)
    assert tracker.error is None


def test_lap_posture_cannot_activate():
    scene = Scene()
    scene.set(((203, 55), (240, 230), (230, 320)))
    states = _run(_tracker(scene), 1.5)
    assert all(s == IDLE for _, s in states)


def test_intent_calibration_records_and_applies(monkeypatch):
    saved = {}
    monkeypatch.setattr(hand_mouse, "save_calibration",
                        lambda g=None, i=None: saved.update(gesture=g, intent=i))
    scene = Scene()
    calib = CalibrationRun(INTENT_STEPS, record_secs=0.6, countdown_secs=0.1, min_samples=10)
    tracker = _tracker(scene, calib=calib)
    lap = ((203, 55), (240, 230), (230, 320))

    def press_space_and_switch():
        tracker.keys.put(ord(" "))          # passo 1: controlando (postura da foto)
        time.sleep(1.0)
        scene.set(lap)
        tracker.keys.put(ord(" "))          # passo 2: não controlando (mão no colo)
    threading.Timer(0.2, press_space_and_switch).start()
    _run(tracker, 2.6)
    assert saved.get("gesture") is None
    assert len(saved["intent"]["CONTROLE"]) >= 10 and len(saved["intent"]["REPOUSO"]) >= 10
    assert tracker.gate.classifier is not None and tracker.gate.mode == "calibrada"
