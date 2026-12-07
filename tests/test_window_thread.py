"""Regressão: arrastar a própria janela do app com o clique do hand tracking.

No Windows, apertar o botão na barra de título prende a thread da interface
num loop do sistema até o botão ser solto. Se o rastreamento rodasse nessa
mesma thread, ninguém soltaria o botão e o app travava. Aqui a thread
principal fica presa enquanto o botão está apertado, como no Windows.
"""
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
from controller import Controller, ControllerConfig, Rect  # noqa: E402
from gestures import PINCH_LEFT, READY  # noqa: E402


class FakeCap:
    def read(self):
        time.sleep(1 / 60)
        return True, np.zeros((48, 64, 3), np.uint8)

    def release(self):
        pass


class FakeLandmarker:
    """Sempre 'vê' uma mão (os pontos não importam: o classificador é roteirizado)."""

    def detect_for_video(self, image, ts):
        pts = [SimpleNamespace(x=0.5 + i * 0.01, y=0.5 + (i % 4) * 0.01, z=0.0) for i in range(21)]
        return SimpleNamespace(hand_landmarks=[pts], hand_world_landmarks=[pts])


class ScriptedClassifier:
    name = "roteiro"

    def __init__(self):
        self.t0 = None

    def update(self, f):
        if self.t0 is None:
            self.t0 = time.perf_counter()
        dt = time.perf_counter() - self.t0
        return PINCH_LEFT if 0.8 < dt < 1.4 else READY

    def reset(self):
        pass


class ModalMouse:
    def __init__(self):
        self.held = threading.Event()
        self.events = []

    def move(self, x, y):
        pass

    def press(self, b):
        self.events.append(("press", b))
        self.held.set()

    def release(self, b):
        self.events.append(("release", b))
        self.held.clear()


def test_dragging_own_window_does_not_freeze():
    mouse = ModalMouse()
    ctrl = Controller(mouse, Rect(0, 0, 1920, 1080), (960, 540), 64, ControllerConfig())
    args = SimpleNamespace(no_preview=False, debug=True)
    tracker = hand_mouse.Tracker(args, FakeCap(), FakeLandmarker(), ScriptedClassifier(), ctrl, None, (64, 48))
    worker = threading.Thread(target=tracker.run, daemon=True)
    worker.start()

    start, deadlock = time.perf_counter(), False
    while time.perf_counter() - start < 2.5:  # "thread da interface"
        t = time.perf_counter()
        while mouse.held.is_set():  # loop modal do Windows
            if time.perf_counter() - t > 5:
                deadlock = True
                break
            time.sleep(0.005)
        if deadlock:
            break
        time.sleep(0.015)
    tracker.stop.set()
    worker.join(timeout=5)

    assert tracker.error is None
    assert not deadlock, "a interface travou esperando o botão ser solto"
    assert mouse.events == [("press", "left"), ("release", "left")]
    frame, fid = tracker.latest()
    assert frame is not None and fid > 0


def test_threaded_camera_always_returns_newest_frame():
    class Counter:
        def __init__(self):
            self.n = 0

        def read(self):
            time.sleep(0.005)
            self.n += 1
            return True, self.n

        def release(self):
            pass

    cam = hand_mouse.ThreadedCamera(Counter())
    ok, first = cam.read()
    time.sleep(0.1)  # "processamento lento": vários frames chegam nesse meio-tempo
    ok2, newest = cam.read()
    cam.release()
    assert ok and ok2
    assert newest - first > 5  # pulou os frames velhos em vez de entregar atrasado


def test_threaded_camera_reports_real_fps():
    class Slow:  # webcam entregando ~15 fps (pouca luz)
        def read(self):
            time.sleep(1 / 15)
            return True, 0

        def release(self):
            pass

    cam = hand_mouse.ThreadedCamera(Slow())
    time.sleep(1.8)
    fps = cam.fps
    cam.release()
    assert fps is not None and 12 < fps < 17
