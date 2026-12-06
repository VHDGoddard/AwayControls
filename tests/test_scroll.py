"""Rolagem com o punho: agarrar e arrastar o conteúdo (como no celular)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from controller import ACTIVE, Controller, ControllerConfig, Rect  # noqa: E402
from gestures import FIST, PINCH_LEFT, READY  # noqa: E402


class Mouse:
    def __init__(self):
        self.pos, self.events, self.scroll_log = None, [], []

    def move(self, x, y):
        self.pos = (x, y)

    def press(self, b):
        self.events.append(("press", b))

    def release(self, b):
        self.events.append(("release", b))

    def scroll_content(self, dx, dy):
        self.scroll_log.append((dx, dy))

    @property
    def scrolled(self):
        return tuple(np.sum(self.scroll_log, axis=0)) if self.scroll_log else (0.0, 0.0)


FPS = 30


def make(**kw):
    m = Mouse()
    c = Controller(m, Rect(0, 0, 1920, 1080), (960, 540), 640, ControllerConfig(**kw))
    t = 0.0
    while t < 0.6:  # ativa
        c.update(t, READY, (320, 240))
        t += 1 / FPS
    assert c.state == ACTIVE
    return m, c, t


def run(c, t, dur, pose, palm):
    end = t + dur
    while t < end:
        c.update(t, pose, palm(t) if callable(palm) else palm)
        t += 1 / FPS
    return t


def test_drag_down_moves_content_down_vertical_only():
    m, c, t = make()
    cursor = m.pos
    rng = np.random.default_rng(0)
    t0 = t
    # punho descendo 40 px na câmera em 0,6 s, com tremor lateral
    t = run(c, t, 0.6, FIST, lambda tt: (320 + rng.normal(0, 2), 240 + 40 * min(1, (tt - t0) / 0.6)))
    sx, sy = m.scrolled
    assert sy > 150, sy          # conteúdo desceu (40 px * ganho ~6,7 - zona morta)
    assert sx == 0               # eixo travado na vertical: tremor lateral não rola pro lado
    assert c.scroll_axis == "y"
    assert m.pos == cursor       # o cursor não anda enquanto rola


def test_drag_sideways_scrolls_horizontally():
    m, c, t = make()
    t0 = t
    # movimento lateral DELIBERADO (~12 cm): aí sim é rolagem horizontal
    t = run(c, t, 0.6, FIST, lambda tt: (320 - 80 * min(1, (tt - t0) / 0.6), 240))
    sx, sy = m.scrolled
    assert sx < -150 and sy == 0  # mão pra esquerda: conteúdo vai pra esquerda


def test_follows_hand_back_and_forth_like_a_grab():
    m, c, t = make()
    t0 = t
    t = run(c, t, 0.5, FIST, lambda tt: (320, 240 + 30 * min(1, (tt - t0) / 0.5)))
    down = m.scrolled[1]
    t1 = t
    t = run(c, t, 0.8, FIST, lambda tt: (320, 270 - 30 * min(1, (tt - t1) / 0.5)))
    assert down > 60
    assert abs(m.scrolled[1]) < 60  # voltou a mão pro lugar: o conteúdo voltou junto


def test_still_fist_does_not_scroll():
    m, c, t = make()
    rng = np.random.default_rng(1)
    run(c, t, 1.0, FIST, lambda tt: (320 + rng.normal(0, 1.5), 240 + rng.normal(0, 1.5)))
    assert m.scroll_log == []


def test_inertia_after_fast_release_then_stops():
    m, c, t = make()
    t0 = t
    t = run(c, t, 0.25, FIST, lambda tt: (320, 240 + 200 * (tt - t0)))  # puxão rápido
    during = m.scrolled[1]
    t = run(c, t, 0.4, READY, (320, 290))  # solta
    after = m.scrolled[1]
    assert after > during + 30  # continuou deslizando depois de soltar
    run(c, t, 2.0, READY, (320, 290))
    assert not c.coasting       # e freou sozinha


def test_slow_release_has_no_inertia():
    m, c, t = make()
    t0 = t
    t = run(c, t, 1.5, FIST, lambda tt: (320, 240 + 15 * (tt - t0)))  # bem devagar
    during = m.scrolled[1]
    run(c, t, 0.5, READY, (320, 262))
    assert m.scrolled[1] == during


def test_no_inertia_option():
    m, c, t = make(scroll_inertia=False)
    t0 = t
    t = run(c, t, 0.25, FIST, lambda tt: (320, 240 + 200 * (tt - t0)))
    during = m.scrolled[1]
    run(c, t, 0.5, READY, (320, 290))
    assert m.scrolled[1] == during


def test_invert():
    m, c, t = make(scroll_invert=True)
    t0 = t
    run(c, t, 0.6, FIST, lambda tt: (320, 240 + 40 * min(1, (tt - t0) / 0.6)))
    assert m.scrolled[1] < -150


def test_closing_hand_through_pinch_does_not_click():
    # caminho PRONTO -> (polegar passa pelo indicador) -> punho: não pode clicar
    m, c, t = make()
    t = run(c, t, 1.5 / FPS, PINCH_LEFT, (320, 240))  # 2 quadros de "pinça" de passagem
    run(c, t, 0.5, FIST, (320, 240))
    assert m.events == []


def test_quick_tap_still_clicks():
    m, c, t = make()
    t = run(c, t, 1.5 / FPS, PINCH_LEFT, (320, 240))  # toque rápido (~50 ms)
    run(c, t, 0.3, READY, (320, 240))
    assert m.events == [("press", "left"), ("release", "left")]


def test_fist_while_dragging_releases_instead_of_scrolling():
    m, c, t = make()
    t = run(c, t, 0.4, PINCH_LEFT, (320, 240))
    assert m.events == [("press", "left")]
    run(c, t, 0.4, FIST, (320, 260))
    assert m.events[-1] == ("release", "left")
    assert c.pressed is None


def test_linux_scroll_sender_steps():
    import hand_mouse

    class Fallback:
        def __init__(self):
            self.calls = []

        def scroll(self, dx, dy):
            self.calls.append((dx, dy))

    if sys.platform in ("win32", "darwin"):
        return
    fb = Fallback()
    s = hand_mouse._ScrollSender(fb)
    s.scroll(0, 130)   # conteúdo desce 130 px -> 2 degraus "pra cima"
    s.scroll(0, 0)
    assert fb.calls == [(0, 2)]


# ---------------------------------- prioridade da vertical (relato de uso real)
def test_arm_drifting_sideways_first_still_scrolls_vertically():
    # o braço "escorrega" ~4 cm pro lado no começo e só depois desce
    m, c, t = make()
    t0 = t
    def hand(tt):
        e = tt - t0
        return (320 + 25 * min(1, e / 0.2), 240 + (60 * min(1, (e - 0.2) / 0.5) if e > 0.2 else 0))
    run(c, t, 0.9, FIST, hand)
    assert c.scroll_axis == "y" or m.scrolled[1] > 150
    assert m.scrolled[0] == 0 and m.scrolled[1] > 150


def test_diagonal_counts_as_vertical():
    m, c, t = make()
    t0 = t
    run(c, t, 0.6, FIST, lambda tt: (320 + 40 * min(1, (tt - t0) / 0.6), 240 + 50 * min(1, (tt - t0) / 0.6)))
    assert m.scrolled[0] == 0 and m.scrolled[1] > 100


def test_horizontal_can_be_disabled():
    m, c, t = make(scroll_horizontal=False)
    t0 = t
    run(c, t, 0.6, FIST, lambda tt: (320 - 80 * min(1, (tt - t0) / 0.6), 240 + 10 * min(1, (tt - t0) / 0.6)))
    assert m.scrolled[0] == 0


# ------------------------------------------- perder a mão sem teleportar o cursor
def _active_ctrl():
    m, c, t = make()
    t = run(c, t, 0.4, READY, (320, 240))
    return m, c, t


def test_hand_lost_and_found_elsewhere_does_not_teleport():
    m, c, t = _active_ctrl()
    before = m.pos
    t = run(c, t, 0.2, None, None)               # perdeu a mão (borrão)
    t = run(c, t, 0.1, READY, (500, 100))        # reapareceu longe
    assert abs(m.pos[0] - before[0]) < 30 and abs(m.pos[1] - before[1]) < 30
    run(c, t, 0.4, READY, (520, 100))            # e segue normal a partir dali
    assert m.pos[0] > before[0] + 60


def test_single_glitch_frame_is_ignored():
    m, c, t = _active_ctrl()
    before = m.pos
    c.update(t, READY, (600, 50))                # 1 quadro com a mão "errada" lá longe
    t += 1 / FPS
    run(c, t, 0.2, READY, (600, 50))
    assert abs(m.pos[0] - before[0]) < 30 and abs(m.pos[1] - before[1]) < 30


def test_fast_move_survives_gesture_flicker():
    # movimento rápido em que o borrão faz o gesto "piscar" OTHER em alguns quadros
    from gestures import OTHER
    m, c, t = _active_ctrl()
    start_x = m.pos[0]
    for i in range(15):
        pose = OTHER if i % 4 == 2 else READY
        c.update(t, pose, (320 + i * 8, 240))
        t += 1 / FPS
    assert m.pos[0] - start_x > 300              # o cursor acompanhou o movimento todo
