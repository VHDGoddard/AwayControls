"""Gesto "piscando" por borrão: a mão é detectada o tempo todo, mas em alguns
quadros não parece o gesto PRONTO. O cursor tem que continuar seguindo."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from controller import ACTIVE, Controller, ControllerConfig, Rect  # noqa: E402
from gestures import OTHER, READY  # noqa: E402

FPS = 30


class Mouse:
    def __init__(self):
        self.pos, self.log = None, []

    def move(self, x, y):
        self.pos = (x, y)
        self.log.append((x, y))

    def press(self, b):
        pass

    def release(self, b):
        pass

    def scroll_content(self, dx, dy):
        pass


def active():
    m = Mouse()
    c = Controller(m, Rect(0, 0, 1920, 1080), (960, 540), 640, ControllerConfig())
    t = 0.0
    while t < 0.8:
        c.update(t, READY, (320, 240))
        t += 1 / FPS
    assert c.state == ACTIVE
    return m, c, t


def sweep(c, t, poses, step=6):
    """Mão andando para a direita `step` px por quadro, com os gestos dados."""
    x = 320
    for pose in poses:
        x += step
        c.update(t, pose, (x, 240))
        t += 1 / FPS
    return t


def test_one_frame_flicker_does_not_make_a_jump():
    m, c, t = active()
    m.log.clear()
    sweep(c, t, [READY] * 6 + [OTHER] + [READY] * 6)
    xs = [x for x, _ in m.log]
    steps = [b - a for a, b in zip(xs, xs[1:])]
    # sem a correção, o quadro "OTHER" ficava parado e o seguinte andava o dobro
    assert max(steps) <= 1.6 * sorted(steps)[len(steps) // 2], steps


def test_short_flicker_does_not_stop_the_cursor():
    m, c, t = active()
    start = m.pos[0]
    # borrão: 4 quadros seguidos (~0,13 s) sem cara de PRONTO, mão andando
    sweep(c, t, [READY] * 3 + [OTHER] * 4 + [READY] * 3, step=10)
    # tem que ter acompanhado o movimento todo (10 quadros * 10 px * ganho ~6,7)
    assert m.pos[0] - start > 500


def test_real_gesture_change_still_pauses():
    # mudou de gesto de verdade (mão aberta por bem mais que a tolerância): para
    m, c, t = active()
    t = sweep(c, t, [OTHER] * 9, step=0)        # 0,3 s de outro gesto, parado
    pos = m.pos
    for i in range(10):                          # agora mexe com a mão aberta
        c.update(t, OTHER, (320 + i * 15, 240))
        t += 1 / FPS
    assert m.pos == pos
