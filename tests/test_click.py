"""Onde o clique sai: no ponto mirado (mão parada) ou no ponto atual (mão em movimento)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from controller import ACTIVE, Controller, ControllerConfig, Rect  # noqa: E402
from gestures import PINCH_LEFT, READY  # noqa: E402

FPS = 30


class Mouse:
    def __init__(self):
        self.pos, self.events = None, []

    def move(self, x, y):
        self.pos = (x, y)

    def press(self, b):
        self.events.append(("press", self.pos))

    def release(self, b):
        self.events.append(("release", self.pos))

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


def test_click_while_moving_lands_on_current_position():
    # relato: "se eu tô mexendo e clico, ele grava uma posição e não a última"
    m, c, t = active()
    x = 320
    for _ in range(12):            # mão andando para a direita
        x += 6
        c.update(t, READY, (x, 240))
        t += 1 / FPS
    last = m.pos                   # onde o cursor estava quando fechei a pinça
    for _ in range(6):
        c.update(t, PINCH_LEFT, (x, 240))
        t += 1 / FPS
    press_pos = m.events[0][1]
    assert abs(press_pos[0] - last[0]) <= 3, (press_pos, last)   # sem "voltar" no caminho


def test_click_while_aiming_still_compensates_small_pinch_slip():
    m, c, t = active()
    for _ in range(15):            # mirando, mão parada
        c.update(t, READY, (330, 240))
        t += 1 / FPS
    aimed = m.pos
    for i in range(3):             # ao fechar a pinça a palma escorrega ~3 px
        c.update(t, READY, (330, 240 + i + 1))
        t += 1 / FPS
    for _ in range(6):
        c.update(t, PINCH_LEFT, (330, 243))
        t += 1 / FPS
    press_pos = m.events[0][1]
    assert abs(press_pos[1] - aimed[1]) <= 3, (press_pos, aimed)  # clica onde mirou
