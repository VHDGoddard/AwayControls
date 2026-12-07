"""Cursor suave: o cursor desliza entre os quadros da câmera em vez de "pular"."""
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from smoothing import SmoothCursor  # noqa: E402


class Inner:
    def __init__(self):
        self.lock = threading.Lock()
        self.log = []      # ("move", x, y) / ("press", b) / ("release", b)

    def move(self, x, y):
        with self.lock:
            self.log.append(("move", x, y))

    def press(self, b):
        with self.lock:
            self.log.append(("press", b))

    def release(self, b):
        with self.lock:
            self.log.append(("release", b))

    def scroll_content(self, dx, dy):
        pass

    def position(self):
        return (0, 0)

    def moves(self):
        with self.lock:
            return [(e[1], e[2]) for e in self.log if e[0] == "move"]


def _sweep(fps, frames=20, step=12):
    """Câmera a `fps` mandando a mão em linha reta, `step` px por quadro."""
    inner = Inner()
    sc = SmoothCursor(inner, rate_hz=240)
    for i in range(frames + 1):
        sc.move(100 + i * step, 300)
        time.sleep(1 / fps)
    time.sleep(0.15)
    sc.close()
    return inner.moves()


def test_glides_between_camera_frames_at_30fps():
    moves = _sweep(30)
    xs = [x for x, _ in moves]
    assert len(moves) > 4 * 21                    # bem mais atualizações que quadros
    steps = [b - a for a, b in zip(xs, xs[1:])]
    assert max(steps) <= 6                         # sem "degraus" de 12 px de quadro em quadro
    assert all(s >= 0 for s in steps)              # sempre para frente, sem tremer para trás
    assert moves[-1] == (100 + 20 * 12, 300)       # termina exatamente no alvo


def test_glides_even_with_slow_15fps_camera():
    moves = _sweep(15, frames=10, step=20)
    xs = [x for x, _ in moves]
    steps = [b - a for a, b in zip(xs, xs[1:])]
    assert max(steps) <= 6                         # 20 px por quadro viram vários passos pequenos
    assert moves[-1] == (300, 300)


def test_click_happens_exactly_at_target():
    inner = Inner()
    sc = SmoothCursor(inner)
    sc.move(100, 100)
    time.sleep(0.05)
    sc.move(400, 250)          # alvo novo, ainda deslizando...
    sc.press("left")           # ...clicou: precisa sair em (400, 250)
    sc.release("left")
    sc.close()
    i = inner.log.index(("press", "left"))
    assert inner.log[i - 1] == ("move", 400, 250)


def test_first_position_is_immediate():
    inner = Inner()
    sc = SmoothCursor(inner)
    sc.move(960, 540)
    assert inner.moves() == [(960, 540)]
    sc.close()


def test_idle_cursor_sends_nothing():
    # parado no alvo: não fica reenviando posição (não briga com o mouse físico)
    inner = Inner()
    sc = SmoothCursor(inner)
    sc.move(10, 10)
    time.sleep(0.1)
    n = len(inner.moves())
    time.sleep(0.2)
    assert len(inner.moves()) == n
    sc.close()


def test_does_not_lag_behind_after_hand_was_almost_still():
    """Bug relatado: com a mão quase parada, as posições chegam espaçadas e o
    deslize ficava lento; ao acelerar, o cursor ficava para trás e depois
    "andava sozinho". O atraso tem que continuar pequeno."""
    inner = Inner()
    sc = SmoothCursor(inner, rate_hz=240)
    x = 100
    for _ in range(6):                 # mão quase parada: 1 posição nova a cada 150 ms
        x += 1
        sc.move(x, 300)
        time.sleep(0.15)
    lags = []
    for _ in range(15):                # movimento rápido a 30 fps, 20 px por quadro
        target_before = x
        x += 20
        lags.append(target_before - inner.moves()[-1][0])  # quanto falta do alvo anterior
        sc.move(x, 300)
        time.sleep(1 / 30)
    t_stop = time.perf_counter()
    while inner.moves()[-1][0] != x and time.perf_counter() - t_stop < 1:
        time.sleep(0.002)
    settle = time.perf_counter() - t_stop
    sc.close()
    assert max(lags[3:]) <= 8, lags    # chega (quase) no alvo antes do próximo quadro
    assert settle <= 0.06, settle      # parou a mão: o cursor para logo, não "anda sozinho"
