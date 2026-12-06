"""Lupa: gesto "V", liga/desliga no controlador e a lente ampliando o fundo."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from controller import ACTIVE, IDLE, Controller, ControllerConfig, Rect  # noqa: E402
from gestures import LENS, PINCH_LEFT, READY, GestureClassifier  # noqa: E402
from test_hand_mouse import FIST_BENDS, MCPS, READY_BENDS, make_hand, ready_thumb  # noqa: E402

V_BENDS = {5: (5, 10, 5), 9: (5, 10, 8), 13: (85, 100, 60), 17: (85, 100, 60)}


# ------------------------------------------------------------------ gesto
def test_v_sign_is_lens():
    assert GestureClassifier().update(make_hand(V_BENDS, (0.0, 0.06, -0.03))) == LENS


def test_other_gestures_are_not_lens():
    pointing = {5: (5, 5, 5), 9: (85, 100, 60), 13: (85, 100, 60), 17: (85, 100, 60)}
    open_hand = {m: (5, 5, 5) for m in MCPS}
    for bends, thumb in ((pointing, (0.0, 0.06, -0.03)), (open_hand, (0.08, 0.05, 0.0)),
                         (FIST_BENDS, (0.0, 0.06, -0.03)), (READY_BENDS, ready_thumb())):
        assert GestureClassifier().update(make_hand(bends, thumb)) != LENS


# ------------------------------------------------------------- controlador
class Mouse:
    def __init__(self):
        self.events = []

    def move(self, x, y):
        pass

    def press(self, b):
        self.events.append(("press", b))

    def release(self, b):
        self.events.append(("release", b))

    def scroll_content(self, dx, dy):
        pass


def run(c, t, dur, pose, palm=(320, 240)):
    end = t + dur
    while t < end:
        c.update(t, pose, palm)
        t += 1 / 30
    return t


def make():
    return Controller(Mouse(), Rect(0, 0, 1920, 1080), (960, 540), 640, ControllerConfig())


def test_hold_v_toggles_once_then_needs_release():
    c = make()
    t = run(c, 0.0, 0.2, LENS)
    assert not c.lens_on              # ainda não segurou o suficiente
    t = run(c, t, 0.4, LENS)
    assert c.lens_on                  # ligou
    t = run(c, t, 2.0, LENS)
    assert c.lens_on                  # segurar mais não fica piscando
    t = run(c, t, 0.2, READY)         # soltou
    t = run(c, t, 0.6, LENS)
    assert not c.lens_on              # novo V: desligou


def test_v_in_idle_does_not_activate_mouse():
    c = make()
    run(c, 0.0, 1.0, LENS)
    assert c.lens_on and c.state == IDLE


def test_lens_survives_deactivation():
    c = make()
    t = run(c, 0.0, 0.7, READY)
    assert c.state == ACTIVE
    t = run(c, t, 0.6, LENS)
    assert c.lens_on
    run(c, t, 2.0, None, None)        # baixou a mão: modo mão desativa...
    assert c.state == IDLE and c.lens_on  # ...mas a lupa continua para ler


def test_v_releases_held_button():
    c = make()
    t = run(c, 0.0, 0.7, READY)
    t = run(c, t, 0.4, PINCH_LEFT)
    run(c, t, 0.2, LENS)
    assert c.mouse.events == [("press", "left"), ("release", "left")]


def test_toggle_lens_by_key():
    c = make()
    c.toggle_lens()
    assert c.lens_on


# --------------------------------------------------------------------- lente
pytest.importorskip("PySide6")
from PySide6.QtCore import QRectF  # noqa: E402
from PySide6.QtGui import QColor, QPainter, QPixmap  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import ui  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _desktop():
    """'Tela' de mentira: metade esquerda vermelha, metade direita azul."""
    pm = QPixmap(1000, 800)
    pm.fill(QColor(0, 0, 255))
    p = QPainter(pm)
    p.fillRect(0, 0, 500, 800, QColor(255, 0, 0))
    p.end()
    return pm


def test_lens_opens_follows_and_magnifies(app):
    desk, grabs = _desktop(), []

    def grab(rect: QRectF):
        grabs.append(rect)
        return desk.copy(rect.toRect())

    state = ui.CursorState(lens=True)
    pos = [(500, 400)]
    lens = ui.LensWindow(lambda: state, lambda: pos[0], radius=100, zoom=4.0, grab=grab)
    lens.timer.stop()
    lens.tick()
    assert lens.isVisible()
    r0, _ = lens.radius_alpha()
    assert r0 < 30                     # nasce do tamanho do cursor
    lens.open_t -= 1.0                 # pula a animação de abertura
    lens.tick()
    r, alpha = lens.radius_alpha()
    assert r == pytest.approx(100) and alpha == 1
    # zoom 4x com raio 100 -> captura 50x50 px ao redor do cursor
    assert grabs[-1].width() == pytest.approx(50)
    assert grabs[-1].center().x() == pytest.approx(500) and grabs[-1].center().y() == pytest.approx(400)
    # a lente desenha o fundo ampliado: na fronteira vermelho|azul, metade de cada
    img = lens.grab().toImage()
    s = lens.S
    left, right = img.pixelColor(s // 2 - 40, s // 2), img.pixelColor(s // 2 + 40, s // 2)
    assert left.red() > 200 and left.blue() < 60
    assert right.blue() > 200 and right.red() < 60
    # segue o cursor
    pos[0] = (200, 300)
    lens.tick()
    assert grabs[-1].center().x() == pytest.approx(200)
    assert lens.pos().x() == 200 - s // 2
    # desliga: encolhe e some
    state.lens = False
    lens.tick()
    lens.close_t -= 1.0
    lens.tick()
    assert not lens.isVisible()
    lens.close()


# ----------------------------------------------------- bordas e monitores
def _fake_screens():
    """Dois monitores lado a lado: esquerdo vermelho (0-500), direito azul (500-1000)."""
    from PySide6.QtCore import QRect

    def solid(color):
        def grab(x, y, w, h):
            pm = QPixmap(w, h)
            pm.fill(QColor(color))
            return pm
        return grab
    return [(QRect(0, 0, 500, 800), solid("red")), (QRect(500, 0, 500, 800), solid("blue"))]


def test_lens_stays_centered_at_bottom_edge(app):
    # cursor na última linha da tela (onde fica a barra de tarefas)
    out = ui.compose_grab(QRectF(200, 750, 100, 100), _fake_screens()).toImage()
    assert out.width() == 100 and out.height() == 100
    top, bottom = out.pixelColor(50, 20), out.pixelColor(50, 90)
    assert top.red() > 200            # parte dentro da tela: conteúdo de verdade
    assert bottom.red() < 60 and bottom.blue() < 60   # abaixo da tela: escuro
    assert out.pixelColor(50, 49).red() > 200  # o CENTRO é o ponto sob o cursor


def test_lens_across_two_monitors(app):
    out = ui.compose_grab(QRectF(450, 300, 100, 100), _fake_screens()).toImage()
    assert out.pixelColor(20, 50).red() > 200
    assert out.pixelColor(80, 50).blue() > 200


def test_lens_fully_inside_one_monitor_is_direct(app):
    out = ui.compose_grab(QRectF(100, 100, 50, 50), _fake_screens())
    assert out.width() == 50 and out.toImage().pixelColor(25, 25).red() > 200


# ------------------------------------------- setinha sobre a barra de tarefas
class FakeHider:
    enabled = True

    def __init__(self):
        self.hidden, self.log = False, []

    def hide(self):
        if not self.hidden:
            self.hidden = True
            self.log.append("hide")

    def restore(self, force=False):
        if self.hidden:
            self.hidden = False
            self.log.append("restore")


def test_system_cursor_reappears_over_taskbar(app):
    over = [False]
    hider = FakeHider()
    st = ui.CursorState(active=True)
    ov = ui.CursorOverlay(lambda: st, lambda: (100, 100), hider, shell_probe=lambda: over[0])
    ov.timer.stop()
    ov.tick()
    assert hider.hidden                 # círculo ativo: setinha escondida
    over[0] = True                      # cursor foi para a barra de tarefas
    ov._shell_checked = 0.0
    ov.tick()
    assert not hider.hidden             # setinha volta
    over[0] = False                     # saiu da barra
    ov._shell_checked = 0.0
    ov.tick()
    assert hider.hidden
    st.active = False                   # desativou: setinha volta de vez
    ov.tick()
    assert hider.log == ["hide", "restore", "hide", "restore"]
    ov.close()


def test_raise_to_top_is_harmless_off_windows(app):
    ui.raise_to_top([None])  # no-op fora do Windows; não pode quebrar
