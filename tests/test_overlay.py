"""O cursor-círculo precisa acompanhar o mouse (bug: ficava parado no centro)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint  # noqa: E402
from PySide6.QtGui import QCursor  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import ui  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _overlay(get_pos=None):
    ov = ui.CursorOverlay(lambda: ui.CursorState(active=True), get_pos)
    ov.timer.stop()  # o teste chama tick() na mão
    return ov


def test_follows_explicit_position(app):
    pos = [(500, 400)]
    ov = _overlay(lambda: pos[0])
    ov.tick()
    assert ov.isVisible()
    assert ov.pos() == QPoint(500 - ov.CX, 400 - ov.CY)
    for p in [(700, 300), (120, 900), (1500, 60)]:
        pos[0] = p
        ov.tick()
        ov.repaint()  # redesenhar não pode devolver o círculo pro lugar antigo
        assert ov.pos() == QPoint(p[0] - ov.CX, p[1] - ov.CY)
    ov.close()


def test_follows_real_cursor_via_qt(app):
    ov = _overlay()  # sem get_pos: usa QCursor.pos(), como no uso normal
    for p in [QPoint(300, 200), QPoint(800, 600)]:
        QCursor.setPos(p)
        if QCursor.pos() != p:
            pytest.skip("esta plataforma de teste não move o cursor")
        ov.tick()
        assert ov.pos() == p - QPoint(ov.CX, ov.CY)
    ov.close()


def test_moving_does_not_repaint_after_animation(app):
    # só acompanhar o cursor = mover a janela; redesenhar a cada tick custava caro
    pos = [(500, 400)]
    ov = _overlay(lambda: pos[0])
    ov.tick()
    ov.appear_t -= 5.0                 # animação de entrada já terminou
    ov.tick()
    calls = []
    ov.update = lambda *a: calls.append(1)
    for i in range(20):
        pos[0] = (500 + i * 7, 400 + i * 3)
        ov.tick()
    assert calls == []
    assert ov.pos() == QPoint(500 + 19 * 7 - ov.CX, 400 + 19 * 3 - ov.CY)
    ov.close()


def test_repaints_when_drawing_changes(app):
    state = ui.CursorState(active=True)
    ov = ui.CursorOverlay(lambda: state, lambda: (300, 300), shell_probe=lambda: False)
    ov.timer.stop()
    ov.tick()
    ov.appear_t -= 5.0
    ov.tick()
    calls = []
    ov.update = lambda *a: calls.append(1)
    state.pressed = "left"             # clique: tem animação
    ov.tick()
    assert calls
    ov.close()


def test_raises_to_top_only_near_taskbar(app, monkeypatch):
    raised = []
    monkeypatch.setattr(ui, "raise_to_top", lambda ws: raised.append(len(ws)))
    over = [False]
    ov = ui.CursorOverlay(lambda: ui.CursorState(active=True), lambda: (100, 100),
                          shell_probe=lambda: over[0])
    ov.timer.stop()
    ov.topmost_group = [ov]
    for _ in range(30):                # longe da barra: nenhuma chamada cara
        ov._shell_checked = 0.0
        ov.tick()
    assert raised == []
    over[0] = True                     # cursor sobre a barra de tarefas
    ov._shell_checked = 0.0
    ov.tick()
    assert raised
    ov.close()
