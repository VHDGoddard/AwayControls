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
