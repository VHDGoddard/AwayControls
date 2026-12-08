"""Interface em Qt: janela da câmera + cursor em círculo, animado, por cima de tudo.

O cursor é uma janelinha transparente, sempre no topo e que deixa os cliques
passarem ("click-through"), que segue a posição do mouse:

  aparece   -> fade in + o círculo cresce e depois encolhe até o tamanho de cursor
  clique    -> o círculo "afunda" como um botão e solta uma onda
  ícone     -> à direita do círculo: ponteiro, clique esquerdo, clique direito ou arrastar
  some      -> fade out expandindo
  lupa ("V") -> o círculo cresce e vira uma lente que amplia o que está atrás

No Windows o cursor do sistema fica invisível enquanto o modo mão está ativo
(o círculo vira o cursor) e volta ao normal ao desativar ou fechar o app.
"""
from __future__ import annotations

import atexit
import math
import signal
import sys
import time
from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import (QColor, QCursor, QGuiApplication, QImage, QPainter, QPainterPath, QPen, QPixmap,
                           QPolygonF, QRadialGradient)
from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget

# Métricas da interface, mostradas no --debug (atualizações/s do círculo e custo).
UI_STATS: dict[str, float] = {}

ACCENT = {"left": QColor(64, 156, 255), "right": QColor(255, 146, 64), "scroll": QColor(176, 112, 255),
          "voice": QColor(240, 60, 70)}


@dataclass
class CursorState:
    active: bool = False
    pressed: str | None = None   # "left" / "right" / None
    dragging: bool = False
    scrolling: bool = False      # punho fechado agarrando a página
    scroll_axis: str | None = None  # "x", "y" ou None (decidindo)
    lens: bool = False           # lupa ligada (independe de "active")
    voice: str | None = None     # ditado: "gravando" / "transcrevendo" / None


def _clamp01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def _ease_out(x: float) -> float:
    return 1 - (1 - _clamp01(x)) ** 3


def _smooth(x: float) -> float:
    x = _clamp01(x)
    return x * x * (3 - 2 * x)


# ------------------------------------------------------------------ Windows
class SystemCursorHider:
    """Deixa o cursor do Windows invisível e depois restaura o tema do usuário."""

    # OCR_NORMAL, IBEAM, WAIT, CROSS, UP, SIZENWSE, SIZENESW, SIZEWE, SIZENS,
    # SIZEALL, NO, HAND, APPSTARTING, HELP
    CURSOR_IDS = (32512, 32513, 32514, 32515, 32516, 32642, 32643, 32644, 32645,
                  32646, 32648, 32649, 32650, 32651)

    def __init__(self, enabled: bool):
        self.enabled = enabled and sys.platform == "win32"
        self.hidden = False
        if self.enabled:
            import ctypes
            from ctypes import wintypes
            u = ctypes.windll.user32
            u.CreateCursor.restype = wintypes.HANDLE
            u.CreateCursor.argtypes = [wintypes.HINSTANCE, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
            u.CopyImage.restype = wintypes.HANDLE
            u.CopyImage.argtypes = [wintypes.HANDLE, ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
            u.SetSystemCursor.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            u.SystemParametersInfoW.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint]
            self._u = u
            and_mask = (ctypes.c_ubyte * 128)(*([0xFF] * 128))  # tudo transparente
            xor_mask = (ctypes.c_ubyte * 128)()
            self._blank = u.CreateCursor(None, 0, 0, 32, 32, and_mask, xor_mask)
            self.restore(force=True)  # se o app caiu antes com o cursor escondido
            atexit.register(self.restore)

    def hide(self) -> None:
        if self.enabled and not self.hidden and self._blank:
            for cid in self.CURSOR_IDS:
                # SetSystemCursor destrói o handle recebido, então passa uma cópia
                self._u.SetSystemCursor(self._u.CopyImage(self._blank, 2, 0, 0, 0), cid)
            self.hidden = True

    def restore(self, force: bool = False) -> None:
        if self.enabled and (self.hidden or force):
            self._u.SystemParametersInfoW(0x57, 0, None, 0)  # SPI_SETCURSORS: recarrega o tema
            self.hidden = False


def exclude_from_capture(widget: QWidget, exclude: bool = True) -> bool:
    """Tira (ou devolve) a janela das capturas de tela: prints, gravações, OBS, Discord...

    A lente PRECISA ficar fora (ela se mostra copiando a tela; sem isso "filmaria" a
    si mesma). Windows 10 2004+: SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE / WDA_NONE).
    macOS: NSWindow.sharingType = none / readOnly. Outros sistemas: não suportado.
    """
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes
            fn = ctypes.windll.user32.SetWindowDisplayAffinity
            fn.argtypes = [wintypes.HWND, wintypes.DWORD]
            return bool(fn(int(widget.winId()), 0x11 if exclude else 0x0))
        if sys.platform == "darwin":
            import objc
            view = objc.objc_object(c_void_p=int(widget.winId()))
            view.window().setSharingType_(0 if exclude else 1)  # NSWindowSharingNone / ReadOnly
            return True
    except Exception as e:
        print(f"[aviso] não consegui mudar a janela nas capturas de tela ({e})")
    return False


# Janelas do próprio Windows que ficam numa "camada" acima de qualquer app
# comum (Menu Iniciar, Pesquisa, painéis rápidos) ou que disputam o topo (barra
# de tarefas). Sobre elas, a setinha do sistema volta a aparecer, para você
# nunca ficar sem cursor.
SHELL_CLASSES = {"Shell_TrayWnd", "Shell_SecondaryTrayWnd", "NotifyIconOverflowWindow",
                 "TopLevelWindowForOverflowXamlIsland", "Windows.UI.Core.CoreWindow",
                 "XamlExplorerHostIslandWindow", "Xaml_WindowedPopupClass"}
SHELL_PROCESSES = {"startmenuexperiencehost.exe", "searchhost.exe", "searchapp.exe",
                   "shellexperiencehost.exe", "shellhost.exe"}


def shell_window_under_cursor() -> bool:
    """Windows: o cursor está sobre a barra de tarefas, o Menu Iniciar ou algo do tipo?"""
    if sys.platform != "win32":
        return False
    import ctypes
    import os
    from ctypes import wintypes
    u, k = ctypes.windll.user32, ctypes.windll.kernel32
    # tipos explícitos: em Python 64 bits, sem isso os "handles" podem ser cortados
    u.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    u.WindowFromPoint.restype = wintypes.HWND
    u.WindowFromPoint.argtypes = [wintypes.POINT]
    u.GetAncestor.restype = wintypes.HWND
    u.GetAncestor.argtypes = [wintypes.HWND, ctypes.c_uint]
    u.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    u.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    k.OpenProcess.restype = wintypes.HANDLE
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                             ctypes.POINTER(wintypes.DWORD)]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    pt = wintypes.POINT()
    u.GetCursorPos(ctypes.byref(pt))
    hwnd = u.WindowFromPoint(pt)
    if not hwnd:
        return False
    root = u.GetAncestor(hwnd, 2) or hwnd  # GA_ROOT
    buf = ctypes.create_unicode_buffer(256)
    u.GetClassNameW(root, buf, 256)
    if buf.value in SHELL_CLASSES:
        return True
    pid = wintypes.DWORD()
    u.GetWindowThreadProcessId(root, ctypes.byref(pid))
    h = k.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    try:
        size = wintypes.DWORD(512)
        path = ctypes.create_unicode_buffer(512)
        if k.QueryFullProcessImageNameW(h, 0, path, ctypes.byref(size)):
            return os.path.basename(path.value).lower() in SHELL_PROCESSES
    finally:
        k.CloseHandle(h)
    return False


def raise_to_top(widgets) -> None:
    """Windows: recoloca as janelas no topo da camada "sempre no topo".

    A barra de tarefas também é "sempre no topo" e, ao ser usada, passa na
    frente de todo mundo. Chamado várias vezes por segundo. Só mexe na ordem
    (SWP_NOMOVE | SWP_NOSIZE): a posição continua sendo do Qt.
    """
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes
    fn = ctypes.windll.user32.SetWindowPos
    fn.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                   ctypes.c_uint]
    for w in widgets:  # o último da lista fica por cima
        if w is not None and w.isVisible():
            fn(int(w.winId()), wintypes.HWND(-1), 0, 0, 0, 0,  # HWND_TOPMOST
               0x0001 | 0x0002 | 0x0010 | 0x0200)  # NOSIZE | NOMOVE | NOACTIVATE | NOOWNERZORDER


# ------------------------------------------------------------------- cursor
class CursorOverlay(QWidget):
    W, H = 150, 110        # tamanho da janelinha (px lógicos)
    CX, CY = 55, 55        # onde fica o "ponto quente" do cursor dentro dela
    RADIUS = 11            # raio do cursor em repouso
    BIG = 42               # raio máximo na animação de entrada
    APPEAR, VANISH = 0.6, 0.25

    SHELL_CHECK_EVERY = 0.1  # s

    def __init__(self, get_state: Callable[[], CursorState], get_pos: Callable[[], tuple] | None = None,
                 hider: SystemCursorHider | None = None, shell_probe: Callable[[], bool] | None = None,
                 capture_visible: bool = True):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                         | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.resize(self.W, self.H)
        self.get_state, self.get_pos, self.hider = get_state, get_pos, hider
        self.shown = False
        self.appear_t: float | None = None
        self.vanish_t: float | None = None
        self.press_amt = 0.0
        self.press_color = ACCENT["left"]
        self.icon = "pointer"
        self.ripples: list[tuple[float, QColor]] = []
        self.last_pressed: str | None = None
        self.last_tick = time.perf_counter()
        self.now = self.last_tick
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(15)
        # Aparecer em gravações/lives (OBS, Discord...). Com a lente ligada o círculo sai
        # da captura (senão apareceria ampliado DENTRO da lente) e a setinha do sistema
        # volta, para quem assiste não ficar sem cursor; ela não aparece na lente, porque
        # a cópia da tela que a lente usa não inclui o cursor do sistema.
        self.capture_visible = capture_visible
        self._excluded: bool | None = None  # estado atual na captura (None = ainda não aplicado)
        self._lens_on = False
        self.shell_probe = shell_probe if shell_probe is not None else shell_window_under_cursor
        self.over_shell = False
        self._shell_checked = 0.0
        # janelas a devolver para o topo quando a barra de tarefas passar na frente
        self.topmost_group: list[QWidget] = []
        self._last_raise = 0.0
        self._last_icon = None
        self.voice_state: str | None = None

    def _sync_system_cursor(self, now: float, force: bool = False) -> None:
        """Perto da barra de tarefas / Menu Iniciar: mostra a setinha do sistema e
        devolve o topo às sobreposições. Longe deles não faz nada caro.

        (Antes, as janelas eram recolocadas no topo 20x/s O TEMPO TODO; no Windows
        isso faz o compositor reprocessar as sobreposições e deixava tudo travado.)
        """
        if force or now - self._shell_checked >= self.SHELL_CHECK_EVERY:
            self._shell_checked = now
            try:
                self.over_shell = bool(self.shell_probe())
            except Exception:
                self.over_shell = False
        if self.over_shell and self.topmost_group and (force or now - self._last_raise >= 0.1):
            self._last_raise = now
            raise_to_top(self.topmost_group)
        if not self.hider or not self.hider.enabled:
            return
        if self.over_shell or (self._lens_on and self.capture_visible):
            self.hider.restore()
        else:
            self.hider.hide()

    def _sync_capture(self) -> None:
        want = (not self.capture_visible) or self._lens_on
        if want != self._excluded:
            exclude_from_capture(self, want)
            self._excluded = want

    def showEvent(self, event) -> None:
        self._sync_capture()
        super().showEvent(event)

    # -------------------------------------------------------------- estado
    def tick(self) -> None:
        t_start = time.perf_counter()
        now = time.perf_counter()
        dt, self.last_tick, self.now = now - self.last_tick, now, now
        if 0 < dt < 0.5:
            UI_STATS["ui_hz"] = 0.9 * UI_STATS.get("ui_hz", 1 / dt) + 0.1 / dt
        self._tick(now, dt)
        UI_STATS["ui_ms"] = 0.9 * UI_STATS.get("ui_ms", 0.0) + 0.1 * (time.perf_counter() - t_start) * 1000

    def _tick(self, now: float, dt: float) -> None:
        st = self.get_state()
        visible = st.active or st.voice is not None  # ditando: mostra o cursor mesmo com o modo mão parado
        self.voice_state = st.voice
        if st.lens != self._lens_on:
            self._lens_on = st.lens
            if self.shown:
                self._sync_capture()
                self._sync_system_cursor(now, force=True)

        if visible and (not self.shown or self.vanish_t is not None):
            if not self.shown:
                self.appear_t = now
            self.vanish_t = None
            self.shown = True
            self._place()
            self.show()
            self._sync_system_cursor(now, force=True)
        elif not visible and self.shown and self.vanish_t is None:
            self.vanish_t = now
            if self.hider:
                self.hider.restore()
        if self.vanish_t is not None and now - self.vanish_t > self.VANISH:
            self.hide()
            self.shown, self.vanish_t = False, None
            self.ripples.clear()
        if not self.shown:
            return

        holding = st.pressed or ("scroll" if st.scrolling else None)
        if holding and holding != self.last_pressed:
            self.press_color = ACCENT.get(holding, ACCENT["left"])
            self.ripples.append((now, self.press_color))
        self.last_pressed = holding
        target = 1.0 if holding else 0.0
        pressing = abs(target - self.press_amt) > 0.002
        self.press_amt = (self.press_amt + (target - self.press_amt) * (1 - math.exp(-dt * 22))
                          if pressing else target)
        if st.voice:
            self.icon = "mic" if st.voice == "gravando" else "thinking"
        elif st.scrolling:
            self.icon = {"x": "scroll_x", "y": "scroll_y"}.get(st.scroll_axis or "", "grab")
        else:
            self.icon = "drag" if st.dragging else (st.pressed or "pointer")
        self.ripples = [(t0, c) for t0, c in self.ripples if now - t0 < 0.45]
        if self.vanish_t is None:
            self._sync_system_cursor(now)
        self._place()
        # Só redesenha quando o DESENHO muda (animação, clique, ícone). Para só
        # acompanhar o cursor basta mover a janela: redesenhar a cada tick custava caro.
        animating = (self.appear_t is not None and now - self.appear_t < self.APPEAR + 0.4) \
            or self.vanish_t is not None or self.ripples or pressing or st.voice is not None
        if animating or self.icon != self._last_icon:
            self._last_icon = self.icon
            self.update()

    def _cursor_pos(self) -> QPoint:
        """Posição do cursor em coordenadas LÓGICAS do Qt.

        Sem get_pos, pergunta ao próprio Qt (QCursor.pos), que já converte a
        escala de cada monitor (125%, 150%...). Mover a janela por fora do Qt
        (API do Windows) não funciona: janelas transparentes são redesenhadas
        na posição que o Qt conhece, e o círculo voltava para o centro.
        """
        if self.get_pos is None:
            return QCursor.pos()
        x, y = self.get_pos()
        return QPoint(int(x), int(y))

    def _place(self) -> None:
        try:
            p = self._cursor_pos()
        except Exception:
            return
        target = QPoint(p.x() - self.CX, p.y() - self.CY)
        if self.pos() != target:
            self.move(target)

    # --------------------------------------------------------------- desenho
    def _radius_alpha(self) -> tuple[float, float]:
        now = self.now
        a_dt = now - (self.appear_t or now)
        if a_dt < 0.3:
            r = self.BIG * _ease_out(a_dt / 0.3)
        else:
            r = self.BIG + (self.RADIUS - self.BIG) * _smooth((a_dt - 0.3) / (self.APPEAR - 0.3))
        alpha = _clamp01(a_dt / 0.25)
        if self.vanish_t is not None:
            v = _clamp01((now - self.vanish_t) / self.VANISH)
            alpha *= 1 - v
            r *= 1 + 0.6 * v
        return r, alpha

    def paintEvent(self, _event) -> None:
        t_start = time.perf_counter()
        self._paint()
        UI_STATS["pintura_ms"] = 0.9 * UI_STATS.get("pintura_ms", 0.0) + 0.1 * (time.perf_counter() - t_start) * 1000

    def _paint(self) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r, alpha = self._radius_alpha()
        c = QPointF(self.CX, self.CY)
        press = self.press_amt

        for t0, color in self.ripples:  # ondas do clique
            age = (self.now - t0) / 0.45
            col = QColor(color)
            col.setAlphaF(0.7 * (1 - age) * alpha)
            p.setPen(QPen(col, 2.5))
            p.setBrush(Qt.NoBrush)
            rr = r * (1 + 1.5 * _ease_out(age))
            p.drawEllipse(c, rr, rr)

        r_eff = max(1.0, r * (1 - 0.28 * press))
        if getattr(self, "voice_state", None) == "gravando":  # gravando: anel vermelho pulsando
            pulse = 0.5 + 0.5 * math.sin(self.now * 2 * math.pi * 1.4)
            red = QColor(ACCENT["voice"])
            red.setAlphaF(alpha * (0.45 + 0.45 * pulse))
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(red, 3.0))
            rr = r_eff + 6 + 4 * pulse
            p.drawEllipse(c, rr, rr)
        fill = QColor(255, 255, 255)
        fill.setAlphaF(alpha * 0.30)
        if press > 0.01:  # mistura com a cor do botão
            pc = self.press_color
            fill = QColor(int(255 + (pc.red() - 255) * press), int(255 + (pc.green() - 255) * press),
                          int(255 + (pc.blue() - 255) * press))
            fill.setAlphaF(alpha * (0.30 + 0.55 * press))
        p.setBrush(fill)
        dark = QColor(0, 0, 0)
        dark.setAlphaF(alpha * 0.55)
        p.setPen(QPen(dark, 4.5))
        p.drawEllipse(c, r_eff, r_eff)
        white = QColor(255, 255, 255)
        white.setAlphaF(alpha)
        p.setPen(QPen(white, 2.2))
        p.drawEllipse(c, r_eff, r_eff)
        p.setPen(Qt.NoPen)  # pontinho central: precisão na mira
        p.setBrush(white)
        p.drawEllipse(c, 1.8, 1.8)

        # Ícone à direita, só depois que a animação de entrada assentou
        icon_alpha = alpha * _clamp01((self.now - (self.appear_t or self.now) - 0.5) / 0.15)
        if icon_alpha > 0.01:
            self._draw_badge(p, QPointF(self.CX + self.RADIUS + 8, self.CY + 4), icon_alpha)
        p.end()

    def _draw_badge(self, p: QPainter, origin: QPointF, alpha: float) -> None:
        p.save()
        p.translate(origin)
        p.setOpacity(alpha)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(22, 24, 32, 215))
        p.drawRoundedRect(QRectF(0, 0, 24, 24), 7, 7)
        white = QColor(255, 255, 255)
        if self.icon == "pointer":
            arrow = QPolygonF([QPointF(*xy) for xy in
                               ((8, 4.5), (8, 18), (11, 15), (13.5, 20), (15.5, 19), (13, 14), (17, 14))])
            p.setBrush(white)
            p.drawPolygon(arrow)
        elif self.icon in ("left", "right"):
            body = QPainterPath()
            body.addRoundedRect(QRectF(7, 4, 10, 16), 5, 5)
            p.save()
            p.setClipPath(body)
            p.setBrush(ACCENT[self.icon])
            p.drawRect(QRectF(7 if self.icon == "left" else 12, 4, 5, 7))
            p.restore()
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(white, 1.6))
            p.drawPath(body)
            p.drawLine(QPointF(12, 4), QPointF(12, 11))
            p.drawLine(QPointF(7, 11), QPointF(17, 11))
        elif self.icon in ("scroll_y", "scroll_x"):  # seta dupla no eixo da rolagem
            p.save()
            if self.icon == "scroll_x":
                p.translate(24, 0)
                p.rotate(90)
            p.setPen(QPen(ACCENT["scroll"].lighter(130), 2.0, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(12, 7), QPointF(12, 17))
            p.setPen(Qt.NoPen)
            p.setBrush(white)
            p.drawPolygon(QPolygonF([QPointF(12, 3), QPointF(7.5, 8.5), QPointF(16.5, 8.5)]))
            p.drawPolygon(QPolygonF([QPointF(12, 21), QPointF(7.5, 15.5), QPointF(16.5, 15.5)]))
            p.restore()
        elif self.icon == "mic":  # microfone (gravando)
            p.setPen(Qt.NoPen)
            p.setBrush(ACCENT["voice"])
            p.drawRoundedRect(QRectF(9, 4, 6, 10), 3, 3)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(white, 1.6, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(QRectF(6.5, 6, 11, 11), 200 * 16, 140 * 16)
            p.drawLine(QPointF(12, 17), QPointF(12, 20))
            p.drawLine(QPointF(9, 20), QPointF(15, 20))
        elif self.icon == "thinking":  # transcrevendo: três pontinhos "andando"
            p.setPen(Qt.NoPen)
            for i in range(3):
                k = 0.5 + 0.5 * math.sin(self.now * 2 * math.pi * 1.6 - i * 0.9)
                dot = QColor(255, 255, 255)
                dot.setAlphaF(0.35 + 0.65 * k)
                p.setBrush(dot)
                p.drawEllipse(QPointF(6.5 + i * 5.5, 12), 1.9 + 0.5 * k, 1.9 + 0.5 * k)
        elif self.icon == "grab":  # punho fechado
            p.setPen(QPen(white, 1.5))
            p.setBrush(ACCENT["scroll"])
            p.drawRoundedRect(QRectF(6, 9, 12, 10), 3.5, 3.5)
            for x in (9, 12, 15):
                p.drawLine(QPointF(x, 9), QPointF(x, 12.5))
            p.drawRoundedRect(QRectF(5, 12, 4, 6), 2, 2)
        else:  # arrastar: setas nas 4 direções
            p.setPen(QPen(white, 1.8, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(12, 5), QPointF(12, 19))
            p.drawLine(QPointF(5, 12), QPointF(19, 12))
            p.setPen(Qt.NoPen)
            p.setBrush(white)
            for tip, a, b in (((12, 3.5), (9.5, 7), (14.5, 7)), ((12, 20.5), (9.5, 17), (14.5, 17)),
                              ((3.5, 12), (7, 9.5), (7, 14.5)), ((20.5, 12), (17, 9.5), (17, 14.5))):
                p.drawPolygon(QPolygonF([QPointF(*tip), QPointF(*a), QPointF(*b)]))
        p.restore()


# --------------------------------------------------------------------- lupa
class LensWindow(QWidget):
    """Lente redonda que segue o cursor e mostra ampliado o que está atrás dela.

    Ao ligar, nasce do tamanho do cursor e cresce até `radius` (o círculo do
    cursor "vira" a lupa); ao desligar, encolhe de volta.
    """

    MARGIN = 16
    OPEN, CLOSE = 0.35, 0.25

    def __init__(self, get_state: Callable[[], CursorState], get_pos: Callable[[], tuple] | None = None,
                 radius: int = 200, zoom: float = 2.5, grab: Callable[[QRectF], QPixmap | None] | None = None,
                 on_open: Callable[[], None] | None = None):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                         | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.R, self.zoom = radius, max(1.0, zoom)
        self.S = 2 * (radius + self.MARGIN)
        self.resize(self.S, self.S)
        self.get_state, self.get_pos = get_state, get_pos
        self.grab_fn = grab or self._grab_screen  # (não "grab": é um método do Qt)
        self.on_open = on_open
        self.shown = False
        self.open_t: float | None = None
        self.close_t: float | None = None
        self.pix: QPixmap | None = None
        self.now = time.perf_counter()
        self.excluded = False
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(16)

    def showEvent(self, event) -> None:
        if not self.excluded:
            self.excluded = exclude_from_capture(self)
            if not self.excluded and sys.platform == "win32":
                print("[aviso] a lupa precisa do Windows 10 versão 2004 ou mais novo.")
        super().showEvent(event)

    def _center(self) -> QPoint:
        if self.get_pos is None:
            return QCursor.pos()
        x, y = self.get_pos()
        return QPoint(int(x), int(y))

    def radius_alpha(self) -> tuple[float, float]:
        if self.open_t is None:
            return 0.0, 0.0
        k = _ease_out((self.now - self.open_t) / self.OPEN)
        r = CursorOverlay.RADIUS + (self.R - CursorOverlay.RADIUS) * k
        alpha = _clamp01((self.now - self.open_t) / 0.15)
        if self.close_t is not None:
            c = _smooth((self.now - self.close_t) / self.CLOSE)
            r = r + (CursorOverlay.RADIUS - r) * c
            alpha *= 1 - c
        return r, alpha

    def tick(self) -> None:
        self.now = now = time.perf_counter()
        want = self.get_state().lens
        if want and (not self.shown or self.close_t is not None):
            if not self.shown:
                self.open_t = now
            self.close_t, self.shown = None, True
            self._place()
            self.show()
            if self.on_open:
                self.on_open()  # cursor por cima da lente
        elif not want and self.shown and self.close_t is None:
            self.close_t = now
        if self.close_t is not None and now - self.close_t > self.CLOSE:
            self.hide()
            self.shown, self.close_t, self.open_t, self.pix = False, None, None, None
        if not self.shown:
            return
        c = self._place()
        r, _ = self.radius_alpha()
        side = 2 * r / self.zoom  # área real (px lógicos) que cabe na lente
        if c is not None and side >= 2:
            self.pix = self.grab_fn(QRectF(c.x() - side / 2, c.y() - side / 2, side, side))
        self.update()

    def _place(self) -> QPoint | None:
        try:
            c = self._center()
        except Exception:
            return None
        target = QPoint(c.x() - self.S // 2, c.y() - self.S // 2)
        if self.pos() != target:
            self.move(target)
        return c

    @staticmethod
    def _grab_screen(rect: QRectF) -> QPixmap | None:
        """Copia um pedaço da tela (coordenadas lógicas globais)."""
        sources = [(s.geometry(), (lambda s: lambda x, y, w, h: s.grabWindow(0, x, y, w, h))(s))
                   for s in QGuiApplication.screens()]
        return compose_grab(rect, sources)

    def paintEvent(self, _event) -> None:
        r, alpha = self.radius_alpha()
        if r <= 1 or alpha <= 0:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        c = QPointF(self.S / 2, self.S / 2)
        # sombra suave em volta
        shadow = QRadialGradient(c, r + self.MARGIN)
        shadow.setColorAt(r / (r + self.MARGIN), QColor(0, 0, 0, int(90 * alpha)))
        shadow.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(shadow)
        p.drawEllipse(c, r + self.MARGIN, r + self.MARGIN)
        # conteúdo ampliado, recortado em círculo
        clip = QPainterPath()
        clip.addEllipse(c, r, r)
        p.save()
        p.setClipPath(clip)
        p.setOpacity(alpha)
        if self.pix is not None and not self.pix.isNull():
            p.drawPixmap(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r), self.pix, QRectF(self.pix.rect()))
        else:
            p.fillRect(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r), QColor(30, 32, 40))
        p.restore()
        # borda: escura por fora + branca por dentro (visível em qualquer fundo)
        p.setBrush(Qt.NoBrush)
        dark = QColor(0, 0, 0)
        dark.setAlphaF(0.55 * alpha)
        p.setPen(QPen(dark, 5))
        p.drawEllipse(c, r, r)
        white = QColor(255, 255, 255)
        white.setAlphaF(alpha)
        p.setPen(QPen(white, 2.5))
        p.drawEllipse(c, r, r)
        p.end()


def compose_grab(rect: QRectF, sources) -> QPixmap | None:
    """Monta a imagem da área `rect` SEMPRE centrada nela, juntando os monitores.

    sources: [(geometria lógica do monitor, grab(x, y, w, h) em coords locais)].
    O que estiver fora de qualquer monitor fica escuro. (Antes a área era
    empurrada para dentro da tela perto das bordas, e o centro da lupa deixava
    de ser o ponto sob o cursor -- por isso não dava para "mirar" a barra de tarefas.)
    """
    w, h = max(1, round(rect.width())), max(1, round(rect.height()))
    x0, y0 = round(rect.x()), round(rect.y())
    want = QRect(x0, y0, w, h)
    pieces, dpr = [], 1.0
    for geo, grab in sources:
        part = want.intersected(geo)
        if part.isEmpty():
            continue
        pix = grab(part.x() - geo.x(), part.y() - geo.y(), part.width(), part.height())
        if pix is None or pix.isNull():
            continue
        pieces.append((part, pix))
        dpr = max(dpr, pix.devicePixelRatio())
    if not pieces:
        return None
    if len(pieces) == 1 and pieces[0][0] == want:
        return pieces[0][1]  # caso comum: tudo dentro de um monitor
    out = QPixmap(round(w * dpr), round(h * dpr))
    out.setDevicePixelRatio(dpr)
    out.fill(QColor(30, 32, 40))
    p = QPainter(out)
    p.setRenderHint(QPainter.SmoothPixmapTransform)
    for part, pix in pieces:
        p.drawPixmap(QRectF(part.x() - x0, part.y() - y0, part.width(), part.height()), pix, QRectF(pix.rect()))
    p.end()
    return out


# ------------------------------------------------------------------ preview
class PreviewWindow(QWidget):
    def __init__(self, tracker, on_quit: Callable[[], None]):
        super().__init__()
        self.setWindowTitle("Hand Mouse")
        self.tracker, self.on_quit = tracker, on_quit
        self.label = QLabel()
        self.label.setAlignment(Qt.AlignCenter)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.label)
        self.last_id = -1
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(15)

    def refresh(self) -> None:
        frame, fid = self.tracker.latest()
        if frame is None or fid == self.last_id:
            return
        self.last_id = fid
        h, w = frame.shape[:2]
        img = QImage(frame.data, w, h, 3 * w, QImage.Format_BGR888).copy()
        if self.label.pixmap() is None or self.label.pixmap().isNull():
            self.resize(w, h)
        self.label.setPixmap(QPixmap.fromImage(img))

    def keyPressEvent(self, event) -> None:
        voice = getattr(self.tracker, "voice", None)
        if voice is not None and voice.typing:
            return  # é o ditado digitando (com esta janela em foco): não é atalho
        text = event.text().lower()
        if event.key() == Qt.Key_Escape or text == "q":
            if self.tracker.calib:
                print("Calibração cancelada (nada foi salvo).")
            self.close()
        elif event.key() == Qt.Key_Backspace:
            self.tracker.keys.put(8)
        elif text:
            self.tracker.keys.put(ord(text[0]))

    def closeEvent(self, event) -> None:
        self.on_quit()
        event.accept()


def run_gui(app: QApplication, tracker, preview: bool, overlay: bool,
            get_state: Callable[[], CursorState], get_pos: Callable[[], tuple] | None,
            hide_system_cursor: bool, lens_radius: int = 200, lens_zoom: float = 2.5,
            keep_on_top: bool = True, cursor_in_capture: bool = True) -> None:
    """Roda o loop da interface na thread principal até o app fechar."""
    hider = SystemCursorHider(hide_system_cursor and overlay)
    windows = []
    cursor = CursorOverlay(get_state, get_pos, hider, capture_visible=cursor_in_capture) if overlay else None
    windows.append(LensWindow(get_state, get_pos, lens_radius, lens_zoom,
                              on_open=(lambda: cursor.raise_() if cursor.isVisible() else None) if cursor else None))
    if cursor:
        windows.append(cursor)
    if cursor and keep_on_top:
        # lente primeiro, cursor por último (fica por cima); só usado perto da barra de tarefas
        cursor.topmost_group = list(windows)
    if preview:
        win = PreviewWindow(tracker, app.quit)
        win.show()
        windows.append(win)

    watchdog = QTimer()  # fecha a interface se o rastreamento parar
    watchdog.timeout.connect(lambda: app.quit() if tracker.stop.is_set() else None)
    watchdog.start(200)
    signal.signal(signal.SIGINT, lambda *_: app.quit())  # Ctrl+C no terminal
    try:
        app.exec()
    finally:
        hider.restore()
        for w in windows:
            w.close()
