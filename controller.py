"""Máquina de estados que transforma gestos em movimentos/cliques do mouse.

Não depende de câmera nem de MediaPipe, então dá para testar isoladamente.

Fluxo:
  IDLE   -- segurar o gesto PRONTO por `activate_hold` s --> ACTIVE (cursor vai pro centro)
  ACTIVE -- com o gesto PRONTO: mover a mão move o cursor
         -- pinça polegar+indicador: botão esquerdo (segurar = arrastar)
         -- pinça polegar+médio: botão direito
         -- punho fechado: "agarra" a página; mover a mão arrasta o conteúdo (rolagem)
  Qualquer estado: 🤙 segurado = grava a voz; ao soltar, transcreve e digita
  Qualquer estado: "V" segurado por `lens_hold` s liga/desliga a lupa (ela continua
  ligada mesmo se o modo mão desativar, para ler com a mão abaixada)
         -- outro gesto: cursor fica parado (como levantar o mouse da mesa)
         -- sem PRONTO/pinça por `pause_timeout` s, ou mão sumiu por `lost_timeout` s --> IDLE
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Protocol

from gestures import FIST, LENS, PHONE, PINCH_LEFT, PINCH_RIGHT, READY

IDLE, ACTIVE = "IDLE", "ACTIVE"
LEFT, RIGHT = "left", "right"


class Mouse(Protocol):
    def move(self, x: int, y: int) -> None: ...
    def press(self, button: str) -> None: ...
    def release(self, button: str) -> None: ...
    def scroll_content(self, dx: float, dy: float) -> None:
        """Move o CONTEÚDO dx, dy pixels (como arrastar com o dedo numa tela de toque)."""


@dataclass
class Rect:
    left: int
    top: int
    right: int   # exclusivo
    bottom: int  # exclusivo

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def center(self) -> tuple[int, int]:
        return (self.left + self.width // 2, self.top + (self.bottom - self.top) // 2)


@dataclass
class ControllerConfig:
    activate_hold: float = 0.5    # s segurando o gesto PRONTO para ativar
    pause_timeout: float = 2.0    # s sem PRONTO/pinça para desativar
    lost_timeout: float = 1.0     # s sem ver a mão para desativar
    pose_grace: float = 0.15      # s de tolerância a falhas rápidas de detecção
    # Ativo: se o gesto "piscar" (o borrão deixa a mão sem cara de PRONTO por alguns
    # quadros), o cursor continua seguindo a mão por até isso. Mais que isso = você
    # mudou de gesto de verdade (ex.: abriu a mão para "levantar o mouse").
    flicker_grace: float = 0.2
    flicker_max_step: float = 0.12  # na piscada, só segue movimentos plausíveis (fração da largura/quadro)
    # Fração da largura da câmera que a mão precisa percorrer para o cursor
    # atravessar a área de trabalho inteira (todos os monitores).
    # Menor = mais sensível.
    reach: float = 0.45
    click_freeze: float = 0.25    # s com o cursor travado depois de apertar
    release_freeze: float = 0.15  # s com o cursor travado depois de soltar
    drag_threshold: float = 12.0  # px: com o botão apertado, mover mais que isso = arrastando
    # Ao fechar a pinça a palma escorrega um pouco; com a mão PARADA mirando, o clique
    # sai onde o cursor estava X s antes. Se o cursor andou mais que `click_rewind_max`
    # (px da câmera) nesse tempo, você estava MOVENDO a mão: o clique sai na posição atual.
    click_rewind: float = 0.10
    click_rewind_max: float = 4.0
    # A pinça precisa durar isso antes de virar clique. Ao fechar a mão para
    # rolar, o polegar passa pelo indicador; se virar punho nesse meio-tempo,
    # o clique é cancelado. Um toque mais rápido que isso ainda conta como clique.
    press_confirm: float = 0.07
    # --- rolagem (punho) ---
    scroll_speed: float = 1.0     # 1.0 = o conteúdo anda o mesmo que o cursor andaria
    scroll_invert: bool = False   # inverte o sentido (padrão: "natural", como no celular)
    scroll_axis_lock: bool = True  # trava no eixo dominante (vertical OU horizontal)
    scroll_deadzone: float = 25.0  # px de conteúdo antes de começar a rolar (decide o eixo)
    scroll_inertia: bool = True   # ao soltar rápido, a página continua deslizando
    inertia_tau: float = 0.30     # s: quanto tempo a inércia leva para frear
    inertia_min_speed: float = 400.0  # px/s: abaixo disso, soltar não desliza
    # --- lupa ("V") ---
    lens_hold: float = 0.4        # s segurando o "V" para ligar/desligar
    # --- voz (🤙) ---
    voice_hold: float = 0.25      # s segurando o 🤙 para começar a gravar
    voice_release: float = 0.35   # s sem o 🤙 para parar (tolera piscadas no meio da frase)
    voice_lost: float = 0.8       # s sem ver a mão, gravando pelo gesto, para parar
    # Filtro One Euro (suavização): min_cutoff menor = mais estável parado;
    # beta maior = menos atraso em movimentos rápidos.
    min_cutoff: float = 0.8
    beta: float = 0.004


class _LowPass:
    def __init__(self):
        self.y: float | None = None

    def __call__(self, x: float, alpha: float) -> float:
        self.y = x if self.y is None else alpha * x + (1 - alpha) * self.y
        return self.y


class OneEuro:
    """Filtro One Euro (Casiez et al.): suaviza tremor sem deixar o cursor 'pesado'."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self.x, self.dx, self.t = _LowPass(), _LowPass(), None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, t: float, x: float) -> float:
        if self.t is None or t <= self.t:
            self.t = t
            self.dx(0.0, 1.0)
            return self.x(x, 1.0)
        dt = t - self.t
        self.t = t
        prev = self.x.y
        dx = self.dx((x - prev) / dt, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(dx)
        return self.x(x, self._alpha(cutoff, dt))


class Controller:
    def __init__(self, mouse: Mouse, desktop: Rect, center: tuple[int, int],
                 frame_width: int, cfg: ControllerConfig | None = None):
        self.mouse, self.desktop, self.center = mouse, desktop, center
        self.cfg = cfg or ControllerConfig()
        self.frame_width = frame_width
        self.fx = OneEuro(self.cfg.min_cutoff, self.cfg.beta)
        self.fy = OneEuro(self.cfg.min_cutoff, self.cfg.beta)
        self.state = IDLE
        self.cursor = center
        self.pressed: str | None = None
        self.press_pos: tuple[int, int] | None = None
        self.dragging = False
        self.c_since: float | None = None
        self.last_hand_t = -1e9
        self.last_engaged_t = -1e9
        self.freeze_until = 0.0
        self.tracking = False
        self.anchor = (0.0, 0.0)
        self.ref = (0.0, 0.0)
        self.history: deque[tuple[float, tuple[int, int]]] = deque(maxlen=64)
        self.pending: tuple[str, float, tuple[int, int]] | None = None  # pinça aguardando confirmação
        self.flicker_frames = 0  # quadros em que o gesto "piscou" e o cursor seguiu mesmo assim (--debug)
        self._last_palm: tuple[float, float] | None = None  # última palma usada para mover
        # rolagem
        self.scrolling = False
        self.scroll_axis: str | None = None      # "x", "y" ou None (ainda decidindo)
        self.sfx = OneEuro(self.cfg.min_cutoff, self.cfg.beta)
        self.sfy = OneEuro(self.cfg.min_cutoff, self.cfg.beta)
        self._scroll_start = (0.0, 0.0)
        self._scroll_base = (0.0, 0.0)
        self._scroll_sent = (0.0, 0.0)
        self._scroll_t = 0.0
        self.scroll_v = (0.0, 0.0)               # px/s do conteúdo
        self.coasting = False                    # inércia em andamento
        self._coast_t = 0.0
        # lupa
        self.lens_on = False
        self._lens_since: float | None = None
        self._lens_latched = False   # já alternou neste "V": precisa soltar para alternar de novo
        # voz: quem grava/transcreve é outro módulo; aqui só decidimos quando começar/parar
        self.on_voice_start = lambda: None
        self.on_voice_stop = lambda: None
        self.voice_recording = False
        self._voice_manual = False    # ligado pelo atalho (não para ao soltar o gesto)
        self._phone_since: float | None = None
        self._phone_last = -1e9

    # ---------------------------------------------------------------- helpers
    @property
    def gain(self) -> float:
        """Pixels de tela por pixel de câmera."""
        return self.desktop.width / (self.cfg.reach * self.frame_width)

    def _set_cursor(self, t: float, pos: tuple[int, int]) -> None:
        self.cursor = pos
        self.mouse.move(*pos)
        self.history.append((t, pos))
        if self.pressed and not self.dragging and self.press_pos is not None:
            if math.dist(pos, self.press_pos) > self.cfg.drag_threshold:
                self.dragging = True

    def _position_at(self, t: float) -> tuple[int, int]:
        for ht, pos in reversed(self.history):
            if ht <= t:
                return pos
        return self.history[0][1] if self.history else self.cursor

    def _release(self) -> None:
        if self.pressed:
            self.mouse.release(self.pressed)
            self.pressed = None
        self.press_pos = None
        self.dragging = False

    def activate(self, t: float) -> None:
        self.state = ACTIVE
        self.tracking = False
        self.last_engaged_t = t
        self.freeze_until = 0.0
        self.history.clear()
        self._set_cursor(t, self.center)

    def deactivate(self) -> None:
        self._release()
        self.pending = None
        self.scrolling = self.coasting = False
        self.scroll_axis = None
        self.state = IDLE
        self.c_since = None
        self.tracking = False

    def toggle_voice(self) -> None:
        """Atalho de teclado: começa/para a gravação sem o gesto."""
        if self.voice_recording:
            self._stop_voice()
        else:
            self._voice_manual = True
            self._start_voice()

    def _start_voice(self) -> None:
        if not self.voice_recording:
            self.voice_recording = True
            self.on_voice_start()

    def _stop_voice(self) -> None:
        if self.voice_recording:
            self.voice_recording, self._voice_manual = False, False
            self.on_voice_stop()

    def _voice_gesture(self, t: float, pose: str | None) -> bool:
        """Trata o 🤙. Retorna True se a mão está no ditado (e nada mais deve acontecer)."""
        cfg = self.cfg
        if pose == PHONE:
            self._phone_last = t
            if self._phone_since is None:
                self._phone_since = t
            if not self.voice_recording and t - self._phone_since >= cfg.voice_hold:
                self._start_voice()
            return True
        if self.voice_recording and not self._voice_manual:
            gone = t - self._phone_last
            if gone > (cfg.voice_lost if pose is None else cfg.voice_release):
                self._phone_since = None
                self._stop_voice()
                return False
            return True  # piscada no meio da frase: continua gravando, cursor parado
        if pose is not None:
            self._phone_since = None
        return False

    def toggle_lens(self) -> None:
        self.lens_on = not self.lens_on

    def _lens_gesture(self, t: float, pose: str | None) -> bool:
        """Trata o "V". Retorna True se a mão está fazendo o "V" (e nada mais deve acontecer)."""
        if pose is None:
            return False  # falha rápida da detecção não "solta" o V
        if pose != LENS:
            self._lens_since, self._lens_latched = None, False
            return False
        if self._lens_since is None:
            self._lens_since = t
        if not self._lens_latched and t - self._lens_since >= self.cfg.lens_hold:
            self.toggle_lens()
            self._lens_latched = True
        return True

    def recenter(self, t: float) -> None:
        if self.state == ACTIVE:
            self.tracking = False
            self._set_cursor(t, self.center)

    # ------------------------------------------------------------- main loop
    def update(self, t: float, pose: str | None, palm: tuple[float, float] | None) -> None:
        """pose: READY / PINCH_LEFT / PINCH_RIGHT / OTHER, ou None se não há mão."""
        cfg = self.cfg
        if pose is not None:
            self.last_hand_t = t

        voice_pose = self._voice_gesture(t, pose)
        lens_pose = not voice_pose and self._lens_gesture(t, pose)

        if self.state == IDLE:
            if lens_pose or voice_pose:
                self.c_since = None
                return
            if pose == READY:
                if self.c_since is None:
                    self.c_since = t
                if t - self.c_since >= cfg.activate_hold:
                    self.activate(t)
            elif pose is not None or t - self.last_hand_t > cfg.pose_grace:
                self.c_since = None
            return

        # ---------------- ACTIVE
        self._coast(t)
        if pose is None:
            if self.scrolling:
                self._end_scroll(t)
            if t - self.last_hand_t > cfg.lost_timeout:
                self.deactivate()
            return

        if lens_pose or voice_pose:  # "V" ou 🤙: cursor parado, solta o que estiver segurando
            if self.scrolling:
                self._end_scroll(t)
            self.pending = None
            if self.pressed:
                self._release()
            self.last_engaged_t = t
            self.tracking = False
            return

        # Rolagem: punho fechado (sem botão apertado)
        if pose == FIST and not self.pressed:
            self.pending = None  # fechou a mão: a "pinça" era só o caminho até o punho
            self.last_engaged_t = t
            if palm is not None:
                self._scroll(t, palm)
            return
        if self.scrolling:
            self._end_scroll(t)

        # Botões
        want = LEFT if pose == PINCH_LEFT else RIGHT if pose == PINCH_RIGHT else None
        if self.pending:
            btn, t0, pos = self.pending
            if want == btn:
                if t - t0 >= cfg.press_confirm:
                    self.pending = None
                    self._press(t, btn, pos)
            else:  # soltou antes da confirmação: foi um toque rápido -> clique completo
                self.pending = None
                self._press(t, btn, pos)
        if want != self.pressed and not self.pending:
            if self.pressed:
                self._release()
                self.freeze_until = t + cfg.release_freeze
                self.tracking = False
            if want:
                # Ao fechar a pinça a mão se mexe um pouco; o clique sai onde o
                # cursor estava um instante antes. Até confirmar, o cursor fica parado.
                self.pending = (want, t, self._click_pos(t))
                self.freeze_until = t + cfg.press_confirm + cfg.click_freeze
                self.tracking = False
                if cfg.press_confirm <= 0:
                    self.pending = None
                    self._press(t, want, self._click_pos(t))

        engaged = pose in (READY, PINCH_LEFT, PINCH_RIGHT)
        if engaged:
            self.last_engaged_t = t
        else:
            idle_for = t - self.last_engaged_t
            if idle_for > cfg.pause_timeout:
                self.deactivate()
                return
            plausible = (palm is not None and self._last_palm is not None
                         and math.dist(palm, self._last_palm) <= cfg.flicker_max_step * self.frame_width)
            if idle_for > cfg.flicker_grace or self.pressed or not plausible:
                self.tracking = False  # "levantou o mouse": ao voltar, não pula
                return
            # piscada do gesto: continua seguindo a mão (sem parar nem "pular" depois)
            self.flicker_frames += 1

        if t < self.freeze_until or palm is None:
            return
        self._move(t, palm)

    def _click_pos(self, t: float) -> tuple[int, int]:
        """Onde o clique deve sair: no ponto mirado (descontando o escorregão da
        pinça) se a mão estava parada; na posição atual se ela estava se movendo."""
        back = self._position_at(t - self.cfg.click_rewind)
        if math.dist(back, self.cursor) <= self.cfg.click_rewind_max * self.gain:
            return back
        return self.cursor

    def _press(self, t: float, button: str, pos: tuple[int, int]) -> None:
        self._set_cursor(t, pos)
        self.mouse.press(button)
        self.pressed = button
        self.press_pos = self.cursor
        self.dragging = False
        self.freeze_until = max(self.freeze_until, t + self.cfg.click_freeze)
        self.tracking = False

    # --------------------------------------------------------------- rolagem
    def _scroll(self, t: float, palm: tuple[float, float]) -> None:
        cfg = self.cfg
        if not self.scrolling:  # agarrou
            self.scrolling, self.coasting = True, False
            self.scroll_axis = None
            self.sfx.reset()
            self.sfy.reset()
            self._scroll_start = palm
            self._scroll_sent = (0.0, 0.0)
            self._scroll_t = t
            self.scroll_v = (0.0, 0.0)
            self.tracking = False
        px, py = self.sfx(t, palm[0]), self.sfy(t, palm[1])
        k = self.gain * cfg.scroll_speed * (-1 if cfg.scroll_invert else 1)
        total = ((px - self._scroll_start[0]) * k, (py - self._scroll_start[1]) * k)
        if self.scroll_axis is None:
            if math.hypot(*total) < cfg.scroll_deadzone:
                return
            # Decide o eixo e começa a partir daqui (sem "pulo" do tamanho da zona morta).
            if cfg.scroll_axis_lock:
                self.scroll_axis = "y" if abs(total[1]) >= abs(total[0]) else "x"
            else:
                self.scroll_axis = "xy"
            self._scroll_base = total
            self._scroll_sent = (0.0, 0.0)
        tx = total[0] - self._scroll_base[0] if "x" in self.scroll_axis else 0.0
        ty = total[1] - self._scroll_base[1] if "y" in self.scroll_axis else 0.0
        dx, dy = tx - self._scroll_sent[0], ty - self._scroll_sent[1]
        if dx or dy:
            self.mouse.scroll_content(dx, dy)
            self._scroll_sent = (tx, ty)
        dt = t - self._scroll_t
        if dt > 0:
            a = 0.35
            self.scroll_v = ((1 - a) * self.scroll_v[0] + a * dx / dt, (1 - a) * self.scroll_v[1] + a * dy / dt)
        self._scroll_t = t

    def _end_scroll(self, t: float) -> None:
        cfg = self.cfg
        self.scrolling = False
        self.freeze_until = t + cfg.release_freeze  # abrir a mão mexe a palma: não pula o cursor
        self.tracking = False
        if (cfg.scroll_inertia and self.scroll_axis
                and math.hypot(*self.scroll_v) >= cfg.inertia_min_speed):
            self.coasting, self._coast_t = True, t
        self.scroll_axis = None

    def _coast(self, t: float) -> None:
        """Inércia: depois de soltar rápido, o conteúdo continua deslizando e freia."""
        if not self.coasting:
            return
        dt = t - self._coast_t
        self._coast_t = t
        if dt <= 0:
            return
        decay = math.exp(-dt / self.cfg.inertia_tau)
        vx, vy = self.scroll_v[0] * decay, self.scroll_v[1] * decay
        self.scroll_v = (vx, vy)
        if math.hypot(vx, vy) < 40:
            self.coasting = False
            return
        self.mouse.scroll_content(vx * dt, vy * dt)

    def _move(self, t: float, palm: tuple[float, float]) -> None:
        self._last_palm = palm
        if not self.tracking:
            self.anchor = (float(self.cursor[0]), float(self.cursor[1]))
            self.ref = palm
            self.fx.reset()
            self.fy.reset()
            self.tracking = True

        g = self.gain
        tx = self.anchor[0] + (palm[0] - self.ref[0]) * g
        ty = self.anchor[1] + (palm[1] - self.ref[1]) * g
        # Se passou da borda, "arrasta" a âncora junto para que voltar a mão
        # já mova o cursor de volta, sem zona morta.
        d = self.desktop
        cx = min(max(tx, d.left), d.right - 1)
        cy = min(max(ty, d.top), d.bottom - 1)
        self.anchor = (self.anchor[0] + cx - tx, self.anchor[1] + cy - ty)

        x = min(max(self.fx(t, cx), d.left), d.right - 1)
        y = min(max(self.fy(t, cy), d.top), d.bottom - 1)
        pos = (int(round(x)), int(round(y)))
        if pos != self.cursor:
            self._set_cursor(t, pos)
        else:
            self.history.append((t, pos))
