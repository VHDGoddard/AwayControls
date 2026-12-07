"""Cursor suave: desacopla a taxa do cursor da taxa da câmera.

(Relógio: time.perf_counter. No Windows com Python <= 3.12 o time.monotonic só
avança de ~15,6 em ~15,6 ms, o que estragava o deslize e o filtro de suavização.)

A câmera entrega 15-30 quadros por segundo; se o cursor só mudasse a cada
quadro, ele andaria em "degraus" (micro-teleportes) num monitor de 60-144 Hz.

O controlador continua calculando UMA posição por quadro. Esta classe recebe
essa posição como "alvo" e uma thread própria desliza o cursor do sistema até
lá a ~240 Hz, em linha reta, levando o mesmo tempo que o intervalo entre dois
quadros. Resultado: movimento contínuo, com no máximo 1 quadro de atraso (a
técnica de "interpolação" que jogos usam para animar a 144 Hz com física a 30 Hz).

Cliques e rolagem: antes de apertar/soltar um botão o cursor "encaixa" no alvo,
então o clique sai exatamente onde o controlador mandou.
"""
from __future__ import annotations

import threading
import time


class SmoothCursor:
    # Só intervalos curtos (movimento contínuo) contam como "intervalo entre quadros".
    # Antes, com a mão quase parada, as posições chegavam a cada 100-200 ms, a média
    # inflava e o deslize ficava lento: ao acelerar, o cursor ficava para trás e
    # depois "andava sozinho" até alcançar.
    MAX_FRAME_GAP = 0.08

    def __init__(self, inner, rate_hz: float = 240.0, max_glide: float = 0.05):
        self.inner = inner
        self.period = 1.0 / rate_hz
        self.max_glide = max_glide          # nunca desliza por mais que isso (s): atraso máximo
        self._lock = threading.Lock()
        self._cur: tuple[float, float] | None = None     # posição atual (float)
        self._start: tuple[float, float] | None = None
        self._target: tuple[float, float] | None = None
        self._t0 = 0.0
        self._dur = 1 / 30
        self._interval = 1 / 30             # intervalo médio entre alvos (= quadros)
        self._last_target_t: float | None = None
        self._sent: tuple[int, int] | None = None
        self.moves_sent = 0                 # p/ diagnóstico e testes
        self._running = True
        self._thread = threading.Thread(target=self._run, name="cursor-suave", daemon=True)
        self._thread.start()

    # ------------------------------------------------------ interface Mouse
    def move(self, x: int, y: int) -> None:
        now = time.perf_counter()
        with self._lock:
            if self._last_target_t is not None:
                dt = now - self._last_target_t
                if 0 < dt < self.MAX_FRAME_GAP:  # ignora pausas (mão parada/sumida)
                    self._interval = 0.7 * self._interval + 0.3 * dt
            self._last_target_t = now
            if self._cur is None:  # primeira posição: vai direto
                self._cur = self._start = self._target = (float(x), float(y))
                self._send(x, y)
                return
            self._start, self._target = self._cur, (float(x), float(y))
            self._t0 = now
            self._dur = min(max(self._interval, 1 / 240), self.max_glide)

    def press(self, button: str) -> None:
        with self._lock:
            self._snap()
            self.inner.press(button)

    def release(self, button: str) -> None:
        with self._lock:
            self._snap()
            self.inner.release(button)

    def scroll_content(self, dx: float, dy: float) -> None:
        with self._lock:
            self.inner.scroll_content(dx, dy)

    def position(self):
        return self.inner.position()

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1)
        with self._lock:
            self._snap()

    # ------------------------------------------------------------- interno
    def _send(self, x: float, y: float) -> None:
        p = (int(round(x)), int(round(y)))
        if p != self._sent:
            self.inner.move(*p)
            self._sent = p
            self.moves_sent += 1

    def _snap(self) -> None:
        """Termina o deslize na hora (antes de clicar)."""
        if self._target is not None:
            self._cur = self._start = self._target
            self._send(*self._target)

    def _step(self, now: float) -> None:
        if self._target is None or self._cur == self._target:
            return
        k = (now - self._t0) / self._dur if self._dur > 0 else 1.0
        if k >= 1.0:
            self._cur = self._target
        else:
            (sx, sy), (tx, ty) = self._start, self._target
            self._cur = (sx + (tx - sx) * k, sy + (ty - sy) * k)
        self._send(*self._cur)

    def _run(self) -> None:
        next_t = time.perf_counter()
        while self._running:
            with self._lock:
                self._step(time.perf_counter())
            next_t += self.period
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.perf_counter()  # atrasou: não tenta "compensar" em rajada
