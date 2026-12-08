"""Hand Mouse: controle o mouse à distância com a mão, pela webcam.

  Para ATIVAR, a mão precisa estar em postura de controle (estendida para a tela);
  depois de ativo, o braço fica livre. Mão em repouso (colo, bolso, apoiada) desativa.
  Gesto PRONTO (joinha com dedos curvados, polegar perto
  do indicador SEM encostar) segurado ~0,5 s           -> ativa; o cursor-círculo aparece no centro
  Mantendo o gesto PRONTO, mova a mão                  -> move o cursor (todos os monitores)
  Polegar encosta no indicador                         -> clique esquerdo (segurar = arrastar)
  Polegar encosta no dedo médio                        -> clique direito
  Punho fechado + mover a mão                          -> agarra e arrasta a página (rolar)
  "V" (sinal de paz) segurado ~0,4 s                   -> liga/desliga a lupa
  Telefone (polegar + mindinho) segurado               -> grava a voz; ao soltar, digita o texto
  Abrir a mão ou deixá-la em repouso                   -> cursor para; logo depois desativa

Primeira vez? Rode com --calibrate para o app aprender os seus gestos e a sua postura de controle.

Teclas na janela da câmera:  q/Esc = sair  p = pausar  c = recentralizar  d = debug  l = lupa  v = voz
Atalhos globais (qualquer janela em foco): Ctrl+Alt+H = pausar   Ctrl+Alt+L = lupa   Ctrl+Alt+V = voz
"""
from __future__ import annotations

import argparse
import json
import os
from collections import deque
import queue
import sys
import textwrap
import threading
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from calibration import (CALIBRATION_PATH, GESTURE_STEPS, INTENT_STEPS, STEPS, CalibrationRun, describe,
                         describe_intent, load_calibration, load_intent, save_calibration)
from controller import ACTIVE, Controller, ControllerConfig, Rect
from gestures import (FIST, LENS, PHONE, PINCH_LEFT, PINCH_RIGHT, READY, CalibratedClassifier, GestureClassifier, GestureConfig,
                      compute_features)
from paths import APP_DIR, app_path, bundled
from smoothing import SmoothCursor
from intent import SIDE_NAMES, IntentClassifier, IntentConfig, IntentGate, intent_features

HERE = APP_DIR  # ao lado do .exe quando empacotado (ver paths.py)
MODELS = {
    "hand": ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task",
             os.path.join(HERE, "hand_landmarker.task"), "mão (~8 MB)"),
    "pose": ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
             os.path.join(HERE, "pose_landmarker_lite.task"), "corpo (~6 MB)"),
}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]
POSE_COLORS = {READY: (0, 200, 0), PINCH_LEFT: (0, 140, 255), PINCH_RIGHT: (255, 80, 200),
               FIST: (255, 110, 170), LENS: (0, 220, 255), PHONE: (60, 60, 255)}
POSE_NAMES = {READY: "PRONTO", PINCH_LEFT: "CLIQUE ESQ", PINCH_RIGHT: "CLIQUE DIR", FIST: "PUNHO (rolar)",
              LENS: "V (lupa)", PHONE: "TELEFONE (voz)"}


# ------------------------------------------------------------------ monitores
def enable_windows_dpi_awareness() -> None:
    """Sem isso, no Windows com escala (125%, 150%...) as coordenadas ficam erradas.
    (O Qt já faz isso ao iniciar; aqui é só garantia.)"""
    if sys.platform != "win32":
        return
    import ctypes
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # per-monitor v2
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass


def get_monitors() -> list[tuple[Rect, bool]]:
    """Lista de (retângulo, é_primário) em coordenadas globais do cursor."""
    if sys.platform == "darwin":
        try:
            import Quartz  # vem junto com o pynput no macOS
            err, ids, n = Quartz.CGGetActiveDisplayList(16, None, None)
            main = Quartz.CGMainDisplayID()
            out = []
            for did in ids[:n]:
                b = Quartz.CGDisplayBounds(did)
                x, y = int(b.origin.x), int(b.origin.y)
                out.append((Rect(x, y, x + int(b.size.width), y + int(b.size.height)), did == main))
            if out:
                return out
        except Exception as e:
            print(f"[aviso] Quartz falhou ({e}); tentando screeninfo")
    try:
        from screeninfo import get_monitors as _gm
        mons = _gm()
        if mons:
            out = [(Rect(m.x, m.y, m.x + m.width, m.y + m.height), bool(m.is_primary)) for m in mons]
            if not any(p for _, p in out):
                out[0] = (out[0][0], True)
            return out
    except Exception as e:
        print(f"[aviso] screeninfo falhou ({e}); assumindo 1920x1080")
    return [(Rect(0, 0, 1920, 1080), True)]


# ---------------------------------------------------------------------- mouse
class _ScrollSender:
    """Converte "mover o conteúdo X pixels" em eventos de rolagem SUAVES do sistema.

    Windows: a rodinha manda "degraus" de 120 unidades (~100 px). Aqui mandamos
    frações de degrau direto pela API (SendInput): navegadores e a maioria dos
    apps rolam suave. macOS: rolagem por pixel. Linux (X11): só degraus inteiros.
    """

    WIN_UNITS_PER_PX = 1.2   # 120 unidades = 1 degrau ~ 100 px de conteúdo
    LINUX_PX_PER_STEP = 60.0

    def __init__(self, fallback):
        self.fallback = fallback  # pynput Controller (Linux)
        self.acc_x = self.acc_y = 0.0
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class MOUSEINPUT(ctypes.Structure):
                _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                            ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                            ("dwExtraInfo", ctypes.c_size_t)]

            class INPUT(ctypes.Structure):
                _fields_ = [("type", wintypes.DWORD), ("mi", MOUSEINPUT)]

            self._ct, self._INPUT, self._MOUSEINPUT = ctypes, INPUT, MOUSEINPUT

    def _win_wheel(self, amount: int, horizontal: bool) -> None:
        ct = self._ct
        flags = 0x01000 if horizontal else 0x0800  # MOUSEEVENTF_HWHEEL / MOUSEEVENTF_WHEEL
        inp = self._INPUT(0, self._MOUSEINPUT(0, 0, amount & 0xFFFFFFFF, flags, 0, 0))
        ct.windll.user32.SendInput(1, ct.byref(inp), ct.sizeof(inp))

    def scroll(self, dx: float, dy: float) -> None:
        """dx, dy: quanto o CONTEÚDO deve andar (px; y positivo = conteúdo desce)."""
        if sys.platform == "win32":
            # roda positiva = rolar pra cima (conteúdo desce); horizontal positiva = conteúdo vai pra esquerda
            self.acc_y += dy * self.WIN_UNITS_PER_PX
            self.acc_x += -dx * self.WIN_UNITS_PER_PX
            for attr, horizontal in (("acc_y", False), ("acc_x", True)):
                amount = int(getattr(self, attr))
                if amount:
                    self._win_wheel(amount, horizontal)
                    setattr(self, attr, getattr(self, attr) - amount)
        elif sys.platform == "darwin":
            import Quartz
            self.acc_y += dy
            self.acc_x += dx
            iy, ix = int(self.acc_y), int(self.acc_x)
            if iy or ix:
                ev = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitPixel, 2, iy, ix)
                Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
                self.acc_y -= iy
                self.acc_x -= ix
        else:
            self.acc_y += dy / self.LINUX_PX_PER_STEP
            self.acc_x += -dx / self.LINUX_PX_PER_STEP
            iy, ix = int(self.acc_y), int(self.acc_x)
            if iy or ix:
                self.fallback.scroll(ix, iy)
                self.acc_y -= iy
                self.acc_x -= ix


class PynputMouse:
    def __init__(self):
        from pynput.mouse import Button, Controller as MouseController
        self._m = MouseController()
        self._reader = MouseController()  # usado pela interface, em outra thread
        self._buttons = {"left": Button.left, "right": Button.right}
        self._scroll = _ScrollSender(self._m)

    def scroll_content(self, dx: float, dy: float) -> None:
        self._scroll.scroll(dx, dy)

    def move(self, x: int, y: int) -> None:
        self._m.position = (x, y)

    def press(self, button: str) -> None:
        self._m.press(self._buttons[button])

    def release(self, button: str) -> None:
        self._m.release(self._buttons[button])

    def position(self) -> tuple[int, int]:
        """Posição REAL do cursor (também acompanha o mouse físico)."""
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes
            pt = wintypes.POINT()
            ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
            return pt.x, pt.y
        x, y = self._reader.position
        return int(x), int(y)


class DryRunMouse:
    """Só imprime; útil para testar os gestos sem mexer no mouse de verdade."""

    def __init__(self):
        self.pos = (0, 0)
        self.scrolled = [0.0, 0.0]

    def scroll_content(self, dx, dy):
        self.scrolled[0] += dx
        self.scrolled[1] += dy

    def move(self, x, y):
        self.pos = (x, y)

    def press(self, button):
        print(f"[dry-run] press {button}")

    def release(self, button):
        print(f"[dry-run] release {button}")

    def position(self):
        return self.pos


# ----------------------------------------------------------------- mediapipe
def ensure_model(kind: str) -> str:
    url, path, desc = MODELS[kind]
    if not os.path.exists(path) and bundled(os.path.basename(path)):
        return bundled(os.path.basename(path))  # embutido no AwayControls.exe
    if not os.path.exists(path):
        print(f"Baixando modelo de {desc} para {path} ...")
        try:
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)
        except Exception as e:
            sys.exit(f"Não consegui baixar o modelo ({e}).\n"
                     f"Baixe manualmente de:\n  {url}\ne salve como:\n  {path}")
    return path


def open_camera(index: int, width: int, height: int, fps: int = 30, settings: bool = False) -> cv2.VideoCapture:
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit(f"Não consegui abrir a câmera {index}. Tente --camera 1")
    if fps > 30:  # muitas webcams só entregam 60 fps no formato MJPG
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # sempre o frame mais novo (menos atraso)
    if settings:
        # Janela de configurações do próprio driver da webcam (Windows/DirectShow).
        # ATENÇÃO: o que se muda nela fica gravado no driver e vale para todos os programas;
        # para valer só no app, use --exposure/--backlight/--gain (são restaurados ao sair).
        if not cap.set(cv2.CAP_PROP_SETTINGS, 1):
            print("[aviso] esta webcam/driver não abriu a janela de configurações")
    return cap


class ThreadedCamera:
    """Lê a câmera numa thread própria e entrega sempre o frame mais novo.

    Sem isso, o loop espera a câmera e só depois processa (uma coisa de cada
    vez): se o processamento passar de ~33 ms, o fps cai pela metade.
    """

    def __init__(self, cap):
        self.cap = cap
        self._cond = threading.Condition()
        self._frame, self._id, self._seen = None, 0, 0
        self._stamps: deque[float] = deque(maxlen=60)
        self._running = True
        self._thread = threading.Thread(target=self._grab, name="camera", daemon=True)
        self._thread.start()

    def _grab(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._cond:
                self._frame, self._id = frame, self._id + 1
                self._stamps.append(time.perf_counter())
                self._cond.notify_all()

    @property
    def fps(self) -> float | None:
        """Quadros por segundo que a CÂMERA entrega de verdade (com pouca luz,
        muitas webcams caem para ~15 fps e a imagem borra)."""
        s = list(self._stamps)
        if len(s) < 20 or s[-1] - s[0] <= 0:
            return None
        return (len(s) - 1) / (s[-1] - s[0])

    def read(self, timeout: float = 1.0):
        with self._cond:
            if not self._cond.wait_for(lambda: self._id != self._seen, timeout):
                return False, None
            self._seen = self._id
            return True, self._frame

    def release(self, on_close=None) -> None:
        """Para a leitura; `on_close` roda com a câmera ainda aberta (ex.: restaurar ajustes)."""
        self._running = False
        self._thread.join(timeout=2)
        if on_close is not None:
            try:
                on_close()
            except Exception as e:
                print(f"[aviso] ao fechar a câmera: {e}")
        self.cap.release()


# -------------------------------------------------------------------- preview
def draw_preview(frame, landmarks_px, pose, ctrl: Controller, feats, paused, debug, fps,
                 classifier_name="", calib_lines=None, thresholds=None, arm=None, arm_side=None,
                 timings=None, intent_mode="", camera_fps=None, voice_msg=None, light_msg=None):
    h, w = frame.shape[:2]
    if arm is not None and arm.shoulder is not None:  # braço: verde = liberado, vermelho = travado
        color = (0, 200, 0) if arm.ok else (0, 0, 230)
        pts = [tuple(int(v) for v in p) for p in (arm.shoulder, arm.elbow, arm.wrist) if p is not None]
        for a, b in zip(pts, pts[1:]):
            cv2.line(frame, a, b, color, 4)
        for p in pts:
            cv2.circle(frame, p, 6, color, -1)
    if landmarks_px is not None:
        color = POSE_COLORS.get(pose, (180, 180, 180))
        pts = landmarks_px.astype(int)
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), color, 2)
        for p in pts:
            cv2.circle(frame, tuple(p), 3, (255, 255, 255), -1)
        if feats is not None:
            cv2.circle(frame, tuple(int(v) for v in feats.palm_px), 7, (0, 255, 255), 2)

    if calib_lines:
        lines = [part for line in calib_lines for part in textwrap.wrap(line, 62)]
        lines.append("mao: detectada" if feats else "mao: NAO detectada")
    else:
        state = "PAUSADO" if paused else ("ATIVO" if ctrl.state == ACTIVE else "aguardando gesto PRONTO")
        shown = POSE_NAMES.get(pose, "outro" if pose else "-")
        cam = f" (camera {camera_fps:.0f})" if camera_fps else ""
        lines = [f"{state} | gesto: {shown} | {fps:4.1f} fps{cam} | {classifier_name}"]
        if camera_fps is not None and camera_fps < 20:
            lines.append(f"camera so entrega {camera_fps:.0f} fps: falta luz? (imagem borra e o cursor da saltos)")
    if arm is not None and arm_side:
        lines.append(f"intencao (braco {SIDE_NAMES[arm_side]}, {intent_mode}): {arm.reason}")
    if ctrl.pressed and not calib_lines:
        lines.append(f"botao {ctrl.pressed} pressionado" + (" (arrastando)" if ctrl.dragging else ""))
    if (ctrl.scrolling or ctrl.coasting) and not calib_lines:
        axis = {"x": "horizontal", "y": "vertical"}.get(ctrl.scroll_axis or "", "decidindo o eixo")
        lines.append("deslizando (inercia)" if ctrl.coasting else f"rolando: {axis}")
    if light_msg:
        lines.append(light_msg)
    if voice_msg and not calib_lines:
        lines.append(f"voz: {voice_msg}")
    if ctrl.lens_on and not calib_lines:
        lines.append("lupa: LIGADA (faca o V de novo para desligar)")
    if debug and feats is not None:
        b = feats.bends
        lines += [
            "dobras: " + " ".join(f"{k[:3]}={v:.0f}" for k, v in b.items()) + f" media={feats.mean_bend:.0f}",
            f"pontas-pulso={feats.tip_wrist:.2f}  "
            f"polegar-base={feats.thumb_spread:.2f}",
        ]
        if thresholds:
            pl, _, pr, _ = thresholds
            lines.append(f"pinca indicador={feats.gap_index:.2f} (clica <{pl:.2f})  "
                         f"medio={feats.gap_middle:.2f} (clica <{pr:.2f})")
            lines.append(f"conferencia 3D: ind={feats.gap_index_3d:.2f} med={feats.gap_middle_3d:.2f} "
                         f"(precisa <{GestureConfig.pinch_max_3d:.2f})")
    if debug and timings:
        lines.append("ms: " + "  ".join(f"{k}={v:.1f}" for k, v in timings.items()))
    lines = [part for line in lines for part in (textwrap.wrap(line, 70) or [""])]  # não corta na borda
    footer = "q: sair  p: pausar  c: centro  d: debug  l: lupa  v: voz  Ctrl+Alt+H: pausar"
    band = frame.copy()
    cv2.rectangle(band, (0, 0), (w, 10 + 22 * len(lines)), (0, 0, 0), -1)
    cv2.rectangle(band, (0, h - 26), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(band, 0.55, frame, 0.45, 0, dst=frame)
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (8, 24 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, footer, (8, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)


# ---------------------------------------------------------------- rastreador
class Tracker:
    """Câmera + MediaPipe + controle do mouse, numa thread separada da interface.

    Importante: no Windows, arrastar/minimizar/fechar uma janela pela barra de
    título prende a thread da interface num loop do sistema até o botão do
    mouse ser solto. Como quem solta o botão é o rastreamento, ele PRECISA
    estar em outra thread; senão o app trava esperando ele mesmo.
    """

    def __init__(self, args, cap, landmarker, classifier, ctrl: Controller, calib, frame_size,
                 pose_landmarker=None, intent_gate: IntentGate | None = None):
        self.args, self.cap, self.landmarker = args, cap, landmarker
        self.pose_landmarker = pose_landmarker
        self.gate = intent_gate or IntentGate(IntentConfig(side=None), frame_width=frame_size[0])
        self.classifier, self.ctrl, self.calib = classifier, ctrl, calib
        self.frame_w, self.frame_h = frame_size
        self.paused, self.debug = False, getattr(args, "debug", False)
        self.pose_every = max(1, getattr(args, "pose_every", 2))
        self.keys: queue.SimpleQueue = queue.SimpleQueue()
        self.stop = threading.Event()
        self.toggle_request = threading.Event()
        self.error: Exception | None = None
        self._lock = threading.Lock()
        self._frame, self._frame_id = None, -1
        self._pose_px = None
        self.ui_stats: dict = {}  # métricas da interface (preenchidas por ui.py), só para o --debug
        self.voice = None         # VoiceTyper (ditado), se ligado
        self.enhancer = None      # LowLightEnhancer (modo pouca luz), se ligado

    def latest(self):
        with self._lock:
            return self._frame, self._frame_id

    def _set_paused(self, paused: bool) -> None:
        self.paused = paused
        print("Pausado" if paused else "Retomado")
        if paused:
            self.ctrl.deactivate()

    def _handle_keys(self, t: float) -> None:
        while True:
            try:
                key = self.keys.get_nowait()
            except queue.Empty:
                return
            if self.calib:
                self.calib.on_key(key, t)
            if key == ord("p"):
                self._set_paused(not self.paused)
            elif key == ord("c"):
                self.ctrl.recenter(t)
            elif key == ord("d"):
                self.debug = not self.debug
            elif key == ord("l"):
                self.ctrl.toggle_lens()
            elif key == ord("v") and self.voice is not None:
                self.ctrl.toggle_voice()

    def run(self) -> None:
        try:
            self._loop()
        except Exception as e:  # mostra o erro em vez de morrer em silêncio
            import traceback
            traceback.print_exc()
            self.error = e
        finally:
            self.ctrl.deactivate()
            self.stop.set()

    def _finish_calibration(self, done: CalibrationRun) -> None:
        save_calibration(done.gesture_samples, done.intent_samples)
        print(f"Calibração salva em {CALIBRATION_PATH}")
        if done.gesture_samples:
            self.classifier = CalibratedClassifier(done.gesture_samples)
            for line in describe(self.classifier):
                print("  " + line)
        if done.intent_samples:
            try:
                self.gate.classifier = IntentClassifier(done.intent_samples)
                for line in describe_intent(self.gate.classifier):
                    print("  " + line)
            except ValueError as e:
                print(f"[aviso] intenção não calibrada: {e}")
        print("Pronto! Já pode usar: faça o gesto PRONTO para ativar.")

    def _mirror(self, landmarks) -> np.ndarray:
        """Pontos normalizados da imagem original -> pixels da imagem espelhada (preview)."""
        return np.array([[(1.0 - p.x) * self.frame_w, p.y * self.frame_h] for p in landmarks])

    def _loop(self) -> None:
        last_ts, fps, avg_dt, t_prev, n = -1, 0.0, 0.0, time.perf_counter(), 0
        flicker_rate, flick_n, flick_t = 0.0, 0, time.perf_counter()
        timings: dict[str, float] = {}
        while not self.stop.is_set():
            t_wait = time.perf_counter()
            ok, raw = self.cap.read()
            if not ok:
                print("[aviso] falha ao ler a câmera")
                time.sleep(0.05)
                continue
            t0 = time.perf_counter()
            t = time.perf_counter()
            ts = max(int(t * 1000), last_ts + 1)
            last_ts = ts
            n += 1
            if self.enhancer is not None:  # pouca luz: tira o ruído e clareia (só quando escuro)
                raw = self.enhancer.process(raw)
            t_light = time.perf_counter()

            # Detecta na imagem ORIGINAL (o modelo do corpo sabe o lado certo assim)
            # e espelha só as coordenadas, para o preview e o movimento.
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
            result = self.landmarker.detect_for_video(image, ts)
            t1 = time.perf_counter()
            if self.pose_landmarker is not None and (n % self.pose_every == 0 or self._pose_px is None):
                pres = self.pose_landmarker.detect_for_video(image, ts)
                if pres.pose_landmarks:
                    pl = pres.pose_landmarks[0]
                    self._pose_px = np.c_[self._mirror(pl), [p.visibility for p in pl]]
                else:
                    self._pose_px = None
            t2 = time.perf_counter()

            hands = [(self._mirror(h), np.array([[p.x, p.y, p.z] for p in result.hand_world_landmarks[i]]))
                     for i, h in enumerate(result.hand_landmarks)]
            gate, intent_vec = self.gate, None
            if self.calib:
                # Calibrando: usa a mão do braço escolhido, em qualquer postura.
                idx = gate.arm_hand(self._pose_px, [h[0] for h in hands]) if gate.enabled else None
                if idx is not None:
                    intent_vec = intent_features(self._pose_px, *hands[idx], gate.cfg.side, gate.cfg.min_visibility)
                status = gate.calibration_status(self._pose_px, hands, idx, intent_vec is not None)
                if idx is None and hands:
                    idx = 0
            else:
                active = self.ctrl.state == ACTIVE and not self.paused
                idx, status = gate.update(t, self._pose_px, hands, active)
                if status.exit and self.ctrl.state == ACTIVE:
                    self.ctrl.deactivate()
                    print("Mão em repouso: modo mão desativado")
                    idx = None

            pose = feats = lm_px = None
            if idx is not None:
                lm_px, world = hands[idx]
                feats = compute_features(world, lm_px)
                pose = self.classifier.update(feats)
            else:
                self.classifier.reset()

            self._handle_keys(t)

            if self.calib:
                self.calib.update(t, feats, intent_vec)
                if self.calib.done:
                    done, self.calib = self.calib, None  # a janela já vê como concluída
                    self._finish_calibration(done)
                pose = None  # não mexe no mouse enquanto calibra

            if self.toggle_request.is_set():
                self.toggle_request.clear()
                self._set_paused(not self.paused)
            if not self.paused:
                self.ctrl.update(t, pose, feats.palm_px if feats else None)
            t3 = time.perf_counter()

            dt = t - t_prev
            t_prev = t
            if dt > 0:  # média do intervalo (média de 1/dt exagera quando os intervalos variam)
                avg_dt = 0.9 * avg_dt + 0.1 * dt if avg_dt else dt
                fps = 1.0 / avg_dt
            new = {"camera": (t0 - t_wait) * 1000, "luz": (t_light - t0) * 1000, "mao": (t1 - t_light) * 1000,
                   "corpo": (t2 - t1) * 1000, "total": (t3 - t0) * 1000}
            timings = {k: 0.9 * timings.get(k, v) + 0.1 * v for k, v in new.items()}
            if t - flick_t >= 1.0:  # quantas vezes por segundo o gesto "piscou" e o cursor seguiu
                flicker_rate = (self.ctrl.flicker_frames - flick_n) / (t - flick_t)
                flick_n, flick_t = self.ctrl.flicker_frames, t

            if not getattr(self.args, "no_preview", False):
                frame = cv2.flip(raw, 1)
                calib = self.calib
                draw_preview(frame, lm_px, pose, self.ctrl, feats, self.paused, self.debug, fps,
                             self.classifier.name, calib.lines(t) if calib else None,
                             getattr(self.classifier, "thresholds", None),
                             status if gate.enabled else None, gate.cfg.side,
                             {**timings, **self.ui_stats, "gesto_piscou/s": flicker_rate}, gate.mode,
                             getattr(self.cap, "fps", None),
                             self.voice.message if self.voice is not None else None,
                             self.enhancer.status() if self.enhancer is not None else None)
                with self._lock:
                    self._frame, self._frame_id = frame, self._frame_id + 1


# ----------------------------------------------------------------------- main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0, help="índice da webcam (padrão 0)")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30, help="fps pedido à webcam (60 se ela suportar)")
    p.add_argument("--low-light", choices=["auto", "on", "off"], default="auto",
                   help="modo pouca luz: tira o ruído e clareia a imagem quando ela escurece (padrão auto)")
    p.add_argument("--backlight", type=float, default=None,
                   help="compensação de luz de fundo da webcam (0 = desligada). Só enquanto o app roda")
    p.add_argument("--gain", type=float, default=None, help="ganho da webcam. Só enquanto o app roda")
    p.add_argument("--self-test", action="store_true",
                   help="testa se tudo carrega (modelos, interface, voz) sem câmera, e sai")
    p.add_argument("--restore-camera", action="store_true",
                   help="devolve a configuração original da webcam (se o app foi fechado à força) e sai")
    p.add_argument("--no-restore-auto-exposure", dest="camera_restore_auto", action="store_false",
                   help="ao sair, não religa a exposição automática da webcam")
    p.add_argument("--exposure", type=float, default=None,
                   help="exposição manual da webcam (Windows: -5, -6, -7...; menor = mais curta). Evita "
                        "que ela caia para 15 fps e borre no escuro. Só enquanto o app roda")
    p.add_argument("--camera-settings", action="store_true",
                   help="abre a janela de configurações do driver da webcam (Windows)")
    p.add_argument("--arm", choices=["right", "left", "off"], default="right",
                   help="braço que controla: a mão dele precisa estar em postura de controle para "
                        "ativar (padrão: right = direito; off = qualquer mão, sem checar postura)")
    p.add_argument("--pose-every", type=int, default=2,
                   help="roda o detector de corpo a cada N frames (padrão 2; 1 = todo frame)")
    p.add_argument("--reach", type=float, default=ControllerConfig.reach,
                   help="fração da largura da câmera que a mão percorre para cruzar todos os "
                        "monitores (menor = mais sensível; padrão %(default)s)")
    p.add_argument("--scroll-speed", type=float, default=ControllerConfig.scroll_speed,
                   help="velocidade da rolagem com o punho (1.0 = acompanha a mão como o cursor)")
    p.add_argument("--scroll-invert", action="store_true",
                   help="inverte o sentido da rolagem (padrão: natural, como arrastar no celular)")
    p.add_argument("--no-inertia", action="store_true", help="ao soltar o punho, a página para na hora")
    p.add_argument("--zoom", type=float, default=2.5, help="aumento da lupa (padrão 2.5x)")
    p.add_argument("--lens-radius", type=int, default=200, help="raio da lupa em px (padrão 200)")
    p.add_argument("--lens-hotkey", default="<ctrl>+<alt>+l",
                   help="atalho global para ligar/desligar a lupa ('' desativa)")
    p.add_argument("--smooth", action="store_true",
                   help="desliza o cursor entre os quadros da câmera (menos 'degraus', até 50 ms de atraso)")
    p.add_argument("--cursor-hz", type=float, default=240.0,
                   help="quantas vezes por segundo o cursor é atualizado ao deslizar (padrão 240)")
    p.add_argument("--hide-cursor-from-capture", action="store_true",
                   help="o cursor-círculo não aparece em gravações/lives (OBS, Discord...); padrão: aparece")
    p.add_argument("--no-topmost", action="store_true",
                   help="não devolve o círculo/lupa para cima da barra de tarefas (para comparar desempenho)")
    p.add_argument("--voice", choices=["auto", "rapido", "intermediario", "bom", "off"], default="auto",
                   help="ditado por voz com o gesto telefone (Whisper local). auto = 'bom' com placa "
                        "NVIDIA, senão 'intermediario'. off desliga")
    p.add_argument("--language", default="pt", help="idioma do ditado (pt, en, es...; auto = detectar)")
    p.add_argument("--mic", default=None, help="microfone (número ou parte do nome; veja --list-mics)")
    p.add_argument("--list-mics", action="store_true", help="lista os microfones e sai")
    p.add_argument("--test-mic", action="store_true",
                   help="grava 2 s de cada microfone enquanto você fala e diz qual captou a sua voz")
    p.add_argument("--voice-hotkey", default="<ctrl>+<alt>+v",
                   help="atalho global que liga/desliga a gravação ('' desativa)")
    p.add_argument("--center", choices=["primary", "desktop"], default="primary",
                   help="onde o cursor aparece ao ativar: centro do monitor principal "
                        "ou centro de todos os monitores juntos")
    p.add_argument("--no-preview", action="store_true", help="não mostra a janela da câmera")
    p.add_argument("--no-overlay", action="store_true", help="não desenha o cursor-círculo")
    p.add_argument("--keep-system-cursor", action="store_true",
                   help="no Windows, não esconde a setinha do sistema enquanto o modo mão está ativo")
    p.add_argument("--debug", action="store_true", help="mostra medidas e tempos na janela")
    p.add_argument("--dry-run", action="store_true", help="não mexe no mouse de verdade")
    p.add_argument("--calibrate", action="store_true",
                   help="grava exemplos dos seus gestos (assistente na janela da câmera)")
    p.add_argument("--calibrate-intent", action="store_true",
                   help="grava só a postura de controle / repouso (mantém a calibração dos gestos)")
    p.add_argument("--no-calibration", action="store_true",
                   help="ignora o calibration.json e usa as regras padrão")
    p.add_argument("--hotkey", default="<ctrl>+<alt>+h",
                   help="atalho global para pausar/retomar (formato pynput; '' desativa)")
    config = load_config(CONFIG_PATH)
    known = {a.dest for a in p._actions}
    unknown = sorted(set(config) - known)
    if unknown:
        print(f"[aviso] {CONFIG_PATH}: opções desconhecidas ignoradas: {', '.join(unknown)}")
    p.set_defaults(**{k: v for k, v in config.items() if k in known})  # a linha de comando ainda manda
    return p.parse_args(argv)


CONFIG_PATH = app_path("config.json")


def self_test(args) -> int:
    """Carrega tudo o que o app usa, sem câmera nem mouse. Serve para conferir o
    executável (no GitHub Actions e no PC de quem baixou). Retorna 0 se ok."""
    ok = True

    def step(name, fn):
        nonlocal ok
        t0 = time.perf_counter()
        try:
            info = fn()
            print(f"  ok    {name} ({time.perf_counter() - t0:.1f} s){': ' + str(info) if info else ''}")
        except Exception as e:
            ok = False
            print(f"  FALHA {name}: {type(e).__name__}: {e}")

    print(f"AwayControls self-test (pasta do app: {APP_DIR})")
    blank = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((480, 640, 3), np.uint8))

    def hand():
        opts = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=ensure_model("hand")),
                                            running_mode=vision.RunningMode.IMAGE)
        with vision.HandLandmarker.create_from_options(opts) as lm:
            return f"{len(lm.detect(blank).hand_landmarks)} mãos numa imagem vazia"

    def pose():
        opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=ensure_model("pose")),
                                            running_mode=vision.RunningMode.IMAGE)
        with vision.PoseLandmarker.create_from_options(opts) as lm:
            lm.detect(blank)

    def interface():
        from PySide6.QtWidgets import QApplication
        import ui
        app = QApplication.instance() or QApplication(sys.argv[:1])
        ws = [ui.CursorOverlay(lambda: ui.CursorState(active=True), lambda: (100, 100), shell_probe=lambda: False),
              ui.LensWindow(lambda: ui.CursorState(lens=True), lambda: (100, 100), grab=lambda r: None)]
        for w in ws:
            w.tick()
            w.close()
        app.processEvents()
        return f"Qt {app.platformName()}"

    def light():
        from lowlight import LowLightEnhancer
        LowLightEnhancer().process(np.full((480, 640, 3), 20, np.uint8))

    def voice():
        import sounddevice as sd
        from voice import load_whisper
        mics = sum(1 for d in sd.query_devices() if d["max_input_channels"] > 0)
        if args.voice == "off":
            return f"{mics} microfone(s); modelo não testado (--voice off)"
        model = load_whisper("base", "cpu")  # o menor, só para conferir que o Whisper roda
        segments, _ = model.transcribe(np.zeros(16000, np.float32), language="pt")
        list(segments)
        return f"{mics} microfone(s); Whisper rodou"

    step("modelo da mão", hand)
    step("modelo do corpo", pose)
    step("interface (Qt)", interface)
    step("modo pouca luz", light)
    step("voz (microfone e Whisper)", voice)
    print("TUDO OK" if ok else "ALGO FALHOU (veja acima)")
    return 0 if ok else 1


def load_config(path: str = CONFIG_PATH) -> dict:
    """Opções salvas (mesmos nomes da linha de comando, com _ no lugar de -), ex.:
    {"exposure": -6, "backlight": 0, "voice": "intermediario"}"""
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return {k.replace("-", "_"): v for k, v in data.items()} if isinstance(data, dict) else {}
    except (OSError, ValueError) as e:
        print(f"[aviso] não consegui ler {path} ({e}); usando os padrões")
        return {}


def _safe_console() -> None:
    """No Windows, um terminal sem UTF-8 (ou a saída redirecionada) não consegue mostrar
    emojis/acentos e o print derrubaria o app. Troca o que não der para mostrar."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv=None):
    _safe_console()
    args = parse_args(argv)
    if args.self_test:
        sys.exit(self_test(args))
    if args.restore_camera:
        from camera import restore_pending
        restore_pending(lambda idx: open_camera(idx, args.width, args.height))
        return
    if args.list_mics:
        from voice import list_microphones
        print(list_microphones())
        return
    if args.test_mic:
        from voice import test_microphones
        mic = int(args.mic) if args.mic is not None and args.mic.isdigit() else args.mic
        test_microphones(mic)
        return
    from PySide6.QtWidgets import QApplication  # cria a interface primeiro: ela ajusta o DPI do processo
    from ui import CursorState, run_gui
    app = QApplication.instance() or QApplication(sys.argv[:1])
    enable_windows_dpi_awareness()

    monitors = get_monitors()
    desktop = Rect(min(r.left for r, _ in monitors), min(r.top for r, _ in monitors),
                   max(r.right for r, _ in monitors), max(r.bottom for r, _ in monitors))
    primary = next(r for r, p in monitors if p)
    center = primary.center if args.center == "primary" else desktop.center
    print(f"Monitores: {[(r.left, r.top, r.width, r.bottom - r.top) for r, _ in monitors]}")
    print(f"Área total: {desktop}  |  centro de ativação: {center}")

    mouse = DryRunMouse() if args.dry_run else PynputMouse()
    cap = open_camera(args.camera, args.width, args.height, args.fps, args.camera_settings)
    # perfil de câmera só enquanto o app roda: guarda os valores atuais e restaura ao sair
    from camera import CameraProfile, CameraSettings
    cam_settings = CameraSettings(cap, args.camera, restore_auto=args.camera_restore_auto)
    cam_settings.apply(CameraProfile(args.exposure, args.backlight, args.gain))
    import atexit
    atexit.register(cam_settings.restore)  # rede de segurança: qualquer saída do Python (já restaurado = nada)
    ok, frame = cap.read()
    if not ok:
        sys.exit("A câmera abriu mas não retornou imagem.")
    frame_h, frame_w = frame.shape[:2]
    cap = ThreadedCamera(cap)

    # o controlador calcula 1 posição por quadro da câmera. Com --smooth, o SmoothCursor
    # desliza o cursor do sistema até ela a ~240 Hz. Padrão: direto (mais fiel à mão).
    out = SmoothCursor(mouse, rate_hz=args.cursor_hz) if args.smooth else mouse
    ctrl = Controller(out, desktop, center, frame_w, ControllerConfig(
        reach=args.reach, scroll_speed=args.scroll_speed, scroll_invert=args.scroll_invert,
        scroll_inertia=not args.no_inertia))
    voice = None
    if args.voice != "off":
        try:
            from voice import MicRecorder, VoiceConfig, VoiceTyper
            mic = int(args.mic) if args.mic is not None and args.mic.isdigit() else args.mic
            typer = (lambda text: print(f"[dry-run] digitaria: {text!r}")) if args.dry_run else None
            kwargs = {"typer": typer} if typer else {}
            voice = VoiceTyper(VoiceConfig(quality=args.voice,
                                           language=None if args.language == "auto" else args.language),
                               recorder=MicRecorder(mic), **kwargs)
            ctrl.on_voice_start, ctrl.on_voice_stop = voice.start, voice.stop
        except ImportError as e:
            print(f"[aviso] ditado por voz desligado: falta uma biblioteca ({e}). "
                  "Rode: pip install -r requirements.txt")
    classifier = None if args.no_calibration else load_calibration()
    if classifier is not None:
        print(f"Usando calibração de {CALIBRATION_PATH}")
        for line in describe(classifier):
            print("  " + line)
    else:
        classifier = GestureClassifier()
        if not args.calibrate:
            print("Sem calibração: usando regras padrão. Para melhorar, rode com --calibrate")
    side = None if args.arm == "off" else args.arm
    intent_clf = None if args.no_calibration else load_intent()
    calib = None
    if args.calibrate or args.calibrate_intent:
        if args.no_preview:
            sys.exit("A calibração precisa da janela da câmera (tire o --no-preview).")
        if args.calibrate_intent and not side:
            sys.exit("--calibrate-intent precisa de um braço (--arm right ou --arm left).")
        steps = INTENT_STEPS if args.calibrate_intent else (STEPS if side else GESTURE_STEPS)
        calib = CalibrationRun(steps)
    hand_opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=ensure_model("hand")),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2 if side else 1,  # 2: acha a mão do braço certo mesmo com a outra na imagem
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    pose_landmarker = None
    if side:
        pose_landmarker = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_model("pose")),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        ))
        if intent_clf is not None:
            print(f"Intenção (braço {SIDE_NAMES[side]}): usando a sua calibração")
            for line in describe_intent(intent_clf):
                print("  " + line)
        else:
            print(f"Intenção (braço {SIDE_NAMES[side]}): regra padrão (mão acima da cintura, não pendurada). "
                  "Para aprender a sua postura: --calibrate-intent")

    if calib:
        print("Calibração: siga as instruções na janela da câmera.")
    else:
        print("Pronto! Levante o braço e faça o gesto PRONTO para a câmera. (q ou Ctrl+C para sair)")

    with vision.HandLandmarker.create_from_options(hand_opts) as landmarker:
        tracker = Tracker(args, cap, landmarker, classifier, ctrl, calib, (frame_w, frame_h),
                          pose_landmarker, IntentGate(IntentConfig(side=side), intent_clf, frame_w))
        import ui as _ui
        tracker.ui_stats = _ui.UI_STATS
        tracker.voice = voice
        if args.low_light != "off":
            from lowlight import LowLightConfig, LowLightEnhancer
            tracker.enhancer = LowLightEnhancer(LowLightConfig(mode=args.low_light))
        hotkeys = {k: fn for k, fn in ((args.hotkey, tracker.toggle_request.set),
                                       (args.lens_hotkey, ctrl.toggle_lens),
                                       (args.voice_hotkey if voice else "", ctrl.toggle_voice)) if k}
        if hotkeys:
            try:
                from pynput import keyboard
                keyboard.GlobalHotKeys(hotkeys).start()
            except Exception as e:
                print(f"[aviso] atalhos globais indisponíveis ({e})")

        def cursor_state() -> CursorState:
            vstate = voice.state if voice is not None else None
            return CursorState(ctrl.state == ACTIVE and not tracker.paused, ctrl.pressed, ctrl.dragging,
                               ctrl.scrolling, ctrl.scroll_axis, ctrl.lens_on,
                               vstate if vstate in ("gravando", "transcrevendo") else None)

        worker = threading.Thread(target=tracker.run, name="hand-tracker", daemon=True)
        worker.start()
        try:
            run_gui(app, tracker, preview=not args.no_preview, overlay=not args.no_overlay,
                    get_state=cursor_state,
                    # posição real: o Qt pergunta ao sistema; no dry-run o mouse não se mexe
                    get_pos=mouse.position if args.dry_run else None,
                    hide_system_cursor=not args.keep_system_cursor and not args.dry_run,
                    lens_radius=args.lens_radius, lens_zoom=args.zoom, keep_on_top=not args.no_topmost,
                    cursor_in_capture=not args.hide_cursor_from_capture)
        except KeyboardInterrupt:
            pass
        finally:
            tracker.stop.set()
            worker.join(timeout=5)
            ctrl.deactivate()  # garante que nenhum botão fique preso
            if voice is not None:
                voice.close()
            if out is not mouse:
                out.close()
            cap.release(on_close=cam_settings.restore)
            if pose_landmarker is not None:
                pose_landmarker.close()
    if tracker.error:
        sys.exit(f"Erro no rastreamento: {tracker.error}")


if __name__ == "__main__":
    main()
