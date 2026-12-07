"""Ditado por voz 100% local: segura o 🤙, fala, solta -> o texto é digitado.

Usa o faster-whisper (Whisper otimizado, roda no seu PC). Três qualidades:

  rapido         Whisper base            ~145 MB  qualquer PC, resposta quase instantânea
  intermediario  Whisper small           ~480 MB  CPU razoável
  bom            Whisper large-v3-turbo  ~1,6 GB  placa de vídeo NVIDIA (ou CPU forte, mais lento)
  auto           "bom" se houver placa NVIDIA utilizável, senão "intermediario"

O modelo é baixado só na primeira vez (fica no cache da Hugging Face) e
carregado em segundo plano, então a câmera não espera. Nenhum áudio sai do PC.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

QUALITIES = {
    "rapido": ("base", 1),            # (modelo, beam_size)
    "intermediario": ("small", 3),
    "bom": ("large-v3-turbo", 5),
}
SAMPLE_RATE = 16000

# Frases que o Whisper "inventa" quando só há silêncio/ruído (vêm de legendas da internet).
HALLUCINATIONS = ("amara.org", "inscreva-se no canal", "legendas pela comunidade", "obrigado por assistir")

LOADING, READY_, RECORDING, TRANSCRIBING, ERROR = "carregando", "pronto", "gravando", "transcrevendo", "erro"


def cuda_available() -> bool:
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def resolve_quality(quality: str) -> str:
    if quality == "auto":
        return "bom" if cuda_available() else "intermediario"
    return quality


def default_model_factory(model_name: str):
    """Carrega o Whisper na placa de vídeo se der; senão na CPU (int8)."""
    from faster_whisper import WhisperModel
    if cuda_available():
        try:
            return WhisperModel(model_name, device="cuda", compute_type="float16"), "placa de video"
        except Exception as e:  # ex.: faltam as DLLs do CUDA/cuDNN no Windows
            print(f"[voz] placa de vídeo indisponível ({e}); usando a CPU")
    return WhisperModel(model_name, device="cpu", compute_type="int8"), "CPU"


def clean_text(text: str) -> str:
    text = " ".join(text.split())
    low = text.lower()
    if any(h in low for h in HALLUCINATIONS):
        return ""
    return text


class MicRecorder:
    """Grava do microfone em 16 kHz mono (reamostra se o aparelho não suportar)."""

    def __init__(self, device: int | str | None = None):
        self.device = device
        self.stream = None
        self.chunks: list[np.ndarray] = []
        self.rate = SAMPLE_RATE

    def _callback(self, indata, frames, time_info, status):
        self.chunks.append(indata[:, 0].copy())

    def start(self) -> None:
        import sounddevice as sd
        self.chunks = []
        try:
            self.rate = SAMPLE_RATE
            self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                         device=self.device, callback=self._callback)
        except Exception:
            # alguns microfones (ex.: WASAPI) só aceitam a taxa nativa
            self.rate = int(sd.query_devices(self.device, "input")["default_samplerate"])
            self.stream = sd.InputStream(samplerate=self.rate, channels=1, dtype="float32",
                                         device=self.device, callback=self._callback)
        self.stream.start()

    def stop(self) -> np.ndarray:
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        audio = np.concatenate(self.chunks) if self.chunks else np.zeros(0, np.float32)
        if self.rate != SAMPLE_RATE and len(audio):
            n = int(len(audio) * SAMPLE_RATE / self.rate)
            audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
        return audio


def pynput_typer(text: str) -> None:
    from pynput.keyboard import Controller
    Controller().type(text)


@dataclass
class VoiceConfig:
    quality: str = "auto"
    language: str | None = "pt"      # None = detectar automaticamente
    min_seconds: float = 0.4         # gravações mais curtas são ignoradas
    min_rms: float = 0.004           # abaixo disso é silêncio
    trailing_space: bool = True      # espaço no fim, para ditar várias vezes seguidas


class VoiceTyper:
    """Liga o gesto ao Whisper. start()/stop() são chamados pelo controlador."""

    def __init__(self, cfg: VoiceConfig | None = None, recorder=None,
                 model_factory: Callable = default_model_factory, typer: Callable[[str], None] = pynput_typer,
                 log: Callable[[str], None] = print):
        self.cfg = cfg or VoiceConfig()
        self.quality = resolve_quality(self.cfg.quality)
        self.model_name, self.beam = QUALITIES[self.quality]
        self.recorder = recorder or MicRecorder()
        self.model_factory, self.typer, self.log = model_factory, typer, log
        self.model = None
        self.where = ""
        self.state = LOADING
        self.message = f"carregando modelo {self.quality} ({self.model_name})..."
        self.last_text = ""
        self._model_ready = threading.Event()
        self._jobs: queue.Queue = queue.Queue()
        self._recording = False
        self.typing = False  # True enquanto digita (a janela do app ignora essas teclas)
        threading.Thread(target=self._load, name="voz-modelo", daemon=True).start()
        threading.Thread(target=self._work, name="voz-transcricao", daemon=True).start()

    # -------------------------------------------------------------- modelo
    def _load(self) -> None:
        try:
            t0 = time.monotonic()
            self.log(f"[voz] carregando o modelo '{self.quality}' ({self.model_name}); "
                     "na primeira vez ele é baixado e pode demorar...")
            self.model, self.where = self.model_factory(self.model_name)
            self.log(f"[voz] pronto ({self.where}, {time.monotonic() - t0:.1f} s). Segure o 🤙 e fale.")
            if not self._recording:
                self.state, self.message = READY_, f"pronta ({self.quality}, {self.where})"
        except Exception as e:
            self.state, self.message = ERROR, f"erro ao carregar o modelo: {e}"
            self.log(f"[voz] {self.message}")
        finally:
            self._model_ready.set()

    # ------------------------------------------------------------- gravação
    def start(self) -> None:
        if self._recording or self.state == ERROR:
            return
        try:
            self.recorder.start()
        except Exception as e:
            self.state, self.message = ERROR, f"microfone indisponível: {e}"
            self.log(f"[voz] {self.message}")
            return
        self._recording = True
        self.state, self.message = RECORDING, "gravando... (solte o gesto para digitar)"

    def stop(self) -> None:
        if not self._recording:
            return
        self._recording = False
        audio = self.recorder.stop()
        self._jobs.put(audio)
        self.state, self.message = TRANSCRIBING, "transcrevendo..."

    # ---------------------------------------------------------- transcrição
    def transcribe(self, audio: np.ndarray) -> str:
        cfg = self.cfg
        if len(audio) < cfg.min_seconds * SAMPLE_RATE:
            return ""
        if float(np.sqrt(np.mean(np.square(audio)))) < cfg.min_rms:
            return ""
        segments, _info = self.model.transcribe(audio, language=cfg.language, beam_size=self.beam,
                                                vad_filter=True, condition_on_previous_text=False)
        return clean_text(" ".join(s.text.strip() for s in segments))

    def _work(self) -> None:
        while True:
            audio = self._jobs.get()
            if audio is None:
                return
            self._model_ready.wait()
            if self.model is None:
                continue
            t0 = time.monotonic()
            try:
                text = self.transcribe(audio)
            except Exception as e:
                self.state, self.message = ERROR, f"erro na transcrição: {e}"
                self.log(f"[voz] {self.message}")
                continue
            secs = time.monotonic() - t0
            if text:
                self.last_text = text
                self.typing = True
                try:
                    self.typer(text + (" " if self.cfg.trailing_space else ""))
                finally:
                    time.sleep(0.05)  # as últimas teclas ainda podem estar na fila do sistema
                    self.typing = False
                self.log(f"[voz] ({secs:.1f} s) {text}")
                msg = f"digitado: {text[:40]}{'...' if len(text) > 40 else ''}"
            else:
                msg = "nao entendi (silencio?)"
            if not self._recording and self._jobs.empty():
                self.state, self.message = READY_, msg

    def close(self) -> None:
        if self._recording:
            self._recording = False
            try:
                self.recorder.stop()
            except Exception:
                pass
        self._jobs.put(None)


def list_microphones() -> str:
    import sounddevice as sd
    lines = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            mark = "*" if i == sd.default.device[0] else " "
            lines.append(f"{mark} {i:3d}  {d['name']}  ({int(d['default_samplerate'])} Hz)")
    return "\n".join(lines) or "nenhum microfone encontrado"
