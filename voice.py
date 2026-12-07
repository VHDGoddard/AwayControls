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
import sys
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


GPU_HINT = ("Para usar a placa de vídeo no ditado, instale as bibliotecas CUDA 12 (uma vez só):\n"
            "    .venv\\Scripts\\python -m pip install nvidia-cublas-cu12 \"nvidia-cudnn-cu12==9.*\"")
GPU, CPU = "placa de video", "CPU"


def add_nvidia_dll_dirs() -> list[str]:
    """Windows: as bibliotecas CUDA instaladas via pip (nvidia-cublas-cu12,
    nvidia-cudnn-cu12) ficam em site-packages/nvidia/*/bin, fora do caminho em
    que o Windows procura DLLs. Coloca essas pastas no caminho."""
    if sys.platform != "win32":
        return []
    import importlib.util
    import os
    added = []
    for pkg in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_runtime", "nvidia.cuda_nvrtc"):
        try:
            spec = importlib.util.find_spec(pkg)
        except (ImportError, ValueError):
            spec = None
        for base in (spec.submodule_search_locations or []) if spec else []:
            path = os.path.join(base, "bin")
            if os.path.isdir(path) and path not in added:
                os.add_dll_directory(path)
                os.environ["PATH"] = path + os.pathsep + os.environ.get("PATH", "")
                added.append(path)
    return added


def cuda_available() -> bool:
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def is_gpu_error(e: Exception) -> bool:
    msg = str(e).lower()
    return any(k in msg for k in ("cublas", "cudnn", "cuda", "cudart"))


def load_whisper(model_name: str, device: str):
    """Carrega o Whisper. Na placa de vídeo, faz uma transcrição de teste: a falta
    das bibliotecas CUDA (cublas64_12.dll, cuDNN) só aparece ao transcrever."""
    from faster_whisper import WhisperModel
    if device == "cuda":
        model = WhisperModel(model_name, device="cuda", compute_type="float16")
        segments, _ = model.transcribe(np.zeros(SAMPLE_RATE, np.float32), language="en", vad_filter=False)
        list(segments)
        return model
    return WhisperModel(model_name, device="cpu", compute_type="int8")


def resolve_quality(quality: str, gpu: bool | None = None) -> str:
    if quality == "auto":
        return "bom" if (cuda_available() if gpu is None else gpu) else "intermediario"
    return quality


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
                 model_factory: Callable[[str, str], object] = load_whisper,
                 typer: Callable[[str], None] = pynput_typer, log: Callable[[str], None] = print,
                 gpu: bool | None = None):
        self.cfg = cfg or VoiceConfig()
        self.recorder = recorder or MicRecorder()
        self.model_factory, self.typer, self.log = model_factory, typer, log
        self._gpu_hint = gpu  # None = detectar (testes podem forçar)
        self.quality = resolve_quality(self.cfg.quality, gpu if gpu is not None else False)
        self.model_name, self.beam = QUALITIES[self.quality]
        self.model = None
        self.where = ""
        self.state = LOADING
        self.message = "carregando o modelo de voz..."
        self.last_text = ""
        self._load_failed = False
        self._model_ready = threading.Event()
        self._jobs: queue.Queue = queue.Queue()
        self._recording = False
        self.typing = False  # True enquanto digita (a janela do app ignora essas teclas)
        threading.Thread(target=self._load, name="voz-modelo", daemon=True).start()
        threading.Thread(target=self._work, name="voz-transcricao", daemon=True).start()

    # -------------------------------------------------------------- modelo
    def _set_quality(self, quality: str) -> None:
        self.quality = quality
        self.model_name, self.beam = QUALITIES[quality]

    def _load_cpu(self) -> None:
        self.model, self.where = self.model_factory(self.model_name, "cpu"), CPU

    def _load(self) -> None:
        try:
            t0 = time.perf_counter()
            add_nvidia_dll_dirs()
            gpu = cuda_available() if self._gpu_hint is None else self._gpu_hint
            self._set_quality(resolve_quality(self.cfg.quality, gpu))
            self.message = f"carregando modelo {self.quality} ({self.model_name})..."
            self.log(f"[voz] carregando o modelo '{self.quality}' ({self.model_name}); "
                     "na primeira vez ele é baixado e pode demorar...")
            if gpu:
                try:
                    self.model, self.where = self.model_factory(self.model_name, "cuda"), GPU
                except Exception as e:
                    self.log(f"[voz] placa de vídeo NVIDIA encontrada, mas não deu para usá-la "
                             f"({str(e).splitlines()[0][:120]}); usando a CPU.\n[voz] {GPU_HINT}")
                    gpu = False
                    if self.cfg.quality == "auto":  # sem placa, o "bom" fica lento demais
                        self._set_quality("intermediario")
            if not gpu:
                self._load_cpu()
            self.log(f"[voz] pronto: '{self.quality}' na {self.where} ({time.perf_counter() - t0:.1f} s). "
                     "Segure o 🤙 e fale.")
            if not self._recording:
                self.state, self.message = READY_, f"pronta ({self.quality}, {self.where})"
        except Exception as e:
            self._load_failed = True
            self.state, self.message = ERROR, f"erro ao carregar o modelo: {e}"
            self.log(f"[voz] {self.message}")
        finally:
            self._model_ready.set()

    # ------------------------------------------------------------- gravação
    def start(self) -> None:
        if self._recording or self._load_failed:  # só um modelo que não carregou impede gravar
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
            t0 = time.perf_counter()
            try:
                try:
                    text = self.transcribe(audio)
                except Exception as e:
                    if not (self.where == GPU and is_gpu_error(e)):
                        raise
                    # placa de vídeo falhou no meio do uso: recarrega na CPU e tenta de novo
                    self.log(f"[voz] a placa de vídeo falhou ({str(e).splitlines()[0][:120]}); "
                             f"mudando para a CPU.\n[voz] {GPU_HINT}")
                    if self.cfg.quality == "auto":
                        self._set_quality("intermediario")
                    self._load_cpu()
                    text = self.transcribe(audio)
            except Exception as e:
                self.state, self.message = ERROR, f"erro na transcrição: {e}"
                self.log(f"[voz] {self.message}")
                continue
            secs = time.perf_counter() - t0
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


def _input_devices():
    """[(índice, nome, sistema de áudio, taxa)] dos aparelhos com entrada."""
    import sounddevice as sd
    apis = sd.query_hostapis()
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            name = " ".join(str(d["name"]).split())
            out.append((i, name, apis[d["hostapi"]]["name"], int(d["default_samplerate"])))
    return out


def _default_input() -> int | None:
    import sounddevice as sd
    try:
        idx = sd.default.device[0]
        return None if idx is None or idx < 0 else int(idx)
    except Exception:
        return None


def list_microphones() -> str:
    default = _default_input()
    lines = ["Os nomes se repetem porque o Windows tem vários sistemas de áudio (MME, DirectSound,",
             "WASAPI...): é o mesmo aparelho. O marcado com * é o padrão, usado se você não passar --mic.", ""]
    for i, name, api, rate in _input_devices():
        mark = "*" if i == default else " "
        note = "  <- qualidade de telefone (Bluetooth 'Hands-Free')" if rate <= 8000 else ""
        lines.append(f"{mark} {i:3d}  {name}  [{api}, {rate} Hz]{note}")
    lines += ["", "Na dúvida, rode --test-mic e fale: ele mostra qual microfone captou a sua voz."]
    return "\n".join(lines)


def _level_bar(rms: float, width: int = 30) -> tuple[str, float]:
    db = 20 * np.log10(max(rms, 1e-6))
    filled = int(round(np.clip((db + 60) / 60, 0, 1) * width))
    return "#" * filled + "." * (width - filled), db


def test_microphones(device=None, seconds: float = 2.0, log: Callable[[str], None] = print) -> int | None:
    """Grava `seconds` de cada microfone enquanto a pessoa fala e mostra o volume.
    Retorna o índice do que captou mais som."""
    devices = _input_devices()
    if device is not None:
        chosen = [d for d in devices if d[0] == device or (isinstance(device, str) and device.lower() in d[1].lower())]
    else:
        # um por aparelho físico (o Windows repete cada um em vários sistemas de áudio)
        seen, chosen = set(), []
        for d in devices:
            key = d[1].lower()[:31]  # o MME corta os nomes em 31 letras
            if key in seen or "mapeador" in key or "driver de captura" in key or "mapper" in key:
                continue
            seen.add(key)
            chosen.append(d)
    if not chosen:
        log("Nenhum microfone encontrado.")
        return None
    log(f"Fale SEM PARAR (conte de 1 a 30) enquanto testo {len(chosen)} microfone(s), {seconds:.0f} s cada...\n")
    best, best_rms = None, 0.0
    for i, name, api, rate in chosen:
        rec = MicRecorder(i)
        try:
            rec.start()
            time.sleep(seconds)
            audio = rec.stop()
        except Exception as e:
            log(f"  [{i:3d}] {name[:45]:45s}  não abriu ({str(e).splitlines()[0][:50]})")
            continue
        rms = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0
        bar, db = _level_bar(rms)
        log(f"  [{i:3d}] {name[:45]:45s}  {bar} {db:6.1f} dB")
        if rms > best_rms:
            best, best_rms = i, rms
    if best is None or best_rms < 0.004:
        log("\nNenhum microfone captou voz. Confira se o fone está ligado e se o Windows deu acesso ao microfone.")
        return None
    name = next(d[1] for d in chosen if d[0] == best)
    default = _default_input()
    tip = "(já é o padrão, não precisa de --mic)" if best == default else f"use: --mic {best}"
    log(f"\nO que mais captou a sua voz: [{best}] {name}  {tip}")
    return best
