"""Calibração guiada: grava exemplos dos seus gestos e da sua postura de controle.

Rode:  python hand_mouse.py --calibrate          (gestos + intenção, 8 passos)
       python hand_mouse.py --calibrate-intent   (só os 2 passos de intenção)

Para cada passo, aperte ESPAÇO e faça o que a tela pede enquanto mexe a mão
pela área que você vai usar. O resultado vai para calibration.json, que o app
carrega automaticamente nas próximas vezes.
"""
from __future__ import annotations

import json
import os
import time

from gestures import FEATURE_NAMES, PINCH_LEFT, PINCH_RIGHT, READY, CalibratedClassifier, HandFeatures
from intent import CONTROL, INTENT_FEATURE_NAMES, REST, IntentClassifier

CALIBRATION_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")

# (rótulo, nome, instrução, tipo, segundos) -- sem acentos: a fonte do OpenCV não desenha
GESTURE_STEPS = [
    (READY, "GESTO PRONTO",
     "Joinha com os dedos curvados, polegar perto do indicador SEM encostar.", "gesture", 4.0),
    (PINCH_LEFT, "CLIQUE ESQUERDO", "Encoste a ponta do polegar na ponta do INDICADOR.", "gesture", 4.0),
    (PINCH_RIGHT, "CLIQUE DIREITO", "Encoste a ponta do polegar na ponta do dedo MEDIO.", "gesture", 4.0),
    ("ABERTA", "MAO ABERTA", "Mao aberta, dedos esticados.", "gesture", 4.0),
    ("PUNHO", "MAO FECHADA (ROLAR)",
     "Feche a mao (punho): e o gesto de ROLAR a pagina. Mexa o punho para cima, para baixo e para os lados.",
     "gesture", 4.0),
    ("LIVRE", "MOVIMENTO LIVRE",
     "Mexa a mao como no dia a dia (apontar, relaxar, coisas aleatorias), mas SEM o gesto PRONTO.",
     "gesture", 4.0),
]
INTENT_STEPS = [
    (CONTROL, "CONTROLANDO",
     "Finja que esta usando a tela: gesto PRONTO e pincas, braco esticado, de lado, cruzando o corpo, "
     "alto e baixo. Varie bastante!", "intent", 10.0),
    (REST, "NAO CONTROLANDO",
     "Deixe a mao APARECENDO mas sem querer controlar: no colo, apoiada, cocando, gesticulando, relaxada.",
     "intent", 10.0),
]
STEPS = GESTURE_STEPS + INTENT_STEPS


# ------------------------------------------------------------------ arquivo
def _read(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def load_calibration(path: str = CALIBRATION_PATH) -> CalibratedClassifier | None:
    data = _read(path)
    if not data.get("samples"):
        return None
    if data.get("feature_names") != FEATURE_NAMES:
        print("[aviso] a calibração dos gestos é de uma versão antiga; rode --calibrate de novo.")
        return None
    return CalibratedClassifier(data["samples"])


def load_intent(path: str = CALIBRATION_PATH) -> IntentClassifier | None:
    data = _read(path)
    if not data.get("intent_samples") or data.get("intent_feature_names") != INTENT_FEATURE_NAMES:
        return None
    try:
        return IntentClassifier(data["intent_samples"])
    except ValueError:
        return None


def _rounded(samples: dict) -> dict:
    return {k: [[round(x, 4) for x in v] for v in vecs] for k, vecs in samples.items()}


def save_calibration(samples: dict | None = None, intent_samples: dict | None = None,
                     path: str = CALIBRATION_PATH) -> None:
    """Salva gestos e/ou intenção, mantendo a outra parte que já estava no arquivo."""
    data = _read(path)
    data.update(version=2, created=time.strftime("%Y-%m-%d %H:%M:%S"))
    if samples is not None:
        data.update(feature_names=FEATURE_NAMES, samples=_rounded(samples))
    if intent_samples is not None:
        data.update(intent_feature_names=INTENT_FEATURE_NAMES, intent_samples=_rounded(intent_samples))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh)


def describe(clf: CalibratedClassifier) -> list[str]:
    pl, rl, pr, rr = clf.thresholds
    acc = clf.accuracy()
    out = [
        f"gestos: acerto estimado (pronto/pinça vs. resto): {acc * 100:.0f}%",
        f"clique esquerdo: encosta < {pl:.2f}, solta > {rl:.2f}",
        f"clique direito:  encosta < {pr:.2f}, solta > {rr:.2f}",
    ]
    out += [f"[aviso] {w}" for w in clf.warnings]
    if acc < 0.9:
        out.append("[aviso] acerto baixo: os gestos gravados ficaram parecidos entre si. "
                   "Rode --calibrate de novo, caprichando em cada gesto.")
    return out


def describe_intent(clf: IntentClassifier) -> list[str]:
    acc = clf.accuracy()
    n_c, n_r = int((clf.y == CONTROL).sum()), int((clf.y == REST).sum())
    out = [f"intenção: acerto estimado (controlando vs. não): {acc * 100:.0f}%  "
           f"({n_c} exemplos controlando, {n_r} em repouso)"]
    if acc < 0.85:
        out.append("[aviso] as posturas de 'controlando' e 'não controlando' ficaram parecidas. "
                   "Rode --calibrate-intent de novo, exagerando a diferença.")
    return out


# --------------------------------------------------------------- assistente
class CalibrationRun:
    """Máquina de estados do assistente. A janela chama on_key/update/lines."""

    def __init__(self, steps=STEPS, countdown_secs: float = 1.5, min_samples: int = 30,
                 record_secs: float | None = None):
        self.steps = list(steps)
        self.countdown_secs, self.min_samples = countdown_secs, min_samples
        self.record_override = record_secs
        self.step = 0
        self.phase = "wait"  # wait -> countdown -> record -> (próximo passo) ... -> done
        self.t0 = 0.0
        self.samples: dict[str, list] = {s[0]: [] for s in self.steps}
        self.message = ""

    @property
    def done(self) -> bool:
        return self.phase == "done"

    @property
    def current(self):
        return self.steps[self.step]

    @property
    def record_secs(self) -> float:
        return self.record_override or self.current[4]

    def _of_kind(self, kind: str) -> dict | None:
        out = {s[0]: self.samples[s[0]] for s in self.steps if s[3] == kind}
        return out or None

    @property
    def gesture_samples(self) -> dict | None:
        return self._of_kind("gesture")

    @property
    def intent_samples(self) -> dict | None:
        return self._of_kind("intent")

    def on_key(self, key: int, t: float) -> None:
        if key == ord(" ") and self.phase == "wait":
            self.phase, self.t0, self.message = "countdown", t, ""
        elif key in (8, ord("b")) and self.phase == "wait" and self.step > 0:  # voltar
            self.step -= 1
            self.samples[self.current[0]] = []

    def update(self, t: float, feats: HandFeatures | None, intent_vec=None) -> None:
        if self.phase == "countdown" and t - self.t0 >= self.countdown_secs:
            self.phase, self.t0 = "record", t
            self.samples[self.current[0]] = []
        elif self.phase == "record":
            label, _, _, kind, _ = self.current
            vec = feats.vector() if (kind == "gesture" and feats is not None) else intent_vec
            if vec is not None:
                self.samples[label].append(list(vec))
            if t - self.t0 >= self.record_secs:
                n = len(self.samples[label])
                if n < self.min_samples:
                    what = "a mao" if kind == "gesture" else "a mao junto com o braco"
                    self.message = f"So vi {what} em {n} frames. Tente de novo (ESPACO)."
                    self.phase = "wait"
                else:
                    self.step += 1
                    self.phase = "done" if self.step >= len(self.steps) else "wait"
                    self.message = f"OK! {n} exemplos gravados."

    def lines(self, t: float) -> list[str]:
        if self.done:
            return ["Calibracao concluida!"]
        _, name, instr, kind, _ = self.current
        out = [f"CALIBRACAO {self.step + 1}/{len(self.steps)} {name}", instr]
        if self.phase == "wait":
            out.append("ESPACO = gravar   b = voltar   q = cancelar")
        elif self.phase == "countdown":
            out.append(f"Prepare... {self.countdown_secs - (t - self.t0):.1f}")
        else:
            n = len(self.samples[self.current[0]])
            out.append(f"GRAVANDO {self.record_secs - (t - self.t0):.1f}s ({n})")
        if self.message:
            out.append(self.message)
        return out
