"""Reconhecimento dos gestos a partir dos 21 pontos da mão do MediaPipe.

Gestos:
  READY       -> gesto de "pronto": parecido com um joinha, dedos curvados e o
                 polegar perto do indicador mas SEM encostar (ativa e move o cursor)
  PINCH_LEFT  -> ponta do polegar encostando na ponta do indicador (botão esquerdo)
  PINCH_RIGHT -> ponta do polegar encostando na ponta do dedo médio (botão direito)
  FIST        -> punho fechado (agarra a página para rolar)
  LENS        -> "V" de paz: indicador e médio esticados (liga/desliga a lupa)
  PHONE       -> 🤙 "telefone": polegar e mindinho esticados (segura = grava e digita a voz)
  OTHER       -> qualquer outra coisa (mão aberta, punho fechado, etc.)

Há dois classificadores:
  GestureClassifier     -> regras fixas (usado quando não há calibração)
  CalibratedClassifier  -> aprende com exemplos da SUA mão (ver calibration.py)

As medidas usam os "world landmarks" (coordenadas 3D em metros) e são
normalizadas pelo tamanho da palma, então funcionam com a mão perto ou longe
da câmera.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_TIP = 5, 8
MIDDLE_MCP, MIDDLE_TIP = 9, 12
RING_MCP, PINKY_MCP = 13, 17

# (MCP, PIP, DIP, TIP) de cada dedo
FINGERS = {
    "indicador": (5, 6, 7, 8),
    "medio": (9, 10, 11, 12),
    "anelar": (13, 14, 15, 16),
    "minimo": (17, 18, 19, 20),
}

# Pontos usados como "centro da palma" para mover o cursor: são estáveis
# mesmo quando os dedos se mexem para fazer a pinça.
PALM_POINTS = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)

READY, PINCH_LEFT, PINCH_RIGHT, OTHER = "PRONTO", "PINCH_LEFT", "PINCH_RIGHT", "OTHER"
FIST = "PUNHO"  # mesmo nome do passo de calibração "mão fechada": calibrações antigas já servem
LENS = "LUPA"   # "V" (sinal de paz): indicador e médio esticados, anelar e mínimo dobrados
PHONE = "TELEFONE"  # 🤙 polegar e mindinho esticados, os outros dobrados: ditado por voz


@dataclass
class GestureConfig:
    # --- Gesto "pronto" (regras fixas; com calibração estes valores não são usados) ---
    # Soma das dobras (graus) nas 3 articulações de cada dedo, medida a partir
    # da linha pulso->base do dedo. Dedo esticado ~40, gesto "pronto" ~70-120,
    # punho fechado ~220+.
    ready_mean_bend_min: float = 65.0
    ready_mean_bend_max: float = 200.0
    ready_finger_bend_min: float = 40.0    # nenhum dedo pode estar esticado
    ready_finger_bend_max: float = 225.0   # nem totalmente fechado
    ready_bend_spread_max: float = 90.0    # os 4 dedos curvados de forma parecida
    # Distância média ponta-dos-dedos -> pulso, em "palmas".
    # Mão aberta ~1.9, gesto "pronto" ~1.7, punho ~0.85.
    ready_tip_wrist_min: float = 1.0
    ready_tip_wrist_max: float = 1.95
    # Distância polegar <-> indicador NA IMAGEM, em "palmas" (perto, mas sem
    # encostar). Gesto "pronto" ~0.55; pinça encostada ~0.1.
    ready_gap_min: float = 0.33
    ready_gap_max: float = 1.5
    # Polegar levantado, longe da base do indicador (como num joinha).
    # Mão relaxada fica em ~0.35-0.4; o gesto "pronto" em ~0.7.
    ready_thumb_spread_min: float = 0.5

    # --- Pinças (cliques) ---
    # Medidas NA IMAGEM (2D), em "palmas": a profundidade estimada pelo
    # MediaPipe é ruim nessa posição de mão e deixava pinça e "pronto" iguais.
    pinch_press: float = 0.25    # abaixo disso conta como "encostou"
    pinch_release: float = 0.32  # acima disso conta como "soltou" (histerese)
    pinch_margin: float = 0.05   # o outro dedo precisa estar pelo menos isso mais longe
    # Conferência em 3D: se em 3D os dedos estão bem longe, é só o polegar
    # passando na frente do dedo (sobreposição na imagem), não um clique.
    pinch_max_3d: float = 0.65
    # Anelar e mínimo não podem estar fechados como num punho (evita que fechar
    # a mão, com o polegar por cima dos dedos, vire um clique).
    pinch_max_rest_bend: float = 205.0

    # --- Punho (rolar) ---
    fist_mean_bend_min: float = 190.0   # dedos bem dobrados (punho ~220-245)
    fist_finger_bend_min: float = 140.0  # todos os 4 (senão é "apontar")
    fist_tip_wrist_max: float = 1.2     # pontas perto do pulso

    # --- "V" (lupa) ---  esticado ~40-55, dobrado ~170+
    v_extended_max: float = 75.0        # indicador e médio esticados
    v_curled_min: float = 130.0         # anelar e mínimo dobrados

    # --- 🤙 telefone (voz) ---
    phone_pinky_max: float = 80.0       # mindinho esticado
    phone_curled_min: float = 130.0     # indicador, médio e anelar dobrados
    phone_thumb_min: float = 0.55       # polegar aberto (longe da base do indicador, em palmas)


@dataclass
class HandFeatures:
    bends: dict
    mean_bend: float
    tip_wrist: float
    gap_index: float      # polegar <-> indicador na imagem (palmas)
    gap_middle: float     # polegar <-> médio na imagem (palmas)
    thumb_spread: float   # polegar <-> base do indicador, 3D (palmas)
    palm_px: tuple        # centro da palma na imagem (pixels)
    gap_index_3d: float = 0.0   # mesmas distâncias, em 3D (só conferência)
    gap_middle_3d: float = 0.0

    def vector(self) -> list[float]:
        """Vetor usado pela calibração (ordem = FEATURE_NAMES)."""
        return [*self.bends.values(), self.tip_wrist, self.gap_index,
                self.gap_middle, self.thumb_spread, self.gap_index_3d, self.gap_middle_3d]


FEATURE_NAMES = [*(f"dobra_{k}" for k in FINGERS), "pontas_pulso",
                 "gap_indicador_2d", "gap_medio_2d", "polegar_base",
                 "gap_indicador_3d", "gap_medio_3d"]
GAP_INDEX_COL, GAP_MIDDLE_COL = FEATURE_NAMES.index("gap_indicador_2d"), FEATURE_NAMES.index("gap_medio_2d")


def _bend(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Quanto o segmento b->c desvia da direção a->b, em graus (0 = reto)."""
    u, v = b - a, c - b
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-9 or nv < 1e-9:
        return 0.0
    cos = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def compute_features(world: np.ndarray, image_px: np.ndarray) -> HandFeatures:
    """world: (21, 3) em metros. image_px: (21, 2) em pixels da imagem."""
    world = np.asarray(world, dtype=float)
    image_px = np.asarray(image_px, dtype=float)
    palm = float(np.linalg.norm(world[MIDDLE_MCP] - world[WRIST])) or 1e-6

    def d(i: int, j: int) -> float:
        return float(np.linalg.norm(world[i] - world[j])) / palm

    bends = {}
    for name, (mcp, pip, dip, tip) in FINGERS.items():
        bends[name] = (
            _bend(world[WRIST], world[mcp], world[pip])
            + _bend(world[mcp], world[pip], world[dip])
            + _bend(world[pip], world[dip], world[tip])
        )
    tips = [f[3] for f in FINGERS.values()]
    palm_px = image_px[list(PALM_POINTS)].mean(axis=0)

    # Tamanho da mão na imagem que não encolhe quando ela gira: de lado, o
    # pulso->dedo médio continua comprido; de frente pra câmera, a largura
    # da palma (base do indicador -> base do mínimo) é que fica comprida.
    def d2(i: int, j: int) -> float:
        return float(np.linalg.norm(image_px[i] - image_px[j]))

    size2d = max(d2(WRIST, INDEX_MCP), d2(WRIST, MIDDLE_MCP), d2(WRIST, PINKY_MCP),
                 1.5 * d2(INDEX_MCP, PINKY_MCP)) or 1e-6
    return HandFeatures(
        bends=bends,
        mean_bend=float(np.mean(list(bends.values()))),
        tip_wrist=float(np.mean([d(t, WRIST) for t in tips])),
        gap_index=d2(THUMB_TIP, INDEX_TIP) / size2d,
        gap_middle=d2(THUMB_TIP, MIDDLE_TIP) / size2d,
        thumb_spread=d(THUMB_TIP, INDEX_MCP),
        palm_px=(float(palm_px[0]), float(palm_px[1])),
        gap_index_3d=d(THUMB_TIP, INDEX_TIP),
        gap_middle_3d=d(THUMB_TIP, MIDDLE_TIP),
    )


def is_fist_shape(f: HandFeatures, cfg: GestureConfig) -> bool:
    return (f.mean_bend >= cfg.fist_mean_bend_min
            and min(f.bends.values()) >= cfg.fist_finger_bend_min
            and f.tip_wrist <= cfg.fist_tip_wrist_max)


def is_v_shape(f: HandFeatures, cfg: GestureConfig) -> bool:
    b = f.bends
    return (b["indicador"] <= cfg.v_extended_max and b["medio"] <= cfg.v_extended_max
            and b["anelar"] >= cfg.v_curled_min and b["minimo"] >= cfg.v_curled_min)


def is_phone_shape(f: HandFeatures, cfg: GestureConfig) -> bool:
    b = f.bends
    return (b["minimo"] <= cfg.phone_pinky_max
            and min(b["indicador"], b["medio"], b["anelar"]) >= cfg.phone_curled_min
            and f.thumb_spread >= cfg.phone_thumb_min)


def is_ready_shape(f: HandFeatures, cfg: GestureConfig) -> bool:
    return (
        cfg.ready_mean_bend_min <= f.mean_bend <= cfg.ready_mean_bend_max
        and all(cfg.ready_finger_bend_min <= b <= cfg.ready_finger_bend_max for b in f.bends.values())
        and max(f.bends.values()) - min(f.bends.values()) <= cfg.ready_bend_spread_max
        and cfg.ready_tip_wrist_min <= f.tip_wrist <= cfg.ready_tip_wrist_max
        and cfg.ready_gap_min <= f.gap_index <= cfg.ready_gap_max
        and f.thumb_spread >= cfg.ready_thumb_spread_min
    )


class _PinchTracker:
    """Detecta as pinças com histerese (não fica piscando perto do limiar)."""

    def __init__(self, press_left, release_left, press_right, release_right, margin,
                 max_3d=GestureConfig.pinch_max_3d):
        self.press = {PINCH_LEFT: press_left, PINCH_RIGHT: press_right}
        self.release = {PINCH_LEFT: release_left, PINCH_RIGHT: release_right}
        self.margin, self.max_3d = margin, max_3d
        self.pinch: str | None = None

    def reset(self) -> None:
        self.pinch = None

    def update(self, f: HandFeatures, allowed: bool) -> str | None:
        gaps = {PINCH_LEFT: f.gap_index, PINCH_RIGHT: f.gap_middle}
        if allowed and self.pinch and gaps[self.pinch] < self.release[self.pinch]:
            return self.pinch
        self.pinch = None
        if not allowed:
            return None
        if (gaps[PINCH_LEFT] < self.press[PINCH_LEFT] and gaps[PINCH_LEFT] + self.margin < gaps[PINCH_RIGHT]
                and f.gap_index_3d < self.max_3d):
            self.pinch = PINCH_LEFT
        elif (gaps[PINCH_RIGHT] < self.press[PINCH_RIGHT] and gaps[PINCH_RIGHT] + self.margin < gaps[PINCH_LEFT]
                and f.gap_middle_3d < self.max_3d):
            self.pinch = PINCH_RIGHT
        return self.pinch


class GestureClassifier:
    """Classificador por regras fixas. Guarda estado para a histerese das pinças."""

    name = "regras padrão"

    def __init__(self, cfg: GestureConfig | None = None):
        self.cfg = cfg = cfg or GestureConfig()
        self.thresholds = (cfg.pinch_press, cfg.pinch_release, cfg.pinch_press, cfg.pinch_release)
        self.pinches = _PinchTracker(cfg.pinch_press, cfg.pinch_release,
                                     cfg.pinch_press, cfg.pinch_release, cfg.pinch_margin,
                                     cfg.pinch_max_3d)

    def reset(self) -> None:
        self.pinches.reset()

    def update(self, f: HandFeatures) -> str:
        is_fist = (f.bends["anelar"] + f.bends["minimo"]) / 2 > self.cfg.pinch_max_rest_bend
        pinch = self.pinches.update(f, allowed=not is_fist)
        if pinch:
            return pinch
        if is_phone_shape(f, self.cfg):
            return PHONE
        if is_fist_shape(f, self.cfg):
            return FIST
        if is_v_shape(f, self.cfg):
            return LENS
        return READY if is_ready_shape(f, self.cfg) else OTHER


# ------------------------------------------------------------------ calibrado
ENGAGED_LABELS = (READY, PINCH_LEFT, PINCH_RIGHT)


class CalibratedClassifier:
    """k vizinhos mais próximos sobre exemplos gravados da mão do usuário.

    samples: {rótulo: [vetor, ...]} com rótulos READY, PINCH_LEFT, PINCH_RIGHT
    e quaisquer outros (mão aberta, punho, livre...) que contam como OTHER.

    O k-NN decide se a mão está na "família" do gesto (pronto/pinças) ou não.
    Quem decide qual botão é a distância polegar<->dedo, com limiares tirados
    dos próprios exemplos.
    """

    name = "calibração"
    PRESS_MIN, PRESS_MAX = 0.12, 0.32  # faixa segura para o limiar de "encostou" (2D)

    def __init__(self, samples: dict, k: int = 7, margin: float = 0.04):
        X, y = [], []
        for label, vecs in samples.items():
            for v in vecs:
                X.append(v)
                y.append(label if label in ENGAGED_LABELS or label == FIST else OTHER)
        if not X:
            raise ValueError("calibração vazia")
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y)
        self.k = min(k, len(self.X))
        self.scale = np.maximum(self.X.std(axis=0), 1e-3)
        self.Xs = self.X / self.scale

        # Distância máxima "razoável" até um exemplo conhecido: acima disso o
        # gesto é algo que não foi gravado -> OTHER.
        d = self._pairwise(self.Xs, self.Xs)
        np.fill_diagonal(d, np.inf)
        nn = d.min(axis=1)
        self.reject_dist = float(np.percentile(nn[np.isfinite(nn)], 95) * 3.0) if len(nn) > 1 else np.inf

        self.warnings: list[str] = []
        self.thresholds = self._pinch_thresholds()
        pl, rl, pr, rr = self.thresholds
        self.pinches = _PinchTracker(pl, rl, pr, rr, margin)

    @staticmethod
    def _pairwise(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2))

    def _pinch_thresholds(self):
        defaults = GestureConfig()
        out = []
        for label, col in ((PINCH_LEFT, GAP_INDEX_COL), (PINCH_RIGHT, GAP_MIDDLE_COL)):
            pinch = self.X[self.y == label, col]
            ready = self.X[self.y == READY, col]
            if len(pinch) < 5 or len(ready) < 5:
                out += [defaults.pinch_press, defaults.pinch_release]
                continue
            lo = float(np.percentile(pinch, 90))  # quase todas as pinças abaixo disso
            hi = float(np.percentile(ready, 10))  # quase todos os "pronto" acima disso
            if hi <= lo:  # sobreposição: pinça e "pronto" gravados parecidos demais
                self.warnings.append(f"{label}: as pinças gravadas se parecem com o gesto PRONTO")
                press, release = (lo + hi) / 2, (lo + hi) / 2 + 0.03
            else:
                press, release = lo + 0.4 * (hi - lo), lo + 0.75 * (hi - lo)
            # Limites de segurança: nunca considerar "encostado" com os dedos longe.
            press = min(max(press, self.PRESS_MIN), self.PRESS_MAX)
            release = min(max(release, press + 0.03), press + 0.08)
            out += [press, release]
        return tuple(out)

    def predict(self, vec) -> str:
        """Rótulo do k-NN sem histerese (READY / PINCH_LEFT / PINCH_RIGHT / OTHER)."""
        v = np.asarray(vec, dtype=float) / self.scale
        d = np.sqrt(((self.Xs - v) ** 2).sum(axis=1))
        idx = np.argpartition(d, self.k - 1)[: self.k]
        if d[idx].min() > self.reject_dist:
            return OTHER
        labels, counts = np.unique(self.y[idx], return_counts=True)
        return str(labels[np.argmax(counts)])

    def accuracy(self) -> float:
        """Acerto 'deixa um de fora' sobre os próprios exemplos (0-1)."""
        d = self._pairwise(self.Xs, self.Xs)
        np.fill_diagonal(d, np.inf)
        k = max(1, min(self.k, len(self.X) - 1))
        ok = 0
        for i in range(len(self.X)):
            idx = np.argpartition(d[i], k - 1)[:k]
            labels, counts = np.unique(self.y[idx], return_counts=True)
            engaged_pred = labels[np.argmax(counts)] in ENGAGED_LABELS
            ok += engaged_pred == (self.y[i] in ENGAGED_LABELS)
        return ok / len(self.X)

    def reset(self) -> None:
        self.pinches.reset()

    def update(self, f: HandFeatures) -> str:
        # O "V" é bem característico: regra fixa, assim calibrações antigas não precisam de um passo novo.
        if is_v_shape(f, GestureConfig()):
            self.pinches.reset()
            return LENS
        if is_phone_shape(f, GestureConfig()):
            self.pinches.reset()
            return PHONE
        label = self.predict(f.vector())
        if label == FIST:
            self.pinches.reset()
            return FIST
        engaged = label in ENGAGED_LABELS
        pinch = self.pinches.update(f, allowed=engaged)
        if pinch:
            return pinch
        return READY if engaged else OTHER
