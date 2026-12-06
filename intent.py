"""Intenção: decide se a mão está ali para controlar a tela ou só "passeando".

Regra de ouro: rígido para ENTRAR, folgado para CONTINUAR.

  Para ativar   -> a mão do braço escolhido precisa estar "em postura de controle"
                   (além do gesto PRONTO, que o controlador já exige).
  Depois ativo  -> basta a mão continuar visível; o braço pode ir para qualquer
                   posição. Só desativa se a mão ficar claramente EM REPOUSO por
                   `rest_timeout` segundos (ou sumir / sair do gesto, como antes).

"Postura de controle" vem de:
  - calibração (recomendado): exemplos seus de "controlando" e "não controlando",
    comparados por vizinhos mais próximos (k-NN). Adapta-se à posição da câmera
    e a qualquer postura gravada (sentado, de pé, deitado...);
  - sem calibração: regra folgada -- mão acima da cintura e não pendurada.

Medidas usadas (todas em relação aos ombros, para não depender da distância):
  posição do pulso e do cotovelo, tamanho aparente da mão (mão estendida para a
  tela fica mais perto da câmera e parece maior) e direção da palma/dedos.
Coordenadas recebidas aqui: pixels da imagem ESPELHADA (a do preview); os lados
"direito/esquerdo" são do seu corpo.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
ARM_POINTS = {"right": (R_SHOULDER, R_ELBOW, R_WRIST), "left": (L_SHOULDER, L_ELBOW, L_WRIST)}
OTHER_SHOULDER = {"right": L_SHOULDER, "left": R_SHOULDER}
SIDE_NAMES = {"right": "direito", "left": "esquerdo"}

CONTROL, REST = "CONTROLE", "REPOUSO"
INTENT_FEATURE_NAMES = ["pulso_x", "pulso_y", "cotovelo_x", "cotovelo_y", "tamanho_mao",
                        "palma_z", "palma_y", "dedos_z", "dedos_y"]


@dataclass
class IntentConfig:
    side: str | None = "right"         # "right", "left" ou None (desligado)
    min_visibility: float = 0.3        # confiança mínima de ombro e cotovelo
    hand_match_max: float = 0.6        # pulso da mão <-> pulso do corpo (em "ombros")
    entry_hold: float = 0.3            # s de tolerância a falhas rápidas na entrada
    rest_timeout: float = 1.0          # s em repouso (com certeza) para desativar
    max_jump: float = 0.25             # ativo: maior salto da mão entre frames (fração da largura)
    # --- regra padrão (sem calibração), em "ombros" abaixo do ombro ---
    entry_max_below_shoulder: float = 1.2   # entrar: pulso acima da "cintura"
    rest_below_shoulder: float = 1.35       # sair: pulso abaixo disso = repouso (colo ~1.4-1.6)
    hanging_angle: float = 35.0             # antebraço a menos disso da vertical p/ baixo = pendurado
    rest_hanging_below_shoulder: float = 1.1  # pendurado só é repouso se o pulso também estiver baixo


@dataclass
class IntentStatus:
    ok: bool                 # a mão escolhida pode ser usada
    reason: str
    exit: bool = False       # ativo, mas em repouso há tempo demais -> desativar
    shoulder: tuple | None = None
    elbow: tuple | None = None
    wrist: tuple | None = None
    label: str | None = None  # CONTROLE / REPOUSO / None


def _hand_size(hand_px: np.ndarray) -> float:
    def d(i, j):
        return float(np.linalg.norm(hand_px[i] - hand_px[j]))
    return max(d(0, 5), d(0, 9), d(0, 17), 1.5 * d(5, 17))


def arm_geometry(pose, side: str, min_visibility: float):
    """(ombro, cotovelo, escala) em px, ou None se o braço não aparece."""
    if pose is None:
        return None
    si, ei, _ = ARM_POINTS[side]
    sh, el = pose[si], pose[ei]
    if sh[2] < min_visibility or el[2] < min_visibility:
        return None
    other = pose[OTHER_SHOULDER[side]]
    shoulder_w = math.dist(sh[:2], other[:2]) if other[2] >= min_visibility else 0.0
    scale = max(shoulder_w, math.dist(sh[:2], el[:2]), 1e-6)
    return np.asarray(sh[:2], float), np.asarray(el[:2], float), scale


def intent_features(pose, hand_px, hand_world, side: str, min_visibility: float = 0.3):
    """Vetor de intenção (ordem = INTENT_FEATURE_NAMES) ou None."""
    geo = arm_geometry(pose, side, min_visibility)
    if geo is None or hand_px is None:
        return None
    sh, el, scale = geo
    hand_px = np.asarray(hand_px, float)
    wr = hand_px[0]
    hw = np.asarray(hand_world, float)
    n = np.cross(hw[5] - hw[0], hw[17] - hw[0])
    n = n / (np.linalg.norm(n) or 1.0)
    dvec = hw[9] - hw[0]
    dvec = dvec / (np.linalg.norm(dvec) or 1.0)
    return [float(v) for v in (
        (wr[0] - sh[0]) / scale, (wr[1] - sh[1]) / scale,
        (el[0] - sh[0]) / scale, (el[1] - sh[1]) / scale,
        _hand_size(hand_px) / scale, n[2], n[1], dvec[2], dvec[1])]


def default_label(vec, cfg: IntentConfig) -> str | None:
    """Regra folgada sem calibração: CONTROLE, REPOUSO ou None (na dúvida)."""
    wx, wy, ex, ey = vec[0], vec[1], vec[2], vec[3]
    fx, fy = wx - ex, wy - ey                       # cotovelo -> pulso (y pra baixo)
    length = math.hypot(fx, fy)
    from_down = math.degrees(math.acos(max(-1.0, min(1.0, fy / length)))) if length > 1e-6 else 0.0
    hanging = from_down < cfg.hanging_angle
    if wy > cfg.rest_below_shoulder or (hanging and wy > cfg.rest_hanging_below_shoulder):
        return REST
    if wy <= cfg.entry_max_below_shoulder and not hanging:
        return CONTROL
    return None


class IntentClassifier:
    """k-NN com exemplos de CONTROLE e REPOUSO gravados na calibração."""

    name = "calibrada"

    def __init__(self, samples: dict, k: int = 7):
        X, y = [], []
        for label in (CONTROL, REST):
            for v in samples.get(label, []):
                X.append(v)
                y.append(label)
        if not X or len(set(y)) < 2:
            raise ValueError("precisa de exemplos de CONTROLE e de REPOUSO")
        self.X = np.asarray(X, float)
        self.y = np.asarray(y)
        self.k = min(k, len(self.X))
        self.scale = np.maximum(self.X.std(axis=0), 1e-3)
        self.Xs = self.X / self.scale
        d = np.sqrt(((self.Xs[:, None, :] - self.Xs[None, :, :]) ** 2).sum(axis=2))
        np.fill_diagonal(d, np.inf)
        self._d = d
        nn = d.min(axis=1)
        self.reject_dist = float(np.percentile(nn[np.isfinite(nn)], 95) * 3.0)

    def predict(self, vec) -> str | None:
        """CONTROLE / REPOUSO, ou None se a postura não parece com nada gravado."""
        v = np.asarray(vec, float) / self.scale
        d = np.sqrt(((self.Xs - v) ** 2).sum(axis=1))
        idx = np.argpartition(d, self.k - 1)[: self.k]
        if d[idx].min() > self.reject_dist:
            return None
        labels, counts = np.unique(self.y[idx], return_counts=True)
        return str(labels[np.argmax(counts)])

    def accuracy(self) -> float:
        k = max(1, min(self.k, len(self.X) - 1))
        ok = 0
        for i in range(len(self.X)):
            idx = np.argpartition(self._d[i], k - 1)[:k]
            labels, counts = np.unique(self.y[idx], return_counts=True)
            ok += labels[np.argmax(counts)] == self.y[i]
        return ok / len(self.X)


@dataclass
class IntentGate:
    cfg: IntentConfig = field(default_factory=IntentConfig)
    classifier: IntentClassifier | None = None
    frame_width: float = 640.0

    def __post_init__(self):
        self.status = IntentStatus(False, "corpo nao detectado")
        self.last_ok_t = -1e9
        self.last_wrist: np.ndarray | None = None
        self.rest_since: float | None = None

    @property
    def enabled(self) -> bool:
        return self.cfg.side in ARM_POINTS

    @property
    def mode(self) -> str:
        return self.classifier.name if self.classifier else "regra padrao"

    def label(self, vec) -> str | None:
        if vec is None:
            return None
        return self.classifier.predict(vec) if self.classifier else default_label(vec, self.cfg)

    def arm_hand(self, pose, hands_px: list) -> int | None:
        """Índice da mão que pertence ao braço escolhido (sem julgar a intenção)."""
        if not hands_px:
            return None
        if not self.enabled:
            return 0
        geo = arm_geometry(pose, self.cfg.side, self.cfg.min_visibility)
        if geo is None:
            return None
        _, _, scale = geo
        wi = ARM_POINTS[self.cfg.side][2]
        if pose[wi][2] < self.cfg.min_visibility:
            return 0 if len(hands_px) == 1 else None
        dists = [math.dist(h[0], pose[wi][:2]) for h in hands_px]
        best = int(np.argmin(dists))
        return best if dists[best] <= self.cfg.hand_match_max * scale else None

    def _nearest_to_last(self, hands_px: list) -> int | None:
        if not hands_px:
            return None
        if self.last_wrist is None:
            return 0
        dists = [math.dist(h[0], self.last_wrist) for h in hands_px]
        best = int(np.argmin(dists))
        return best if dists[best] <= self.cfg.max_jump * self.frame_width else None

    def _arm_points(self, pose):
        geo = arm_geometry(pose, self.cfg.side, self.cfg.min_visibility) if self.enabled else None
        if geo is None:
            return {}
        return {"shoulder": tuple(geo[0]), "elbow": tuple(geo[1])}

    def calibration_status(self, pose, hands: list, idx: int | None, have_vec: bool) -> IntentStatus:
        """Só para mostrar na tela durante a calibração: braço e mão estão sendo vistos?"""
        pts = self._arm_points(pose)
        wrist = tuple(hands[idx][0][0]) if idx is not None else None
        if have_vec:
            reason = "braco e mao detectados"
        elif pose is None:
            reason = "corpo nao detectado"
        elif not pts:
            reason = "braco nao aparece (ombro e cotovelo)"
        else:
            reason = "mao deste braco nao detectada"
        self.status = IntentStatus(have_vec, reason, wrist=wrist, **pts)
        return self.status

    def update(self, t: float, pose, hands: list, active: bool) -> tuple[int | None, IntentStatus]:
        """hands: lista de (pontos_px (21,2), pontos_mundo (21,3)). Retorna (índice da mão, status)."""
        hands_px = [h[0] for h in hands]
        if not self.enabled:
            idx = self._nearest_to_last(hands_px) if active else (0 if hands else None)
            if idx is not None:
                self.last_wrist = np.asarray(hands_px[idx][0], float)
            self.status = IntentStatus(idx is not None, "desligado")
            return idx, self.status

        pts = self._arm_points(pose)
        if active:
            # CONTINUAR: segue a mesma mão, em qualquer posição do braço.
            idx = self._nearest_to_last(hands_px)
            if idx is None:  # pulou longe (falha do detector)? reencontra pela mão do braço
                idx = self.arm_hand(pose, hands_px)
            if idx is None:
                self.rest_since = None
                self.status = IntentStatus(False, "mao sumiu", **pts)
                return None, self.status
            self.last_wrist = np.asarray(hands_px[idx][0], float)
            vec = intent_features(pose, hands[idx][0], hands[idx][1], self.cfg.side, self.cfg.min_visibility)
            lab = self.label(vec)
            if lab == REST:
                self.rest_since = self.rest_since if self.rest_since is not None else t
            else:
                self.rest_since = None
            resting = self.rest_since is not None and t - self.rest_since >= self.cfg.rest_timeout
            reason = "em repouso: desativando" if resting else (
                "em repouso?" if self.rest_since is not None else "controlando")
            self.status = IntentStatus(True, reason, exit=resting, wrist=tuple(self.last_wrist),
                                       label=lab, **pts)
            return idx, self.status

        # ENTRAR: precisa ser a mão do braço escolhido, em postura de controle.
        self.rest_since = None
        idx = self.arm_hand(pose, hands_px)
        if idx is None:
            reason = ("corpo nao detectado" if pose is None else
                      "braco nao aparece (ombro e cotovelo)" if not pts else
                      "nenhuma mao deste braco" if hands else "sem mao")
            ok = False
            lab = None
        else:
            vec = intent_features(pose, hands[idx][0], hands[idx][1], self.cfg.side, self.cfg.min_visibility)
            lab = self.label(vec)
            ok = lab == CONTROL
            reason = "pronto para ativar" if ok else ("em repouso" if lab == REST else "postura nao reconhecida")
        if ok:
            self.last_ok_t = t
        elif idx is not None and t - self.last_ok_t <= self.cfg.entry_hold:
            ok, reason = True, f"pronto (tolerando: {reason})"  # falha rápida
        if ok:
            self.last_wrist = np.asarray(hands_px[idx][0], float)
        self.status = IntentStatus(ok, reason, wrist=tuple(hands_px[idx][0]) if idx is not None else None,
                                   label=lab, **pts)
        return (idx if ok else None), self.status
