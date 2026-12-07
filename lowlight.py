"""Modo pouca luz: clareia a imagem da câmera antes do MediaPipe.

Medido (fotos de mãos escurecidas com o ruído de uma webcam simples, mãos
detectadas em 6, média de 3 rodadas):

    luz:                         35%   20%   12%    custo/quadro
    nada                         4,3   2,7   1,0      0 ms
    só clarear                   3,7   0,3   0,0    1,3 ms   <- realça o ruído: PIORA
    desfoque leve + clarear      6,0   6,0   2,3    ~2 ms
    filtro bilateral + clarear   6,3   6,0   5,0    ~5 ms
    NLmeans + clarear            6,0   6,0   2,7    185 ms   <- caro demais

Por isso: primeiro tira o ruído (leve se a imagem está só um pouco escura,
bilateral -- que preserva as bordas dos dedos -- se está bem escura) e depois
ajusta o brilho. Liga sozinho quando a imagem escurece (com folga para não ficar
ligando e desligando) e não custa nada na luz normal.

Não faz milagre: se a CÂMERA já caiu para 15 fps e borrou, isso não volta.
O ideal no escuro é travar a exposição da câmera (--exposure ou
--camera-settings) para ela ficar em 30 fps sem borrão, e deixar este modo
clarear a imagem escura que sobra.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class LowLightConfig:
    mode: str = "auto"         # "auto", "on" ou "off"
    on_below: float = 70.0     # liga quando o brilho médio (0-255) cai abaixo disso
    off_above: float = 95.0    # desliga quando sobe acima disso (folga)
    target: float = 115.0      # brilho médio desejado depois de clarear
    max_gain: float = 8.0
    strong_from_gain: float = 2.5  # a partir desse ganho, usa o filtro bilateral (mais ruído)


class LowLightEnhancer:
    def __init__(self, cfg: LowLightConfig | None = None):
        self.cfg = cfg or LowLightConfig()
        self.active = self.cfg.mode == "on"
        self.brightness = 0.0
        self.gain = 1.0
        self.filter = ""
        self._luts: dict[int, np.ndarray] = {}

    @staticmethod
    def measure(frame: np.ndarray) -> float:
        small = cv2.resize(frame, (80, 60), interpolation=cv2.INTER_AREA)
        return float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())

    def _lut(self, gain: float) -> np.ndarray:
        key = int(round(gain * 10))  # reaproveita a tabela para ganhos parecidos
        lut = self._luts.get(key)
        if lut is None:
            lut = np.clip(np.arange(256) * (key / 10.0), 0, 255).astype(np.uint8)
            self._luts[key] = lut
        return lut

    def process(self, frame: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        if cfg.mode == "off":
            self.active = False
            return frame
        self.brightness = b = self.measure(frame)
        if cfg.mode == "auto":
            if self.active and b > cfg.off_above:
                self.active = False
            elif not self.active and b < cfg.on_below:
                self.active = True
        if not self.active:
            self.gain, self.filter = 1.0, ""
            return frame
        self.gain = float(np.clip(cfg.target / max(b, 1.0), 1.0, cfg.max_gain))
        if self.gain >= cfg.strong_from_gain:
            self.filter = "bilateral"
            clean = cv2.bilateralFilter(frame, 7, 40, 7)
        else:
            self.filter = "leve"
            clean = cv2.GaussianBlur(frame, (5, 5), 0)
        return cv2.LUT(clean, self._lut(self.gain))

    def status(self) -> str | None:
        if not self.active:
            return None
        return f"modo pouca luz: clareando x{self.gain:.1f} ({self.filter})"
