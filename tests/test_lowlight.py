"""Modo pouca luz: liga sozinho no escuro, clareia sem realçar o ruído, e é barato."""
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytest.importorskip("cv2")

from lowlight import LowLightConfig, LowLightEnhancer  # noqa: E402


def scene(level, noise=0.0, seed=0):
    """Cena com textura (bordas), no brilho `level` (0-1) e com ruído de câmera."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:480, 0:640]
    base = 128 + 80 * np.sin(x / 23.0) * np.cos(y / 31.0)
    img = np.repeat(base[..., None], 3, axis=2) * level + rng.normal(0, noise, (480, 640, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def test_normal_light_is_untouched_and_free():
    e = LowLightEnhancer()
    frame = scene(1.0)
    assert e.process(frame) is frame and not e.active and e.status() is None


def test_dark_frame_gets_brighter_without_amplifying_noise():
    e = LowLightEnhancer()
    dark = scene(0.15, noise=5)
    out = e.process(dark)
    assert e.active and e.gain > 2
    assert out.mean() > 2.5 * dark.mean()                     # clareou
    clean = scene(0.15)                                        # mesma cena sem ruído, clareada igual
    lut = np.clip(np.arange(256) * e.gain, 0, 255).astype(np.uint8)
    only_gain = lut[dark]                                      # "só clarear" (o que piorava a detecção)
    err_filtered = np.abs(out.astype(int) - lut[clean].astype(int)).mean()
    err_gain_only = np.abs(only_gain.astype(int) - lut[clean].astype(int)).mean()
    assert err_filtered < 0.6 * err_gain_only                  # bem menos ruído que só clarear
    assert "pouca luz" in e.status()


def test_turns_on_and_off_with_a_margin():
    e = LowLightEnhancer(LowLightConfig(on_below=70, off_above=95))
    e.process(scene(0.4))          # ~51 de brilho: liga
    assert e.active
    e.process(scene(0.65))         # ~83: na folga, continua ligado (não fica piscando)
    assert e.active
    e.process(scene(0.85))         # ~109: desliga
    assert not e.active


def test_forced_modes():
    bright, dark = scene(1.0), scene(0.1)
    off = LowLightEnhancer(LowLightConfig(mode="off"))
    assert off.process(dark) is dark
    on = LowLightEnhancer(LowLightConfig(mode="on"))
    assert on.process(bright) is not bright and on.active


def test_cheap_enough_per_frame():
    e = LowLightEnhancer()
    frame = scene(0.1, noise=5)
    e.process(frame)
    t = time.perf_counter()
    for _ in range(30):
        e.process(frame)
    ms = (time.perf_counter() - t) / 30 * 1000
    assert ms < 15, ms             # ~5 ms na prática; folga para máquinas lentas
