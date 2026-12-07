"""Perfil de câmera só enquanto o app roda: aplica ao abrir, restaura ao sair."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
cv2 = pytest.importorskip("cv2")

from camera import CameraProfile, CameraSettings, restore_pending  # noqa: E402


class FakeCap:
    """Webcam com a configuração "de fábrica": exposição automática, luz de fundo 1."""

    def __init__(self, exposure=-4.0, backlight=1.0, gain=0.0, auto=True):
        self.values = {cv2.CAP_PROP_EXPOSURE: exposure, cv2.CAP_PROP_BACKLIGHT: backlight,
                       cv2.CAP_PROP_GAIN: gain}
        self.auto = auto
        self.log = []
        self.released = False

    def get(self, prop):
        return self.values.get(prop, -1.0)

    def set(self, prop, value):
        self.log.append((prop, value))
        if prop == cv2.CAP_PROP_AUTO_EXPOSURE:
            self.auto = round(value) == 1     # como o DirectShow do OpenCV
            return True
        if prop in self.values:
            self.values[prop] = value
            if prop == cv2.CAP_PROP_EXPOSURE:
                self.auto = False
            return True
        return False

    def release(self):
        self.released = True


def test_applies_profile_and_restores_factory_settings(tmp_path):
    path = str(tmp_path / "restore.json")
    cap = FakeCap()
    s = CameraSettings(cap, 0, path, log=lambda m: None)
    s.apply(CameraProfile(exposure=-6, backlight=0))
    assert cap.values[cv2.CAP_PROP_EXPOSURE] == -6 and cap.values[cv2.CAP_PROP_BACKLIGHT] == 0
    assert not cap.auto
    assert os.path.exists(path)              # guardado ANTES de mexer (sobrevive a travamento)
    s.restore()
    assert cap.values[cv2.CAP_PROP_EXPOSURE] == -4 and cap.values[cv2.CAP_PROP_BACKLIGHT] == 1
    assert cap.auto                          # exposição automática religada...
    assert cap.log[-1] == (cv2.CAP_PROP_AUTO_EXPOSURE, 1)   # ...por último
    assert not os.path.exists(path)


def test_restore_is_idempotent(tmp_path):
    cap = FakeCap()
    s = CameraSettings(cap, 0, str(tmp_path / "r.json"), log=lambda m: None)
    s.apply(CameraProfile(exposure=-6))
    s.restore()
    n = len(cap.log)
    s.restore()                              # a rede de segurança (atexit) chama de novo: nada muda
    assert len(cap.log) == n


def test_no_profile_touches_nothing(tmp_path):
    path = str(tmp_path / "r.json")
    cap = FakeCap()
    s = CameraSettings(cap, 0, path, log=lambda m: None)
    s.apply(CameraProfile())
    s.restore()
    assert cap.log == [] and not os.path.exists(path)


def test_after_a_crash_the_file_holds_the_true_originals(tmp_path):
    path = str(tmp_path / "r.json")
    cap = FakeCap()
    CameraSettings(cap, 0, path, log=lambda m: None).apply(CameraProfile(exposure=-6, backlight=0))
    # app fechado à força: não restaurou. A câmera continua com o perfil do app.
    cap2 = FakeCap(exposure=-6, backlight=0, auto=False)
    s = CameraSettings(cap2, 0, path, log=lambda m: None)
    s.apply(CameraProfile(exposure=-6, backlight=0))
    s.restore()
    assert cap2.values[cv2.CAP_PROP_EXPOSURE] == -4 and cap2.values[cv2.CAP_PROP_BACKLIGHT] == 1
    assert cap2.auto


def test_restore_camera_command(tmp_path):
    path = str(tmp_path / "r.json")
    CameraSettings(FakeCap(), 1, path, log=lambda m: None).apply(CameraProfile(exposure=-6))
    opened = []

    def open_cap(idx):
        opened.append(idx)
        return FakeCap(exposure=-6, auto=False)
    assert restore_pending(open_cap, path, log=lambda m: None)
    assert opened == [1] and not os.path.exists(path)
    assert not restore_pending(open_cap, path, log=lambda m: None)   # nada pendente


def test_unreadable_property_is_skipped(tmp_path):
    cap = FakeCap()
    del cap.values[cv2.CAP_PROP_BACKLIGHT]   # câmera sem compensação de luz de fundo
    s = CameraSettings(cap, 0, str(tmp_path / "r.json"), log=lambda m: None)
    s.apply(CameraProfile(exposure=-6, backlight=0))
    s.restore()
    assert cap.values[cv2.CAP_PROP_EXPOSURE] == -4 and cap.auto


def test_config_file_sets_defaults_and_cli_still_wins(tmp_path, monkeypatch, capsys):
    pytest.importorskip("mediapipe")
    import hand_mouse
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"exposure": -6, "backlight": 0, "voice": "rapido", "low-light": "on",
                               "inventada": 1}))
    monkeypatch.setattr(hand_mouse, "CONFIG_PATH", str(cfg))
    args = hand_mouse.parse_args([])
    assert args.exposure == -6 and args.backlight == 0 and args.voice == "rapido"
    assert args.low_light == "on"                       # aceita "-" ou "_" no nome
    assert "inventada" in capsys.readouterr().out       # avisa sobre opção desconhecida
    assert hand_mouse.parse_args(["--exposure", "-7"]).exposure == -7   # a linha de comando manda


def test_no_config_file_means_defaults(tmp_path, monkeypatch):
    pytest.importorskip("mediapipe")
    import hand_mouse
    monkeypatch.setattr(hand_mouse, "CONFIG_PATH", str(tmp_path / "nao_existe.json"))
    args = hand_mouse.parse_args([])
    assert args.exposure is None and args.voice == "auto"
