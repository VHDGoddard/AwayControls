"""Perfil de câmera só enquanto o app roda.

Ajustes como exposição manual e compensação de luz de fundo ficam GRAVADOS no
driver da webcam e valem para todos os programas (Zoom, Teams...). Aqui o app:

  1. ao abrir, lê os valores atuais e guarda num arquivo (camera_restore.json);
  2. aplica o perfil do app (ex.: exposição -6 manual, luz de fundo 0);
  3. ao fechar, devolve os valores guardados e religa a exposição automática;
  4. se o app foi fechado à força, o arquivo ficou para trás: na próxima
     abertura os valores dele são tratados como os originais (e `--restore-camera`
     restaura na hora, sem abrir o app).

Limite do OpenCV no Windows (DirectShow): dá para LIGAR/DESLIGAR a exposição
automática, mas não para LER se ela estava ligada. Por isso, ao restaurar, ela é
religada (o padrão de fábrica das webcams); `camera_restore_auto: false` no
config.json desliga esse comportamento.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
RESTORE_PATH = os.path.join(HERE, "camera_restore.json")

# nome -> propriedade do OpenCV (lidas e gravadas como número)
PROPS = {"backlight": cv2.CAP_PROP_BACKLIGHT, "gain": cv2.CAP_PROP_GAIN, "exposure": cv2.CAP_PROP_EXPOSURE}
UNREADABLE = -1.0  # o que o OpenCV devolve quando a câmera não tem a propriedade


@dataclass
class CameraProfile:
    exposure: float | None = None     # manual (desliga a automática); Windows: -5, -6, -7...
    backlight: float | None = None    # compensação de luz de fundo (0 = desligada)
    gain: float | None = None

    def changes(self) -> dict:
        return {k: v for k, v in (("backlight", self.backlight), ("gain", self.gain),
                                  ("exposure", self.exposure)) if v is not None}


def _read_file(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


class CameraSettings:
    def __init__(self, cap, camera_index: int, path: str = RESTORE_PATH, restore_auto: bool = True,
                 log=print):
        self.cap, self.camera, self.path, self.log = cap, camera_index, path, log
        self.restore_auto = restore_auto
        self.originals: dict | None = None

    def apply(self, profile: CameraProfile) -> None:
        changes = profile.changes()
        if not changes:
            return
        pending = _read_file(self.path)
        if pending and pending.get("camera") == self.camera:
            # o app não restaurou da última vez (fechado à força): os valores do arquivo
            # é que são os originais; os atuais ainda são o perfil do app
            originals = pending["values"]
            auto = pending.get("auto_exposure", self.restore_auto)
            self.log("[câmera] a última sessão não restaurou a câmera; vou restaurar ao sair")
        else:
            originals = {}
            for name in changes:
                value = self.cap.get(PROPS[name])
                if value != UNREADABLE:
                    originals[name] = value
            auto = self.restore_auto and "exposure" in changes
        self.originals = {"camera": self.camera, "values": originals, "auto_exposure": auto}
        with open(self.path, "w", encoding="utf-8") as fh:  # antes de mexer: sobrevive a um travamento
            json.dump(self.originals, fh)
        for name, value in changes.items():
            if name == "exposure":
                self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # manual (0 no Windows, 0.25 no Linux)
            ok = self.cap.set(PROPS[name], value)
            got = self.cap.get(PROPS[name])
            self.log(f"[câmera] {name}: {originals.get(name, '?')} -> {value} "
                     f"({'ok' if ok else 'a câmera não aceitou'}; ela informa {got})")

    def restore(self) -> None:
        if not self.originals:
            return
        values = self.originals["values"]
        for name in ("backlight", "gain", "exposure"):
            if name in values:
                self.cap.set(PROPS[name], values[name])
        if self.originals.get("auto_exposure"):
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  # por último: senão o valor manual a desligaria
        restored = ", ".join(f"{k}={v}" for k, v in values.items())
        self.log(f"[câmera] configuração original restaurada ({restored}"
                 f"{', exposição automática' if self.originals.get('auto_exposure') else ''})")
        self.originals = None
        try:
            os.remove(self.path)
        except OSError:
            pass


def restore_pending(open_cap, path: str = RESTORE_PATH, log=print) -> bool:
    """--restore-camera: restaura o que ficou pendente de uma sessão fechada à força."""
    pending = _read_file(path)
    if not pending:
        log("[câmera] nada a restaurar: a última sessão já devolveu a configuração original.")
        return False
    cap = open_cap(pending["camera"])
    try:
        s = CameraSettings(cap, pending["camera"], path, log=log)
        s.originals = pending
        s.restore()
    finally:
        cap.release()
    return True
