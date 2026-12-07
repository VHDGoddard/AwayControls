"""Onde o app guarda e procura arquivos.

Rodando como script: a pasta do código. Rodando como AwayControls.exe
(PyInstaller): a pasta do .exe -- e NÃO a pasta temporária em que o
PyInstaller descompacta o programa, que some ao fechar (a calibração, o
config.json e o estado da câmera seriam perdidos a cada execução).
"""
from __future__ import annotations

import os
import sys

FROZEN = bool(getattr(sys, "frozen", False))
APP_DIR = os.path.dirname(os.path.abspath(sys.executable if FROZEN else __file__))
# arquivos embutidos no .exe (ex.: modelos do MediaPipe); fora do .exe = a própria pasta
BUNDLE_DIR = getattr(sys, "_MEIPASS", APP_DIR)


def app_path(name: str) -> str:
    """Arquivo do usuário (gravável): calibração, config.json, modelos baixados..."""
    return os.path.join(APP_DIR, name)


def bundled(name: str) -> str | None:
    """Arquivo embutido no .exe, se existir."""
    path = os.path.join(BUNDLE_DIR, name)
    return path if os.path.exists(path) else None
