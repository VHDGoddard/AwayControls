"""Gera o executável do AwayControls com o PyInstaller.

    pip install -r requirements.txt pyinstaller
    python build_exe.py

Resultado: dist/AwayControls/ (pasta com AwayControls.exe e as bibliotecas) e
dist/AwayControls-<sistema>.zip. É uma PASTA e não um .exe único de propósito:
o app junta MediaPipe, Qt e Whisper (centenas de MB) e um .exe único teria de se
descompactar inteiro a cada abertura (10-20 s para abrir).

Os modelos do MediaPipe (mão e corpo) vão embutidos: nada é baixado na primeira
vez, exceto o modelo de voz (Whisper), que depende da qualidade escolhida.
"""
from __future__ import annotations

import os
import shutil
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "AwayControls"
MODELS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                            "hand_landmarker/float16/latest/hand_landmarker.task",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                                 "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
}


def fetch_models(folder: str) -> list[str]:
    os.makedirs(folder, exist_ok=True)
    paths = []
    for name, url in MODELS.items():
        path = os.path.join(folder, name)
        local = os.path.join(HERE, name)  # já baixado pelo app?
        if not os.path.exists(path):
            if os.path.exists(local):
                shutil.copy(local, path)
            else:
                print(f"baixando {name}...")
                urllib.request.urlretrieve(url, path)
        paths.append(path)
    return paths


def main() -> None:
    import PyInstaller.__main__

    build = os.path.join(HERE, "build")
    models = fetch_models(os.path.join(build, "models"))
    args = [
        os.path.join(HERE, "hand_mouse.py"),
        "--name", NAME,
        "--onedir", "--console", "--noconfirm", "--clean",
        "--distpath", os.path.join(HERE, "dist"),
        "--workpath", build,
        "--specpath", build,
        # bibliotecas nativas e dados que o PyInstaller não acha sozinho
        "--collect-all", "mediapipe",
        "--collect-all", "faster_whisper",   # inclui o modelo do detector de voz (Silero VAD)
        "--collect-all", "ctranslate2",
        "--collect-all", "onnxruntime",
        # coisas grandes que o app não usa (o matplotlib NÃO: o mediapipe o importa ao iniciar)
        "--exclude-module", "tkinter",
        "--exclude-module", "torch",
        "--exclude-module", "tensorflow",
    ]
    for m in models:
        args += ["--add-data", f"{m}{os.pathsep}."]
    if sys.platform == "win32":
        args += ["--collect-all", "_sounddevice_data",  # PortAudio (microfone)
                 "--hidden-import", "pynput.keyboard._win32", "--hidden-import", "pynput.mouse._win32"]
    elif sys.platform == "darwin":
        args += ["--hidden-import", "pynput.keyboard._darwin", "--hidden-import", "pynput.mouse._darwin"]
    else:
        args += ["--hidden-import", "pynput.keyboard._xorg", "--hidden-import", "pynput.mouse._xorg"]
    PyInstaller.__main__.run(args)

    for extra in ("README.md",):
        shutil.copy(os.path.join(HERE, extra), os.path.join(HERE, "dist", NAME, extra))
    system = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    archive = shutil.make_archive(os.path.join(HERE, "dist", f"{NAME}-{system}"), "zip",
                                  os.path.join(HERE, "dist"), NAME)
    print(f"\npronto: {archive}")


if __name__ == "__main__":
    main()
