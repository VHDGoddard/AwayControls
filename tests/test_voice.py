"""Ditado por voz: gesto 🤙, quando gravar/parar, e o fluxo gravar -> transcrever -> digitar."""
import os
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from controller import ACTIVE, IDLE, Controller, ControllerConfig, Rect  # noqa: E402
from gestures import LENS, OTHER, PHONE, READY, GestureClassifier  # noqa: E402
from test_hand_mouse import FIST_BENDS, READY_BENDS, make_hand, ready_thumb  # noqa: E402

PHONE_BENDS = {5: (85, 100, 60), 9: (85, 100, 60), 13: (85, 100, 60), 17: (5, 5, 5)}


# ------------------------------------------------------------------ gesto
def test_phone_gesture():
    assert GestureClassifier().update(make_hand(PHONE_BENDS, (0.09, 0.03, 0.0))) == PHONE


def test_pinky_up_with_thumb_tucked_is_not_phone():
    assert GestureClassifier().update(make_hand(PHONE_BENDS, (0.0, 0.06, -0.03))) != PHONE


def test_other_gestures_are_not_phone():
    v = {5: (5, 10, 5), 9: (5, 10, 8), 13: (85, 100, 60), 17: (85, 100, 60)}
    for bends, thumb in ((FIST_BENDS, (0.0, 0.06, -0.03)), (READY_BENDS, ready_thumb()),
                         (v, (0.0, 0.06, -0.03))):
        assert GestureClassifier().update(make_hand(bends, thumb)) != PHONE
    assert GestureClassifier().update(make_hand(v, (0.0, 0.06, -0.03))) == LENS


# ------------------------------------------------------------- controlador
class Mouse:
    def __init__(self):
        self.pos, self.events = None, []

    def move(self, x, y):
        self.pos = (x, y)

    def press(self, b):
        self.events.append(("press", b))

    def release(self, b):
        self.events.append(("release", b))

    def scroll_content(self, dx, dy):
        pass


def make():
    c = Controller(Mouse(), Rect(0, 0, 1920, 1080), (960, 540), 640, ControllerConfig())
    log = []
    c.on_voice_start = lambda: log.append("start")
    c.on_voice_stop = lambda: log.append("stop")
    return c, log


def run(c, t, dur, pose, palm=(320, 240)):
    end = t + dur
    while t < end:
        c.update(t, pose, palm)
        t += 1 / 30
    return t


def test_hold_phone_records_release_stops():
    c, log = make()
    t = run(c, 0.0, 0.15, PHONE)
    assert log == []                   # ainda não segurou o suficiente
    t = run(c, t, 2.0, PHONE)
    assert log == ["start"]            # começou uma vez só
    t = run(c, t, 0.2, READY)
    assert log == ["start"]            # 0,2 s sem o gesto: ainda gravando (tolerância)
    run(c, t, 0.4, READY)
    assert log == ["start", "stop"]


def test_flicker_mid_sentence_does_not_cut_recording():
    c, log = make()
    t = run(c, 0.0, 0.5, PHONE)
    t = run(c, t, 0.1, OTHER)          # borrão: gesto "piscou"
    t = run(c, t, 0.1, None, None)     # mão sumiu por um instante
    run(c, t, 0.5, PHONE)
    assert log == ["start"]


def test_hand_lost_stops_recording():
    c, log = make()
    t = run(c, 0.0, 0.5, PHONE)
    run(c, t, 1.2, None, None)
    assert log == ["start", "stop"]


def test_works_without_activating_the_mouse():
    c, log = make()
    run(c, 0.0, 1.0, PHONE)
    assert log == ["start"] and c.state == IDLE


def test_cursor_frozen_while_dictating():
    c, log = make()
    t = run(c, 0.0, 0.8, READY)
    assert c.state == ACTIVE
    pos = c.mouse.pos
    for i in range(20):                # ditando com a mão se mexendo
        c.update(t, PHONE, (320 + i * 5, 240))
        t += 1 / 30
    assert c.mouse.pos == pos and c.mouse.events == []


def test_hotkey_toggle_ignores_gesture():
    c, log = make()
    c.toggle_voice()
    run(c, 0.0, 1.5, READY)            # sem o gesto: continua gravando (foi pelo atalho)
    assert log == ["start"]
    c.toggle_voice()
    assert log == ["start", "stop"]


# --------------------------------------------------------- gravar -> digitar
class FakeRecorder:
    def __init__(self, audio):
        self.audio, self.started = audio, False

    def start(self):
        self.started = True

    def stop(self):
        self.started = False
        return self.audio


class FakeModel:
    def __init__(self, text, delay=0.0):
        self.text, self.delay, self.calls = text, delay, []

    def transcribe(self, audio, **kw):
        self.calls.append(kw)
        time.sleep(self.delay)
        return [SimpleNamespace(text=" " + self.text)], None


def speech(seconds=1.5):
    t = np.arange(int(16000 * seconds)) / 16000
    return (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def typer_and_log():
    typed = []
    done = threading.Event()

    def typer(text):
        typed.append(text)
        done.set()
    return typed, done, typer


def make_voice(audio, text="abrir o navegador", load_delay=0.0, **cfg):
    from voice import VoiceConfig, VoiceTyper
    typed, done, typer = typer_and_log()
    model = FakeModel(text)

    def factory(name):
        time.sleep(load_delay)
        return model, "CPU"
    v = VoiceTyper(VoiceConfig(quality="rapido", **cfg), recorder=FakeRecorder(audio),
                   model_factory=factory, typer=typer, log=lambda m: None)
    return v, model, typed, done


def test_dictation_types_text():
    v, model, typed, done = make_voice(speech())
    v._model_ready.wait(2)
    v.start()
    assert v.state == "gravando"
    v.stop()
    assert done.wait(2)
    assert typed == ["abrir o navegador "]
    assert model.calls[0]["language"] == "pt" and model.calls[0]["vad_filter"] is True
    time.sleep(0.1)
    assert v.state == "pronto" and "digitado" in v.message
    v.close()


def test_recording_while_model_still_loading_waits_and_types():
    v, model, typed, done = make_voice(speech(), load_delay=0.4)
    v.start()                          # o modelo ainda está carregando
    v.stop()
    assert done.wait(3)
    assert typed == ["abrir o navegador "]
    v.close()


def test_silence_and_too_short_are_ignored():
    for audio in (np.zeros(16000 * 2, np.float32), speech(0.2)):
        v, model, typed, done = make_voice(audio)
        v._model_ready.wait(2)
        v.start()
        v.stop()
        time.sleep(0.3)
        assert typed == [] and model.calls == []
        v.close()


def test_whisper_hallucination_on_noise_is_dropped():
    v, model, typed, done = make_voice(speech(), text="Legendas pela comunidade Amara.org")
    v._model_ready.wait(2)
    v.start()
    v.stop()
    time.sleep(0.3)
    assert typed == []
    v.close()


def test_quality_presets():
    from voice import QUALITIES, resolve_quality
    assert QUALITIES["rapido"][0] == "base"
    assert QUALITIES["intermediario"][0] == "small"
    assert QUALITIES["bom"][0] == "large-v3-turbo"
    assert resolve_quality("auto") in ("bom", "intermediario")
