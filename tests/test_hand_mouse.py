"""Testes da lógica de gestos e do controlador (não precisam de câmera).

Rode com:  python -m pytest tests
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from controller import ACTIVE, IDLE, Controller, ControllerConfig, Rect  # noqa: E402
from calibration import (GESTURE_STEPS, INTENT_STEPS, STEPS, CalibrationRun, describe,  # noqa: E402
                         load_calibration, save_calibration)
from gestures import (FIST, OTHER, PINCH_LEFT, PINCH_RIGHT, READY, CalibratedClassifier,  # noqa: E402
                      GestureClassifier, compute_features)

# ------------------------------------------------------------ mão sintética
# Palma no plano XY, dedos apontando para +Y, dobrando em direção a -Z.
MCPS = {5: (0.025, 0.085), 9: (0.0, 0.09), 13: (-0.02, 0.085), 17: (-0.038, 0.075)}
SEG = {5: (0.040, 0.025, 0.020), 9: (0.045, 0.028, 0.022),
       13: (0.042, 0.026, 0.020), 17: (0.032, 0.020, 0.018)}


def make_hand(bends, thumb_tip):
    """bends: {mcp: (b_mcp, b_pip, b_dip)} em graus. thumb_tip: (x, y, z)."""
    pts = np.zeros((21, 3))
    for mcp, (mx, my) in MCPS.items():
        pts[mcp] = (mx, my, 0.0)
        direction = np.array([mx, my, 0.0]) / math.hypot(mx, my)
        angle = 0.0
        cur = pts[mcp].copy()
        for k, (seg, b) in enumerate(zip(SEG[mcp], bends[mcp])):
            angle += math.radians(b)
            d = np.array([direction[0] * math.cos(angle), direction[1] * math.cos(angle), -math.sin(angle)])
            cur = cur + d * seg
            pts[mcp + 1 + k] = cur
    # polegar: interpolado da base até a ponta
    base = np.array([0.03, 0.02, 0.0])
    tip = np.array(thumb_tip)
    for k, i in enumerate((1, 2, 3, 4)):
        pts[i] = base + (tip - base) * (k + 1) / 4
    image_px = pts[:, :2] * 3000 + 300
    return compute_features(pts, image_px)


def uniform(b):
    return {m: b for m in MCPS}


def tip_of(feats_hand_bends, mcp):
    # recalcula a posição da ponta de um dedo para posicionar o polegar
    mx, my = MCPS[mcp]
    direction = np.array([mx, my, 0.0]) / math.hypot(mx, my)
    cur, angle = np.array([mx, my, 0.0]), 0.0
    for seg, b in zip(SEG[mcp], feats_hand_bends[mcp]):
        angle += math.radians(b)
        cur = cur + np.array([direction[0] * math.cos(angle), direction[1] * math.cos(angle), -math.sin(angle)]) * seg
    return cur


def classify(f):
    return GestureClassifier().update(f)


READY_BENDS = uniform((25, 40, 25))   # total 90 por dedo, como na foto do gesto
OPEN_BENDS = uniform((5, 5, 5))
FIST_BENDS = uniform((85, 100, 60))   # total 245


def ready_thumb(gap=0.045):
    """Polegar levantado, a `gap` metros abaixo da ponta do indicador."""
    return tip_of(READY_BENDS, 5) + np.array([0.01, -gap, 0.0])


def test_ready_shape():
    assert classify(make_hand(READY_BENDS, ready_thumb())) == READY


def test_relaxed_hand_with_thumb_tucked_is_not_ready():
    # mão relaxada: dedos curvados mas o polegar perto da base do indicador
    assert classify(make_hand(READY_BENDS, (0.035, 0.07, -0.02))) == OTHER


def test_open_hand_is_not_ready():
    assert classify(make_hand(OPEN_BENDS, (0.08, 0.05, 0.0))) == OTHER


def test_fist_is_scroll_not_ready_nor_click():
    assert classify(make_hand(FIST_BENDS, (0.0, 0.06, -0.03))) == FIST


def test_pointing_is_not_ready():
    bends = {5: (5, 5, 5), 9: (85, 100, 60), 13: (85, 100, 60), 17: (85, 100, 60)}
    assert classify(make_hand(bends, (0.0, 0.06, -0.03))) == OTHER


def test_pinches_with_hysteresis():
    left = tip_of(READY_BENDS, 5) + np.array([0.0, -0.01, 0.0])
    right = tip_of(READY_BENDS, 9) + np.array([0.0, -0.01, 0.0])
    gc = GestureClassifier()
    assert gc.update(make_hand(READY_BENDS, left)) == PINCH_LEFT
    # afastou um pouco, mas ainda abaixo do limiar de soltura -> continua pressionado
    mid = tip_of(READY_BENDS, 5) + np.array([0.0, -0.03, 0.0])
    assert gc.update(make_hand(READY_BENDS, mid)) == PINCH_LEFT
    gc.reset()
    assert gc.update(make_hand(READY_BENDS, right)) == PINCH_RIGHT


# Pontos que o app desenhou numa captura real de pinça (polegar encostado no
# indicador, mão de lado). Em 3D a profundidade estimada deixava essa pinça
# parecida com o gesto PRONTO; na imagem a diferença é enorme.
REAL_PINCH_PX = np.array([
    (154, 218), (116, 204), (84, 174), (56, 156), (35, 140), (104, 123), (73, 106),
    (53, 113), (40, 128), (119, 110), (105, 72), (83, 59), (58, 60), (138, 110),
    (134, 67), (116, 49), (98, 37), (156, 120), (170, 85), (173, 59), (174, 34)], float)


def test_real_pinch_capture_clicks():
    f = make_hand(READY_BENDS, tip_of(READY_BENDS, 5) + np.array([0.0, -0.012, 0.0]))
    real = compute_features(np.c_[REAL_PINCH_PX / 1300, np.zeros(21)], REAL_PINCH_PX)
    f.gap_index, f.gap_middle = real.gap_index, real.gap_middle
    assert f.gap_index < 0.15
    assert GestureClassifier().update(f) == PINCH_LEFT


def test_thumb_in_front_of_index_is_not_a_click():
    # na imagem os dedos se sobrepõem, mas em 3D o polegar está 7 cm à frente
    thumb = tip_of(READY_BENDS, 5) + np.array([0.0, 0.0, -0.07])
    f = make_hand(READY_BENDS, thumb)
    assert f.gap_index < 0.05 and f.gap_index_3d > 0.65
    assert GestureClassifier().update(f) != PINCH_LEFT


# ------------------------------------------------------------- calibração
def _jitter(rng, bends, amount=8):
    return {m: tuple(b + rng.normal(0, amount) for b in v) for m, v in bends.items()}


def _calibration_samples(seed=0, n=60):
    rng = np.random.default_rng(seed)
    s = {READY: [], PINCH_LEFT: [], PINCH_RIGHT: [], "ABERTA": [], "PUNHO": [], "LIVRE": []}
    for _ in range(n):
        b = _jitter(rng, READY_BENDS)
        s[READY].append(make_hand(b, ready_thumb(rng.uniform(0.035, 0.06))).vector())
        s[PINCH_LEFT].append(make_hand(b, tip_of(b, 5) + rng.normal(0, 0.004, 3)).vector())
        s[PINCH_RIGHT].append(make_hand(b, tip_of(b, 9) + rng.normal(0, 0.004, 3)).vector())
        s["ABERTA"].append(make_hand(_jitter(rng, OPEN_BENDS), (0.08, 0.05, 0.0)).vector())
        s["PUNHO"].append(make_hand(_jitter(rng, FIST_BENDS), (0.0, 0.06, -0.03)).vector())
        s["LIVRE"].append(make_hand(_jitter(rng, READY_BENDS), (0.035, 0.07, -0.02)).vector())
    return s


def test_calibrated_classifier():
    clf = CalibratedClassifier(_calibration_samples())
    assert clf.accuracy() > 0.95
    rng = np.random.default_rng(1)
    b = _jitter(rng, READY_BENDS)
    assert clf.update(make_hand(b, ready_thumb(0.05))) == READY
    clf.reset()
    assert clf.update(make_hand(b, tip_of(b, 5))) == PINCH_LEFT
    clf.reset()
    assert clf.update(make_hand(b, tip_of(b, 9))) == PINCH_RIGHT
    clf.reset()
    assert clf.update(make_hand(FIST_BENDS, (0.0, 0.06, -0.03))) == FIST  # passo "PUNHO" da calibração
    assert clf.update(make_hand(OPEN_BENDS, (0.08, 0.05, 0.0))) == OTHER
    pl, rl, pr, rr = clf.thresholds
    assert pl < rl and pr < rr


def test_bad_calibration_keeps_safe_click_thresholds():
    # usuário gravou o gesto PRONTO no lugar das pinças: limiar não pode explodir
    s = _calibration_samples(n=30)
    s[PINCH_LEFT] = list(s[READY])
    s[PINCH_RIGHT] = list(s[READY])
    clf = CalibratedClassifier(s)
    pl, rl, pr, rr = clf.thresholds
    assert pl <= CalibratedClassifier.PRESS_MAX and pr <= CalibratedClassifier.PRESS_MAX
    assert clf.warnings
    assert any("acerto baixo" in line or "aviso" in line for line in describe(clf))


def test_calibration_roundtrip(tmp_path):
    samples = _calibration_samples(n=20)
    path = str(tmp_path / "calibration.json")
    save_calibration(samples, path=path)
    clf = load_calibration(path)
    assert clf is not None and len(clf.X) == 6 * 20


def test_old_calibration_file_is_ignored(tmp_path):
    import json
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"feature_names": ["velho"], "samples": {}}))
    assert load_calibration(str(path)) is None


def test_calibration_run_flow():
    run_ = CalibrationRun(record_secs=1.0, countdown_secs=0.2, min_samples=5)
    f = make_hand(READY_BENDS, ready_thumb())
    t = 0.0
    for _ in STEPS:
        run_.on_key(ord(" "), t)
        for _ in range(40):  # 40 frames a 30 fps = 1,33 s
            t += 1 / 30
            run_.update(t, f, [0.1] * 9)  # vetor de intenção de mentira
        assert run_.lines(t)
    assert run_.done
    assert all(len(v) >= 5 for v in run_.samples.values())
    assert set(run_.gesture_samples) == {s[0] for s in GESTURE_STEPS}
    assert set(run_.intent_samples) == {s[0] for s in INTENT_STEPS}
    assert len(run_.intent_samples[INTENT_STEPS[0][0]][0]) == 9


def test_intent_step_needs_arm_and_hand():
    run_ = CalibrationRun(INTENT_STEPS, record_secs=0.5, countdown_secs=0.1, min_samples=5)
    run_.on_key(ord(" "), 0.0)
    f = make_hand(READY_BENDS, ready_thumb())
    for i in range(30):  # mão visível, mas sem o braço: não grava intenção
        run_.update(i / 30, f, None)
    assert run_.step == 0 and "braco" in run_.message


def test_saving_intent_keeps_gesture_calibration(tmp_path):
    from calibration import load_intent
    from intent import CONTROL, REST
    path = str(tmp_path / "calibration.json")
    save_calibration(_calibration_samples(n=10), path=path)
    rng = np.random.default_rng(0)
    intent = {CONTROL: (rng.normal(0, 0.1, (20, 9)) + 1).tolist(), REST: rng.normal(0, 0.1, (20, 9)).tolist()}
    save_calibration(intent_samples=intent, path=path)
    assert load_calibration(path) is not None   # gestos continuam lá
    assert load_intent(path) is not None


def test_calibration_run_retries_without_hand():
    run_ = CalibrationRun(record_secs=0.5, countdown_secs=0.1, min_samples=5)
    run_.on_key(ord(" "), 0.0)
    for i in range(30):
        run_.update(i / 30, None)
    assert run_.step == 0 and run_.phase == "wait" and "de novo" in run_.message


# -------------------------------------------------------------- controlador
class FakeMouse:
    def __init__(self):
        self.pos, self.events = None, []

    def move(self, x, y):
        self.pos = (x, y)

    def press(self, b):
        self.events.append(("press", b, self.pos))

    def release(self, b):
        self.events.append(("release", b, self.pos))


DESK = Rect(-1920, 0, 1920, 1080)  # dois monitores lado a lado
CENTER = (960, 540)


def make_ctrl(**kw):
    m = FakeMouse()
    return m, Controller(m, DESK, CENTER, frame_width=640, cfg=ControllerConfig(**kw))


def run(ctrl, t0, t1, pose, palm, fps=30):
    t = t0
    while t < t1:
        p = palm(t) if callable(palm) else palm
        ctrl.update(t, pose, p)
        t += 1 / fps
    return t


def test_activation_centers_cursor():
    m, ctrl = make_ctrl()
    run(ctrl, 0, 0.3, READY, (320, 240))
    assert ctrl.state == IDLE and m.pos is None
    run(ctrl, 0.3, 0.7, READY, (320, 240))
    assert ctrl.state == ACTIVE and m.pos == CENTER


def test_moves_left_to_other_monitor_and_clamps():
    m, ctrl = make_ctrl()
    t = run(ctrl, 0, 0.6, READY, (320, 240))
    t = run(ctrl, t, t + 1.5, READY, lambda tt: (320 - min(1, (tt - 0.6)) * 250, 240))
    assert m.pos[0] < 0, "cursor deveria ter ido para o monitor da esquerda"
    assert m.pos[0] >= DESK.left
    # voltar a mão traz o cursor de volta imediatamente (sem zona morta)
    x_edge = m.pos[0]
    run(ctrl, t, t + 0.5, READY, (320 - 250 + 40, 240))
    assert m.pos[0] > x_edge


def test_click_rewinds_and_freezes():
    m, ctrl = make_ctrl()
    t = run(ctrl, 0, 0.6, READY, (320, 240))
    t = run(ctrl, t, t + 0.5, READY, (300, 240))
    settled = m.pos
    # ao fechar a pinça a palma escorrega 15 px em 0,1 s, mas o clique sai no ponto anterior
    t = run(ctrl, t, t + 0.1, READY, lambda tt: (300, 240 + (tt - t) * 150))
    t = run(ctrl, t, t + 0.1, PINCH_LEFT, (300, 260))
    t = run(ctrl, t, t + 0.1, READY, (300, 240))
    assert m.events[0][:2] == ("press", "left")
    assert abs(m.events[0][2][1] - settled[1]) < 40
    assert m.events[1][:2] == ("release", "left")


def test_right_click():
    m, ctrl = make_ctrl()
    t = run(ctrl, 0, 0.6, READY, (320, 240))
    t = run(ctrl, t, t + 0.1, PINCH_RIGHT, (320, 240))
    run(ctrl, t, t + 0.1, READY, (320, 240))
    assert [e[:2] for e in m.events] == [("press", "right"), ("release", "right")]


def test_other_pose_pauses_then_deactivates():
    m, ctrl = make_ctrl()
    t = run(ctrl, 0, 0.6, READY, (320, 240))
    pos = m.pos
    t = run(ctrl, t, t + 1.0, OTHER, (100, 100))
    assert ctrl.state == ACTIVE and m.pos == pos  # parado, sem pular
    # volta ao gesto PRONTO em outro lugar: não pode pular
    t = run(ctrl, t, t + 0.2, READY, (100, 100))
    assert m.pos == pos
    run(ctrl, t, t + 2.5, OTHER, (100, 100))
    assert ctrl.state == IDLE


def test_lost_hand_releases_button():
    m, ctrl = make_ctrl()
    t = run(ctrl, 0, 0.6, READY, (320, 240))
    t = run(ctrl, t, t + 0.2, PINCH_LEFT, (320, 240))
    run(ctrl, t, t + 1.5, None, None)
    assert ctrl.state == IDLE
    assert [e[:2] for e in m.events] == [("press", "left"), ("release", "left")]
