"""Testes da intenção: rígido para entrar, folgado para continuar."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from intent import (CONTROL, L_ELBOW, L_SHOULDER, R_ELBOW, R_SHOULDER, R_WRIST, REST,  # noqa: E402
                    IntentClassifier, IntentConfig, IntentGate, default_label, intent_features)

RNG = np.random.default_rng(0)
HAND_WORLD = RNG.normal(0, 0.03, (21, 3))
HAND_OFFSETS = np.array([(0, 0), (8, -6), (14, -14), (18, -22), (22, -28), (4, -30), (4, -44), (4, -52),
                         (4, -58), (-4, -32), (-4, -48), (-4, -56), (-4, -62), (-11, -30), (-11, -44),
                         (-11, -51), (-11, -56), (-17, -26), (-17, -36), (-17, -42), (-17, -46)], float)


def hand_at(wrist, scale=1.0):
    return (np.asarray(wrist, float) + HAND_OFFSETS * scale, HAND_WORLD)


def pose(r_shoulder, r_elbow, r_wrist, l_shoulder, vis=1.0):
    p = np.zeros((33, 3))
    p[:, 2] = vis
    p[R_SHOULDER, :2], p[R_ELBOW, :2], p[R_WRIST, :2] = r_shoulder, r_elbow, r_wrist
    p[L_SHOULDER, :2] = l_shoulder
    p[L_ELBOW, :2] = (l_shoulder[0], l_shoulder[1] + 150)
    return p


# Pontos que o app desenhou nas duas capturas que você mandou (braço direito):
# 1) antebraço deitado, cruzando na frente do corpo   2) antebraço pra frente/de lado
PHOTO1 = pose((203, 55), (250, 226), (115, 222), l_shoulder=(20, 55))
PHOTO2 = pose((72, 58), (107, 212), (212, 240), l_shoulder=(-108, 58))
L_SHAPE = pose((380, 250), (430, 330), (440, 210), l_shoulder=(260, 250))
ON_LAP = pose((380, 250), (420, 400), (360, 470), l_shoulder=(260, 250))
HANGING = pose((380, 250), (395, 380), (400, 470), l_shoulder=(260, 250))


def gate(**kw):
    return IntentGate(IntentConfig(side="right", **kw), frame_width=640)


def test_user_photos_are_valid_control_postures():
    for p in (PHOTO1, PHOTO2):
        idx, st = gate().update(0.0, p, [hand_at(p[R_WRIST, :2])], active=False)
        assert idx == 0 and st.ok, st.reason


def test_old_l_shape_still_valid():
    idx, st = gate().update(0.0, L_SHAPE, [hand_at(L_SHAPE[R_WRIST, :2])], active=False)
    assert st.ok


def test_hand_on_lap_or_hanging_cannot_activate():
    for p in (ON_LAP, HANGING):
        idx, st = gate().update(0.0, p, [hand_at(p[R_WRIST, :2])], active=False)
        assert idx is None and not st.ok


def test_other_hand_cannot_activate():
    other = hand_at((150, 260))  # mão esquerda levantada; o braço direito está no colo
    idx, st = gate().update(0.0, ON_LAP, [other], active=False)
    assert idx is None


def test_no_body_cannot_activate():
    idx, st = gate().update(0.0, None, [hand_at((300, 200))], active=False)
    assert idx is None and "corpo" in st.reason


def test_active_follows_hand_anywhere_and_only_exits_after_rest_timeout():
    g = gate(rest_timeout=1.0)
    g.update(0.0, PHOTO1, [hand_at(PHOTO1[R_WRIST, :2])], active=False)
    # ativo: braço numa posição "estranha" (pendurado, mas ainda alto): continua
    weird = pose((203, 55), (215, 200), (220, 245), l_shoulder=(20, 55))
    idx, st = g.update(0.1, weird, [hand_at((140, 230))], active=True)
    idx, st = g.update(0.2, weird, [hand_at((220, 245))], active=True)
    assert idx == 0 and not st.exit
    # sem corpo detectado: continua (o corpo só importa para entrar)
    idx, st = g.update(0.3, None, [hand_at((222, 246))], active=True)
    assert idx == 0 and not st.exit
    # mão vai pro colo: só desativa depois de 1 s em repouso
    lap = pose((203, 55), (240, 230), (230, 300), l_shoulder=(20, 55))
    t, exited_at = 0.4, None
    while t < 2.0:
        idx, st = g.update(t, lap, [hand_at((230, 300))], active=True)
        if st.exit and exited_at is None:
            exited_at = t
        t += 0.1
    assert exited_at is not None and 1.3 <= exited_at <= 1.5


def test_active_tracks_the_same_hand_with_two_hands():
    g = gate()
    g.update(0.0, PHOTO1, [hand_at(PHOTO1[R_WRIST, :2])], active=False)
    hands = [hand_at((10, 10)), hand_at((120, 220))]
    idx, st = g.update(0.1, None, hands, active=True)
    assert idx == 1


def test_gate_off_accepts_any_hand():
    g = IntentGate(IntentConfig(side=None))
    idx, st = g.update(0.0, None, [hand_at((5, 5))], active=False)
    assert idx == 0 and st.ok


def test_default_rule_labels():
    cfg = IntentConfig()
    vec = intent_features(PHOTO2, *hand_at(PHOTO2[R_WRIST, :2]), "right")
    assert default_label(vec, cfg) == CONTROL
    vec = intent_features(ON_LAP, *hand_at(ON_LAP[R_WRIST, :2]), "right")
    assert default_label(vec, cfg) == REST


def test_calibrated_intent_learns_unusual_postures():
    # O usuário controla com a mão BAIXA (ex.: deitado) e relaxa com a mão alta:
    # a regra padrão erraria, a calibração aprende o contrário.
    rng = np.random.default_rng(1)
    ctrl_v = [intent_features(pose((380, 250), (420, 380), (360 + dx, 440 + dy), (260, 250)),
                              *hand_at((360 + dx, 440 + dy), 1.6), "right")
              for dx, dy in rng.normal(0, 8, (40, 2))]
    rest_v = [intent_features(pose((380, 250), (430, 330), (440 + dx, 210 + dy), (260, 250)),
                              *hand_at((440 + dx, 210 + dy), 0.8), "right")
              for dx, dy in rng.normal(0, 8, (40, 2))]
    clf = IntentClassifier({CONTROL: ctrl_v, REST: rest_v})
    assert clf.accuracy() > 0.95
    g = IntentGate(IntentConfig(side="right"), clf, 640)
    low = pose((380, 250), (420, 380), (362, 441), (260, 250))
    idx, st = g.update(0.0, low, [hand_at((362, 441), 1.6)], active=False)
    assert st.ok, st.reason
