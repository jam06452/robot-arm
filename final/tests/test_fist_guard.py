import numpy as np
from fist_guard import FistGuard

def run(g, steps):
    out = None
    for t, closure, disp, pitch, roll in steps:
        out = g.update(t, closure, (disp, pitch, roll))
    return out

def test_passthrough_when_open():
    g = FistGuard()
    out = run(g, [(i / 30, 0., (1., 2., 3.), .1, .2) for i in range(30)])
    assert np.allclose(out[0], [1, 2, 3]) and out[1] == .1 and out[2] == .2

def test_fist_does_not_move_arm_and_does_not_jump_afterwards():
    g = FistGuard(); steps = []
    for i in range(60):                       # 2 s open hand at rest
        steps.append((i / 30, 0., (0., 0., 0.), 0., 0.))
    for i in range(60, 75):                   # fist closes over 0.5 s; landmarks drift
        k = (i - 59) / 15
        steps.append((i / 30, k, (3 * k, 2 * k, 4 * k), .5 * k, -.4 * k))
    for i in range(75, 150):                  # fist held, landmarks stay shifted
        steps.append((i / 30, 1., (3., 2., 4.), .5, -.4))
    outs = []
    for s in steps:
        outs.append(g.update(s[0], s[1], s[2:]))
    # While the fist formed and settled the commanded pose never left the pre-fist pose.
    for o in outs[63:90]:         # frames 60-62 are before the fist is detectable
        assert np.allclose(o[0], 0, atol=1e-9) and abs(o[2]) < 1e-9   # position and roll held
    # After settling, no jump: still at pre-fist pose.
    assert np.allclose(outs[-1][0], 0, atol=1e-9)

def test_hand_can_move_while_gripping():
    g = FistGuard(); steps = []
    for i in range(60): steps.append((i / 30, 0., (0., 0., 0.), 0., 0.))
    for i in range(60, 75):
        k = (i - 59) / 15; steps.append((i / 30, k, (2 * k, 0., 0.), 0., 0.))
    for i in range(75, 120): steps.append((i / 30, 1., (2., 0., 0.), 0., 0.))
    for i in range(120, 150):                 # now move right 5 cm with the fist held
        steps.append((i / 30, 1., (2. + 5 * (i - 119) / 30, 0., 0.), 0., 0.))
    out = run(g, steps)
    assert np.isclose(out[0][0], 5.0, atol=1e-6)

def test_repeated_timestamp_is_ignored_and_none_channels_pass():
    g = FistGuard()
    a = g.update(1., 0., ((1., 1., 1.), None, None))
    b = g.update(1., 0., ((9., 9., 9.), None, None))
    assert a == b and a[1] is None


def test_tilt_is_never_held_or_reanchored():
    g = FistGuard(); out = None
    for i in range(60): g.update(i / 30, 0., ((0., 0., 0.), 0., 0.))
    for i in range(60, 75):
        k = (i - 59) / 15; out = g.update(i / 30, k, ((0., 0., 0.), .5 * k, 0.))
    assert abs(out[1] - .5) < 1e-9            # followed the hand during the fist
    for i in range(75, 140): out = g.update(i / 30, 1., ((0., 0., 0.), .5, 0.))
    assert abs(out[1] - .5) < 1e-9            # and was not re-anchored away afterwards

def test_slow_closure_drift_from_hand_rotation_does_not_freeze():
    g = FistGuard()
    for i in range(120):                       # closure drifts 0.22 -> 0.42 over 0.6 s, as in real data
        k = min(1., i / 18)
        out = g.update(i / 30, .22 + .2 * k, ((1. * k, 0., 0.), 0.3 * k, 0.))
        assert not g.frozen
    assert abs(out[1] - .3) < 1e-9 and abs(out[0][0] - 1.) < 1e-9


def test_tilt_gate_on_a_real_recording():
    """Real session: every fist flipped the tilt to about -80 deg (the clamp)."""
    import json
    from pathlib import Path
    from fist_guard import TiltGate
    rows = json.loads((Path(__file__).parent / 'data' / 'fist_session_rows.json').read_text())
    gate = TiltGate(); raw_bad = gated_bad = fists = 0
    for r in rows:
        disp, ts, closure, tilt, roll = r['row']
        if tilt is None or closure is None:
            continue
        out = gate.update(ts, closure, tilt)
        if closure > .4:                                   # clearly a fist
            fists += 1
            raw_bad += tilt < -.8                          # raw tilt was corrupted (< -46 deg)
            gated_bad += out < -.8
        else:
            pass
    assert fists > 50 and raw_bad > .6 * fists             # the problem is in the data
    assert gated_bad == 0                                  # and the gate removes it

def test_tilt_gate_is_transparent_for_an_open_hand_and_releases():
    from fist_guard import TiltGate
    g = TiltGate()
    for i in range(60):
        assert g.update(i / 30, .05, .2 + .001 * i) == .2 + .001 * i
    for i in range(60, 90):                                 # fist: geometry flips to -80
        assert abs(g.update(i / 30, .8, -1.4) - .2) < .06
    out = None
    for i in range(90, 120):                                # open again
        out = g.update(i / 30, .04, .25)
    assert out == .25


def test_tilt_gate_lets_deliberate_tilt_through_on_a_second_recording():
    """Tilting down with relaxed (closure .05-.3) or open fingers must not be held like a fist."""
    import json
    from pathlib import Path
    import numpy as np
    from fist_guard import TiltGate
    rows = json.loads((Path(__file__).parent / 'data' / 'tilt_session_rows.json').read_text())
    gate = TiltGate(); relaxed, opened, fist = [], [], []
    for r in rows:
        disp, ts, closure, tilt, roll = r['row']
        if tilt is None or closure is None:
            continue
        out = gate.update(ts, closure, tilt)
        if tilt < -.7 and .05 < closure < .3: relaxed.append((tilt, out))
        elif tilt < -.7 and closure < .05: opened.append((tilt, out))
        elif closure > .5: fist.append(out)
    assert len(relaxed) > 50 and len(opened) > 15
    assert np.mean([o for _, o in relaxed]) < -.9          # about -63 deg of the raw -77
    assert np.mean([o for _, o in opened]) < -1.1          # about -72 deg of the raw -78
    assert all(abs(o) < .3 for o in fist)                  # real fists are still held
