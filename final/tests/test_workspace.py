import numpy as np
import pytest
import mujoco
import so101_adapter
import teleop_3d
from so101_adapter import SO101Adapter, JOINTS
from robot_adapter import RobotCommand
from workspace import ReachableWorkspace
from so101_kinematics import solve_point_ik
from test_stiction import StictionServo, config


@pytest.fixture(scope='module')
def ws():
    a = SO101Adapter(config())
    return a, ReachableWorkspace(a.model, a.site, a.joints, a.qids, 0.)


def test_reachable_points_are_untouched(ws):
    a, w = ws
    for p in ([.30, 0., .30], [.25, .08, .20], [.28, -.1, .35]):
        out, moved = w.clamp(p)
        assert moved < 1e-9 and np.allclose(out, p)


def test_unreachable_targets_are_pulled_in_and_idempotent(ws):
    a, w = ws
    for p in ([.40, 0., .42], [.40, .25, .10], [.05, 0., .30], [.30, 0., -.10]):
        out, moved = w.clamp(p)
        assert moved > .005                                 # it really was unreachable
        again, moved2 = w.clamp(out)
        assert moved2 < 1e-9 and np.allclose(again, out)    # and the result is reachable


def test_minimum_height_and_pan_limit(ws):
    a, w = ws
    out, _ = w.clamp([.30, 0., -.20])
    assert out[2] >= .02 - w.cell
    theta = lambda q: abs(np.arctan2(q[1] - w.axis[1], q[0] - w.axis[0]))
    out, _ = w.clamp(w.axis.tolist() + [.3] and [w.axis[0] - .2, w.axis[1] + .2, .25])   # behind the base
    assert theta(out) <= w.pan_limit + 1e-9


def test_clamped_path_is_continuous_across_the_boundary(ws):
    """Within the teleop command box (<= 40 cm forward, <= 42 cm high), crossing the reach boundary
    must not make the target jump: on recorded commands the clamp never added more than 0.91 cm to a
    step, and no frame exceeded a 1 cm excess."""
    a, w = ws
    raw = [np.array([.34 + .0006 * i, 0., .30 + .0012 * i]) for i in range(100)]     # sweeps out of reach
    path = [w.clamp(p)[0] for p in raw]
    excess = np.linalg.norm(np.diff(path, axis=0), axis=1) - np.linalg.norm(np.diff(raw, axis=0), axis=1)
    assert excess.max() < .01
    assert any(w.clamp(p)[1] > .005 for p in raw)             # and the sweep really did leave the reach


def test_ik_reaches_the_clamped_target(ws):
    a, w = ws
    a.data.qpos[a.qids] = np.deg2rad([0, -40, 28, 0, 0]); mujoco.mj_forward(a.model, a.data)
    for p in ([.40, 0., .42], [.40, .20, .10], [.32, -.15, .38]):
        tgt, _ = w.clamp(p)
        ang = solve_point_ik(a.model, a.data, a.site, a.joints[:3], tgt, scratch=a.scratch,
                             fixed={a.qids[3]: 0., a.qids[4]: 0.})
        a.scratch.qpos[a.qids[:3]] = ang; mujoco.mj_forward(a.model, a.scratch)
        assert np.linalg.norm(a.scratch.site_xpos[a.site] - tgt) < .01


def test_warm_start_continues_from_the_previous_solution(ws):
    a, w = ws
    a.data.qpos[a.qids] = np.deg2rad([0, -40, 28, 0, 0]); mujoco.mj_forward(a.model, a.data)
    kw = dict(scratch=a.scratch, fixed={a.qids[3]: 0., a.qids[4]: 0.})
    first = solve_point_ik(a.model, a.data, a.site, a.joints[:3], [.30, 0., .25], **kw)
    nxt = solve_point_ik(a.model, a.data, a.site, a.joints[:3], [.305, 0., .25], start=first, **kw)
    assert np.abs(np.degrees(nxt - first)).max() < 3         # a 5 mm move is a small joint change


def make_adapter(**extra):
    so101_adapter.sleep = lambda s: None
    t = [0.]
    def clock():
        t[0] += .002
        return t[0]
    c = config(); c.update(extra)
    a = SO101Adapter(c, transport=StictionServo(band=0.), clock=clock)
    a.connect()
    return a, t


def test_adapter_clamps_unreachable_commands_and_reports_it():
    a, t = make_adapter()
    x, y, z, p0, r = a.home()
    assert a.workspace is not None
    for _ in range(50):
        t[0] += .01
        a.send(RobotCommand((.40, 0., .42), p0, r, .5, t[0]))      # far out and high: unreachable
    assert a.last_clamp_cm > 1
    a._read()
    tip = a.data.site_xpos[a.site]
    assert np.linalg.norm(tip - a.workspace.clamp([.40, 0., .42])[0]) < .015
    assert a.telemetry()['clamp_cm'] > 1


def test_clamp_can_be_disabled():
    a, t = make_adapter(reachable_clamp=False)
    a.home()
    assert a.workspace is None and a.height_gains is None


def test_height_gains_are_computed_and_asymmetric_mapping_is_used():
    a, t = make_adapter()
    x, y, z, p0, r = a.home()
    down, up = a.height_gains
    assert 1 <= up < down <= 6                  # home sits near the top of the reach
    home = np.array([x, y, z]) * 100
    assert teleop_3d.map_displacement((0, 4, 0), home, a.height_gains)[2] == pytest.approx(home[2] + 4 * up)
    assert teleop_3d.map_displacement((0, -4, 0), home, a.height_gains)[2] == pytest.approx(home[2] - 4 * down)
    assert teleop_3d.map_displacement((0, 4, 0), home, 4.0)[2] == pytest.approx(min(home[2] + 16, 42))   # scalar still works
