import math
from types import SimpleNamespace as P
from teleop_3d import ImageTilt

W, H = 1000, 800

def hand(dx_px, dy_px):
    """Wrist at image centre; all four knuckles displaced by (dx, dy) pixels (y down)."""
    pts = [P(x=.5, y=.5) for _ in range(21)]
    for i in (5, 9, 13, 17):
        pts[i] = P(x=.5 + dx_px / W, y=.5 + dy_px / H)
    return pts

def elev(tilt, dx, dy, t=0.):
    return tilt.update(hand(dx, dy), W, H, t)

def test_up_sideways_down_relative_to_neutral():
    t = ImageTilt(); elev(t, 0, -200, 0.)                  # neutral: fingers up
    side = [elev(t, 200, 0, .5 + i * .1) for i in range(30)][-1]
    assert abs(side - (-1.4)) < 1e-6                         # 90 deg change, clamped to +/-1.4 rad
    down = [elev(t, 0, 200, 4. + i * .1) for i in range(30)][-1]
    assert down < -1.3                                       # clamped near -1.4

def test_left_and_right_are_the_same_elevation():
    a = ImageTilt(); b = ImageTilt()
    for t in (a, b): elev(t, 0, -200, 0.)
    ra = [elev(a, 150, -150, .5 + i * .1) for i in range(30)][-1]
    rb = [elev(b, -150, -150, .5 + i * .1) for i in range(30)][-1]
    assert abs(ra - rb) < 1e-6

def test_fingers_raising_increases_pitch():
    t = ImageTilt(); elev(t, 200, 0, 0.)                    # neutral: fingers sideways
    up = [elev(t, 100, -170, .5 + i * .1) for i in range(30)][-1]
    assert up > .5

def test_palm_pointing_at_camera_is_unavailable():
    t = ImageTilt()
    assert elev(t, 5, -5) is None
