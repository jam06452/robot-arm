import json
import preflight
from test_stiction import config

def levels(cfg):
    return {text: level for level, text in preflight.check_config(cfg)}

def find(results, fragment):
    return [(l, t) for t, l in results.items() if fragment in t]

def good():
    c = config(); c['port'] = __file__          # any existing path stands in for the port
    c['home_joint_deg'] = {'shoulder_pan': 0, 'shoulder_lift': -60, 'elbow_flex': 60, 'wrist_flex': 0, 'wrist_roll': 0}
    c['min_voltage_v'] = 4.2
    return c

def test_good_config_has_no_failures():
    assert not [t for t, l in levels(good()).items() if l == 'FAIL']

def test_roll_on_the_seam_fails():
    c = good(); c['home_joint_deg']['wrist_roll'] = 179
    assert any(l == 'FAIL' for l, _ in find(levels(c), 'wrap'))

def test_missing_port_fails():
    c = good(); c['port'] = '/dev/tty.nonexistent'
    assert any(l == 'FAIL' for l, _ in find(levels(c), 'serial port'))

def test_watchdog_threshold_warnings():
    c = good(); c['min_voltage_v'] = 4.0
    assert any(l == 'WARN' for l, _ in find(levels(c), 'min_voltage_v'))
    c['min_voltage_v'] = 4.9
    assert any(l == 'WARN' for l, _ in find(levels(c), 'ordinary supply dips'))

def test_unprotected_and_unsafe_settings_are_flagged():
    c = good(); c['motion_limits'] = False; c['homing_rate'] = 'servo'; c['homing_lead_deg'] = 360
    r = levels(c)
    assert find(r, 'motion_limits is off') and find(r, 'full-speed homing')

def test_bad_structural_lead_is_rejected_by_the_adapter():
    c = good(); c['tracking_lead_deg'] = {'shoulder_lift': 30}
    assert any(l == 'FAIL' for l, _ in find(levels(c), 'adapter rejects'))
