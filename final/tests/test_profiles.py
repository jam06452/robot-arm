import json
import pytest
from so101_adapter import SO101Adapter, load_config, merge_config

def test_nested_merge_keeps_unrelated_joint_settings():
    base = {'servo_gains': {'elbow_flex': {'p': 32, 'i': 0}, 'gripper': {'p': 32}}, 'a': 1}
    out = merge_config(base, {'servo_gains': {'elbow_flex': {'p': 24}}, 'a': 2})
    assert out == {'servo_gains': {'elbow_flex': {'p': 24, 'i': 0}, 'gripper': {'p': 32}}, 'a': 2}
    assert base['servo_gains']['elbow_flex']['p'] == 32           # not mutated

@pytest.mark.parametrize('name', ['safe', 'fast'])
def test_shipped_profiles_build_a_valid_adapter(name):
    adapter = SO101Adapter(load_config('so101.example.json', name))
    assert adapter.motion_limits is True            # both profiles limit the structural joints

def test_safe_profile_is_gentler_than_fast():
    safe = SO101Adapter(load_config('so101.example.json', 'safe'))
    fast = SO101Adapter(load_config('so101.example.json', 'fast'))
    assert (fast.max_accel[1:3] > safe.max_accel[1:3]).all() and (fast.max_speed[1:3] > safe.max_speed[1:3]).all()
    assert (fast.lead_vec[1:3] > safe.lead_vec[1:3]).all()
    assert load_config('so101.example.json', 'safe')['servo_gains']['elbow_flex']['torque_limit'] == 600

def test_unknown_or_unsafe_profile_names_rejected():
    with pytest.raises(RuntimeError): load_config('so101.example.json', 'nope')
    with pytest.raises(ValueError): load_config('so101.example.json', '../x')
