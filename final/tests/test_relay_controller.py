from datetime import datetime, timedelta, timezone
import pytest
from relay_controller import (TargetGate, backoff_delay, controller_url, handle_message,
                              read_config, require_secure, validate_target, validate_telemetry)

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)

def target(seq=1, age=0.0, **over):
    t = {"type": "target", "arm_id": "a", "sequence": seq,
         "captured_at": (NOW - timedelta(seconds=age)).isoformat(),
         "position_m": [0.1, 0.0, 0.2], "pitch_rad": 0.0, "roll_rad": 0.0, "gripper": 0.5}
    t.update(over)
    return t

def telem(**over):
    t = {"type": "telemetry", "arm_id": "a", "status": "online", "timestamp": NOW.isoformat()}
    t.update(over)
    return t

def gate(**kw):
    return TargetGate(clock=lambda: NOW, **kw)

@pytest.mark.parametrize("over", [
    {"sequence": True}, {"sequence": -1}, {"position_m": [float("nan"), 0, 0]},
    {"position_m": [True, 0, 0]}, {"pitch_rad": float("inf")}, {"gripper": 1.5},
    {"captured_at": "yesterday"}, {"captured_at": 5}])
def test_target_rejects_bad_values(over):
    with pytest.raises(ValueError):
        validate_target(target(**over), "a")

def test_target_accepts_good():
    validate_target(target(captured_at="2026-01-01T00:00:00Z"), "a")

@pytest.mark.parametrize("over", [
    {"timestamp": "nope"}, {"gripper": 2}, {"gripper": True},
    {"position_m": [1, 2]}, {"joints_rad": [float("nan")] * 5}])
def test_telemetry_rejects_bad_values(over):
    with pytest.raises(ValueError):
        validate_telemetry(telem(**over), "a")

def test_telemetry_accepts_own_hello():
    validate_telemetry(telem(), "a")

def test_gate_drops_out_of_order_and_stale():
    g = gate(max_age_s=0.2)
    g.accept(target(5))
    with pytest.raises(ValueError, match="out-of-order"):
        g.accept(target(5))
    with pytest.raises(ValueError, match="out-of-order"):
        g.accept(target(4))
    with pytest.raises(ValueError, match="stale"):
        g.accept(target(6, age=0.5))
    g.accept(target(6, age=0.1))

def test_gate_reset_allows_restarted_sequence():
    g = gate()
    g.accept(target(100))
    g.reset()
    g.accept(target(1))

def test_handle_message_kinds():
    g = gate()
    assert handle_message([1], "a", g)[0] == "rejected"
    assert handle_message(telem(), "a", g)[0] == "telemetry"
    assert handle_message(target(1), "a", g)[0] == "target"
    assert handle_message(target(1), "a", g)[0] == "rejected"
    assert handle_message({"type": "command", "command_id": "c"}, "a", g)[0] == "command"
    assert handle_message({"type": "hello"}, "a", g)[0] == "other"

def test_secure_url_rules():
    require_secure("wss://relay.example/controller")
    require_secure("ws://localhost:8080/controller")
    with pytest.raises(ValueError):
        require_secure("ws://relay.example/controller")

def test_read_config_reports_missing():
    with pytest.raises(SystemExit, match="RELAY_TOKEN"):
        read_config({"RELAY_URL": "wss://x", "RELAY_ARM_ID": "a"})

def test_backoff_grows_and_caps():
    assert all(0.5 <= backoff_delay(0) <= 1.0 for _ in range(20))
    assert all(backoff_delay(20) <= 30 for _ in range(20))

def test_controller_url_adds_arm_id():
    assert controller_url("wss://h", "a") == "wss://h/controller?arm_id=a"
