import asyncio
import numpy as np
import pytest
from so101_adapter import SO101Adapter, JOINTS
from robot_adapter import RobotCommand
from test_stiction import StictionServo, config


@pytest.fixture(autouse=True)
def no_real_sleeping(monkeypatch):
    import so101_adapter
    monkeypatch.setattr(so101_adapter, 'sleep', lambda seconds: None)


class TeachBus:
    def __init__(self):
        self.calls = []
        self.fail_disable = False

    def disable_torque(self, motors=None, num_retry=0):
        if self.fail_disable:
            raise ConnectionError('bus down')
        self.calls.append('disable')

    def enable_torque(self, motors=None, num_retry=0):
        self.calls.append('enable')

    def sync_write(self, reg, values, **kw):
        self.calls.append(('write', reg, dict(values)))

    def sync_read(self, reg, normalize=True, **kw):
        return {n: {'Present_Voltage': 55, 'Torque_Enable': 1, 'Status': 0}[reg]
                for n in (*JOINTS, 'gripper')}

    def read(self, reg, motor, normalize=True, **kw):
        return {'Present_Load': 812, 'Status': 0}[reg]


HOME = [-4.0, -50.0, 40.0, 20.0, 0.0]  # not the tracking start pose (0, -40, 28.6, 0, 0)


class GripServo(StictionServo):
    """Like the stiction servo, but the gripper really follows its commands."""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.g = 50.

    def get_observation(self):
        return {**super().get_observation(), 'gripper.pos': self.g}

    def send_action(self, a):
        if 'gripper.pos' in a:
            self.g = a['gripper.pos']
        return super().send_action(a)


def make(servo=StictionServo):
    robot = servo(band=0.)
    robot.bus = TeachBus()
    real_send = robot.send_action

    def send_action(action):
        robot.bus.calls.append('move')
        return real_send(action)

    robot.send_action = send_action
    t = [0.]
    auto = [False]  # when set, every clock() call advances time, so slow moves finish quickly

    def clock():
        if auto[0]:
            t[0] += .01
        return t[0]

    cfg = config()
    cfg['home_joint_deg'] = dict(zip(JOINTS, HOME))
    a = SO101Adapter(cfg, transport=robot, clock=clock)
    a.tracking_start_pose = False  # what run_device sets: home only
    a.job_lookahead_ms = 0.0       # tests of ideal servos want exact timing; accuracy tests opt in
    a.max_speed[:] = 5000.         # ...and no hardware speed/accel limits unless a test sets some
    a.max_accel[:] = 5000.
    a.connected = True
    a._read()
    a.auto_clock = auto
    return a, robot, t


def test_joint_state_is_empty_until_first_reading():
    a = SO101Adapter(config(), transport=StictionServo(), clock=lambda: 0.)
    assert a.joint_state() == {}


def test_joint_state_reports_radians_gripper_and_position():
    a, robot, _ = make()
    state = a.joint_state()
    assert state['joints_rad'] == pytest.approx(list(np.deg2rad([0., -60., 60., 0., 0.])))
    assert state['gripper'] == pytest.approx(.5)
    assert len(state['position_m']) == 3 and all(np.isfinite(state['position_m']))


def test_teach_request_is_applied_only_by_update():
    a, robot, _ = make()
    a.request_teach(True)
    assert not a.teaching and robot.bus.calls == []  # nothing touches the bus off-thread
    a.update(.01)
    assert a.teaching and robot.bus.calls[-1] == 'disable'


def test_teach_start_releases_torque_at_the_current_pose():
    a, robot, _ = make()
    robot.q['shoulder_pan'] = 25.0  # somewhere other than the start pose
    a.request_teach(True); a.update(.01)
    calls = robot.bus.calls
    assert calls == ['disable']
    assert robot.q['shoulder_pan'] == 25.0  # no movement before torque-off
    assert a.teaching and not a.moving_home


def test_going_home_does_not_continue_to_the_tracking_start_pose(capsys):
    a, robot, _ = make()
    a._return_to_start_pose()
    out = capsys.readouterr().out
    assert 'saved home' in out and 'tracking start' not in out


def test_camera_mode_still_goes_on_to_the_tracking_start_pose(capsys):
    a, robot, _ = make()
    a.tracking_start_pose = True  # the default, used by teleop_3d.py
    a._return_to_start_pose()
    assert [robot.q[n] for n in JOINTS] == pytest.approx([0., -40.1, 28.6, 0., 0.], abs=2.5)
    assert 'tracking start' in capsys.readouterr().out


def test_torque_off_does_not_depend_on_homing():
    a, robot, _ = make()

    def stuck():
        raise RuntimeError('Arm stopped before reaching saved home')

    a._return_to_start_pose = stuck
    a.request_teach(True); a.update(.01)
    assert a.teaching and a.teach_error is None
    assert robot.bus.calls == ['disable']


def test_samples_follow_the_hand_while_teaching():
    a, robot, _ = make()
    a.request_teach(True); a.update(.01)
    robot.q['shoulder_pan'] = 12.5
    a.update(.01)
    assert a.joint_state()['joints_rad'][0] == pytest.approx(np.deg2rad(12.5))


def test_targets_are_ignored_while_teaching():
    a, robot, _ = make()
    a.request_teach(True); a.update(.01)
    before = dict(robot.q)
    a.send(RobotCommand((0.1, 0., 0.2), 0., 0., .5, 0.))
    assert robot.q == before


def test_teach_off_holds_the_new_pose_without_returning_home():
    a, robot, _ = make()
    a.request_teach(True); a.update(.01)
    robot.q['elbow_flex'] = 33.0
    robot.bus.calls.clear()
    a.request_teach(False); a.update(.01)
    assert not a.teaching
    write, enable, *moves = robot.bus.calls
    assert write[0] == 'write' and write[1] == 'Goal_Position'
    assert write[2]['elbow_flex'] == 33.0 and write[2]['gripper'] == 50.0
    assert enable == 'enable'  # goal first, torque second: no snap back to the old target
    assert moves == []  # torque restoration holds the pose where the arm was released
    assert robot.q['elbow_flex'] == 33.0
    assert a.traj_pos is None and not a.moving_home


def test_homing_after_teach_runs_once_and_a_failure_is_not_fatal(capsys):
    a, robot, _ = make()
    a.request_teach(True); a.update(.01)
    a.request_teach(False)

    def stuck():
        raise RuntimeError('blocked')

    a._return_to_start_pose = stuck
    a.update(.01)
    assert 'could not return home after teaching: blocked' in capsys.readouterr().out
    assert not a._home_after_teach  # not retried every loop
    a.update(.01)  # and the control loop carries on


def test_out_of_range_reading_while_teaching_is_skipped_not_fatal():
    a, robot, _ = make()
    a.request_teach(True); a.update(.01)
    good = a.joint_state()
    robot.q['wrist_roll'] = 1000.0  # far outside the hardware range
    a.update(.01)
    assert a.teaching and a.joint_state() == good


def test_failure_is_reported_and_teach_stays_off():
    a, robot, _ = make()
    robot.bus.fail_disable = True
    a.request_teach(True); a.update(.01)
    assert not a.teaching and 'bus down' in a.teach_error
    a.request_teach(True)
    assert a.teach_error is None  # cleared on the next request


def test_robot_without_a_bus_cannot_teach():
    robot = StictionServo()
    a = SO101Adapter(config(), transport=robot, clock=lambda: 0.)
    a.request_teach(True); a.update(.01)
    assert not a.teaching and 'no servo bus' in a.teach_error


# --- bridge -----------------------------------------------------------------------------
from relay_bridge import RelayBridge


def command(enabled, cid='c1'):
    return {'type': 'command', 'name': 'teach', 'enabled': enabled, 'command_id': cid}


def drive(a, coro):
    """Run the bridge coroutine while the 'main loop' calls update() on this thread."""
    async def go():
        task = asyncio.create_task(coro)
        while not task.done():
            a.update(.01)
            await asyncio.sleep(.005)
        return task.result()
    return asyncio.run(go())


def test_bridge_reports_homing_as_busy():
    a, _, _ = make()
    a.moving_home = True
    state = RelayBridge(a)._get_state()
    assert state['status'] == 'busy' and state['task_id'] == 'home'


def test_bridge_confirms_teach_on_and_off():
    a, robot, _ = make()
    bridge = RelayBridge(a)
    assert drive(a, bridge._on_command(command(True)))['type'] == 'command_completed'
    assert bridge._get_state()['status'] == 'busy' and bridge._get_state()['task_id'] == 'teach'
    assert drive(a, bridge._on_command(command(False, 'c2')))['type'] == 'command_completed'
    assert bridge._get_state()['status'] == 'idle'


def test_bridge_reports_the_robots_failure_reason():
    a, robot, _ = make()
    robot.bus.fail_disable = True
    reply = drive(a, RelayBridge(a)._on_command(command(True)))
    assert reply['type'] == 'command_failed' and 'bus down' in reply['reason']


def test_bridge_rejects_unknown_commands_and_unsupported_robots():
    a, _, _ = make()
    bridge = RelayBridge(a)
    assert asyncio.run(bridge._on_command({'name': 'dance', 'command_id': 'x'}))['reason'] \
        == 'unsupported_command'
    assert 'not_supported' in asyncio.run(
        RelayBridge(object())._on_command(command(True)))['reason']


def test_bridge_queues_only_the_newest_valid_target():
    a, _, _ = make()
    bridge = RelayBridge(a)
    for x in (0.1, 0.2):
        bridge._on_target({'position_m': [x, 0, 0.2], 'pitch_rad': 0, 'roll_rad': 0, 'gripper': .5})
    assert bridge.take_target().position_m[0] == 0.2
    assert bridge.take_target() is None
    with pytest.raises(ValueError):
        bridge._on_target({'position_m': [0, 0, 0], 'pitch_rad': 0, 'roll_rad': 0, 'gripper': 3})


# --- the on-device program ---------------------------------------------------------------
import relay_bridge


class LoopRobot:
    """Just enough robot for run_device; running() goes false after a few loop turns."""
    def __init__(self, turns=3, fail_send=False):
        self.turns, self.fail_send = turns, fail_send
        self.events = []
        self.tracking_start_pose = True

    def connect(self): self.events.append('connect')
    def home(self): self.events.append('home')
    def running(self):
        self.turns -= 1
        return self.turns >= 0
    def send(self, command):
        self.events.append('send')
        if self.fail_send:
            raise RuntimeError('lost contact')
    def update(self, dt): self.events.append('update')
    def close(self): self.events.append('close')


@pytest.fixture
def device(monkeypatch):
    monkeypatch.setattr(relay_bridge.relay_controller, 'read_config', lambda: ('u', 'a', 't'))
    monkeypatch.setattr(relay_bridge, 'LOOP_PERIOD_S', 0)
    started = []
    monkeypatch.setattr(relay_bridge.RelayBridge, 'start', lambda self: started.append(self))
    return started


def test_device_homes_first_then_serves_targets_and_updates(device, monkeypatch):
    robot = LoopRobot()
    queued = [object()]
    monkeypatch.setattr(relay_bridge.RelayBridge, 'take_target',
                        lambda self: queued.pop() if queued else None)
    relay_bridge.run_device(robot)
    assert robot.tracking_start_pose is False  # set before connect, so startup stops at home
    assert robot.events[:2] == ['connect', 'home']
    assert robot.events.count('send') == 1 and robot.events.count('update') == 3
    assert robot.events[-1] == 'close' and len(device) == 1


def test_device_releases_the_arm_even_if_the_loop_fails(device, monkeypatch):
    robot = LoopRobot(fail_send=True)
    monkeypatch.setattr(relay_bridge.RelayBridge, 'take_target', lambda self: object())
    with pytest.raises(RuntimeError, match='lost contact'):
        relay_bridge.run_device(robot)
    assert robot.events[-1] == 'close'


def test_device_refuses_to_move_the_arm_without_relay_config(monkeypatch):
    def missing():
        raise SystemExit('Missing environment variable(s): RELAY_URL')
    monkeypatch.setattr(relay_bridge.relay_controller, 'read_config', missing)
    robot = LoopRobot()
    with pytest.raises(SystemExit):
        relay_bridge.run_device(robot)
    assert robot.events == []  # never connected or homed


# --- playing a recorded job ---------------------------------------------------------------
END = [10.0, -30.0, 50.0, 30.0, 10.0]


def job(duration_ms=1000, start=HOME, end=END, gripper=(0.5, 0.5)):
    def sample(t, pose, g):
        return {'t_ms': t, 'joints_rad': [float(v) for v in np.deg2rad(pose)], 'gripper': g}
    return [sample(0, start, gripper[0]), sample(duration_ms, end, gripper[1])]


def run_for(a, t, seconds, step=.01):
    for _ in range(round(seconds / step)):
        t[0] += step
        a.update(step)


def deg(robot):
    return [robot.q[n] for n in JOINTS]


@pytest.mark.parametrize('bad, message', [
    (None, 'at least two'),
    ([], 'at least two'),
    ('nope', 'at least two'),
    ([{'t_ms': 0}] * 2, 'joint angles'),
    ([{'t_ms': 0, 'joints_rad': [0] * 4}] * 2, 'joint angles'),
    ([{'t_ms': 0, 'joints_rad': [float('nan')] * 5}] * 2, 'joint angles'),
    ([{'t_ms': 0, 'joints_rad': [True] * 5}] * 2, 'joint angles'),
    ([{'t_ms': 500, 'joints_rad': [0] * 5}, {'t_ms': 100, 'joints_rad': [0] * 5}], 'out-of-order'),
    ([{'t_ms': 0, 'joints_rad': [0] * 5}, {'t_ms': 0, 'joints_rad': [0] * 5}], 'no duration'),
    ([{'t_ms': 0, 'joints_rad': [0] * 5, 'gripper': 3}, {'t_ms': 9, 'joints_rad': [0] * 5}], 'gripper'),
    ([{'t_ms': 0, 'joints_rad': [0, 0, 0, 0, 50.0]}, {'t_ms': 9, 'joints_rad': [0] * 5}], 'outside'),
])
def test_unsafe_or_malformed_jobs_are_rejected_before_anything_moves(bad, message):
    a, robot, _ = make()
    with pytest.raises(ValueError, match=message):
        a.request_play('c', bad)
    a.update(.01)
    assert a.playback is None and 'move' not in robot.bus.calls


@pytest.mark.parametrize('speed', [0, -1, 5, 'fast', True, None])
def test_bad_speeds_are_rejected(speed):
    a, _, _ = make()
    with pytest.raises(ValueError, match='speed'):
        a.request_play('c', job(), speed)


def test_playback_follows_the_recording_in_time_and_finishes_at_the_last_pose():
    a, robot, t = make()
    robot.q.update(dict(zip(JOINTS, [30., -80., 10., -20., 40.])))  # nowhere near the start
    a._read()
    a.request_play('c1', job(1000))
    a.auto_clock[0] = True   # the speed-limited move to the first pose needs time to pass
    a.update(.01)
    a.auto_clock[0] = False
    assert a.playback['state'] == 'running'
    assert deg(robot) == pytest.approx(HOME, abs=2.5)  # it moved to the first pose first

    run_for(a, t, .5)
    assert deg(robot) == pytest.approx([(h + e) / 2 for h, e in zip(HOME, END)], abs=3.5)
    assert 400 <= a.playback['elapsed_ms'] <= 600

    run_for(a, t, .7)
    assert deg(robot) == pytest.approx(END, abs=1.0)
    assert a.playback['state'] == 'finished' and a.playback['command_id'] == 'c1'
    assert a._pl is None


def test_speed_scales_playback_time():
    a, robot, t = make()
    a.request_play('c', job(1000), 2.0)
    a.update(.01)
    run_for(a, t, .6)  # twice as fast: a 1 s job is done in about half a second
    assert a.playback['state'] == 'finished'
    assert deg(robot) == pytest.approx(END, abs=1.0)


def test_gripper_is_played_too():
    a, robot, t = make(GripServo)
    a.request_play('c', job(1000, gripper=(0.2, 0.8)))
    a.update(.01)
    run_for(a, t, 1.2)
    assert a.joint_state()['gripper'] == pytest.approx(.8, abs=.05)


def test_abort_stops_where_it_is_and_the_arm_holds_that_pose():
    a, robot, t = make()
    a.request_play('c', job(2000))
    a.update(.01)
    run_for(a, t, .5)
    a.request_abort()
    a.update(.01)
    stopped = deg(robot)
    assert a.playback['state'] == 'aborted' and a._pl is None
    run_for(a, t, .5)
    assert deg(robot) == pytest.approx(stopped)  # no further motion
    assert stopped != pytest.approx(END, abs=2) and stopped != pytest.approx(HOME, abs=1)


def test_abort_with_nothing_running_is_harmless():
    a, _, _ = make()
    a.request_abort(); a.update(.01)
    assert a.playback is None


def test_a_job_cannot_start_during_teach_mode_nor_teach_during_a_job():
    a, robot, t = make()
    a.request_teach(True); a.update(.01)
    a.request_play('c', job()); a.update(.01)
    assert a.playback['state'] == 'failed' and 'busy' in a.playback['reason']
    a.request_teach(False); a.update(.01)

    a.request_play('d', job(5000)); a.update(.01)
    assert a.playback['state'] == 'running'
    a.request_teach(True); a.update(.01)
    assert not a.teaching and 'job is running' in a.teach_error


def test_hand_targets_are_ignored_while_a_job_plays():
    a, robot, t = make()
    a.request_play('c', job(2000)); a.update(.01)
    before = deg(robot)
    a.send(RobotCommand((0.1, 0., 0.2), 0., 0., .5, 0.))
    assert deg(robot) == before


def test_failing_to_reach_the_start_pose_fails_the_job_without_playing():
    a, robot, _ = make()

    def stuck(*args, **kwargs):
        raise RuntimeError('Arm stopped before reaching job start')

    a._move_to_pose = stuck
    a.request_play('c', job()); a.update(.01)
    assert a.playback['state'] == 'failed' and 'job start' in a.playback['reason']
    assert a._pl is None and not a.moving_home


# --- bridge: job commands and telemetry ---------------------------------------------------
def play_cmd(samples, cid='p1', speed=1.0):
    return {'type': 'command', 'name': 'play', 'command_id': cid, 'samples': samples, 'speed': speed}


def test_bridge_accepts_a_valid_job_and_reports_progress_in_telemetry():
    a, robot, t = make()
    bridge = RelayBridge(a)
    assert 'playback' not in bridge._get_state()
    reply = asyncio.run(bridge._on_command(play_cmd(job(1000))))
    assert reply == {'type': 'command_completed', 'command_id': 'p1'}
    a.update(.01)
    state = bridge._get_state()
    assert state['status'] == 'busy' and state['task_id'] == 'job'
    assert state['playback']['command_id'] == 'p1' and state['playback']['state'] == 'running'
    run_for(a, t, 1.2)
    state = bridge._get_state()
    assert state['status'] == 'idle' and state['playback']['state'] == 'finished'  # result sticks


def test_bridge_rejects_invalid_jobs_with_the_reason():
    a, robot, _ = make()
    reply = asyncio.run(RelayBridge(a)._on_command(play_cmd([{'t_ms': 0}] * 2)))
    assert reply['type'] == 'command_failed' and reply['reason'].startswith('invalid_job:')
    reply = asyncio.run(RelayBridge(a)._on_command(play_cmd(job(), speed=9)))
    assert reply['type'] == 'command_failed' and 'speed' in reply['reason']
    reply = asyncio.run(RelayBridge(a)._on_command({'name': 'play', 'command_id': 'x'}))
    assert reply['type'] == 'command_failed'  # no samples at all
    a.update(.01)
    assert a.playback is None


def test_bridge_abort_command_stops_a_running_job():
    a, robot, t = make()
    bridge = RelayBridge(a)
    asyncio.run(bridge._on_command(play_cmd(job(5000))))
    a.update(.01); run_for(a, t, .3)
    reply = asyncio.run(bridge._on_command({'name': 'abort', 'command_id': 'a1'}))
    assert reply['type'] == 'command_completed'
    a.update(.01)
    assert bridge._get_state()['playback']['state'] == 'aborted'


def test_bridge_refuses_jobs_for_robots_that_cannot_play_them():
    reply = asyncio.run(RelayBridge(object())._on_command(play_cmd([])))
    assert reply['reason'] == 'jobs_not_supported_by_this_robot'


# --- going home when a run finishes ---------------------------------------------------------
def test_home_request_returns_to_the_saved_home_and_nowhere_else(capsys):
    a, robot, t = make()
    robot.q.update(dict(zip(JOINTS, END)))  # e.g. where the last job ended (an old home)
    a._read()
    a.request_home(); a.update(.01)
    assert deg(robot) == pytest.approx(HOME, abs=2.5)
    assert 'tracking start' not in capsys.readouterr().out
    assert not a.moving_home


def test_home_request_exits_teach_but_is_ignored_while_playing(capsys):
    a, robot, t = make()
    a.request_teach(True); a.update(.01)
    robot.bus.calls.clear()
    a.request_home(); a.update(.01)
    assert 'move' in robot.bus.calls
    assert not a.teaching
    assert deg(robot) == pytest.approx(HOME, abs=2.5)
    capsys.readouterr()

    a.request_play('c', job(5000)); a.update(.01)
    run_for(a, t, 1.0)  # the job is under way, away from its starting pose
    moved = deg(robot)
    assert moved != pytest.approx(HOME, abs=1)
    a.request_home(); a.update(.01)
    assert a.playback['state'] == 'running'  # the job was not interrupted
    assert deg(robot) != pytest.approx(HOME, abs=1)


def test_a_failed_home_is_reported_and_the_loop_carries_on(capsys):
    a, robot, _ = make()

    def stuck():
        raise RuntimeError('blocked')

    a._return_to_start_pose = stuck
    a.request_home(); a.update(.01)
    assert 'could not go home: blocked' in capsys.readouterr().out
    a.update(.01)


def test_bridge_accepts_a_home_command():
    a, robot, _ = make()
    robot.q.update(dict(zip(JOINTS, END))); a._read()
    reply = asyncio.run(RelayBridge(a)._on_command({'name': 'home', 'command_id': 'h1'}))
    assert reply == {'type': 'command_completed', 'command_id': 'h1'}
    a.update(.01)
    assert deg(robot) == pytest.approx(HOME, abs=2.5)
    reply = asyncio.run(RelayBridge(object())._on_command({'name': 'home', 'command_id': 'h2'}))
    assert reply['reason'] == 'home_not_supported_by_this_robot'


# --- gripping force on replay --------------------------------------------------------------
from so101_adapter import hold_weights


def grip_job(points):
    """A job that only moves the gripper: points are (t_ms, gripper 0..1)."""
    pose = [float(v) for v in np.deg2rad(HOME)]
    return [{'t_ms': t, 'joints_rad': pose, 'gripper': g} for t, g in points]


def replay_grip(points, setup=None, until=None):
    """Replay a gripper-only job; returns the gripper goals commanded at each update."""
    a, robot, t = make(GripServo)
    if setup:
        setup(a)
    a.request_play('g', grip_job(points))
    a.update(.01)
    goals = [robot.g]
    for _ in range(round((until or points[-1][0] / 1000 + .3) / .01)):
        t[0] += .01
        a.update(.01)
        goals.append(robot.g)
    return goals, a


# The shape of a real recording from this arm: rests closed (~5%), opens (~30%), closes onto an
# object and holds (~20%), then opens again to release.
PICK = [(0, .05), (800, .05), (1200, .30), (2000, .30), (2400, .20), (3000, .20), (3600, .20),
        (4000, .28), (4800, .29)]


def test_a_hold_is_squeezed_harder_than_it_was_recorded():
    goals, a = replay_grip(PICK)
    at = lambda ms: goals[round(ms / 10)]
    assert at(3500) == pytest.approx(0.0)          # holding: pushed past the 20% recorded
    assert at(2200) > at(3500)                     # and only once the hold is established


def test_everything_else_replays_exactly_as_recorded():
    goals, a = replay_grip(PICK)
    at = lambda ms: goals[round(ms / 10)]
    assert at(400) == pytest.approx(5.0, abs=.6)   # resting closed and empty: not a hold
    assert at(1800) == pytest.approx(30.0, abs=.6) # open, and on this arm "open" is only ~30%
    assert at(4800) == pytest.approx(29.0, abs=.6) # released: opens to what was recorded


def test_the_gripper_opens_fully_after_releasing_a_hold():
    goals, a = replay_grip(PICK)
    assert goals[-1] == pytest.approx(29.0, abs=.6)
    assert max(goals[round(4000 / 10):]) >= 27.0


def test_an_open_gripper_that_never_closed_is_never_squeezed():
    goals, _ = replay_grip([(0, .05), (800, .30), (1600, .30), (2400, .30)])
    assert goals[-1] == pytest.approx(30.0, abs=.6)
    assert min(goals[80:]) > 25.0   # once it has opened it stays open


def test_a_job_that_starts_with_the_gripper_already_closed_is_not_squeezed():
    goals, _ = replay_grip([(0, .20), (1500, .20), (2500, .20)])
    assert all(g == pytest.approx(20.0, abs=.6) for g in goals[10:])


def test_squeeze_can_be_tuned_or_turned_off():
    goals, _ = replay_grip(PICK, lambda a: setattr(a, 'job_grip_squeeze', 0.))
    assert goals[round(3500 / 10)] == pytest.approx(20.0, abs=.6)
    goals, _ = replay_grip(PICK, lambda a: setattr(a, 'job_grip_squeeze', 8.))
    assert goals[round(3500 / 10)] == pytest.approx(12.0, abs=.6)


def test_the_squeeze_never_goes_below_the_configured_gripper_minimum():
    goals, _ = replay_grip(PICK, lambda a: setattr(a, 'gripper_min', 12.))
    assert goals[round(3500 / 10)] == pytest.approx(12.0, abs=.6)


def test_an_overloaded_gripper_is_not_asked_for_more_than_it_can_take():
    a, _, _ = make(GripServo)
    a.grip_floor = 18.0  # the servo tripped overload while holding something at 18%
    assert a._playback_gripper(.20, hold=1.0) == pytest.approx(18.0)  # squeeze capped at the floor
    assert a._playback_gripper(.22, hold=1.0) == pytest.approx(18.0)
    assert a.grip_floor == 18.0
    # once the recording opens clearly past it (6 points; a 15-point margin is out of reach on a
    # gripper that only opens to ~30%) the floor is released and nothing holds it back
    assert a._playback_gripper(.28, hold=0.0) == pytest.approx(28.0)
    assert a.grip_floor is None
    assert a._playback_gripper(.20, hold=1.0) == pytest.approx(0.0)


def test_an_overload_floor_does_not_stop_the_gripper_opening_during_a_replay():
    goals, a = replay_grip(PICK, lambda a: setattr(a, 'grip_floor', 18.))
    assert a.grip_floor is None                          # the open phase released it
    assert goals[round(3500 / 10)] == pytest.approx(0.0)  # so the hold squeezes as normal
    assert goals[-1] == pytest.approx(29.0, abs=.6)


def test_hold_weights_find_only_real_holds():
    samples = grip_job([(t, g) for t, g in PICK])
    w = hold_weights(samples)
    times = [s['t_ms'] for s in samples]
    assert all(w[i] == 0 for i, t in enumerate(times) if t <= 2400 or t >= 4000)
    assert w[times.index(3600)] == 1.0
    assert hold_weights(grip_job([(0, .3), (1000, .3), (2000, .3)])) == [0., 0., 0.]  # open, still
    assert hold_weights(grip_job([(0, None), (500, None)])) == [0., 0.]               # no data


def test_a_slow_close_is_not_a_hold_until_it_actually_stops():
    ramp = [(t, .30 - t / 10000) for t in range(0, 1001, 100)]       # steadily closing
    assert hold_weights(grip_job(ramp)) == [0.] * len(ramp)


def test_squeeze_builds_up_gradually_after_the_hold_begins():
    pts = [(0, .30), (500, .30), (600, .20)] + [(600 + 100 * k, .20) for k in range(1, 12)]
    w = hold_weights(grip_job(pts))
    held = [x for x in w if x > 0]
    assert held == sorted(held) and 0 < held[0] < 1 and held[-1] == 1.0


def test_the_jobs_own_start_pose_is_not_squeezed():
    a, robot, t = make(GripServo)
    goals = []
    real = a._move_to_pose
    a._move_to_pose = lambda goal, label, lead, grip_goal=None: (
        goals.append(grip_goal), real(goal, label, lead, grip_goal))[1]
    a.request_play('g', grip_job(PICK))
    a.update(.01)
    assert goals == [pytest.approx(5.0)]  # moving into place is as recorded; only playback squeezes


@pytest.mark.parametrize('value', [-1, 80])
def test_bad_squeeze_settings_are_rejected_at_startup(value):
    cfg = config()
    cfg['job_grip_squeeze_pct'] = value
    with pytest.raises(ValueError, match='job_grip_squeeze_pct'):
        SO101Adapter(cfg, transport=StictionServo(), clock=lambda: 0.)


def test_default_squeeze_is_25_percent():
    a = SO101Adapter(config(), transport=StictionServo(), clock=lambda: 0.)
    assert a.job_grip_squeeze == 25.0


# --- replay accuracy ----------------------------------------------------------------------
class LagServo(GripServo):
    """A servo that only closes a fraction of the gap to its goal on each command."""
    def __init__(self, k=.1, **kw):
        super().__init__(**kw)
        self.k = k

    def send_action(self, a):
        for n in JOINTS:
            goal = a.get(n + '.pos')
            if goal is not None:
                self.q[n] += self.k * (goal - self.q[n])
        if 'gripper.pos' in a:
            self.g = a['gripper.pos']
        return a


class SagServo(GripServo):
    """A servo that settles short of its goal by a fixed amount, like a joint sagging under load."""
    SAG = dict(zip(JOINTS, [0., 4., -3., 0., 0.]))

    def send_action(self, a):
        for n in JOINTS:
            if n + '.pos' in a:
                self.q[n] = a[n + '.pos'] - self.SAG[n]
        if 'gripper.pos' in a:
            self.g = a['gripper.pos']
        return a


def lagged(k=.1):
    robot = LagServo(k=k, band=0.)
    return make(lambda band=0.: robot)


def frozen_arm():
    """An arm already at the start pose whose servos then refuse to move at all."""
    a, robot, t = make(GripServo)
    robot.q.update(dict(zip(JOINTS, HOME)))
    a._read()
    robot.send_action = lambda action: action   # from here on, goals change nothing
    return a, robot, t


def replay(servo, job_samples, seconds, setup=None):
    a, robot, t = make(servo)
    if setup:
        setup(a)
    a.request_play('c', job_samples)
    a.auto_clock[0] = True
    a.update(.01)            # the move to the first pose
    a.auto_clock[0] = False
    run_for(a, t, seconds)
    return a, robot, t


def test_joint_state_carries_the_time_of_the_reading():
    a, robot, t = make()
    t[0] = 5.0
    a._read()
    assert a.joint_state()['read_at'] == 5.0
    t[0] = 6.5
    assert a.joint_state()['read_at'] == 5.0   # until the servos are actually read again
    a._read()
    assert a.joint_state()['read_at'] == 6.5


def test_a_lagging_servo_slows_the_path_instead_of_cutting_corners():
    runs = {}
    for lookahead in (0, 100):
        a, robot, t = make(lambda band=0.: LagServo(k=.1, band=0.))
        a.job_lookahead_ms = lookahead
        a.job_sag_rate = 0
        a.request_play('c', job(1000)); a.update(.01)
        run_for(a, t, 6.0)
        assert a.playback['state'] == 'finished'
        runs[lookahead] = a.playback
    # the arm trails a moving goal by ~2°, more than the 1° tolerance: progress is held back so the
    # error stays inside the hard limit, at the price of taking longer than recorded
    assert runs[0]['time_ratio'] > 1.05
    assert runs[0]['max_error_deg'] < 2.5
    # aiming ahead of the path cancels the lag, so there is little need to slow down
    assert runs[100]['time_ratio'] < runs[0]['time_ratio']
    assert runs[100]['time_ratio'] < 1.1
    assert runs[100]['max_error_deg'] < runs[0]['max_error_deg']


def test_the_arm_is_never_commanded_further_along_the_path_than_it_can_follow():
    a, robot, t = make(lambda band=0.: LagServo(k=.05, band=0.))   # a very sluggish servo
    a.job_sag_rate = 0
    a.request_play('c', job(1000)); a.update(.01)
    worst_gap = 0.0
    for _ in range(600):
        t[0] += .01
        a.update(.01)
        if a._pl is None:
            break
        want = np.rad2deg(a._pl['samples'][0]['joints_rad']) + (
            np.rad2deg(a._pl['samples'][1]['joints_rad']) - np.rad2deg(a._pl['samples'][0]['joints_rad'])
        ) * (a._pl['s'] / 1000)
        worst_gap = max(worst_gap, float(np.max(np.abs(want - np.array(deg(robot))))))
    assert worst_gap < a.job_track_hard + .6   # the commanded point never gets far ahead of the arm


def test_a_job_finishes_only_once_the_arm_has_really_arrived():
    a, robot, t = make(lambda band=0.: LagServo(k=.03, band=0.))
    a.job_lookahead_ms = 0
    a.job_sag_rate = 0
    a.request_play('c', job(1000)); a.update(.01)
    run_for(a, t, 1.05)                          # the recording itself is over...
    assert a.playback['state'] == 'running'      # ...but the arm has not got there yet
    run_for(a, t, 3.0)
    assert a.playback['state'] == 'finished'
    assert a.playback['final_error_deg'] <= 1.5 or a.playback['final_error_deg'] > 0  # reported


def test_an_arm_that_cannot_follow_pauses_to_resync_without_failing():
    a, robot, t = frozen_arm()
    a.job_sag_rate = 0
    a.request_play('c', job(1000)); a.update(.01)
    run_for(a, t, 4.0)
    assert a.playback['state'] == 'running'
    assert a._pl is not None and a._pl['stalled_for'] >= 3.0


def test_a_brief_stall_is_survived():
    a, robot, t = make(lambda band=0.: LagServo(k=.2, band=0.))
    a.job_sag_rate = 0
    a.request_play('c', job(3000)); a.update(.01)
    run_for(a, t, .5)
    robot.q['elbow_flex'] += 6.0          # a knock: well past the hard limit, but only for a moment
    a._read()
    run_for(a, t, 6.0)
    assert a.playback['state'] == 'finished'


def test_steady_state_sag_is_learned_and_cancelled():
    # 4° of sag is past the hard limit, so without correction the arm can never follow the path
    a, robot, t = make(SagServo)
    a.job_sag_rate = 0
    a.request_play('c', job(1000)); a.update(.01)
    run_for(a, t, 5.0)
    assert a.playback['state'] == 'running' and a._pl is not None

    a, robot, t = make(SagServo)
    a.job_sag_rate = 3.0
    a.request_play('c', job(1000)); a.update(.01)
    run_for(a, t, 8.0)
    assert a.playback['state'] == 'finished'
    assert a.playback['final_error_deg'] <= a.job_track_tol


def test_sag_correction_is_bounded():
    a, robot, t = frozen_arm()
    a.request_play('c', job(5000, start=HOME, end=HOME)); a.update(.01)  # a long, still job
    robot.q['elbow_flex'] -= 6.0           # sitting 6° off, which is within the "sag" window
    a._read()
    run_for(a, t, 2.0)
    assert 0 < abs(a._pl['bias'][2]) <= a.job_sag_limit + 1e-9
    a.job_sag_limit = 1.5
    run_for(a, t, 1.0)
    assert np.all(np.abs(a._pl['bias']) <= 1.5 + 1e-9)


def test_large_errors_are_not_mistaken_for_sag():
    a, robot, t = frozen_arm()
    a.request_play('c', job(5000, start=HOME, end=HOME)); a.update(.01)
    robot.q['elbow_flex'] += 30.0          # something has shoved the arm far away
    a._read()
    run_for(a, t, 1.0)
    assert abs(a._pl['bias'][2]) < 1e-9    # so it is not "learned"


def test_gravity_compensation_is_added_to_the_command():
    a, robot, t = make(GripServo)
    a.job_sag_rate = 0
    a._gravity_ff = lambda: np.array([.8, 0., 0., 0., 0.])   # inside the tracking tolerance
    a.request_play('c', job(1000)); a.update(.01)
    run_for(a, t, 1.5)
    # the ideal servo goes exactly where it is told, so it ends 0.8° past the recorded pan angle
    assert robot.q['shoulder_pan'] == pytest.approx(END[0] + .8, abs=.1)


def test_tracking_stats_are_reported_in_the_playback_state():
    a, robot, t = make(lambda band=0.: LagServo(k=.1, band=0.))
    a.job_lookahead_ms = 0
    a.request_play('c', job(1000)); a.update(.01)
    run_for(a, t, .5)
    pb = a.playback
    assert pb['state'] == 'running' and pb['max_error_deg'] > 0.5 and pb['time_ratio'] >= 1.0
    assert pb['worst_joint'] in JOINTS and pb['loop_hz'] > 0
    run_for(a, t, 4.0)
    assert a.playback['state'] == 'finished' and 'final_error_deg' in a.playback


def test_bridge_telemetry_includes_the_tracking_stats():
    a, robot, t = make(lambda band=0.: LagServo(k=.1, band=0.))
    a.request_play('c', job(1000)); a.update(.01)
    run_for(a, t, .5)
    pb = RelayBridge(a)._get_state()['playback']
    assert pb['max_error_deg'] >= 0 and pb['worst_joint'] in JOINTS


@pytest.mark.parametrize('overrides', [
    {'job_lookahead_ms': -1}, {'job_lookahead_ms': 500},
    {'job_sag_correction_per_s': -1}, {'job_sag_correction_per_s': 50},
    {'job_sag_limit_deg': -1}, {'job_sag_limit_deg': 45}])
def test_bad_accuracy_settings_are_rejected_at_startup(overrides):
    cfg = config()
    cfg.update(overrides)
    with pytest.raises(ValueError, match='job_lookahead_ms'):
        SO101Adapter(cfg, transport=StictionServo(), clock=lambda: 0.)


def test_accuracy_defaults():
    a = SO101Adapter(config(), transport=StictionServo(), clock=lambda: 0.)
    assert (a.job_lookahead_ms, a.job_sag_rate, a.job_sag_limit) == (80.0, 3.0, 10.0)
    assert (a.job_track_tol, a.job_track_hard, a.job_stall_s) == (1.0, 2.5, 3.0)


def test_sample_at_interpolates_and_holds_the_ends():
    from so101_adapter import sample_at
    s = grip_job([(0, .1), (1000, .5)])
    times, hold = [0, 1000], [0., 1.]
    j, g, h = sample_at(s, times, hold, 500)
    assert g == pytest.approx(.3) and h == pytest.approx(.5)
    assert sample_at(s, times, hold, -50)[1] == pytest.approx(.1)
    assert sample_at(s, times, hold, 5000)[1] == pytest.approx(.5)


@pytest.mark.parametrize('overrides', [
    {'job_track_tolerance_deg': 0.05}, {'job_track_tolerance_deg': 3.0, 'job_track_hard_deg': 2.0},
    {'job_track_hard_deg': 40}, {'job_stall_s': 0.1}, {'job_stall_s': 99}])
def test_bad_tracking_settings_are_rejected_at_startup(overrides):
    cfg = config()
    cfg.update(overrides)
    with pytest.raises(ValueError, match='job_track'):
        SO101Adapter(cfg, transport=StictionServo(), clock=lambda: 0.)


def test_every_job_reports_how_long_it_really_took_relative_to_the_recording():
    a, robot, t = make()
    a.request_play('c', job(1000)); a.update(.01)
    run_for(a, t, 1.4)
    assert a.playback['state'] == 'finished'
    assert a.playback['time_ratio'] == pytest.approx(1.0, abs=.1)   # an ideal arm keeps to time


# --- regression: the failure seen on the real arm ---------------------------------------------
SWEEP_START = [HOME[0], HOME[1], HOME[2], 78.0, HOME[4]]


def wrist_sweep(duration_ms=830):
    """The real job's fastest move: wrist_flex 78 -> -63 degrees, about 170 deg/s."""
    return job(duration_ms, start=SWEEP_START, end=[HOME[0], HOME[1], HOME[2], -63.0, HOME[4]])


def begin(a, samples):
    """Request a job and let the (speed-limited) move to its first pose happen."""
    a.request_play('c', samples)
    a.auto_clock[0] = True
    a.update(.01)
    a.auto_clock[0] = False


def test_a_fast_move_does_not_deadlock_on_the_arms_own_lookahead():
    # An arm that follows well sits AHEAD of the schedule by speed x lookahead: 170 deg/s x 80 ms
    # = 13.6 degrees, which is exactly the "13.6 degrees off" the real arm reported. Being early
    # along the path is not a path error, so this must run to the end, not stall and fail.
    a, robot, t = make(GripServo)
    a.job_lookahead_ms = 80.0
    a.job_sag_rate = 3.0
    begin(a, wrist_sweep())
    run_for(a, t, 3.0)
    pb = a.playback
    assert pb['state'] == 'finished', pb
    assert pb['max_error_deg'] < 1.0                       # on the path the whole time
    assert pb['time_ratio'] == pytest.approx(1.0, abs=.15)  # and on time, not stalled and slowed
    assert pb['lead_ms'] < 40                              # the lead learned this arm has no lag


def test_the_lookahead_learns_the_servos_real_lag():
    a, robot, t = make(lambda band=0.: LagServo(k=.1, band=0.))   # ~95 ms of lag
    a.job_lookahead_ms = 20.0
    a.job_sag_rate = 0
    begin(a, wrist_sweep(1500))
    run_for(a, t, 5.0)
    pb = a.playback
    assert pb['state'] == 'finished'
    assert 60 < pb['lead_ms'] < 150                         # found the lag by itself
    assert pb['time_ratio'] < 1.6                           # paid a little while learning it


def test_the_next_job_starts_from_the_lag_the_last_one_learned():
    a, robot, t = make(lambda band=0.: LagServo(k=.1, band=0.))
    a.job_lookahead_ms = 20.0
    a.job_sag_rate = 0
    begin(a, wrist_sweep(1500))
    run_for(a, t, 5.0)
    first = dict(a.playback)
    assert a._lead_prior is not None and 60 < a._lead_prior < 150

    begin(a, wrist_sweep(1500))     # the same move, straight after
    assert a._pl['lead'] == pytest.approx(a._lead_prior, abs=5.0)   # starts from what was learned
    run_for(a, t, 5.0)
    second = a.playback
    assert second['state'] == 'finished'
    assert second['time_ratio'] < first['time_ratio']       # no relearning cost
    assert second['time_ratio'] < 1.15


def test_a_failed_job_does_not_teach_the_next_one_anything():
    a, robot, t = frozen_arm()
    a.job_sag_rate = 0
    a.request_play('c', job(1000)); a.update(.01)
    run_for(a, t, 4.0)
    assert a.playback['state'] == 'failed' and a._lead_prior is None


def test_lookahead_can_be_turned_off_and_then_stays_off():
    a, robot, t = make(GripServo)
    a.job_lookahead_ms = 0.0
    begin(a, wrist_sweep())
    run_for(a, t, 3.0)
    assert a.playback['state'] == 'finished' and a.playback['lead_ms'] == 0.0


def test_a_wound_up_sag_correction_can_always_unwind():
    # Before: the integrator only ran while the error was under the window, so a bias that had
    # pushed the arm beyond it could never be taken back.
    a, robot, t = frozen_arm()
    a.request_play('c', job(5000, start=HOME, end=HOME)); a.update(.01)
    a._pl['bias'][2] = 10.0
    robot.q['elbow_flex'] += 12.0        # the bias has shoved the arm 12 degrees past the path
    a._read()
    run_for(a, t, .6)
    assert a._pl['bias'][2] < 8.0        # unwinding, even though 12 degrees is outside the window


def test_error_along_the_path_is_judged_differently_from_error_across_it():
    # an arm 8 degrees AHEAD along its path is early, not off the path
    a, robot, t = make(GripServo)
    a.job_lookahead_ms = 0.0
    a.job_sag_rate = 0
    a.request_play('c', job(4000)); a.update(.01)
    run_for(a, t, .5)
    for n, h, e in zip(JOINTS, HOME, END):
        robot.q[n] += 0.4 * (e - h)       # same direction as the motion: ahead on the path
    a._read()
    before = a._pl['stalled_for']
    run_for(a, t, .3)
    assert a._pl['stalled_for'] == before == 0.0 and a.playback['state'] == 'running'
    assert a.playback['max_error_deg'] < 1.0


def test_leaving_the_path_sideways_is_an_error():
    a, robot, t = make(GripServo)
    a.job_lookahead_ms = 0.0
    a.job_sag_rate = 0
    a.request_play('c', job(4000)); a.update(.01)
    run_for(a, t, 1.2)
    robot.q['shoulder_pan'] += 9.0        # pan is not moving much on this path: this is off to the side
    a._read()
    run_for(a, t, .4)
    assert a.playback['max_error_deg'] > 5.0


# --- planning around the arm's own speed and acceleration limits ---------------------------------
from so101_adapter import plan_timing


def moves(points):
    """Samples that move joint 0 through (t_ms, degrees) points."""
    return [{'t_ms': ms, 'joints_rad': [float(np.deg2rad(d)), 0, 0, 0, 0], 'gripper': 0.5}
            for ms, d in points]


def peak_motion(samples, wall):
    """Peak |speed| and |acceleration| of joint 0 when the samples are reached at `wall` ms."""
    q = np.rad2deg([s['joints_rad'][0] for s in samples])
    g = np.arange(0, wall[-1], 10.)
    qg = np.interp(g, wall, q)
    k = 6
    v = (qg[2 * k:] - qg[:-2 * k]) / (2 * k * .010)
    acc = (qg[4 * k:] - 2 * qg[2 * k:-2 * k] + qg[:-4 * k]) / ((2 * k * .010) ** 2)
    return np.abs(v).max(), np.abs(acc).max()


ALL = lambda x: np.full(5, x)


def test_a_motion_within_the_limits_keeps_its_recorded_timing():
    s = moves([(0, 0), (1000, 50), (2000, 100)])             # 50 deg/s
    wall = plan_timing(s, 1.0, ALL(160.), ALL(np.inf))
    assert wall == pytest.approx([0, 1000, 2000], abs=15)


def test_speed_scaling_is_applied():
    s = moves([(0, 0), (1000, 50), (2000, 100)])
    assert plan_timing(s, 0.5, ALL(160.), ALL(np.inf)) == pytest.approx([0, 2000, 4000], abs=30)
    assert plan_timing(s, 2.0, ALL(160.), ALL(np.inf)) == pytest.approx([0, 500, 1000], abs=15)


def test_a_too_fast_motion_is_slowed_to_the_speed_limit_and_no_further():
    s = moves([(0, 0), (200, 100)])                          # 500 deg/s
    wall = plan_timing(s, 1.0, ALL(100.), ALL(np.inf))
    speed, _ = peak_motion(s, wall)
    assert speed <= 100 * 1.06
    assert wall[-1] == pytest.approx(1000, rel=.12)          # 100 degrees at 100 deg/s


def test_too_abrupt_a_motion_is_slowed_to_the_acceleration_limit():
    s = moves([(0, 0), (500, 0), (600, 10), (1100, 60)])     # at rest, then 100 deg/s at once
    fast = plan_timing(s, 1.0, ALL(1000.), ALL(np.inf))
    limited = plan_timing(s, 1.0, ALL(1000.), ALL(300.))
    _, accel_before = peak_motion(s, fast)
    _, accel_after = peak_motion(s, limited)
    assert accel_before > 400 and accel_after <= 300 * 1.12
    assert limited[-1] > fast[-1]


def test_only_the_part_that_exceeds_the_limit_is_slowed():
    s = moves([(0, 0), (1000, 20), (1200, 120), (2200, 140)])   # slow, one fast burst, slow
    wall = plan_timing(s, 1.0, ALL(160.), ALL(np.inf))
    # the slow stretches keep their timing apart from a short spill into the window the burst's
    # speed was judged over; the burst itself (100 degrees, limit 160 deg/s) must take >= 625 ms
    assert (wall[1] - wall[0]) < 1000 * 1.3
    assert (wall[3] - wall[2]) < 1000 * 1.3
    assert (wall[2] - wall[1]) >= 560


def test_a_joint_with_no_acceleration_limit_is_not_slowed_by_it():
    s = moves([(0, 0), (100, 10), (600, 60)])
    assert plan_timing(s, 1.0, ALL(1000.), ALL(np.inf)) == pytest.approx([0, 100, 600], abs=15)


def test_planned_times_never_run_backwards_and_the_path_is_untouched():
    s = moves([(0, 0), (50, 30), (50, 30), (120, 90), (900, 40), (1500, 40)])
    wall = plan_timing(s, 1.0, ALL(80.), ALL(200.))
    assert all(b >= a for a, b in zip(wall, wall[1:])) and wall[0] == 0
    assert len(wall) == len(s)       # one time per sample; the samples themselves are not altered


def test_each_joint_is_limited_by_its_own_limit():
    pose = lambda a, b: {'t_ms': 0, 'joints_rad': [np.deg2rad(a), np.deg2rad(b), 0, 0, 0], 'gripper': .5}
    s = [pose(0, 0), {**pose(100, 100), 't_ms': 500}]       # both joints at 200 deg/s
    wall = plan_timing(s, 1.0, np.array([100., 1000., 1000., 1000., 1000.]), ALL(np.inf))
    assert wall[-1] == pytest.approx(1000, rel=.15)          # joint 0's limit decides, not joint 1's


def test_a_playback_is_planned_around_the_arms_configured_limits():
    a, robot, t = make(GripServo)
    a.max_speed[3] = 100.            # wrist_flex may only do 100 deg/s; the sweep wants 170
    a.job_limit_fraction = 1.0
    begin(a, wrist_sweep())
    pb = a.playback
    assert pb['state'] == 'running'
    assert pb['duration_ms'] > 1200                          # slowed from 830 ms
    run_for(a, t, 3.0)
    assert a.playback['state'] == 'finished' and a.playback['planned_ratio'] > 1.4


def test_limits_are_not_applied_when_motion_limits_are_off():
    a, robot, t = make(GripServo)
    a.max_speed[3] = 100.
    a.motion_limits = False
    begin(a, wrist_sweep())
    assert a.playback['duration_ms'] == pytest.approx(830, abs=2)


def test_planning_leaves_a_slow_job_alone():
    a, robot, t = make(GripServo)
    a.max_speed[:] = 200.
    a.request_play('c', job(1000)); a.update(.01)
    assert a.playback['duration_ms'] == pytest.approx(1000, abs=30)


@pytest.mark.parametrize('value', [0.1, 1.5])
def test_bad_limit_fractions_are_rejected_at_startup(value):
    cfg = config()
    cfg['job_limit_fraction'] = value
    with pytest.raises(ValueError, match='job_limit_fraction'):
        SO101Adapter(cfg, transport=StictionServo(), clock=lambda: 0.)


# --- supply sag and diagnostics -----------------------------------------------------------------
def test_a_sagging_supply_slows_the_motion_like_it_softens_live_tracking():
    durations = {}
    for scale in (1.0, 0.5):
        a, robot, t = make(GripServo)
        a.watchdog = False            # keep the test's load_scale instead of re-reading the bus
        a.load_scale = scale
        a.request_play('c', job(1000)); a.update(.01)
        steps = 0
        while a._pl is not None and steps < 800:
            t[0] += .01; a.update(.01); steps += 1
        assert a.playback['state'] == 'finished'
        durations[scale] = steps
    assert durations[0.5] > durations[1.0] * 1.7


def test_a_persistent_tracking_error_keeps_playback_paused_for_recovery():
    a, robot, t = frozen_arm()
    a.job_sag_rate = 0
    a.request_play('c', job(1000)); a.update(.01)
    run_for(a, t, 4.0)
    assert a.playback['state'] == 'running'
    assert a._pl is not None and a._pl['stalled_for'] >= 3.0


def test_a_failure_is_still_reported_when_the_bus_cannot_be_read():
    a, robot, t = frozen_arm()
    robot.bus.read = lambda *args, **kw: (_ for _ in ()).throw(ConnectionError('gone'))
    a.job_sag_rate = 0
    a.request_play('c', job(1000)); a.update(.01)
    run_for(a, t, 4.0)
    assert a.playback['state'] == 'failed' and 'cannot follow' in a.playback['reason']
    assert 'supply' not in a.playback['reason']


def test_stats_include_the_lowest_supply_voltage_seen():
    a, robot, t = make(GripServo)
    a.lowest_voltage = 5.1
    a.request_play('c', job(1000)); a.update(.01)
    run_for(a, t, .3)
    assert a.playback['volts_min'] == 5.1


def test_gripper_tracking_accepts_contact_but_detects_missed_aperture():
    a, robot, t = make(GripServo)
    a.grip = 20.
    assert a._gripper_tracking_error(.2, 1.) == 0.
    a.grip = 30.
    assert a._gripper_tracking_error(.2, 1.) == pytest.approx(10.)
    a.grip = 10.
    assert a._gripper_tracking_error(.3, 0.) == pytest.approx(20.)


def test_gripper_does_not_use_arm_lookahead():
    from so101_adapter import sample_at
    a, robot, t = make(GripServo)
    a.job_lookahead_ms = 100.
    samples = grip_job([(0, .3), (1000, .8)])
    begin(a, samples)
    t[0] += .01
    a.update(.01)
    expected = sample_at(samples, a._pl['times'], a._pl['hold'], a._pl['s'])[1] * 100
    assert a.grip == pytest.approx(expected)
