"""Check everything that has gone wrong before the arm moves.  Read-only: never enables torque.

  SO101_CONFIG=final/so101.local.json PYTHONPATH=final python3 final/preflight.py [--camera] [--no-hardware]

Prints PASS / WARN / FAIL per check and exits 1 on any FAIL.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')
SERVO_UNDERVOLT_V = 4.0       # STS3215 Min_Voltage_Limit register (verified on the arm: 40 = 4.0 V)


def check_config(config, base=HERE):
    """Static checks on the config and files. Returns a list of (level, message)."""
    out = []
    def add(level, text): out.append((level, text))

    port = config.get('port', '')
    add('PASS' if port and os.path.exists(port) else 'FAIL', f'serial port {port or "(not set)"} present')
    # calibration
    cal = None
    if config.get('calibration_dir'):
        path = Path(config['calibration_dir']) / (config.get('id', '') + '.json')
        try:
            cal = json.loads(path.read_text()); add('PASS', f'calibration file {path.name} readable')
        except Exception as error:
            add('FAIL', f'calibration file {path}: {error}')
    else:
        add('WARN', 'no calibration_dir: joint limits come from the model, not the calibration')
    if cal:
        for name in (*JOINTS, 'gripper'):
            e = cal.get(name)
            if not e or not 0 <= e['range_min'] < e['range_max'] <= 4095:
                add('FAIL', f'calibration range for {name} invalid')
    # home pose
    home = config.get('home_joint_deg')
    if home is None:
        add('WARN', 'no home_joint_deg saved (run so101_adapter.py --save-home)')
    else:
        roll = home.get('wrist_roll', 0)
        add('FAIL' if abs(roll) > 150 else 'PASS',
            f'home wrist_roll {roll:.0f} deg {"is next to the +/-180 encoder wrap" if abs(roll) > 150 else "clear of the wrap"}')
        if cal:
            for name in JOINTS:
                e = cal[name]; half = (e['range_max'] - e['range_min']) * 180 / 4095
                if abs(home[name]) > half:
                    add('FAIL', f'home {name} {home[name]:.0f} deg outside the calibrated range +/-{half:.0f}')
    # adapter construction validates leads, limits, tilt mode etc.
    try:
        import so101_adapter
        adapter = so101_adapter.SO101Adapter(config)
        add('PASS', 'adapter accepts the config (leads, limits, tilt mode)')
        if not adapter.motion_limits:
            add('WARN', 'motion_limits is off: pan/lift/elbow accelerations are unprotected (a shoulder cracked this way)')
        if adapter.lead_vec[:3].max() > 8:
            add('WARN', f'pan/lift/elbow lead {adapter.lead_vec[:3].max():.0f} deg is high')
        if config.get('homing_rate') == 'servo' and config.get('homing_lead_deg', 0) > 60:
            add('WARN', 'full-speed homing (servo, lead >60) dropped the supply below the servos cutoff')
        mv = adapter.min_voltage
        if mv < SERVO_UNDERVOLT_V + .1:
            add('WARN', f'min_voltage_v {mv} is at/below the servos own cutoff ({SERVO_UNDERVOLT_V} V): no warning before a reset')
        elif mv > 4.6:
            add('WARN', f'min_voltage_v {mv} will stop the arm on ordinary supply dips')
        else:
            add('PASS', f'watchdog threshold {mv} V is above the servo cutoff ({SERVO_UNDERVOLT_V} V)')
    except Exception as error:
        add('FAIL', f'adapter rejects the config: {error}')
    for name, gains in config.get('servo_gains', {}).items():
        if name in JOINTS[:3] and gains.get('p', 0) > 48:
            add('WARN', f'{name} P={gains["p"]} is stiff for a structural joint')
    # files
    add('PASS' if (HERE / 'hand_landmarker.task').exists() else 'FAIL', 'hand_landmarker.task present')
    rec = HERE / 'recordings'
    try:
        rec.mkdir(exist_ok=True); (rec / '.w').write_text('x'); (rec / '.w').unlink()
        add('PASS', 'recordings/ writable')
    except Exception as error:
        add('WARN', f'cannot write recordings/: {error}')
    return out


def check_hardware(config):
    """Read-only servo checks."""
    import so101_adapter
    out = []
    def add(level, text): out.append((level, text))
    adapter = so101_adapter.SO101Adapter(config)
    bus = adapter._make_follower().bus
    try:
        bus.connect(handshake=False)
    except Exception as error:
        return [('FAIL', f'cannot open the servo bus: {str(error).splitlines()[0]}')]
    try:
        names = [*JOINTS, 'gripper']
        dead = []
        for n in names:
            try: bus.ping(n)
            except Exception: dead.append(n)
        add('FAIL' if dead else 'PASS', f'servos answering: {len(names) - len(dead)}/{len(names)}' + (f' (missing {", ".join(dead)})' if dead else ''))
        if dead:
            return out
        volts = bus.sync_read('Present_Voltage', normalize=False, num_retry=3)
        low = min(volts.values()) / 10
        add('FAIL' if low < 4.5 else 'WARN' if low < 5.0 else 'PASS', f'supply at idle {low:.1f} V (servo cutoff {SERVO_UNDERVOLT_V} V; sags ~1 V under load)')
        temp = max(bus.sync_read('Present_Temperature', normalize=False, num_retry=3).values())
        add('WARN' if temp > 50 else 'PASS', f'hottest servo {temp} C')
        status = bus.sync_read('Status', normalize=False, num_retry=3)
        bad = {n: v for n, v in status.items() if v}
        add('FAIL' if bad else 'PASS', f'servo error flags: {bad or "none"}')
        torque = bus.sync_read('Torque_Enable', normalize=False, num_retry=3)
        add('PASS', 'torque is ' + ('ON for ' + ', '.join(n for n, v in torque.items() if v) if any(torque.values()) else 'off (arm is limp)'))
        pos = bus.sync_read('Present_Position', num_retry=3)
        if config.get('calibration_dir'):
            for i, n in enumerate(JOINTS):
                lo, hi = adapter.feedback_limits[i]
                if not lo <= pos[n] <= hi:
                    add('FAIL', f'{n} at {pos[n]:.0f} deg is outside its calibrated range')
    finally:
        bus.disconnect(disable_torque=False)
    return out


def check_camera():
    try:
        import cv2
        cam = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
        ok, frame = cam.read(); cam.release()
        return [('PASS' if ok else 'FAIL', f'camera delivers frames ({frame.shape[1]}x{frame.shape[0]})' if ok else 'camera did not return a frame (permissions? another app?)')]
    except Exception as error:
        return [('FAIL', f'camera: {error}')]


def main(argv):
    path = os.environ.get('SO101_CONFIG')
    if not path:
        print('Set SO101_CONFIG to your robot JSON configuration'); return 1
    import so101_adapter
    config = so101_adapter.load_config(path, os.environ.get('SO101_PROFILE'))
    results = check_config(config)
    if '--no-hardware' not in argv:
        results += check_hardware(config)
    if '--camera' in argv:
        results += check_camera()
    for level, text in results:
        print(f'{level:4}  {text}')
    fails = sum(level == 'FAIL' for level, _ in results)
    warns = sum(level == 'WARN' for level, _ in results)
    print(f'\n{len(results) - fails - warns} passed, {warns} warnings, {fails} failed')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
