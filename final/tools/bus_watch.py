"""Ping servos 1-6 once a second and print when any appear or drop out.

Run it, then reseat cables / power-cycle the arm and watch which change brings
the servos back. Read-only: it never moves or enables torque.

    python3 final/tools/bus_watch.py [port]
"""
import json
import sys
import time
from pathlib import Path

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

cfg = Path(__file__).resolve().parents[1] / 'so101.local.json'
port = sys.argv[1] if len(sys.argv) > 1 else json.loads(cfg.read_text())['port']
bus = FeetechMotorsBus(port=port, motors={f'm{i}': Motor(i, 'sts3215', MotorNormMode.DEGREES)
                                          for i in range(1, 7)})
bus.connect(handshake=False)
print(f'watching {port} (Ctrl-C to stop)')
last = None
try:
    while True:
        found = tuple(i for i in range(1, 7) if bus.ping(i, num_retry=1) is not None)
        if found != last:
            print(time.strftime('%H:%M:%S'), 'found', list(found) or 'NONE')
            last = found
        time.sleep(1)
except KeyboardInterrupt:
    pass
finally:
    bus.disconnect(disable_torque=False) if bus.is_connected else None
