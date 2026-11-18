"""Session recorder: one JSON object per line, all stamped with time.monotonic().

Kinds: start, config, hand (camera row + raw landmarks), cmd (command sent to the robot),
robot (measured joints/targets/voltage), error, end. Replay and analysis live in
session_replay.py and tools/analyze_session.py.
"""
import json
import time
from pathlib import Path
from threading import Lock


def _plain(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    if isinstance(value, (set, tuple)):
        return list(value)
    return str(value)


class SessionLog:
    def __init__(self, directory=None, name=None):
        directory = Path(directory) if directory else Path(__file__).with_name('recordings')
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / (name or time.strftime('%Y%m%d-%H%M%S') + '.jsonl')
        self._file = open(self.path, 'w', buffering=1)
        self._lock = Lock()
        self.write('start', wall=time.time(), version=1)

    def write(self, kind, **data):
        line = json.dumps({'k': kind, 't': round(time.monotonic(), 4), **data},
                          separators=(',', ':'), default=_plain)
        with self._lock:
            if not self._file.closed:
                self._file.write(line + '\n')

    def close(self):
        with self._lock:
            if not self._file.closed:
                self._file.close()


class NullLog:
    path = None

    def write(self, kind, **data):
        pass

    def close(self):
        pass


def load(path):
    with open(path) as source:
        return [json.loads(line) for line in source if line.strip()]
