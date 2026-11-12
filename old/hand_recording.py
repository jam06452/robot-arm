"""Versioned JSON-lines recordings of processed hand coordinates (no video)."""
import json
import math


class Recorder:
    def __init__(self, path):
        self.file = open(path, 'x', encoding='utf-8')
        self.start = None
        self.count = 0
        self.file.write(json.dumps({'format': 'hand_3d', 'version': 1,
                                    'units': 'cm', 'axes': ['right', 'up', 'away']}) + '\n')

    def write(self, position, displacement, timestamp):
        if self.start is None:
            self.start = timestamp
        self.file.write(json.dumps({'t': timestamp - self.start,
                                    'position_cm': position,
                                    'displacement_cm': displacement}, allow_nan=False) + '\n')
        self.file.flush()
        self.count += 1

    def close(self):
        self.file.close()


def load_recording(path):
    samples = []
    with open(path, encoding='utf-8') as source:
        header = json.loads(source.readline())
        if not isinstance(header, dict) or any(header.get(k) != v for k, v in
                [('format', 'hand_3d'), ('version', 1), ('units', 'cm'),
                 ('axes', ['right', 'up', 'away'])]):
            raise ValueError('Unsupported hand recording format')
        for number, line in enumerate(source, 2):
            try:
                row = json.loads(line)
                t = row['t']
                xyz = row['displacement_cm']
                if not isinstance(t, (float, int)) or not math.isfinite(t) or t < 0:
                    raise ValueError('invalid time')
                if samples and t < samples[-1][0]:
                    raise ValueError('timestamps must be ordered')
                if xyz is not None and (not isinstance(xyz, list) or len(xyz) != 3 or
                        any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in xyz)):
                    raise ValueError('expected three finite coordinates or null')
                samples.append((t, xyz))
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f'Invalid recording at line {number}: {error}') from error
    if not samples:
        raise ValueError('Recording contains no samples')
    return samples


class Playback:
    def __init__(self, samples):
        self.samples = samples
        self.index = -1

    def sample(self, elapsed):
        while self.index + 1 < len(self.samples) and self.samples[self.index + 1][0] <= elapsed:
            self.index += 1
        if self.index < 0:
            return None, 0
        timestamp, xyz = self.samples[self.index]
        return xyz, timestamp
