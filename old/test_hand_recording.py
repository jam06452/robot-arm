import tempfile
from pathlib import Path
import unittest

from hand_recording import Recorder, Playback, load_recording


class RecordingTest(unittest.TestCase):
    def test_roundtrip_timing_loss_and_reset(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'motion.jsonl'
            recorder = Recorder(path)
            recorder.write([1, 2, 30], [0, 0, 0], 100)
            recorder.write(None, None, 100.5)
            recorder.write([2, 3, 31], [0, 0, 0], 101)
            recorder.close()
            playback = Playback(load_recording(path))
            self.assertEqual(playback.sample(0), ([0, 0, 0], 0))
            self.assertEqual(playback.sample(.25), ([0, 0, 0], 0))
            self.assertEqual(playback.sample(.5), (None, .5))
            self.assertEqual(playback.sample(1.1), ([0, 0, 0], 1))
            self.assertEqual(playback.sample(10), ([0, 0, 0], 1))
            with self.assertRaises(FileExistsError):
                Recorder(path)
            with path.open('a') as stream:
                stream.write('{"t": 0.1, "displacement_cm": [1,2,3]}\n')
            with self.assertRaisesRegex(ValueError, 'ordered'):
                load_recording(path)

    def test_invalid_coordinates(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'bad.jsonl'
            Recorder(path).close()
            with self.assertRaisesRegex(ValueError, 'no samples'):
                load_recording(path)
            with path.open('a') as stream:
                stream.write('{"t": 0, "displacement_cm": [1,2]}\n')
            with self.assertRaisesRegex(ValueError, 'coordinates'):
                load_recording(path)


if __name__ == '__main__':
    unittest.main()
