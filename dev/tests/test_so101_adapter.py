import json
from pathlib import Path
import unittest
import numpy as np
from robot_adapter import RobotCommand
from so101_adapter import SO101Adapter, JOINTS

class FakeRobot:
    def __init__(self):
        self.is_connected = False
        self.is_calibrated = True
        self.actions = []
    def connect(self, calibrate):
        assert calibrate is False
        self.is_connected = True
    def disconnect(self):
        self.is_connected = False
    def get_observation(self):
        return {**{n+'.pos': 0. for n in JOINTS}, 'gripper.pos': 37.}
    def send_action(self, action):
        self.actions.append(action)
        return action

class DriverTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.
        self.fake = FakeRobot()
        config = json.loads((Path(__file__).parents[2]/'final/so101.example.json').read_text())
        self.driver = SO101Adapter(config, self.fake, lambda: self.now)
        self.driver.connect()
    def tearDown(self):
        self.driver.close()
    def command(self, timestamp):
        x,y,z,p,r = self.driver.home()
        return RobotCommand((x+.01,y,z),p,r,1.,timestamp)
    def test_startup_does_not_send_and_reads_gripper(self):
        self.assertEqual(self.fake.actions, [])
        self.assertEqual(self.driver.gripper_position(), .37)
    def test_units_and_motion_caps(self):
        self.now += .02
        self.driver.send(self.command(self.now))
        action = self.fake.actions[-1]
        self.assertEqual(set(action), {n+'.pos' for n in (*JOINTS,'gripper')})
        self.assertTrue(all(abs(action[n+'.pos']) <= .400001 for n in JOINTS))
        self.assertAlmostEqual(action['gripper.pos'],39.)
    def test_stale_future_and_invalid_commands_do_not_write(self):
        for timestamp in (self.now-1, self.now+1):
            self.driver.send(self.command(timestamp))
        with self.assertRaises(ValueError):
            self.driver.send(RobotCommand((np.nan,0,0),0,0,.5,self.now))
        self.assertEqual(self.fake.actions, [])
    def test_missing_calibration_disconnects(self):
        self.driver.close()
        self.fake.is_calibrated = False
        with self.assertRaises(RuntimeError):
            self.driver.connect()
        self.assertFalse(self.fake.is_connected)

if __name__ == '__main__':
    unittest.main()
