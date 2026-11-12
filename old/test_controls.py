import unittest
import numpy as np
import mujoco
from teleop import map_hand_to_robot
from teleop_3d import (solve_position_ik, gripper_pitch, SCENE, ARM_JOINTS)


class ControlsTest(unittest.TestCase):
    def test_workspace_and_inverted_depth(self):
        home = [25, 0, 20]
        origin = [0.1, -0.1, 40]
        np.testing.assert_allclose(map_hand_to_robot(origin, home, origin, home), [25, 0, 7.875])
        np.testing.assert_allclose(map_hand_to_robot((0.32, 0.32, 25), home, origin, home), [40, 25, 42])
        np.testing.assert_allclose(map_hand_to_robot((-0.32, -0.32, 55), home, origin, home), [10, -25, 0])
        self.assertEqual(map_hand_to_robot((0, 0, None), [23, 0, 0], origin, home)[0], 23)
        other_origin = [0.1, -0.1, 65]
        np.testing.assert_allclose(map_hand_to_robot(other_origin, home, other_origin, home), [25, 0, 7.875])

    def test_height_is_absolute_even_at_initial_detection(self):
        for initial_y in (-0.32, 0, 0.32):
            origin = [0, initial_y, 55]
            for y, expected in [(-0.5, 0), (-0.32, 0), (0, 21), (0.32, 42), (0.5, 42)]:
                target = map_hand_to_robot((0, y, 55), [25, 0, 20], origin, [25, 0, 20])
                self.assertAlmostEqual(target[2], expected)

    def test_amplified_movement(self):
        home = [25, 0, 21]
        origin = [0, 0, 40]
        np.testing.assert_allclose(
            map_hand_to_robot((0.08, 0.08, 38), home, origin, home),
            [29, 12.5, 31.5])

    def test_fist(self):
        from hand_controls import fist_closed_fraction
        from types import SimpleNamespace as Point
        hand = [Point(x=0, y=0, z=0) for _ in range(21)]
        for mcp, pip, dip in ((5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19)):
            hand[pip] = Point(x=0, y=1, z=0)
            hand[dip] = Point(x=0, y=2, z=0)
        self.assertEqual(fist_closed_fraction(hand), 0)
        for dip in (7, 11, 15, 19):
            hand[dip] = Point(x=0, y=1, z=1)
        self.assertEqual(fist_closed_fraction(hand), 1)

    def test_tilt_direction_and_fist_independence(self):
        from hand_controls import hand_pitch_rad
        from types import SimpleNamespace as Point
        for dy, expected in [(-0.06, np.pi / 4), (0.06, -np.pi / 4)]:
            hand = [Point(x=0, y=0, z=0) for _ in range(21)]
            for i in (5, 9, 13, 17):
                hand[i] = Point(x=0, y=dy, z=0.06)
            self.assertAlmostEqual(hand_pitch_rad(hand), expected)
            for i in (4, 8, 12, 16, 20):
                hand[i] = Point(x=0.01, y=-dy, z=-0.01)
            self.assertAlmostEqual(hand_pitch_rad(hand), expected)

    def test_up_and_down_ik(self):
        model = mujoco.MjModel.from_xml_path(str(SCENE))
        data = mujoco.MjData(model)
        data.qpos[model.joint('shoulder_lift').qposadr[0]] = -0.7
        data.qpos[model.joint('elbow_flex').qposadr[0]] = 0.5
        site = model.site('gripperframe').id
        for pitch in (-0.5, 0.5):
            _, solved = solve_position_ik(model, data, site,
                [model.joint(n) for n in ARM_JOINTS], np.array([0.25, 0, 0.2]), pitch, 0)
            self.assertLess(abs(gripper_pitch(solved, site) - pitch), 0.03)
            self.assertLess(np.linalg.norm(solved.site_xpos[site] - [0.25, 0, 0.2]), 0.002)

    def test_tilt_reaches_simulated_motors(self):
        model = mujoco.MjModel.from_xml_path(str(SCENE))
        data = mujoco.MjData(model)
        joints = [model.joint(n) for n in ARM_JOINTS]
        for name, angle in (("shoulder_lift", -.7), ("elbow_flex", .5)):
            data.qpos[model.joint(name).qposadr[0]] = angle
            data.ctrl[model.actuator(name).id] = angle
        mujoco.mj_forward(model, data)
        site = model.site('gripperframe').id
        target = data.site_xpos[site].copy()
        for pitch, roll in ((-.3, -.6), (.7, .6)):
            for _ in range(150):
                angles, _ = solve_position_ik(model, data, site, joints, target,
                                               pitch, roll, position_priority=True)
                data.ctrl[model.actuator("wrist_roll").id] = roll
                for name, angle in zip(ARM_JOINTS, angles):
                    data.ctrl[model.actuator(name).id] = angle
                for _ in range(10):
                    mujoco.mj_step(model, data)
            self.assertLess(abs(data.qpos[model.joint("wrist_roll").qposadr[0]] - roll), .03)
            self.assertLess(abs(gripper_pitch(data, site) - pitch), .03)
            self.assertLess(np.linalg.norm(data.site_xpos[site] - target), .005)

    def test_position_priority_preserves_reachable_tilt(self):
        model = mujoco.MjModel.from_xml_path(str(SCENE))
        data = mujoco.MjData(model)
        joints = [model.joint(n) for n in ARM_JOINTS]
        data.qpos[joints[1].qposadr[0]] = -.7
        data.qpos[joints[2].qposadr[0]] = .5
        site = model.site('gripperframe').id
        target = np.array([.25, 0, .20])
        for pitch in (-.5, .5):
            _, solved = solve_position_ik(model, data, site, joints, target, pitch, 0,
                                          position_priority=True)
            self.assertLess(abs(gripper_pitch(solved, site) - pitch), .03)
            self.assertLess(np.linalg.norm(solved.site_xpos[site] - target), .002)

    def test_position_priority_relaxes_tilt_at_high_target(self):
        model = mujoco.MjModel.from_xml_path(str(SCENE))
        data = mujoco.MjData(model)
        joints = [model.joint(n) for n in ARM_JOINTS]
        data.qpos[joints[1].qposadr[0]] = -.7
        data.qpos[joints[2].qposadr[0]] = .5
        site = model.site('gripperframe').id
        target = np.array([.30, 0, .42])
        _, balanced = solve_position_ik(model, data, site, joints, target, .2, 0)
        _, positional = solve_position_ik(model, data, site, joints, target, .2, 0,
                                          position_priority=True)
        self.assertLess(np.linalg.norm(positional.site_xpos[site] - target),
                        np.linalg.norm(balanced.site_xpos[site] - target))
        self.assertGreater(positional.site_xpos[site, 2], .40)

    def test_high_target_height_survives_tilt_and_rotation(self):
        model = mujoco.MjModel.from_xml_path(str(SCENE))
        data = mujoco.MjData(model)
        joints = [model.joint(n) for n in ARM_JOINTS]
        data.qpos[joints[1].qposadr[0]] = -.7
        data.qpos[joints[2].qposadr[0]] = .5
        site = model.site('gripperframe').id
        target = np.array([.30, 0, .42])
        for pitch in (-1.2, -.5, .2, 1.2):
            for roll in (-.6, .6):
                _, solved = solve_position_ik(model, data, site, joints, target,
                                               pitch, roll, position_priority=True)
                self.assertLess(abs(solved.site_xpos[site, 2] - target[2]), .002)

    def test_reused_scratch_matches_fresh_ik_without_allocations(self):
        from unittest.mock import patch
        model = mujoco.MjModel.from_xml_path(str(SCENE))
        data = mujoco.MjData(model)
        scratch = mujoco.MjData(model)
        joints = [model.joint(n) for n in ARM_JOINTS]
        data.qpos[joints[1].qposadr[0]] = -.7
        data.qpos[joints[2].qposadr[0]] = .5
        original = data.qpos.copy()
        site = model.site('gripperframe').id
        for target, pitch in (([.3, 0, .42], -.8), ([.25, 0, .2], .5)):
            args = (model, data, site, joints, np.array(target), pitch, .3)
            expected, pose = solve_position_ik(*args, position_priority=True)
            expected_xyz = pose.site_xpos[site].copy()
            with patch('teleop_3d.mujoco.MjData', side_effect=AssertionError('allocation')):
                angles, result = solve_position_ik(*args, position_priority=True, scratch=scratch)
            self.assertIs(result, scratch)
            np.testing.assert_allclose(angles, expected)
            np.testing.assert_allclose(result.site_xpos[site], expected_xyz)
            np.testing.assert_array_equal(data.qpos, original)

    def test_tip_ik(self):
        model = mujoco.MjModel.from_xml_path(str(SCENE))
        data = mujoco.MjData(model)
        joints = [model.joint(n) for n in ARM_JOINTS]
        for j, angle in zip(joints, [0.2, -0.7, 0.5, 0.3]):
            data.qpos[j.qposadr[0]] = angle
        mujoco.mj_forward(model, data)
        site = model.site('gripperframe').id
        target = data.site_xpos[site].copy()
        pitch = gripper_pitch(data, site)
        data.qpos[joints[0].qposadr[0]] += 0.15
        _, solved = solve_position_ik(model, data, site, joints, target, pitch, 0)
        self.assertLess(np.linalg.norm(solved.site_xpos[site] - target), 0.002)
        self.assertLess(abs(gripper_pitch(solved, site) - pitch), 0.03)


if __name__ == '__main__':
    unittest.main()
