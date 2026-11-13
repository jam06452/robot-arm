"""CPU checks for the task math used by the CUDA Warp trainer."""
import unittest
from types import SimpleNamespace
import numpy as np
import mujoco
import torch
from learned_control import Environment, generalized_advantages
from learned_control_warp import advantages, rotation, task_potential, build_model, world_rotation


class WarpTaskTests(unittest.TestCase):
    def test_rotations_match_mujoco(self):
        rng = np.random.default_rng(4)
        q = rng.normal(size=(100, 4))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        expected = np.empty((100, 9))
        for quat, mat in zip(q, expected):
            mujoco.mju_quat2Mat(mat, quat)
        np.testing.assert_allclose(rotation(torch.tensor(q)).numpy().reshape(100, 9), expected, atol=1e-12)

    def test_world_rotation_layouts(self):
        q = torch.tensor([[[1., 0., 0., 0.], [.5, .5, .5, .5]],
                          [[0., 0., 0., 1.], [0., 1., 0., 0.]]])
        matrices = rotation(q)
        for geom in (False, True):
            prefix = 'geom_' if geom else ''
            for flat in (False, True):
                value = matrices.flatten(-2) if flat else matrices
                data = SimpleNamespace(**{prefix+'xmat': value})
                actual = world_rotation(data, lambda x: x, 1, geom=geom)
                torch.testing.assert_close(actual, matrices[:, 1])
            data = SimpleNamespace(**{prefix+'xquat': q})
            torch.testing.assert_close(world_rotation(data, lambda x: x, 1, geom=geom), matrices[:, 1])
        with self.assertRaisesRegex(RuntimeError, 'Unsupported Warp Data layout'):
            world_rotation(SimpleNamespace(), lambda x: x, 0, geom=True)

    def test_terminal_and_bootstrap_advantages(self):
        rng = np.random.default_rng(8)
        reward = rng.normal(size=(17, 3)).astype(np.float32)
        value = rng.normal(size=(17, 3)).astype(np.float32)
        done = rng.random((17, 3)) < .2
        done[-1, 0] = True
        boot = rng.normal(size=3).astype(np.float32)
        expected = generalized_advantages(reward.T, done.T, value.T, boot).T
        actual = advantages(*map(torch.from_numpy, (reward, done, value, boot)))
        np.testing.assert_allclose(actual.numpy(), expected, atol=1e-6)

    def test_reward_matches_original_before_and_after_lift(self):
        rng = np.random.default_rng(18)
        for lifted in (False, True):
            for grasp in (0., .5, 1.):
                for _ in range(10):
                    obj = rng.uniform([.19, -.13, 0], [.28, .13, .12])
                    hand = rng.uniform([.15, -.2, 0], [.3, .2, .2])
                    target = rng.uniform([.19, -.13], [.28, .13])
                    env = Environment.__new__(Environment)
                    env.obj = SimpleNamespace(xpos=obj)
                    env.jaw1 = env.jaw2 = SimpleNamespace(xpos=hand)
                    env.target, env.lifted, env.reward_mode = target, lifted, 'grasp'
                    env.lift_offset = np.array([0, 0, .016])
                    env.grasp = lambda: grasp
                    expected = env.potential()
                    actual = task_potential(torch.tensor(obj[None]), torch.tensor(hand[None]),
                                            torch.tensor(target[None]), torch.tensor([lifted]),
                                            torch.tensor([grasp]))
                    self.assertAlmostEqual(actual.item(), expected, places=6)

    def test_target_marker_does_not_change_dynamics_dimensions(self):
        model = build_model()
        marker = model.geom('warp_target_visual')
        self.assertEqual(int(marker.contype[0]), 0)
        self.assertEqual(int(marker.conaffinity[0]), 0)
        self.assertEqual(model.nq, 13)
        self.assertEqual(model.nv, 12)
        self.assertEqual(model.nu, 6)
        self.assertEqual(model.nmocap, 1)


if __name__ == '__main__':
    unittest.main()
