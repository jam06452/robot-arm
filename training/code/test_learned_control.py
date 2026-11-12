"""Run with graphics-session access: python3 -m unittest discover -s training/code -p test_learned_control.py"""
import unittest
from unittest.mock import patch, MagicMock
import numpy as np
import torch
from learned_control import Environment, Policy, ParallelEnvironments, generalized_advantages


class ControlTests(unittest.TestCase):
    def test_render_quality_preserves_physics_and_rewards(self):
        fast = Environment(seed=123, horizon=8, render_quality='fast')
        full = Environment(seed=123, horizon=8, render_quality='full')
        try:
            observation = fast.reset()
            full.reset()
            self.assertEqual(observation[0].shape, (3, 64, 64))
            self.assertEqual(observation[0].dtype, np.uint8)
            previous = observation[0].copy()
            rng = np.random.default_rng(1)
            for _ in range(8):
                action = rng.normal(size=6)
                a, ra, da, sa = fast.step(action)
                b, rb, db, sb = full.step(action)
                np.testing.assert_array_equal(fast.data.qpos, full.data.qpos)
                np.testing.assert_array_equal(a[1], b[1])
                self.assertEqual((ra, da, sa), (rb, db, sb))
                self.assertTrue(np.all(fast.data.ctrl >= fast.low))
                self.assertTrue(np.all(fast.data.ctrl <= fast.high))
            self.assertTrue(da)
            np.testing.assert_array_equal(observation[0], previous)
        finally:
            fast.close()
            full.close()

    @unittest.skipUnless(torch.backends.mps.is_available(), 'Requires Metal access')
    def test_cpu_actor_matches_mps_learner(self):
        torch.manual_seed(7)
        actor = Policy()
        learner = Policy().to('mps')
        learner.load_state_dict(actor.state_dict())
        rgb = torch.randint(256, (4, 3, 64, 64), dtype=torch.uint8)
        q = torch.randn(4, 18)
        with torch.no_grad():
            cpu_dist, cpu_value = actor(rgb, q)
            gpu_dist, gpu_value = learner(rgb.to('mps'), q.to('mps'))
        torch.testing.assert_close(cpu_dist.mean, gpu_dist.mean.cpu(), atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(cpu_value, gpu_value.cpu(), atol=1e-5, rtol=1e-4)


class ParallelTests(unittest.TestCase):
    def test_returns_respect_terminals_and_environment_columns(self):
        rewards = torch.tensor([[1., 10.], [2., 20.], [3., 30.]])
        dones = torch.tensor([[False, False], [True, False], [False, True]])
        values = torch.zeros_like(rewards)
        actual = generalized_advantages(rewards, dones, values, torch.tensor([4., 99.]))
        expected = torch.tensor([[1 + .99 * .95 * 2, 10 + .99 * .95 * (20 + .99 * .95 * 30)],
                                 [2, 20 + .99 * .95 * 30], [3 + .99 * 4, 30]])
        torch.testing.assert_close(actual, expected)

    def test_watched_worker_streams_actual_state(self):
        mirror = MagicMock()
        with patch('learned_control.TrainingViewer', return_value=mirror):
            pool = ParallelEnvironments(2, 51, 2, 'fast', viewer=True)
        serial = Environment(51, 2, 'fast')
        try:
            pool.reset()
            serial.reset()
            for _ in range(3):
                pool.step(np.zeros((2, 6)))
                _, _, done, _ = serial.step(np.zeros(6))
                if done:
                    serial.reset()
                state = mirror.update.call_args.args[0]
                np.testing.assert_array_equal(state['qpos'], serial.data.qpos)
                np.testing.assert_array_equal(state['qvel'], serial.data.qvel)
                np.testing.assert_array_equal(state['target'], serial.target)
                self.assertEqual(state['time'], serial.data.time)
        finally:
            pool.close()
            serial.close()
        mirror.close.assert_called_once()

    def test_workers_match_serial_and_reset_independently(self):
        pool = ParallelEnvironments(2, 51, 2, 'fast')
        serial = Environment(51, 2, 'fast')
        processes = list(pool.processes)
        try:
            observations = pool.reset()
            reference = serial.reset()
            np.testing.assert_array_equal(observations[0][0], reference[0])
            self.assertFalse(np.array_equal(observations[0][0], observations[0][1]))
            for _ in range(3):
                observations, rewards, dones, successes = pool.step(np.zeros((2, 6)))
                ref, reward, done, success = serial.step(np.zeros(6))
                if done:
                    ref = serial.reset()
                np.testing.assert_array_equal(observations[0][0], ref[0])
                np.testing.assert_array_equal(observations[1][0], ref[1])
                self.assertEqual((rewards[0], dones[0], successes[0]), (reward, done, success))
        finally:
            pool.close()
            serial.close()
        self.assertTrue(all(not process.is_alive() for process in processes))


if __name__ == '__main__':
    unittest.main()
