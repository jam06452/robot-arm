"""Run: python3 -m unittest discover -s training -p 'test_genetic_timing.py'."""
import unittest
import numpy as np
from genetic_train import Controller, controls, timing, Evaluator
from train_policy import load, ROOT


class TimingTests(unittest.TestCase):
    def test_variable_duration_and_padding(self):
        m=Controller().model
        steps,ends=timing([1.,.3],m)
        self.assertEqual(ends[0,-1]+1,4400)
        np.testing.assert_array_equal(steps[:,[0,8]],[[200,400],[200,400]])
        commands,_=controls(np.zeros((2,8,5)),m,[1.,.3])
        last=ends[1,-1]
        np.testing.assert_allclose(commands[1,last:],np.broadcast_to(commands[1,last],commands[1,last:].shape))
        self.assertLess(last,ends[0,-1])

    def test_camera_reset_preserves_yaw(self):
        from vision_policy import prepare
        c=Controller()
        prepare(c,np.array([.25,0]),np.array([.22,.1]),np.pi/2)
        rotation=c.data.body('table_object').xmat.reshape(3,3)
        np.testing.assert_allclose(rotation[:,0],[0,1,0],atol=1e-12)
        np.testing.assert_allclose(rotation[:,2],[0,0,1],atol=1e-12)

    def test_batch_padding_does_not_change_fitness(self):
        predict,_=load(ROOT/'models'/'wide_motor_policy.pt')
        bank=np.load(ROOT/'data'/'camera_bank.npz')
        wp=np.array([predict(x) for x in bank['observed'][:2]])
        evaluator=Evaluator(1,2)
        try:
            scores,success=evaluator.evaluate(wp,bank['truth'][:2],np.array([1.,.35]),np.array([.8,-2.1]))
            for i,scale in enumerate([1.,.35]):
                single,ok=evaluator.evaluate(wp[i:i+1],bank['truth'][i:i+1],np.array([scale]),np.array([[.8,-2.1][i]]))
                self.assertAlmostEqual(scores[i],single[0],places=8)
                self.assertEqual(success[i],ok[0])
        finally:evaluator.close()

if __name__=='__main__':unittest.main()
