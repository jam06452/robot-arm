"""Scripted SO-101 pick and place. Run with --headless for validation."""
from pathlib import Path
import argparse
import time
import numpy as np
import mujoco
from scipy.optimize import least_squares

SCENE = Path(__file__).resolve().parent.parent / 'assets' / 'robot_table.xml'

class Controller:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        self.joints = self.model.actuator_trnid[:, 0]
        self.qadr = self.model.jnt_qposadr[self.joints]
        self.bounds = self.model.actuator_ctrlrange.copy()
        self.viewer = None
        self.max_height = 0.

    def solve(self, xyz, seed):
        def residual(q):
            self.ik_data.qpos[self.qadr] = np.r_[q, 0.]
            mujoco.mj_forward(self.model, self.ik_data)
            midpoint = (self.ik_data.geom('fixed_jaw_sph_tip1').xpos + self.ik_data.geom('moving_jaw_sph_tip1').xpos) / 2
            axis = self.ik_data.site('gripperframe').xmat.reshape(3,3)[:,0]
            side = self.ik_data.site("gripperframe").xmat.reshape(3,3)[:,1]
            tangent = np.array([-xyz[1], xyz[0]-.0388, 0.])
            tangent /= np.linalg.norm(tangent)
            return np.r_[midpoint - xyz, .02 * (axis - [0,0,-1]), .05*(side-tangent)]
        result = least_squares(residual, seed[:5], bounds=(self.bounds[:5,0], self.bounds[:5,1]), max_nfev=300)
        rng = np.random.default_rng(42)
        for _ in range(20):
            if np.linalg.norm(result.fun) < .002:
                break
            candidate = least_squares(residual, rng.uniform(self.bounds[:5,0], self.bounds[:5,1]), bounds=(self.bounds[:5,0], self.bounds[:5,1]), max_nfev=300)
            if np.linalg.norm(candidate.fun) < np.linalg.norm(result.fun):
                result = candidate
        if np.linalg.norm(residual(result.x)[:3]) > .003:
            raise RuntimeError(f'Unreachable waypoint: {xyz}')
        return result.x

    def move(self, q, seconds):
        start = self.data.ctrl.copy()
        count = round(seconds/self.model.opt.timestep)
        for i in range(count):
            t = (i+1)/count
            self.data.ctrl[:] = start + (q-start)*(t*t*(3-2*t))
            mujoco.mj_step(self.model, self.data)
            self.max_height = max(self.max_height, self.data.body('table_object').xpos[2])
            if self.viewer:
                if not self.viewer.is_running():
                    raise KeyboardInterrupt
                self.viewer.sync()
                time.sleep(self.model.opt.timestep)

    def run(self, grasp_height=.016, grasp_offset=-.015, start=(.25, 0.), target=(.22, .10), policy=None, observed_start=None, observed_target=None, motion_time_scale=1., table_yaw=0.):
        mujoco.mj_resetData(self.model, self.data)
        self.max_height = 0.
        self.waypoints = []
        start, target = np.asarray(start), np.asarray(target)
        table_joint = self.model.joint("table_free").qposadr[0]
        self.data.qpos[table_joint:table_joint+2] = start
        self.data.qpos[table_joint+3:table_joint+7] = [np.cos(table_yaw/2),0,0,np.sin(table_yaw/2)]
        self.model.site("placement_target").pos[:2] = target

        # Perception may supply estimates; true poses above are used only for reset/scoring.
        actual_target = target.copy()
        if observed_start is not None:
            start = np.asarray(observed_start)
        if observed_target is not None:
            target = np.asarray(observed_target)

        def command(xyz, seed):
            index = len(self.waypoints)
            arm = self.solve(np.array(xyz), seed) if policy is None else policy[index]
            arm = np.clip(arm, self.bounds[:5, 0], self.bounds[:5, 1])
            self.waypoints.append(arm.copy())
            return arm
        def grasp_xy(point):
            radial = point - np.array([.0388, 0.])
            return point + grasp_offset * radial / np.linalg.norm(radial)

        q = np.zeros(6)
        # Initialize in a clear, overhead pose before starting physics.
        q[:5] = command([*start,.12], q)
        q[5] = 1.
        self.data.qpos[self.qadr] = q
        self.data.ctrl[:] = q
        mujoco.mj_forward(self.model,self.data)
        self.move(q, 1.)
        carried = True
        for label, xyz, grip, duration in [
            ('approach', [*grasp_xy(start),grasp_height], 1., 3.),
            ('close', [*grasp_xy(start),grasp_height], -.17, 2.),
            ('lift', [*start,.12], -.17, 3.),
            ('carry', [*target,.12], -.17, 3.),
            ('lower', [*grasp_xy(target),grasp_height], -.17, 3.),
            ('release', [*grasp_xy(target),grasp_height], 1., 2.),
            ('retreat', [*target,.14], 1., 3.),
        ]:
            q = np.r_[command(xyz, q), grip]
            self.move(q,duration*motion_time_scale)
            if label in ('lift', 'carry'):
                carried &= self.data.body('table_object').xpos[2] > .05
            print(label, np.round(self.data.body('table_object').xpos,4), flush=True)
        self.move(q,2.)
        pos = self.data.body('table_object').xpos.copy()
        body = self.model.body('table_object').id
        joint = self.model.body_jntadr[body]
        velocity = self.data.qvel[self.model.jnt_dofadr[joint]:self.model.jnt_dofadr[joint]+6]
        upright = self.data.body('table_object').xmat.reshape(3,3)[2,2] > .98
        mesh_id = self.model.geom('table').dataid[0]
        first = self.model.mesh_vertadr[mesh_id]
        count = self.model.mesh_vertnum[mesh_id]
        vertices = self.model.mesh_vert[first:first+count]
        world_vertices = vertices @ self.data.geom('table').xmat.reshape(3,3).T + self.data.geom('table').xpos
        inside = np.all(np.abs(world_vertices[:, :2] - actual_target) <= .04)
        success = bool(inside and carried and upright and np.linalg.norm(pos[:2]-actual_target) < .02
                       and abs(pos[2]) < .003 and np.linalg.norm(velocity) < .01)
        print(f'Upright: {upright}; final speed norm: {np.linalg.norm(velocity):.6f}')
        print(f'Success: {success}; peak height: {self.max_height:.3f} m; final position: {pos}')
        return success

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headless', action='store_true')
    args = parser.parse_args()
    controller = Controller()
    if args.headless:
        success = controller.run()
    else:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(controller.model,controller.data) as viewer:
            controller.viewer=viewer
            success=controller.run()
    raise SystemExit(0 if success else 1)

if __name__ == '__main__':
    main()
