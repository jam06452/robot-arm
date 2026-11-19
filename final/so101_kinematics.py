"""Shared SO-101 model kinematics; no physics stepping or robot I/O."""
from math import atan2, hypot
import numpy as np
import mujoco

PITCH_IK_WEIGHT_M = 0.10

def gripper_pitch(data, site_id):
    """World up/down angle of the gripper's forward axis."""
    forward = data.site_xmat[site_id].reshape(3, 3)[:, 0]
    return atan2(forward[2], hypot(forward[0], forward[1]))


def solve_position_ik(model, sim_data, site_id, joints, target, pitch, roll, *,
                      position_priority=False, scratch=None):
    """Return joints and a borrowed scratch pose, overwritten on the next call."""
    work = mujoco.MjData(model) if scratch is None else scratch
    candidates = []
    for weight in ((PITCH_IK_WEIGHT_M, .03, .01, .001) if position_priority
                   else (PITCH_IK_WEIGHT_M,)):
        angles, work = _solve_pose_ik(model, sim_data, site_id, joints, target,
                                     pitch, roll, weight, work)
        error = np.linalg.norm(work.site_xpos[site_id] - target)
        tilt_error = abs(gripper_pitch(work, site_id) - pitch)
        # Snapshot poses: all solves share one MjData, so retaining work here
        # would make every candidate alias the final solve.
        candidates.append((error, tilt_error, work.qpos.copy(), angles))
        if len(candidates) == 1 and error <= .002:
            return angles, work
    limit = min(c[0] for c in candidates) + .002
    best = min((c for c in candidates if c[0] <= limit), key=lambda c: c[1])
    work.qpos[:] = best[2]
    mujoco.mj_forward(model, work)
    return best[3], work


def _solve_pose_ik(model, sim_data, site_id, joints, target, pitch, roll, weight, work):
    """Joint-limited weighted pose IK; retain the best feasible iterate."""
    work.qpos[:] = sim_data.qpos
    work.qpos[model.joint("wrist_roll").qposadr[0]] = roll
    qids = [j.qposadr[0] for j in joints]
    dofs = [j.dofadr[0] for j in joints]
    best, best_cost = work.qpos.copy(), float("inf")
    for _ in range(80):
        mujoco.mj_forward(model, work)
        current_pitch = gripper_pitch(work, site_id)
        error = np.r_[target - work.site_xpos[site_id],
                      weight * (pitch - current_pitch)]
        cost = error @ error
        if cost < best_cost:
            best, best_cost = work.qpos.copy(), cost
        if np.linalg.norm(error[:3]) < .0005 and abs(pitch - current_pitch) < .005:
            break
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, work, jacp, jacr, site_id)
        forward = work.site_xmat[site_id].reshape(3, 3)[:, 0]
        horizontal = max(np.hypot(forward[0], forward[1]), 1e-8)
        # d(asin(forward.z))/dq, using df/dq = angular_axis cross forward.
        pitch_jac = weight * (jacr[0, dofs] * forward[1]
                              - jacr[1, dofs] * forward[0]) / horizontal
        jac = np.vstack((jacp[:, dofs], pitch_jac))
        delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.008**2 * np.eye(4), error)
        for joint, qid, step in zip(joints, qids, np.clip(delta, -0.12, 0.12)):
            work.qpos[qid] = np.clip(work.qpos[qid] + step, *joint.range)
    work.qpos[:] = best
    mujoco.mj_forward(model, work)
    return work.qpos[qids].copy(), work




def solve_point_ik(model, sim_data, site_id, joints, target, *, scratch=None, fixed=None, start=None):
    """Joint-limited damped least-squares IK for a point only (no orientation term).

    `fixed` maps qpos indices to values held during the solve (e.g. the wrist at its neutral
    angle). Returns the angles of `joints`."""
    work = mujoco.MjData(model) if scratch is None else scratch
    work.qpos[:] = sim_data.qpos
    for index, value in (fixed or {}).items():
        work.qpos[index] = value
    if start is not None:                      # continue from the previous solution: no branch flips
        work.qpos[[j.qposadr[0] for j in joints]] = start
    qids = [j.qposadr[0] for j in joints]
    dofs = [j.dofadr[0] for j in joints]
    best, best_error = work.qpos[qids].copy(), float("inf")
    for _ in range(80):
        mujoco.mj_forward(model, work)
        error = target - work.site_xpos[site_id]
        norm = float(np.linalg.norm(error))
        if norm < best_error:
            best, best_error = work.qpos[qids].copy(), norm
        if norm < .0005:
            break
        jacp = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, work, jacp, None, site_id)
        jac = jacp[:, dofs]
        delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.008**2 * np.eye(3), error)
        for joint, qid, step in zip(joints, qids, np.clip(delta, -0.12, 0.12)):
            work.qpos[qid] = np.clip(work.qpos[qid] + step, *joint.range)
    return best
