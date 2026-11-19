"""Reachable-workspace map for the SO-101, built from the MuJoCo model.

Commanded points the arm cannot reach make the IK return best-effort solutions that flip
between branches (recorded: 82 deg in one 33 ms frame, 660 deg/s joint speeds), and the tip then
lags the hand. This pulls every target smoothly to the nearest reachable point first.

Geometry: pan turns about a vertical axis; with the wrist at its neutral angle the tip's
reach in the arm's plane (radius r from the pan axis, height z) depends on lift and elbow only,
so a 2D (r, z) mask captures it. A safety margin keeps targets off the fully stretched or
folded poses, where the Jacobian is singular.
"""
import mujoco
import numpy as np
from scipy import ndimage


class ReachableWorkspace:
    def __init__(self, model, site_id, joints, qids, wrist_ref, roll=0., margin_m=.02,
                 min_z_m=.02, pan_margin_deg=4., cell_m=.005, step_deg=1.):
        data = mujoco.MjData(model)
        self.axis = self._pan_axis(model, data, site_id, qids)
        lift, elbow = joints[1], joints[2]
        pts = []
        for lq in np.radians(np.arange(*np.degrees(lift.range), step_deg)):
            for eq in np.radians(np.arange(*np.degrees(elbow.range), step_deg)):
                data.qpos[qids] = [0., lq, eq, wrist_ref, roll]
                mujoco.mj_forward(model, data)
                tip = data.site_xpos[site_id]
                pts.append((np.hypot(tip[0] - self.axis[0], tip[1] - self.axis[1]), tip[2]))
        pts = np.array(pts)
        self.cell = cell_m
        self.r0, self.z0 = 0., pts[:, 1].min() - .05
        nr = int(np.ceil((pts[:, 0].max() + .05) / cell_m))
        nz = int(np.ceil((pts[:, 1].max() + .05 - self.z0) / cell_m))
        mask = np.zeros((nr, nz), bool)
        mask[np.clip((pts[:, 0] / cell_m).astype(int), 0, nr - 1),
             np.clip(((pts[:, 1] - self.z0) / cell_m).astype(int), 0, nz - 1)] = True
        mask = ndimage.binary_closing(mask, iterations=2)
        mask = ndimage.binary_fill_holes(mask)
        inside = ndimage.distance_transform_edt(mask) * cell_m
        zs = self.z0 + (np.arange(nz) + .5) * cell_m
        self.safe = (inside >= margin_m) & (zs[None, :] >= min_z_m)
        # nearest safe cell for every cell: constant-time projection
        self._nearest = ndimage.distance_transform_edt(~self.safe, return_distances=False,
                                                       return_indices=True)
        # Smooth signed distance to the safe set (positive outside, in cells): projecting along its
        # gradient is continuous, where snapping to the nearest grid cell staircases by a cell or two.
        sdf = ndimage.distance_transform_edt(~self.safe) - ndimage.distance_transform_edt(self.safe)
        self._sdf = ndimage.gaussian_filter(sdf, 2.)
        self._gr, self._gz = np.gradient(self._sdf)
        self.pan_limit = float(min(abs(joints[0].range[0]), joints[0].range[1])) - np.radians(pan_margin_deg)
        self.nr, self.nz = nr, nz

    @staticmethod
    def _pan_axis(model, data, site_id, qids):
        tips = []
        for pan in (0., .6, -.6):
            data.qpos[qids] = [pan, -.7, .5, 0., 0.]
            mujoco.mj_forward(model, data)
            tips.append(data.site_xpos[site_id][:2].copy())
        p0, p1, p2 = tips
        A = 2 * np.array([p1 - p0, p2 - p0])
        b = np.array([p1 @ p1 - p0 @ p0, p2 @ p2 - p0 @ p0])
        return np.linalg.solve(A, b)

    def _cell(self, r, z):
        return (int(np.clip(r / self.cell, 0, self.nr - 1)),
                int(np.clip((z - self.z0) / self.cell, 0, self.nz - 1)))

    def clamp(self, target):
        """Return (reachable target, distance moved in metres)."""
        target = np.asarray(target, float)
        dx, dy = target[0] - self.axis[0], target[1] - self.axis[1]
        r, theta = np.hypot(dx, dy), np.arctan2(dy, dx)
        theta_c = float(np.clip(theta, -self.pan_limit, self.pan_limit))
        r_c, z_c = r, target[2]
        for _ in range(8):                               # follow the distance gradient to the boundary
            coords = [[r_c / self.cell - .5], [(z_c - self.z0) / self.cell - .5]]
            d = ndimage.map_coordinates(self._sdf, coords, order=1, mode='nearest')[0]
            if d <= 0:
                break
            gr = ndimage.map_coordinates(self._gr, coords, order=1, mode='nearest')[0]
            gz = ndimage.map_coordinates(self._gz, coords, order=1, mode='nearest')[0]
            norm = np.hypot(gr, gz)
            if norm < 1e-6:
                break
            r_c -= d * gr / norm * self.cell
            z_c -= d * gz / norm * self.cell
        if not self.safe[self._cell(r_c, z_c)]:         # fallback: nearest safe cell
            ni, nj = self._nearest[0][self._cell(r_c, z_c)], self._nearest[1][self._cell(r_c, z_c)]
            r_c, z_c = (ni + .5) * self.cell, self.z0 + (nj + .5) * self.cell
        out = np.array([self.axis[0] + r_c * np.cos(theta_c), self.axis[1] + r_c * np.sin(theta_c), z_c])
        return out, float(np.linalg.norm(out - target))

    def z_bounds(self, r):
        """(lowest, highest) safe height at radius r."""
        col = self.safe[int(np.clip(r / self.cell, 0, self.nr - 1))]
        idx = np.flatnonzero(col)
        if not len(idx):
            return None
        return self.z0 + idx[0] * self.cell, self.z0 + (idx[-1] + 1) * self.cell
