"""Offline waist kinematics derived from the stock HU_D04_01 MJCF."""

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

WAIST_PR = ("waist_roll_joint", "waist_pitch_joint")
WAIST_AB = ("waist_A_joint", "waist_B_joint")
VERIFIED_PR_LIMIT = 0.20
CLOSURE_TOL_M = 1e-9


class OliWaistKinematics:
    """Solve the two rod closures on the assembly branch near model zero."""

    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.pr = tuple(model.joint(name).id for name in WAIST_PR)
        self.ab = tuple(model.joint(name).id for name in WAIST_AB)
        self.rods = tuple(int(model.joint(f"waist_{side}_rod_joint").qposadr[0]) for side in "AB")
        self.equalities = tuple(model.equality(f"waist_connect_{side}").id for side in "AB")

    def _solve(self, fixed_ids, fixed_angles, moving_ids):
        fixed_angles = np.asarray(fixed_angles, dtype=float)
        if fixed_angles.shape != (2,) or not np.isfinite(fixed_angles).all():
            raise ValueError("Expected two finite angles in radians")
        lower, upper = self.model.jnt_range[list(fixed_ids)].T
        if np.any(fixed_angles < lower) or np.any(fixed_angles > upper):
            raise ValueError("Fixed angles exceed MJCF limits")
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.model.jnt_qposadr[list(fixed_ids)]] = fixed_angles
        moving_qpos = self.model.jnt_qposadr[list(moving_ids)]
        lower, upper = self.model.jnt_range[list(moving_ids)].T

        def closure(values):
            self.data.qpos[moving_qpos] = values[:2]
            for address, rotvec in zip(self.rods, values[2:].reshape(2, 3)):
                quaternion = Rotation.from_rotvec(rotvec).as_quat()
                self.data.qpos[address:address + 4] = quaternion[[3, 0, 1, 2]]
            mujoco.mj_fwdPosition(self.model, self.data)
            rows = (self.data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & np.isin(
                self.data.efc_id, self.equalities
            )
            residual = self.data.efc_pos[rows]
            if residual.shape != (6,):
                raise RuntimeError("Expected two active three-component waist closures")
            return residual

        result = least_squares(
            closure, np.zeros(8),
            bounds=(np.r_[lower, [-np.inf] * 6], np.r_[upper, [np.inf] * 6]),
            gtol=1e-13, ftol=1e-13, xtol=1e-13, max_nfev=150,
        )
        if np.max(np.abs(closure(result.x))) > CLOSURE_TOL_M:
            raise ValueError("Waist closures have no converged solution on the local branch")
        return result.x[:2]

    def pr_to_ab(self, roll_pitch):
        """Map model (roll, pitch) to MJCF motor (A, B), all in radians."""
        if np.any(np.abs(roll_pitch) > VERIFIED_PR_LIMIT):
            raise ValueError("Waist angles outside the local verification box")
        return self._solve(self.pr, roll_pitch, self.ab)

    def ab_to_pr(self, motor_ab):
        """Map MJCF motor (A, B) to model (roll, pitch), all in radians."""
        roll_pitch = self._solve(self.ab, motor_ab, self.pr)
        if np.any(np.abs(roll_pitch) > VERIFIED_PR_LIMIT + 1e-8):
            raise ValueError("Waist angles outside the local verification box")
        return roll_pitch
