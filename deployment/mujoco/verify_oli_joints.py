"""Verify the OLI joint profile and waist closure against the pinned assets."""

import ctypes
import itertools
import os
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from pxr import Gf, Usd, UsdPhysics

from deployment.mujoco.oli_waist import OliWaistKinematics, VERIFIED_PR_LIMIT, WAIST_AB, WAIST_PR
from legged_lab.assets.oli import (
    OLI_JOINT_NAMES, OLI_MODEL_DIR, OLI_MODEL_SIGN, OLI_MODEL_ZERO_RAD,
    OLI_NOMINAL_POS_RAD, OLI_USD_AXIS_OVERRIDES,
)


def native_path(path):
    resolved = str(path.resolve(strict=True))
    if os.name != "nt" or resolved.isascii():
        return resolved
    buffer = ctypes.create_unicode_buffer(32768)
    size = ctypes.windll.kernel32.GetShortPathNameW(resolved, buffer, len(buffer))
    if not 0 < size < len(buffer) or not buffer.value.isascii():
        raise OSError("MuJoCo requires an ASCII model path on this Windows installation")
    return buffer.value


def verify_joint_coordinates(model):
    urdf = ET.parse(OLI_MODEL_DIR / "urdf/HU_D04_01.urdf")
    joints = {j.attrib["name"]: j for j in urdf.findall("joint") if j.get("type") == "revolute"}
    stage = Usd.Stage.Open(str(OLI_MODEL_DIR / "usd/HU_D04_01.usd"))
    usd_joints = {p.GetName(): UsdPhysics.RevoluteJoint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    if len(OLI_JOINT_NAMES) != 31 or set(OLI_JOINT_NAMES) != joints.keys() or joints.keys() != usd_joints.keys():
        raise RuntimeError("Joint profile, URDF and USD joint names disagree")

    units = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}
    for name in OLI_JOINT_NAMES:
        joint = model.joint(name)
        axis = np.fromstring(joints[name].find("axis").attrib["xyz"], sep=" ")
        axis /= np.linalg.norm(axis)
        usd = usd_joints[name]
        frame = Gf.Rotation(Gf.Quatd(usd.GetLocalRot1Attr().Get()))
        axis_token = usd.GetAxisAttr().Get()
        if not axis_token and name in OLI_USD_AXIS_OVERRIDES:
            # The pinned USD authors an empty token for these two axes. Check
            # the intended X joint frame; confirm or author X in the Isaac asset.
            print(f"USD {name}: empty axis token, checking intended X frame")
            axis_token = OLI_USD_AXIS_OVERRIDES[name]
        usd_axis = frame.TransformDir(Gf.Vec3d(*units[axis_token]))
        np.testing.assert_allclose(axis, joint.axis * OLI_MODEL_SIGN[name], atol=1e-5)
        np.testing.assert_allclose(axis, usd_axis, atol=1e-5)
        np.testing.assert_allclose(model.qpos0[joint.qposadr[0]], OLI_MODEL_ZERO_RAD[name], atol=1e-10)
        limit = joints[name].find("limit").attrib
        lower, upper = joint.range
        nominal = OLI_NOMINAL_POS_RAD[name]
        if not max(float(limit["lower"]), lower) <= nominal <= min(float(limit["upper"]), upper):
            raise ValueError(f"Nominal position outside model limits: {name}")
    print("Joint profile: 31 names, signed axes, MJCF reference zeros and nominal limits verified")


def verify_waist(model):
    driven_joints = {int(joint_id) for joint_id in model.actuator_trnid[:, 0]}
    if not all(model.joint(name).id in driven_joints for name in WAIST_AB) or any(
        model.joint(name).id in driven_joints for name in WAIST_PR
    ):
        raise RuntimeError("Expected A/B actuators and passive waist roll/pitch joints")

    waist = OliWaistKinematics(model)
    np.testing.assert_allclose(waist.pr_to_ab([0., 0.]), [0., 0.], atol=1e-8)
    grid = np.linspace(-VERIFIED_PR_LIMIT, VERIFIED_PR_LIMIT, 5)
    max_error = 0.0
    max_condition = 0.0
    for point in itertools.product(grid, repeat=2):
        pr = np.array(point)
        ab = waist.pr_to_ab(pr)
        max_error = max(max_error, float(np.max(np.abs(waist.ab_to_pr(ab) - pr))))
        # One-sided difference into the validated box at its boundary.
        jacobian = np.column_stack([
            (waist.pr_to_ab(pr + delta) - ab) / delta[index]
            for index, delta in enumerate(np.diag(np.where(pr > 0, -1e-5, 1e-5)))
        ])
        max_condition = max(max_condition, float(np.linalg.cond(jacobian)))
    if max_error > 1e-7 or max_condition > 10:
        raise RuntimeError(f"Waist grid verification failed: {max_error=}, {max_condition=}")
    near_zero = np.column_stack([(waist.pr_to_ab(delta) - waist.pr_to_ab(-delta)) / 2e-5
                                 for delta in np.eye(2) * 1e-5])
    np.testing.assert_array_equal(np.sign(near_zero), [[1, -1], [-1, -1]])
    print("Neutral d(A,B)/d(roll,pitch):\n", near_zero)
    print(f"Waist: 25 poses; max round-trip error {max_error:.3g} rad, max Jacobian condition {max_condition:.3g}")


if __name__ == "__main__":
    model = mujoco.MjModel.from_xml_path(native_path(OLI_MODEL_DIR / "xml/HU_D04_01.xml"))
    verify_joint_coordinates(model)
    verify_waist(model)
