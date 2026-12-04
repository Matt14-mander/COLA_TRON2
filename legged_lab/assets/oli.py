"""Joint coordinates for the pinned LimX HU_D04_01 simulation assets."""

from legged_lab.assets import COLA_ASSET_DIR

OLI_MODEL_DIR = COLA_ASSET_DIR / "oli/humanoid-description/HU_D04_description"

_LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
_ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_yaw", "wrist_pitch", "wrist_roll")

OLI_POLICY_JOINT_NAMES = (
    *(f"left_{joint}_joint" for joint in _LEG),
    *(f"right_{joint}_joint" for joint in _LEG),
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    *(f"left_{joint}_joint" for joint in _ARM),
    *(f"right_{joint}_joint" for joint in _ARM),
)
OLI_HELD_JOINT_NAMES = ("head_yaw_joint", "head_pitch_joint")
OLI_JOINT_NAMES = OLI_POLICY_JOINT_NAMES + OLI_HELD_JOINT_NAMES

# q_policy = sign * (q_native - zero_rad). Positive follows the model's
# authored right-handed axis, including the mirrored hip pitch axes.
OLI_MODEL_ZERO_RAD = dict.fromkeys(OLI_JOINT_NAMES, 0.0)
OLI_MODEL_SIGN = dict.fromkeys(OLI_JOINT_NAMES, 1)
# The pinned USD has empty axis tokens for these hip frames. Use these
# explicit tokens when preparing the Isaac asset, leaving the submodule intact.
OLI_USD_AXIS_OVERRIDES = {"left_hip_pitch_joint": "X", "right_hip_pitch_joint": "X"}

# Nominal starting point for COLA simulation, separate from model zero.
# Based on LimX walking offsets, subject to foot/grasp calibration.
OLI_NOMINAL_POS_RAD = dict(zip(OLI_JOINT_NAMES, (
    -0.15, 0.0, -0.05, 0.30, -0.16, 0.0,
    -0.15, 0.0,  0.05, 0.30, -0.16, 0.0,
    0.0, 0.0, 0.0,
    0.10,  0.10, -0.20, -0.20, 0.0, 0.0, 0.0,
    0.10, -0.10,  0.20, -0.20, 0.0, 0.0, 0.0,
    0.0, 0.0,
), strict=True))
