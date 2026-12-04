"""Isaac articulation for the pinned OLI model."""

import xml.etree.ElementTree as ET

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
import isaaclab.sim as sim_utils
from isaaclab.sim.utils import clone
from pxr import Usd, UsdPhysics

from legged_lab.assets.oli import (
    OLI_JOINT_NAMES, OLI_MODEL_DIR, OLI_NOMINAL_POS_RAD, OLI_USD_AXIS_OVERRIDES,
)

OLI_PHASE1_ROOT_HEIGHT = 0.90
OLI_PHASE1_POS_RAD = OLI_NOMINAL_POS_RAD | {
    f"{side}_{joint}_joint": angle
    for side in ("left", "right")
    for joint, angle in (("shoulder_pitch", -0.30), ("elbow", -0.80))
}


@clone
def spawn_oli(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Author valid hip-axis tokens on the source prim before replication."""
    # The outer clone wrapper activates contact sensors after the edits.
    prim = sim_utils.spawn_from_usd(
        prim_path, cfg.replace(activate_contact_sensors=False), translation, orientation, **kwargs
    )
    joints = {
        child.GetName(): UsdPhysics.RevoluteJoint(child)
        for child in Usd.PrimRange(prim)
        if child.IsA(UsdPhysics.RevoluteJoint)
    }
    for name, axis in OLI_USD_AXIS_OVERRIDES.items():
        if not joints[name].GetAxisAttr().Set(axis):
            raise RuntimeError(f"Could not author the OLI joint axis for {name}")
    return prim


def make_oli_phase1_asset():
    urdf = OLI_MODEL_DIR / "urdf/HU_D04_01.urdf"
    usd = OLI_MODEL_DIR / "usd/HU_D04_01.usd"
    if not urdf.is_file() or not usd.is_file():
        raise FileNotFoundError("Initialize the OLI asset: git submodule update --init -- assets/oli/humanoid-description")
    limits = {
        joint.attrib["name"]: joint.find("limit").attrib
        for joint in ET.parse(urdf).findall("joint") if joint.get("type") == "revolute"
    }
    if limits.keys() != set(OLI_JOINT_NAMES):
        raise ValueError("Pinned OLI URDF does not match the 31-axis joint contract")
    # LimX HU_D04_01 walking-controller gains in virtual joint coordinates.
    kp, kd = {}, {}
    for name in OLI_JOINT_NAMES:
        if "_hip_" in name or "_knee_" in name:
            kp[name], kd[name] = 139.41, 17.75
        elif "_ankle_" in name or name.startswith("waist_"):
            kp[name], kd[name] = 93.65, 11.92
        elif "_shoulder_" in name or "_elbow_" in name:
            kp[name], kd[name] = 87.51, 11.14
        else:
            kp[name], kd[name] = 15.12, 1.93

    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            func=spawn_oli,
            usd_path=str(usd),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False, retain_accelerations=False,
                linear_damping=0.0, angular_damping=0.0,
                max_linear_velocity=1000.0, max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=4, solver_velocity_iteration_count=1,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, OLI_PHASE1_ROOT_HEIGHT),
            joint_pos=OLI_PHASE1_POS_RAD, joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=0.80,
        actuators={"body": ImplicitActuatorCfg(
            joint_names_expr=list(OLI_JOINT_NAMES),
            effort_limit_sim={name: float(limits[name]["effort"]) for name in OLI_JOINT_NAMES},
            velocity_limit_sim={name: float(limits[name]["velocity"]) for name in OLI_JOINT_NAMES},
            stiffness=kp, damping=kd,
        )},
    )
