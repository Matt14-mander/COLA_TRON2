"""Runtime USD correction for the SFYG hip-pitch joints."""

from isaaclab import sim as sim_utils
from isaaclab.sim.utils import clone
from pxr import Usd, UsdPhysics


@clone
def spawn_sfyg(prim_path, cfg, translation=None, orientation=None, **kwargs):
    prim = sim_utils.spawn_from_usd(
        prim_path, cfg.replace(activate_contact_sensors=False), translation, orientation, **kwargs
    )
    joints = {
        child.GetName(): UsdPhysics.RevoluteJoint(child)
        for child in Usd.PrimRange(prim)
        if child.IsA(UsdPhysics.RevoluteJoint)
    }
    for name in ("proximal_pitch_L_Joint", "proximal_pitch_R_Joint"):
        # The joint's authored local frame rotates X onto the URDF pitch axis.
        if not joints[name].GetAxisAttr().Set("X"):
            raise RuntimeError(f"Could not author the USD axis for {name}")
    return prim
