"""World-frame rigid-bar forces across IsaacLab versions."""

from isaaclab.utils import math as math_utils


def apply_bar_wrench(bar, force_w, torque_w):
    """Stage a world-frame wrench about the bar's center of mass."""
    composer = getattr(bar, "instantaneous_wrench_composer", None)
    if composer is not None:
        composer.set_forces_and_torques(
            forces=force_w.unsqueeze(1), torques=torque_w.unsqueeze(1), is_global=True,
        )
    else:
        # The legacy API accepts link-frame inputs and keeps them until replaced.
        quat_w = bar.data.root_link_quat_w
        force_b = math_utils.quat_apply_inverse(quat_w, force_w)
        torque_b = math_utils.quat_apply_inverse(quat_w, torque_w)
        bar.set_external_force_and_torque(forces=force_b.unsqueeze(1), torques=torque_b.unsqueeze(1))
