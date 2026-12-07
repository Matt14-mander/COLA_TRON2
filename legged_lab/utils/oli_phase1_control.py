"""Four-value commands for OLI Phase 1 with a fixed two-hand carry target."""

import math

def base_command_values(command):
    """Validate [vx, vy, wz, h] in SI units and return scalar values."""
    vx, vy, wz, height = map(float, command)
    if not all(math.isfinite(value) for value in (vx, vy, wz, height)) or height <= 0:
        raise ValueError("Expected finite [vx, vy, wz, h] with h > 0")
    return vx, vy, wz, height


class OliPhase1Control:
    """Write a yaw-frame velocity and world-Z height command before observation."""

    def __init__(self, env):
        from torch.nn.functional import normalize

        self.base = env.command_generator
        self.hands = env.pose_command_generator
        nominal = env.cfg.experiment.pose_trajectory
        self.center_xyz = self.hands.left_xyz.new_tensor(
            [nominal.left_center_xyz, nominal.right_center_xyz]
        )
        self.center_quat = normalize(
            self.hands.left_quat.new_tensor([nominal.left_center_quat, nominal.right_center_quat]),
            dim=1,
        )

    def set_command(self, command):
        """Apply the same [vx, vy, wz, h] to the OLI environments and hold the hand targets."""
        vx, vy, wz, height = base_command_values(command)
        self.base.vel_command_b[:] = self.base.vel_command_b.new_tensor([vx, vy, wz])
        self.base.height_command_b.fill_(height)
        self.hands.left_xyz[:], self.hands.right_xyz[:] = self.center_xyz
        self.hands.left_quat[:], self.hands.right_quat[:] = self.center_quat
