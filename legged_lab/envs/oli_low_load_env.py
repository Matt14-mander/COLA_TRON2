"""Two-hand OLI bar scene running the unmodified Phase 1 observations and actions."""

from copy import copy
import math
from types import SimpleNamespace

import torch
from isaaclab.utils import math as math_utils

from legged_lab.envs.base.locomotion_env import LocomotionEnv
from legged_lab.terrains import FLAT_TERRAINS_CFG
from legged_lab.utils.env_utils.collaboration_scene import CollaborationSceneCfg
from legged_lab.utils.env_utils.fixed_bar_attachment import FixedBarAttachmentCfg

BAR_MASS_KG = 0.5
BAR_LENGTH_M = 1.2
MAX_HUMAN_FORCE_N = 5.0
FOLLOW_SPEED_M_S = 0.12


def configure_low_load(cfg, seed):
    cfg.scene.num_envs = 1
    cfg.scene.seed = seed
    cfg.scene.max_episode_length_s = 20.0
    cfg.scene.terrain_generator = FLAT_TERRAINS_CFG.replace(num_rows=1, num_cols=1)
    cfg.noise.add_noise = False
    cfg.domain_rand.action_delay.enable = False
    events = cfg.domain_rand.events
    for name in (
        "physics_material", "add_base_mass", "randomize_coms_without_inertia",
        "reset_body_link_mass", "reset_hand_mass", "randomize_joint_gains", "push_robot",
    ):
        setattr(events, name, None)
    events.reset_base.params.update(pose_range={}, velocity_range={})
    events.reset_robot_joints.params["position_range"] = (1.0, 1.0)


class OliLowLoadEnv(LocomotionEnv):
    def __init__(self, cfg, headless, *, with_bar=True):
        self.with_bar = with_bar
        super().__init__(cfg, headless)

    def _create_scene_cfg(self):
        if not self.with_bar:
            return super()._create_scene_cfg()
        pose = self.cfg.experiment.pose_trajectory
        x, y, z = pose.left_center_xyz
        # OLI Phase 1 centers were computed at its nominal reset pose. Use
        # their separation for both anchor points instead of the G1 offsets.
        bar_z = self.cfg.scene.robot.init_state.pos[2] + z
        bar = SimpleNamespace(bar_size=(0.025, BAR_LENGTH_M, 0.025), bar_mass=BAR_MASS_KG,
                              initial_center_position=(x, 0.0, bar_z))
        self.bar_anchor_offsets = ((0.0, y, 0.0), (0.0, pose.right_center_xyz[1], 0.0))
        w, qx, qy, qz = pose.left_center_quat
        self.fixed_wrist_rotation = (w, -qx, -qy, -qz)
        scene = copy(self.cfg.scene)
        scene.bar_attachment = FixedBarAttachmentCfg(
            left_wrist_body_name="left_hand_manip", right_wrist_body_name="right_hand_manip",
            left_wrist_position=(0.0, 0.0, 0.0), right_wrist_position=(0.0, 0.0, 0.0),
            left_wrist_rotation=self.fixed_wrist_rotation,
            left_bar_position=self.bar_anchor_offsets[0], right_bar_position=self.bar_anchor_offsets[1],
        )
        cfg = CollaborationSceneCfg(scene, bar, self.physics_dt, self.step_dt, fixed_side="left")
        # The two wrist joints are the only robot-to-bar force path. Disable
        # contact on this diagnostic bar so linear momentum gives their sum.
        cfg.carried_bar.spawn.collision_props.collision_enabled = False
        return cfg

    def reset(self, env_ids):
        if self.with_bar and len(env_ids):
            bar = self.scene["carried_bar"]
            state = bar.data.default_root_state[env_ids].clone()
            state[:, :3] += self.scene.env_origins[env_ids]
            bar.write_root_state_to_sim(state, env_ids=env_ids)
        super().reset(env_ids)

    def set_low_load_command(self, vx):
        command = self.command_generator
        command.vel_command_b.zero_()
        command.vel_command_b[:, 0] = vx
        command.height_command_b.fill_(self.cfg.scene.robot.init_state.pos[2])
        pose = self.pose_command_generator
        nominal = self.cfg.experiment.pose_trajectory
        for side in ("left", "right"):
            for component in ("xyz", "quat"):
                target = getattr(pose, f"{side}_{component}")
                value = target.new_tensor(getattr(nominal, f"{side}_center_{component}"))
                if component == "quat":
                    value = torch.nn.functional.normalize(value, dim=0)
                target.copy_(value)


def bar_metrics(axis_world, velocity_before, velocity_after, mass, gravity, external_force, dt):
    """Signed elevation and world-frame resultant wrist force on the bar."""
    tilt = torch.rad2deg(torch.atan2(axis_world[2], torch.linalg.vector_norm(axis_world[:2])))
    reaction = mass * ((velocity_after - velocity_before) / dt - gravity) - external_force
    return tilt, reaction


def apply_bar_wrench(bar, force_w, torque_w):
    """Apply a world-frame wrench about the bar COM on either IsaacLab API."""
    composer = getattr(bar, "instantaneous_wrench_composer", None)
    if composer is not None:
        composer.set_forces_and_torques(
            forces=force_w.unsqueeze(1), torques=torque_w.unsqueeze(1), is_global=True,
        )
    else:
        # Older set_external_force_and_torque only accepts body-local values.
        # Replace its persistent buffer every physics step, including at zero force.
        quat_w = bar.data.root_link_quat_w
        force_b = math_utils.quat_apply_inverse(quat_w, force_w)
        torque_b = math_utils.quat_apply_inverse(quat_w, torque_w)
        bar.set_external_force_and_torque(forces=force_b.unsqueeze(1), torques=torque_b.unsqueeze(1))


class LowLoadBarProbe:
    def __init__(self, env):
        self.env = env
        self.bar = env.scene["carried_bar"]
        reference = self.bar.data.root_pos_w
        self.gravity = reference.new_tensor(env.sim.cfg.gravity)
        self.local_axis = reference.new_tensor([[0.0, 1.0, 0.0]])
        self.human_offset = self.local_axis * (-BAR_LENGTH_M / 2)
        self.anchors = reference.new_tensor(env.bar_anchor_offsets)
        self.fixed_wrist_rotation = torch.nn.functional.normalize(
            reference.new_tensor([env.fixed_wrist_rotation]), dim=-1,
        )
        self.hand_ids, _ = env.robot.find_bodies(["left_hand_manip", "right_hand_manip"], preserve_order=True)
        if len(self.hand_ids) != 2:
            raise RuntimeError("Both OLI hand_manip links must be present")
        self.target_vx = 0.0
        self.substeps = []
        self.startup = []

    def start_case(self):
        self.startup.clear()

    def _anchor_errors(self, *, fresh=False):
        bar = self.bar.data
        robot = self.env.robot
        if fresh:
            # Query PhysX after reset/FK rather than using a link pose cached
            # at the previous case's final simulation timestamp.
            self.env.sim.physics_sim_view.update_articulations_kinematic()
            hands = robot.root_physx_view.get_link_transforms()[0, self.hand_ids]
            hand_pos = hands[:, :3]
            left_quat = math_utils.convert_quat(hands[0:1, 3:7], to="wxyz")
        else:
            hand_pos = robot.data.body_link_pos_w[0, self.hand_ids]
            left_quat = robot.data.body_link_quat_w[0, self.hand_ids[:1]]
        quats = bar.root_link_quat_w.expand(2, -1).contiguous()
        anchor_world = bar.root_link_pos_w + math_utils.quat_apply(quats, self.anchors)
        gaps = torch.linalg.vector_norm(hand_pos - anchor_world, dim=-1)
        fixed_quat = math_utils.quat_mul(left_quat, self.fixed_wrist_rotation)
        fixed_rot_error = torch.rad2deg(math_utils.quat_error_magnitude(fixed_quat, bar.root_link_quat_w))[0]
        return gaps, fixed_rot_error

    def _record_startup(self, gaps, fixed_rot_error, reaction=None):
        bar = self.bar.data
        left, right = (gaps * 1000.0).tolist()
        vx, vy, vz = bar.root_com_lin_vel_w[0].tolist()
        index = len(self.startup)
        values = [left, right, float(fixed_rot_error), vx, vy, vz]
        forces = [None] * 4
        if reaction is not None:
            forces = [*reaction.tolist(), float(torch.linalg.vector_norm(reaction))]
            values.extend(forces)
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError(f"Non-finite OLI startup measurement at physics step {index}")
        self.startup.append({
            "physics_step": index, "time_s": index * self.env.physics_dt,
            "left_anchor_gap_mm": left, "right_anchor_gap_mm": right,
            "fixed_rotation_error_deg": float(fixed_rot_error),
            "bar_com_vx_m_s": vx, "bar_com_vy_m_s": vy, "bar_com_vz_m_s": vz,
            "constraint_fx_n": forces[0], "constraint_fy_n": forces[1],
            "constraint_fz_n": forces[2], "constraint_force_norm_n": forces[3],
        })

    def before_step(self):
        bar = self.bar.data
        if not self.startup:
            self._record_startup(*self._anchor_errors(fresh=True))
        self.velocity_before = bar.root_com_lin_vel_w[0].clone()
        offset = math_utils.quat_apply(bar.root_link_quat_w, self.human_offset)
        world_lever = bar.root_link_pos_w + offset - bar.root_com_pos_w
        endpoint_v = bar.root_com_lin_vel_w + torch.linalg.cross(bar.root_com_ang_vel_w, world_lever, dim=-1)
        force = torch.zeros_like(endpoint_v)
        # Gentle forward velocity servo at the simulated human's end.
        force[:, 0] = torch.clamp(25.0 * (self.target_vx - endpoint_v[:, 0]),
                                  -MAX_HUMAN_FORCE_N, MAX_HUMAN_FORCE_N)
        self.applied_force = force[0]
        torque = torch.linalg.cross(world_lever, force, dim=-1)
        apply_bar_wrench(self.bar, force, torque)

    def after_step(self):
        bar = self.bar.data
        axis = math_utils.quat_apply(bar.root_link_quat_w, self.local_axis)[0]
        tilt, reaction = bar_metrics(
            axis, self.velocity_before, bar.root_com_lin_vel_w[0], BAR_MASS_KG,
            self.gravity, self.applied_force, self.env.physics_dt,
        )
        anchor_gap, fixed_rot_error = self._anchor_errors()
        if len(self.startup) <= 8:
            self._record_startup(anchor_gap, fixed_rot_error, reaction)
        self.substeps.append(torch.cat((
            tilt.reshape(1), reaction, torch.linalg.vector_norm(reaction).reshape(1),
            self.applied_force[:1], anchor_gap,
        )))
