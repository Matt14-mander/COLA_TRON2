"""SFYG Phase 1 with ten leg actions and a PD-held arm."""

import torch
from isaaclab.managers import RewardTermCfg

import legged_lab.mdp as mdp
from legged_lab.assets.tron2.sfyg import (
    SFYG_COLA_ACTION_CLIP, SFYG_COLA_ACTION_SCALE, SFYG_COLA_HEIGHT_OFFSETS,
    SFYG_LEG_JOINTS, load_profile, make_sfyg_asset,
)
from legged_lab.envs.base.common_config import LocomotionExperimentCfg, TerminationObservationCfg
from legged_lab.envs.base.locomotion_config import LocomotionEnvCfg
from legged_lab.envs.base.locomotion_env import LocomotionEnv
from legged_lab.envs.base.reward_config import Phase1RewardCfg
from legged_lab.envs.g1.phase_1_locomotion_config import Phase1LocomotionAgentCfg
from legged_lab.envs.tron2.config import SFYGRewards
from legged_lab.mdp.commands import UniformVelocityHeightCommand
from legged_lab.terrains import FLAT_TERRAINS_CFG, PHASE1_TERRAINS_CFG

SFYG_BASE_TASK = "tron2_sfyg_phase_1_base"
SFYG_COLA_TASK = "tron2_sfyg_phase_1_cola"
SFYG_FEET_PATTERN = "ankle_pitch_[LR]_Link"
SFYG_KNEE_PATTERN = "knee_[LR]_Link"


class SfygBaseCommand(UniformVelocityHeightCommand):
    def __init__(self, cfg, env):
        self.external_command = None
        super().__init__(cfg, env)

    @property
    def command(self):
        if self.external_command is not None:
            return self.external_command.expand(self.num_envs, -1)
        return super().command


class SfygBaseLocomotionEnv(LocomotionEnv):
    velocity_command_type = SfygBaseCommand

    def _create_pose_command_generator(self):
        return None

    def set_base_command(self, command):
        """Hold [vx, vy, wz, h] across resamples and resets until set again."""
        generator = self.command_generator
        values = torch.as_tensor(command, device=self.device, dtype=generator.vel_command_b.dtype)
        if values.shape != (4,) or not torch.isfinite(values).all() or values[3] <= 0:
            raise ValueError("Expected finite [vx, vy, wz, h] with a positive base height")
        generator.external_command = values.clone()

    def action_targets(self, actions):
        targets = super().action_targets(actions)
        limits = self.robot.data.soft_joint_pos_limits[:, self.policy_joint_ids]
        targets[:, self.policy_joint_ids] = targets[:, self.policy_joint_ids].clamp(
            min=limits[..., 0], max=limits[..., 1]
        )
        return targets


def use_full_base_commands(cfg):
    """Enable small lateral/yaw commands and a 6 cm height span after the forward pilot."""
    height = cfg.scene.robot.init_state.pos[2]
    ranges = cfg.commands.ranges
    ranges.lin_vel_x = (-0.25, 0.45)
    ranges.lin_vel_y = (-0.12, 0.12)
    ranges.ang_vel_z = (-0.35, 0.35)
    ranges.height = (height - 0.06, height)


def _configure_pilot(cfg, profile):
    cfg.scene.terrain_generator = FLAT_TERRAINS_CFG.replace(num_rows=1, num_cols=1)
    cfg.robot.action_scale = profile["action_scale"]
    cfg.normalization.clip_actions = 5.0

    height = cfg.scene.robot.init_state.pos[2]
    cfg.commands.heading_command = False
    cfg.commands.ranges.heading = None
    cfg.commands.ranges.lin_vel_x = (0.20, 0.45)
    cfg.commands.ranges.lin_vel_y = (0.0, 0.0)
    cfg.commands.ranges.ang_vel_z = (0.0, 0.0)
    cfg.commands.ranges.height = (height, height)

    cfg.reward = SFYGRewards()
    cfg.reward.hand_position = None
    cfg.reward.hand_orientation = None
    cfg.reward.track_velocity.weight = 2.0
    cfg.reward.track_velocity.params["std"] = 0.25
    cfg.reward.stillness = RewardTermCfg(
        func=mdp.zero_velocity_command_stillness_reward, weight=0.25, params={"std": 0.5},
    )

    events = cfg.domain_rand.events
    events.physics_material = None
    events.add_base_mass = None
    events.randomize_coms_without_inertia = None
    events.reset_body_link_mass = None
    events.reset_hand_mass = None
    events.randomize_joint_gains = None
    events.push_robot = None
    events.reset_base.params.update(pose_range={}, velocity_range={})
    events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    cfg.domain_rand.action_delay.enable = False
    cfg.noise.add_noise = False


def _configure_cola(cfg, profile):
    # Keep the released velocity ranges, standing probability and resampling.
    cfg.scene.terrain_generator = PHASE1_TERRAINS_CFG
    height = cfg.scene.robot.init_state.pos[2]
    # SFYG's nominal height is 0.695 m and its flat-foot reach is about 0.707 m.
    cfg.commands.ranges.height = tuple(height + offset for offset in SFYG_COLA_HEIGHT_OFFSETS)
    cfg.robot.action_scale = SFYG_COLA_ACTION_SCALE
    cfg.normalization.clip_actions = SFYG_COLA_ACTION_CLIP

    reward = Phase1RewardCfg()
    for name in (
        "upper_body_ee_left_quat_reward", "upper_body_ee_right_quat_reward",
        "upper_body_ee_left_xyz_quat_reward", "upper_body_ee_right_xyz_quat_reward",
        "joint_deviation_arms", "joint_deviation_waist_yaw",
        "waist_roll_zero_position_penalty", "waist_roll_position_jitter_penalty",
    ):
        setattr(reward, name, None)
    reward.body_orientation_l2.params["asset_cfg"].body_names = ["base_Link"]
    reward.undesired_contacts.params["sensor_cfg"].body_names = cfg.robot.terminate_contacts_body_names
    for name in ("fly", "feet_air_time", "feet_slide", "feet_force", "feet_stumble"):
        getattr(reward, name).params["sensor_cfg"].body_names = list(profile["feet_body_names"])
    for name in ("feet_slide", "feet_too_near", "feet_too_far", "feet_orientation"):
        getattr(reward, name).params["asset_cfg"].body_names = list(profile["feet_body_names"])
    for name in ("knees_too_near", "knees_too_far"):
        getattr(reward, name).params["asset_cfg"].body_names = [SFYG_KNEE_PATTERN]
    for name in ("ankle_action_rate_l2", "ankle_pos_limits"):
        getattr(reward, name).params["asset_cfg"].joint_names = ["ankle_pitch_[LR]_Joint"]
    reward.joint_deviation_hip.params["asset_cfg"].joint_names = ["proximal_(roll|yaw)_[LR]_Joint"]
    cfg.reward = reward

    events = cfg.domain_rand.events
    events.add_base_mass.params["asset_cfg"].body_names = ["base_Link"]
    events.randomize_coms_without_inertia.params["asset_cfg"].body_names = ["base_Link"]
    events.reset_body_link_mass.params["asset_cfg"].body_names = ["proximal_(pitch|roll|yaw)_[LR]_Link"]
    events.reset_hand_mass.params["asset_cfg"].body_names = ["gripper_base_Link"]
    events.randomize_joint_gains.params["asset_cfg"].joint_names = list(SFYG_LEG_JOINTS)
    # Scaling absolute joint angles would displace the nominal +/-pi hip yaw.
    events.reset_robot_joints.params["position_range"] = (1.0, 1.0)


def make_sfyg_base_configs(*, cola=False):
    profile = load_profile()
    cfg = LocomotionEnvCfg()
    cfg.experiment = LocomotionExperimentCfg(
        termination_observation=TerminationObservationCfg(
            robot_contact_force_threshold=1.0, feet_contact_force_threshold=0.5, object_min_height=None,
        ),
        pose_trajectory=None,
    )
    cfg.scene.robot = make_sfyg_asset()
    cfg.scene.terrain_type = "generator"
    cfg.scene.height_scanner.prim_body_name = "base_Link"
    cfg.robot.policy_joint_names = list(SFYG_LEG_JOINTS)
    cfg.robot.feet_body_names = list(profile["feet_body_names"])
    cfg.robot.terminate_contacts_body_names = [f"^(?!{SFYG_FEET_PATTERN}$).*$"]
    if cola:
        _configure_cola(cfg, profile)
        task = SFYG_COLA_TASK
    else:
        _configure_pilot(cfg, profile)
        task = SFYG_BASE_TASK

    agent = Phase1LocomotionAgentCfg(
        experiment_name=task, wandb_project=task,
    )
    if cola:
        agent.max_iterations = 10000
    else:
        agent.save_interval = 50
    return cfg, agent
