"""OLI Phase 2 teacher scenes and the earlier low-load configuration."""

import math

from isaaclab.utils import configclass

from legged_lab.assets.oli import OLI_POLICY_JOINT_NAMES
from legged_lab.assets.oli_isaac import OLI_PHASE1_ROOT_HEIGHT, make_oli_phase1_asset
from legged_lab.envs.g1.phase_2_teacher_left_fixed_bar_config import (
    Phase2TeacherLeftFixedBarAgentCfg,
    Phase2TeacherLeftFixedBarEnvCfg,
)
from legged_lab.envs.g1.phase_2_teacher_no_object_config import Phase2TeacherNoObjectEnvCfg
from legged_lab.terrains import FLAT_TERRAINS_CFG
from legged_lab.utils.env_utils.fixed_bar_attachment import FixedBarAttachmentCfg

OLI_PHASE2_TASK = "oli_phase_2_teacher_fixed_bar"

# FK of the official hand_manip links after reset_joints_by_scale applies the
# asset's 0.8 soft limit factor (not the unclipped Phase 1 reference pose).
LEFT_XYZ = (0.314066150, 0.282899949, 0.083588998)
RIGHT_XYZ = (0.314066150, -0.282899949, 0.083588998)
LEFT_QUAT = (0.957495455, 0.154952784, 0.242176678, -0.023292589)
RIGHT_QUAT = (0.957495455, -0.154952784, 0.242176678, 0.023292589)


def _configure_oli_robot(cfg):
    cfg.scene.robot = make_oli_phase1_asset()
    cfg.scene.height_scanner.prim_body_name = "waist_pitch_link"
    cfg.robot.policy_joint_names = OLI_POLICY_JOINT_NAMES
    cfg.robot.terminate_contacts_body_names = ["^(?!.*(ankle|hand|contact_foot)).*$"]
    cfg.commands.debug_vis = cfg.pose_commands.debug_vis = False

    grasp = cfg.experiment.grasp
    grasp.left_palm_xyz, grasp.right_palm_xyz = LEFT_XYZ, RIGHT_XYZ
    grasp.left_palm_quat, grasp.right_palm_quat = LEFT_QUAT, RIGHT_QUAT

    reward = cfg.reward
    reward.body_orientation_l2.params["asset_cfg"].body_names = ["waist_pitch_link"]
    reward.undesired_contacts.params["sensor_cfg"].body_names = "(?!.*(ankle|hand|wrist|contact_foot).*).*"
    for side in ("left", "right"):
        for kind in ("quat", "xyz_quat"):
            params = getattr(reward, f"loose_upper_body_ee_{side}_{kind}_reward").params
            params["asset_cfg"].body_names = [f"{side}_hand_manip"]
            if "wrist_to_palm_position" in params:
                params["wrist_to_palm_position"] = (0.0, 0.0, 0.0)

    events = cfg.domain_rand.events
    events.add_base_mass.params["asset_cfg"].body_names = ["waist_pitch_link"]
    events.randomize_coms_without_inertia.params["asset_cfg"].body_names = ["waist_pitch_link"]
    if events.reset_hand_mass is not None:
        events.reset_hand_mass.params["asset_cfg"].body_names = ["(left|right)_wrist_roll_link"]


def _configure_oli_bar_attachment(cfg):
    """Use the OLI reset hand frames with either side welded to the centered bar."""
    lw, lx, ly, lz = LEFT_QUAT
    rw, rx, ry, rz = RIGHT_QUAT
    cfg.scene.bar_attachment = FixedBarAttachmentCfg(
        fixed_side=cfg.fixed_bar_side,
        left_wrist_body_name="left_hand_manip", right_wrist_body_name="right_hand_manip",
        left_wrist_position=(0.0, 0.0, 0.0), right_wrist_position=(0.0, 0.0, 0.0),
        left_wrist_rotation=(lw, -lx, -ly, -lz), right_wrist_rotation=(rw, -rx, -ry, -rz),
        left_bar_position=(0.0, LEFT_XYZ[1], 0.0), right_bar_position=(0.0, RIGHT_XYZ[1], 0.0),
    )


@configclass
class OliPhase2TrainEnvCfg(Phase2TeacherLeftFixedBarEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_oli_robot(self)
        self.scene.terrain_generator = FLAT_TERRAINS_CFG
        self.scene.bar_collision_enabled = False

        height = OLI_PHASE1_ROOT_HEIGHT
        bar_z = height + LEFT_XYZ[2]
        motion = self.experiment.support_motion
        motion.no_object_height_command = height
        motion.bar_height_command_offset = -LEFT_XYZ[2]
        motion.bar_height_command_range = (height - 0.04, height + 0.04)
        motion.planar_velocity_noise = 0.0
        motion.angular_velocity_noise = 0.0
        self.support_height_control.corrected_height_range = (bar_z - 0.04, bar_z + 0.04)

        self.commands.heading_command = False
        self.commands.ranges.heading = None
        self.commands.ranges.lin_vel_x = (0.20, 0.45)
        self.commands.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.ranges.height = (height, height)
        self.commands.ranges.link_height = (bar_z - 0.025, bar_z + 0.025)

        bar = self.bar_controller
        bar.bar_size = (0.025, 1.2, 0.025)
        bar.bar_mass = 0.5
        bar.initial_center_position = (LEFT_XYZ[0], 0.0, bar_z)
        bar.human_endpoint_offset = (0.0, -0.6, 0.0)
        bar.robot_endpoint_offset = (0.0, 0.6, 0.0)
        bar.target_yaw_offset_range = (-math.pi / 2,) * 2
        bar.horizontal_force_limit = 15.0
        bar.integral_force_limit = 4.0
        bar.gain_randomization_enabled = False
        _configure_oli_bar_attachment(self)

        events = self.domain_rand.events
        events.reset_target_object_mass = None
        events.push_robot = None
        events.reset_root_and_box_link_setting_with_joint_state_uniform.params.update(
            pose_range={}, velocity_range={},
        )


@configclass
class OliPhase2LeftFixedBarEnvCfg(Phase2TeacherLeftFixedBarEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        solver = self.scene.robot.spawn.articulation_props
        _configure_oli_robot(self)
        oli_solver = self.scene.robot.spawn.articulation_props
        oli_solver.solver_position_iteration_count = solver.solver_position_iteration_count
        oli_solver.solver_velocity_iteration_count = solver.solver_velocity_iteration_count
        _configure_oli_bar_attachment(self)

        # Keep the G1 command spans relative to each robot's nominal pose.
        root_height = OLI_PHASE1_ROOT_HEIGHT
        bar_height = root_height + LEFT_XYZ[2]
        bar = self.bar_controller
        bar_height_shift = bar_height - bar.initial_center_position[2]
        bar.initial_center_position = (LEFT_XYZ[0], 0.0, bar_height)
        motion = self.experiment.support_motion
        root_height_shift = root_height - motion.no_object_height_command
        motion.no_object_height_command = root_height
        motion.bar_height_command_offset += root_height_shift - bar_height_shift
        motion.bar_height_command_range = tuple(z + root_height_shift for z in motion.bar_height_command_range)
        self.commands.ranges.height = (root_height, root_height)
        self.commands.ranges.link_height = tuple(z + bar_height_shift for z in self.commands.ranges.link_height)
        support = self.support_height_control
        support.corrected_height_range = tuple(z + bar_height_shift for z in support.corrected_height_range)


@configclass
class OliPhase2RightFixedBarEnvCfg(OliPhase2LeftFixedBarEnvCfg):
    fixed_bar_side: str = "right"


@configclass
class OliPhase2NoObjectEnvCfg(Phase2TeacherNoObjectEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_oli_robot(self)
        height = OLI_PHASE1_ROOT_HEIGHT
        self.experiment.support_motion.no_object_height_command = height
        self.commands.ranges.height = self.commands.ranges.link_height = (height, height)


def make_oli_phase2_configs():
    agent = Phase2TeacherLeftFixedBarAgentCfg(
        experiment_name=OLI_PHASE2_TASK, wandb_project=OLI_PHASE2_TASK, max_iterations=1000, save_interval=100,
    )
    return OliPhase2TrainEnvCfg(), agent


def make_oli_phase2_static_configs(topology):
    env_cls = {
        "left": OliPhase2LeftFixedBarEnvCfg,
        "right": OliPhase2RightFixedBarEnvCfg,
        "no_object": OliPhase2NoObjectEnvCfg,
    }[topology]
    name = "oli_phase_2_teacher_static_mix"
    return env_cls(), Phase2TeacherLeftFixedBarAgentCfg(
        experiment_name=name, wandb_project=name, max_iterations=8000,
    )
