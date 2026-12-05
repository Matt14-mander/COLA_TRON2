"""OLI low-load Phase 2 residual teacher on the flat double-grasp scene."""

import math

from isaaclab.utils import configclass

from legged_lab.assets.oli import OLI_POLICY_JOINT_NAMES
from legged_lab.assets.oli_isaac import OLI_PHASE1_ROOT_HEIGHT, make_oli_phase1_asset
from legged_lab.envs.g1.phase_2_teacher_left_fixed_bar_config import (
    Phase2TeacherLeftFixedBarAgentCfg,
    Phase2TeacherLeftFixedBarEnvCfg,
)
from legged_lab.terrains import FLAT_TERRAINS_CFG
from legged_lab.utils.env_utils.fixed_bar_attachment import FixedBarAttachmentCfg

OLI_PHASE2_TASK = "oli_phase_2_teacher_fixed_bar"

# FK of the official hand_manip links after reset_joints_by_scale applies the
# asset's 0.8 soft limit factor (not the unclipped Phase 1 reference pose).
LEFT_XYZ = (0.314066150, 0.282899949, 0.083588998)
RIGHT_XYZ = (0.314066150, -0.282899949, 0.083588998)
LEFT_QUAT = (0.957495455, 0.154952784, 0.242176678, -0.023292589)
RIGHT_QUAT = (0.957495455, -0.154952784, 0.242176678, 0.023292589)


@configclass
class OliPhase2TrainEnvCfg(Phase2TeacherLeftFixedBarEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = make_oli_phase1_asset()
        self.scene.terrain_generator = FLAT_TERRAINS_CFG
        self.scene.bar_collision_enabled = False
        self.scene.height_scanner.prim_body_name = "waist_pitch_link"
        self.robot.policy_joint_names = OLI_POLICY_JOINT_NAMES
        self.robot.terminate_contacts_body_names = ["^(?!.*(ankle|hand|contact_foot)).*$"]

        height = OLI_PHASE1_ROOT_HEIGHT
        bar_z = height + LEFT_XYZ[2]
        grasp = self.experiment.grasp
        grasp.left_palm_xyz, grasp.right_palm_xyz = LEFT_XYZ, RIGHT_XYZ
        grasp.left_palm_quat, grasp.right_palm_quat = LEFT_QUAT, RIGHT_QUAT
        motion = self.experiment.support_motion
        motion.no_object_height_command = height
        motion.bar_height_command_offset = -LEFT_XYZ[2]
        motion.bar_height_command_range = (height - 0.04, height + 0.04)
        motion.planar_velocity_noise = 0.0
        motion.angular_velocity_noise = 0.0
        self.support_height_control.corrected_height_range = (bar_z - 0.04, bar_z + 0.04)

        self.commands.debug_vis = self.pose_commands.debug_vis = False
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
        w, x, y, z = LEFT_QUAT
        self.scene.bar_attachment = FixedBarAttachmentCfg(
            left_wrist_body_name="left_hand_manip", right_wrist_body_name="right_hand_manip",
            left_wrist_position=(0.0, 0.0, 0.0), right_wrist_position=(0.0, 0.0, 0.0),
            left_wrist_rotation=(w, -x, -y, -z),
            left_bar_position=(0.0, LEFT_XYZ[1], 0.0), right_bar_position=(0.0, RIGHT_XYZ[1], 0.0),
        )

        reward = self.reward
        reward.body_orientation_l2.params["asset_cfg"].body_names = ["waist_pitch_link"]
        reward.undesired_contacts.params["sensor_cfg"].body_names = "(?!.*(ankle|hand|wrist|contact_foot).*).*"
        for side in ("left", "right"):
            for kind in ("quat", "xyz_quat"):
                term = getattr(reward, f"loose_upper_body_ee_{side}_{kind}_reward")
                term.params["asset_cfg"].body_names = [f"{side}_hand_manip"]
                term.params["wrist_to_palm_position"] = (0.0, 0.0, 0.0)

        events = self.domain_rand.events
        events.add_base_mass.params["asset_cfg"].body_names = ["waist_pitch_link"]
        events.randomize_coms_without_inertia.params["asset_cfg"].body_names = ["waist_pitch_link"]
        events.reset_target_object_mass = None
        events.push_robot = None
        events.reset_root_and_box_link_setting_with_joint_state_uniform.params.update(
            pose_range={}, velocity_range={},
        )


def make_oli_phase2_configs():
    agent = Phase2TeacherLeftFixedBarAgentCfg(
        experiment_name=OLI_PHASE2_TASK, wandb_project=OLI_PHASE2_TASK, max_iterations=1000, save_interval=100,
    )
    return OliPhase2TrainEnvCfg(), agent
