"""COLA Phase 1 on the LimX OLI HU_D04_01."""

from isaaclab.utils import configclass

from legged_lab.assets.oli import OLI_POLICY_JOINT_NAMES
from legged_lab.assets.oli_isaac import OLI_PHASE1_ROOT_HEIGHT, make_oli_phase1_asset
from legged_lab.envs.g1.phase_1_locomotion_config import Phase1LocomotionAgentCfg, Phase1LocomotionEnvCfg


@configclass
class OliPhase1EnvCfg(Phase1LocomotionEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        g1_root_height = self.scene.robot.init_state.pos[2]
        self.scene.robot = make_oli_phase1_asset()
        self.scene.height_scanner.prim_body_name = "waist_pitch_link"
        self.scene.foot_sensor_pattern = "(left|right)_ankle_roll_link"
        self.robot.policy_joint_names = OLI_POLICY_JOINT_NAMES
        self.robot.feet_body_names = ["(left|right)_ankle_roll_link"]
        self.robot.terminate_contacts_body_names = ["^(?!.*(ankle|hand|contact_foot)).*$"]

        # Match the same relative height offsets from each robot's nominal root.
        height_offset = OLI_PHASE1_ROOT_HEIGHT - g1_root_height
        self.commands.ranges.height = tuple(z + height_offset for z in self.commands.ranges.height)
        # FK at OLI_PHASE1_POS_RAD, including the official USD wrist-to-hand
        # manipulation transforms, expressed in the root frame.
        pose = self.experiment.pose_trajectory
        pose.left_center_xyz = (0.315662, 0.219519, 0.078421)
        pose.right_center_xyz = (0.315662, -0.219519, 0.078421)
        pose.left_center_quat = (0.965191, 0.093640, 0.236627, -0.060385)
        pose.right_center_quat = (0.965191, -0.093640, 0.236627, 0.060385)

        reward = self.reward
        reward.body_orientation_l2.params["asset_cfg"].body_names = ["waist_pitch_link"]
        reward.undesired_contacts.params["sensor_cfg"].body_names = "(?!.*(ankle|hand|wrist|contact_foot).*).*"
        for side in ("left", "right"):
            for component in ("quat", "xyz_quat"):
                term = getattr(reward, f"upper_body_ee_{side}_{component}_reward")
                term.params["asset_cfg"].body_names = [f"{side}_hand_manip"]

        events = self.domain_rand.events
        events.add_base_mass.params["asset_cfg"].body_names = ["waist_pitch_link"]
        events.randomize_coms_without_inertia.params["asset_cfg"].body_names = ["waist_pitch_link"]
        events.reset_hand_mass.params["asset_cfg"].body_names = ["(left|right)_wrist_roll_link"]


def make_oli_phase1_configs():
    name = "oli_phase_1_locomotion"
    return OliPhase1EnvCfg(), Phase1LocomotionAgentCfg(experiment_name=name, wandb_project=name)
