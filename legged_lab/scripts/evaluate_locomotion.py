import os

import argparse
from pathlib import Path
import sys

# Prefer this checkout over stale editable installs of another COLA tree.
ROOT = str(Path(__file__).resolve().parents[2])
if sys.path[0] != ROOT:
    sys.path.insert(0, ROOT)

from isaaclab.app import AppLauncher
import legged_lab.utils.cli_args as cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Evaluate a phase-1 COLA checkpoint.")
parser.add_argument(
    "--task",
    type=str,
    default="cola_phase_1_locomotion",
    help="Registered locomotion task.",
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--metrics-dir", type=Path, help="Run the fixed OLI Phase 1 test and write CSV files here.")
parser.add_argument("--eval-repeats", type=int, default=3, help="Number of fixed-sequence trials in CSV mode.")
command_mode = parser.add_mutually_exclusive_group()
command_mode.add_argument(
    "--base-command", nargs=4, type=float, metavar=("VX", "VY", "WZ", "H"),
    help="Apply one OLI command for four seconds, with nominal two-hand targets.",
)
command_mode.add_argument(
    "--base-command-test", action="store_true",
    help="Run stand, crouch in place, crouched forward, and stand up with fixed hand targets.",
)

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if (args_cli.base_command is not None or args_cli.base_command_test) and args_cli.metrics_dir is None:
    parser.error("--base-command and --base-command-test require --metrics-dir")
if args_cli.base_command is not None:
    from legged_lab.utils.oli_phase1_control import base_command_values

    try:
        args_cli.base_command = base_command_values(args_cli.base_command)
    except ValueError as exc:
        parser.error(str(exc))
if args_cli.metrics_dir is not None:
    if args_cli.task != "oli_phase_1_locomotion" or args_cli.num_envs not in (None, 1):
        parser.error("--metrics-dir requires --task=oli_phase_1_locomotion and one environment")
    if args_cli.eval_repeats < 1:
        parser.error("--eval-repeats must be positive")
    if args_cli.seed is None:
        args_cli.seed = 42

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
from isaaclab_rl.rsl_rl import export_policy_as_jit, export_policy_as_onnx
from legged_lab.utils.task_registry import task_registry
from legged_lab.utils.app import run_with_simulation_app
from rsl_rl.runners import OnPolicyRunnerEnd2end

from legged_lab.envs import *  # noqa:F401, F403
from legged_lab.utils.cli_args import update_rsl_rl_cfg
from isaaclab_tasks.utils import get_checkpoint_path


def frame_robot(env):
    """Place the viewport near robot 0, including on generated terrain."""
    x, y, z = env.robot.data.root_pos_w[0].tolist()
    env.sim.set_camera_view(
        eye=(x + 3.2, y - 3.8, z + 1.5),
        target=(x, y, z + 0.2),
    )


def evaluate():
    runner: OnPolicyRunnerEnd2end
    env_class_name = args_cli.task
    env_cfg, agent_cfg = task_registry.get_cfgs(env_class_name)

    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.events.push_robot = None
    env_cfg.scene.max_episode_length_s = 40.0
    env_cfg.scene.num_envs = 1
    env_cfg.scene.env_spacing = 2.5
    env_cfg.scene.height_scanner.drift_range = (0.0, 0.0)

    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.metrics_dir is not None:
        from legged_lab.terrains import FLAT_TERRAINS_CFG
        from legged_lab.utils.phase1_metrics import BASE_COMMAND_TEST, SEGMENTS, SEGMENT_SECONDS

        segments = BASE_COMMAND_TEST if args_cli.base_command_test else SEGMENTS
        if args_cli.base_command is not None:
            vx, vy, wz, height = args_cli.base_command
            root_height = env_cfg.scene.robot.init_state.pos[2]
            segments = (("base_command", vx, vy, wz, height - root_height, False),)

        env_cfg.scene.terrain_generator = FLAT_TERRAINS_CFG.replace(num_rows=1, num_cols=1)
        env_cfg.scene.max_episode_length_s = len(segments) * SEGMENT_SECONDS + 1.0
        events = env_cfg.domain_rand.events
        events.physics_material = None
        events.add_base_mass = None
        events.randomize_coms_without_inertia = None
        events.reset_body_link_mass = None
        events.reset_hand_mass = None
        events.randomize_joint_gains = None
        events.reset_base.params.update(pose_range={}, velocity_range={})
        events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        env_cfg.domain_rand.action_delay.enable = False

    agent_cfg = update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.seed = agent_cfg.seed

    env_class = task_registry.get_task_class(env_class_name)
    env = env_class(env_cfg, args_cli.headless)
    if not args_cli.headless:
        frame_robot(env)

    log_root_path = os.path.join("logs", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if "/" in agent_cfg.load_run:
        resume_path = get_checkpoint_path(
            os.path.dirname(agent_cfg.load_run),
            os.path.basename(agent_cfg.load_run),
            agent_cfg.load_checkpoint,
        )
    else:
        resume_path = get_checkpoint_path(
            log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint
        )
    log_dir = os.path.dirname(resume_path)

    runner = OnPolicyRunnerEnd2end(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    runner.load(resume_path, load_optimizer=False)

    policy = runner.get_inference_policy(device=env.device)
    if args_cli.metrics_dir is not None:
        from legged_lab.utils.phase1_metrics import run_fixed_phase1

        run_fixed_phase1(
            env, policy, args_cli.metrics_dir, args_cli.eval_repeats, resume_path, agent_cfg.seed,
            frame_robot=None if args_cli.headless else frame_robot,
            segments=segments,
        )
        return

    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(runner.alg.policy, runner.obs_normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(runner.alg.policy, normalizer=runner.obs_normalizer, path=export_model_dir, filename="policy.onnx")

    if not args_cli.headless:
        from legged_lab.utils.keyboard import Keyboard
        keyboard = Keyboard(env)  # noqa:F841

    obs, _ = env.get_observations()
    step = 0

    while simulation_app.is_running():

        with torch.inference_mode():
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)
        step += 1
        if not args_cli.headless and step % 5 == 0:
            frame_robot(env)


if __name__ == "__main__":
    run_with_simulation_app(simulation_app, evaluate)
