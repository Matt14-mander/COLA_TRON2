"""Check the loaded SFYG articulation and deterministic Phase 1 reset in Isaac."""

import argparse

from isaaclab.app import AppLauncher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settle-steps", type=int, default=48, help="Physics substeps to check for sole contact.")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.settle_steps < 1:
        parser.error("--settle-steps must be positive")
    launcher = AppLauncher(args)
    from legged_lab.utils.app import run_with_simulation_app

    run_with_simulation_app(launcher.app, lambda: check(args))


def check(args):
    import torch

    from isaaclab.utils.math import quat_apply, quat_apply_inverse
    from legged_lab.assets.tron2.sfyg import load_profile
    from legged_lab.envs.tron2.phase_1_base import SFYG_LEG_JOINTS, SfygBaseLocomotionEnv, make_sfyg_base_configs

    cfg, _ = make_sfyg_base_configs()
    cfg.scene.num_envs = 1
    cfg.scene.seed = 42
    cfg.device = cfg.sim.device = args.device
    env = SfygBaseLocomotionEnv(cfg, args.headless)
    robot = env.robot
    ids = torch.arange(1, device=env.device)
    names = robot.data.joint_names
    profile = load_profile()["joint_parameters"]
    if set(names) != set(profile):
        raise RuntimeError(f"Unexpected joints in the SFYG USD: {names}")
    leg_ids = env.policy_joint_ids
    if tuple(names[index] for index in leg_ids) != SFYG_LEG_JOINTS:
        raise RuntimeError("The resolved policy order does not match the SFYG leg order")
    hold_ids = [index for index in range(len(names)) if index not in leg_ids]

    defaults = robot.data.default_joint_pos.clone()
    reference = defaults.new_tensor([profile[name]["default_position"] for name in names])
    torch.testing.assert_close(defaults[0], reference, atol=1e-5, rtol=0.0)
    for _ in range(2):
        env.reset(ids)
        torch.testing.assert_close(robot.data.joint_pos, defaults, atol=1e-4, rtol=0.0)
        torch.testing.assert_close(robot.data.joint_vel, torch.zeros_like(defaults), atol=1e-4, rtol=0.0)
        torch.testing.assert_close(
            robot.data.root_pos_w[0] - env.scene.env_origins[0],
            defaults.new_tensor(cfg.scene.robot.init_state.pos), atol=1e-4, rtol=0.0,
        )

    limits = robot.data.soft_joint_pos_limits[0]
    if not ((defaults[0] >= limits[:, 0]) & (defaults[0] <= limits[:, 1])).all():
        raise RuntimeError("At least one SFYG default joint target is outside the effective limits")
    feet, foot_names = robot.find_bodies(cfg.robot.feet_body_names, preserve_order=True)
    if len(feet) != 2 or len(env.contact_sensor.body_names) < 2:
        raise RuntimeError("Expected two SFYG foot links and a body contact sensor")

    print(f"SFYG_RESET root_w={robot.data.root_pos_w[0].tolist()} held_joints={[names[i] for i in hold_ids]}", flush=True)
    up = defaults.new_tensor([[0.0, 0.0, 1.0]]).expand(2, -1).contiguous()
    # The foot link frame is not guaranteed to be a sole frame. Report its pose as-is.
    foot_up_w = quat_apply(robot.data.body_link_quat_w[0, feet], up)
    foot_up_b = quat_apply_inverse(robot.data.root_quat_w[0:1].expand(2, -1).contiguous(), foot_up_w)
    print(f"SFYG_FEET names={foot_names} link_z_w={robot.data.body_link_pos_w[0, feet, 2].tolist()} link_up_b={foot_up_b.tolist()}", flush=True)

    def physics_step(targets):
        robot.set_joint_position_target(targets)
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)

    foot_peak = torch.zeros(2, device=env.device)
    body_peak = torch.zeros(len(env.contact_sensor.body_names), device=env.device)
    for _ in range(args.settle_steps):
        physics_step(defaults)
        forces = torch.linalg.vector_norm(env.contact_sensor.data.net_forces_w[0], dim=-1)
        body_peak = torch.maximum(body_peak, forces)
        foot_peak = torch.maximum(foot_peak, forces[env.feet_cfg.body_ids])
    nonfoot_ids = env.termination_contact_cfg.body_ids
    contact_names = env.contact_sensor.body_names
    contacts = {
        contact_names[index]: round(body_peak[index].item(), 3)
        for index in nonfoot_ids if body_peak[index].item() > cfg.experiment.termination_observation.robot_contact_force_threshold
    }
    print(f"SFYG_CONTACT foot_peak_n={foot_peak.tolist()} nonfoot_peak_n={contacts}", flush=True)

    def response(action, joint_id):
        env.reset(ids)
        pose = robot.data.root_pose_w.clone()
        pose[:, 2] += 0.20
        robot.write_root_pose_to_sim(pose)
        env.sim.forward()
        targets = env.action_targets(action)
        torch.testing.assert_close(targets[:, hold_ids], defaults[:, hold_ids])
        for _ in range(cfg.sim.decimation):
            physics_step(targets)
        return robot.data.joint_pos[0, joint_id].item()

    bad_joints = []
    for action_id, joint_id in enumerate(leg_ids):
        low, high = limits[joint_id].tolist()
        default = defaults[0, joint_id].item()
        offset = min(0.04, 0.5 * (default - low), 0.5 * (high - default))
        if offset <= 1e-4:
            bad_joints.append(names[joint_id])
            print(f"SFYG_JOINT {names[joint_id]} effective_limits_rad={[low, high]} default_rad={default:.6f} insufficient_probe_range=True", flush=True)
            continue
        action = torch.zeros((1, env.num_actions), device=env.device)
        action[0, action_id] = offset / env.action_scale
        travel = response(action, joint_id) - response(-action, joint_id)
        print(f"SFYG_JOINT {names[joint_id]} effective_limits_rad={[low, high]} default_rad={default:.6f} probe_rad={offset:.6f} positive_minus_negative_rad={travel:.6f}", flush=True)
        if not travel > 1e-5:
            bad_joints.append(names[joint_id])

    env.reset(ids)
    command = (0.35, 0.05, 0.10, cfg.scene.robot.init_state.pos[2] - 0.03)
    env.set_base_command(command)
    obs, extras = env.get_observations()
    critic = extras["observations"]["critic"]
    if (obs.shape[1], critic.shape[1], env.num_actions) != (400, 450, 10):
        raise RuntimeError("Expected 400 actor observations, 450 critic observations, and 10 actions")
    torch.testing.assert_close(obs[0, -40:-36], defaults.new_tensor(command))
    if bad_joints or contacts or not (foot_peak > cfg.experiment.termination_observation.feet_contact_force_threshold).all():
        raise RuntimeError(f"SFYG reset checks failed: joint_sign_or_range={bad_joints}, nonfoot_contacts={contacts}, foot_peak_n={foot_peak.tolist()}")
    print("SFYG_ASSET_RESET_PASS actions=10 obs=400 privileged_obs=450", flush=True)


if __name__ == "__main__":
    main()
