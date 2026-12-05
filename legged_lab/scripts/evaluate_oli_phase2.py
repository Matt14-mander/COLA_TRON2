"""Compare a trained OLI Phase 2 teacher with its zero-residual backbone."""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Phase 2 checkpoint not found: {args.checkpoint}")
    launcher = AppLauncher(args)
    from legged_lab.utils.app import run_with_simulation_app

    run_with_simulation_app(launcher.app, lambda: evaluate(args))


def forward_command(target, time_s):
    """Hold for one second, then ramp to target over one second."""
    return target * min(max(time_s - 1.0, 0.0), 1.0)


def evaluate(args):
    import numpy as np
    import torch
    from rsl_rl.runners import OnPolicyRunnerWholePipeResi

    from legged_lab.envs import task_registry
    from legged_lab.envs.oli_phase_2_config import OLI_PHASE2_TASK
    from legged_lab.utils.phase1_metrics import write_csv

    cfg, agent = task_registry.get_cfgs(OLI_PHASE2_TASK)
    cfg.scene.num_envs = 1
    cfg.scene.seed = agent.seed = args.seed
    cfg.device = cfg.sim.device = agent.device = args.device
    cfg.noise.add_noise = False
    cfg.domain_rand.action_delay.enable = False
    for name in (
        "physics_material", "add_base_mass", "randomize_coms_without_inertia",
        "reset_body_link_mass", "reset_hand_mass", "randomize_joint_gains", "push_robot",
    ):
        setattr(cfg.domain_rand.events, name, None)
    env = task_registry.get_task_class(OLI_PHASE2_TASK)(cfg, args.headless)
    runner = OnPolicyRunnerWholePipeResi(env, agent.to_dict(), log_dir=None, device=env.device)
    state = torch.load(args.checkpoint, map_location=env.device, weights_only=False)["model_state_dict"]
    policy = runner.alg.policy
    if not any(name.startswith("residual_actor.") for name in state):
        raise ValueError("--checkpoint must point to a trained Phase 2 teacher")
    policy.load_state_dict(state, strict=True)
    policy.eval()

    def set_command(vx):
        generator = env.command_generator
        generator.vel_command_w.zero_()
        generator.vel_command_w[0, 0] = vx
        generator.link_height_command_b.fill_(cfg.bar_controller.initial_center_position[2])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, summary = [], []
    env_ids = torch.arange(1, device=env.device)
    with torch.inference_mode():
        for mode in ("zero_residual", "trained_residual"):
            for case, target, duration in (("static_hold", 0.0, 4.0), ("forward", 0.35, 6.0)):
                print(f"[OLI Phase 2 evaluation] {mode} {case}", flush=True)
                env.reset(env_ids)
                set_command(0.0)
                obs, _ = env.get_observations()
                case_rows = []
                planned = round(duration / env.step_dt)
                for step in range(planned):
                    time_s = (step + 1) * env.step_dt
                    command = forward_command(target, step * env.step_dt)
                    base_obs, residual = policy.actor_forward(obs)
                    if mode == "zero_residual":
                        residual = torch.zeros_like(residual)
                    action = policy.actor(base_obs) + residual
                    if not torch.isfinite(action).all():
                        raise RuntimeError(f"Non-finite {mode} action at step {step + 1}")

                    def measure(reward, contact, bar_low, timeout):
                        vector = env.get_bar_vector_w()[0]
                        tilt = torch.rad2deg(torch.atan2(vector[2].abs(), torch.linalg.vector_norm(vector[:2])))
                        values = torch.stack((
                            env.robot.data.root_lin_vel_w[0, 0], tilt,
                            torch.linalg.vector_norm(env.controller_force_w[0]),
                            residual.abs().max(), action.abs().max(), reward[0],
                        )).tolist()
                        if not np.isfinite(values).all():
                            raise RuntimeError(f"Non-finite {mode} measurement at step {step + 1}")
                        case_rows.append(dict(
                            policy=mode, case=case, step=step + 1, time_s=time_s, cmd_vx_m_s=command,
                            actual_vx_m_s=values[0], abs_tilt_deg=values[1],
                            human_controller_force_n=values[2], residual_abs_max=values[3],
                            action_abs_max=values[4], reward=values[5],
                            body_contact=int(contact[0]), bar_low=int(bar_low[0]), timeout=int(timeout[0]),
                        ))

                    obs, _, done, _ = env.step(
                        action, observe_transition=measure,
                        set_next_command=lambda: set_command(forward_command(target, time_s)),
                    )
                    if not args.headless and step % 5 == 0:
                        x, y, z = env.robot.data.root_pos_w[0].tolist()
                        env.sim.set_camera_view((x + 3.2, y - 3.8, z + 1.5), (x, y, z + 0.2))
                    if bool(done[0]):
                        break

                rows.extend(case_rows)
                tail = [row for row in case_rows if row["time_s"] > 2.0]
                tilt = [row["abs_tilt_deg"] for row in case_rows]
                forces = [row["human_controller_force_n"] for row in case_rows]
                end = case_rows[-1]
                summary.append(dict(
                    policy=mode, case=case, checkpoint=str(args.checkpoint.resolve()), seed=args.seed,
                    steps=len(case_rows), planned_steps=planned, duration_s=end["time_s"],
                    body_contact=end["body_contact"], bar_low=end["bar_low"], timeout=end["timeout"],
                    tilt_mean_deg=float(np.mean(tilt)), tilt_p95_deg=float(np.percentile(tilt, 95)),
                    human_controller_force_p95_n=float(np.percentile(forces, 95)),
                    residual_abs_peak=max(row["residual_abs_max"] for row in case_rows),
                    action_abs_peak=max(row["action_abs_max"] for row in case_rows),
                    post_2s_steps=len(tail),
                    post_2s_vx_mean_m_s=float(np.mean([row["actual_vx_m_s"] for row in tail])) if tail else None,
                    post_2s_vx_mae_m_s=float(np.mean([
                        abs(row["actual_vx_m_s"] - row["cmd_vx_m_s"]) for row in tail
                    ])) if tail else None,
                    episode_return=sum(row["reward"] for row in case_rows),
                ))
                write_csv(args.output_dir / "phase2_steps.csv", rows)
                write_csv(args.output_dir / "phase2_summary.csv", summary)

    print(f"OLI_PHASE2_EVAL_COMPLETE cases={len(summary)} output={args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
