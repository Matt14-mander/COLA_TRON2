"""Evaluate the frozen OLI Phase 1 backbone in a low-load two-hand bar scene."""

import argparse
import math
from pathlib import Path

from isaaclab.app import AppLauncher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-bar", action="store_true", help="Run only the matching unladen forward test.")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    launcher = AppLauncher(args)
    from legged_lab.utils.app import run_with_simulation_app

    run_with_simulation_app(launcher.app, lambda: evaluate(args))


def evaluate(args):
    import numpy as np
    import torch
    from isaaclab.utils import math as math_utils
    from rsl_rl.runners import OnPolicyRunnerEnd2end

    from legged_lab.envs.oli_low_load_env import (
        BAR_MASS_KG, FOLLOW_SPEED_M_S, MAX_HUMAN_FORCE_N, LowLoadBarProbe, OliLowLoadEnv, configure_low_load,
    )
    from legged_lab.envs.oli_phase_1_config import make_oli_phase1_configs
    from legged_lab.utils.phase1_metrics import write_csv

    cfg, agent = make_oli_phase1_configs()
    configure_low_load(cfg, args.seed)
    cfg.device = cfg.sim.device = agent.device = args.device
    env = OliLowLoadEnv(cfg, args.headless, with_bar=not args.no_bar)
    runner = OnPolicyRunnerEnd2end(env, agent.to_dict(), log_dir=None, device=env.device)
    runner.load(str(args.checkpoint), load_optimizer=False)
    runner.alg.policy.requires_grad_(False)
    policy = runner.get_inference_policy(device=env.device)
    probe = None if args.no_bar else LowLoadBarProbe(env)
    cases = (("static_hold", 0.0, 4.0), ("slow_forward", FOLLOW_SPEED_M_S, 6.0))
    if args.no_bar:
        cases = (("slow_forward_no_bar", FOLLOW_SPEED_M_S, 6.0),)
    rows, summary, startup = [], [], []

    with torch.inference_mode():
        for case, target, duration in cases:
            print(f"[OLI low load] {case}", flush=True)
            env.reset(torch.arange(1, device=env.device))
            if probe is not None:
                probe.start_case()
            env.set_low_load_command(0.0)
            obs, _ = env.get_observations()
            case_rows, case_substeps = [], []
            steps = round(duration / env.step_dt)
            for step in range(steps):
                time_s = step * env.step_dt
                next_time_s = (step + 1) * env.step_dt
                # Give the weld one second to settle before ramping to 0.12 m/s.
                command = target * min(max(time_s - 1.0, 0.0), 1.0)
                next_command = target * min(max(next_time_s - 1.0, 0.0), 1.0)
                if probe is not None:
                    probe.target_vx = command
                    probe.substeps.clear()

                def observe_transition(env):
                    bar_values = (None,) * 10
                    if probe is not None:
                        samples = torch.stack(probe.substeps).cpu().numpy()
                        if not np.isfinite(samples).all():
                            raise RuntimeError(f"{case}: non-finite bar state at step {step + 1}")
                        case_substeps.append(samples)
                        tilt, force_x, force_y, force_z, force_norm, human_x, left_gap, right_gap = samples.T
                        bar_values = (
                            float(tilt[-1]), float(np.abs(tilt).max()),
                            float(force_x.mean()), float(force_y.mean()), float(force_z.mean()),
                            float(force_norm.mean()), float(force_norm.max()), float(human_x.mean()),
                            float(left_gap.max() * 1000.0), float(right_gap.max() * 1000.0),
                        )
                    timeout = bool(env.time_out_buf[0])
                    fall = bool(env.reset_buf[0]) and not timeout
                    robot = env.robot.data
                    velocity = math_utils.quat_apply_inverse(
                        math_utils.yaw_quat(robot.root_quat_w), robot.root_lin_vel_w,
                    )
                    row = {
                        "case": case, "step": step + 1, "time_s": next_time_s,
                        "cmd_vx_m_s": command, "actual_vx_m_s": float(velocity[0, 0]),
                    }
                    row.update(zip((
                        "bar_tilt_deg", "bar_abs_tilt_peak_deg",
                        "constraint_fx_mean_n", "constraint_fy_mean_n", "constraint_fz_mean_n",
                        "constraint_force_norm_mean_n", "constraint_force_norm_peak_n", "human_fx_mean_n",
                        "left_anchor_gap_peak_mm", "right_anchor_gap_peak_mm",
                    ), bar_values, strict=True))
                    row.update(fall=int(fall), timeout=int(timeout))
                    case_rows.append(row)

                action = policy(obs)  # Zero residual: execute the frozen backbone actions directly.
                if action.shape != (1, 29) or not torch.isfinite(action).all():
                    raise RuntimeError(f"{case}: invalid Phase 1 policy action")
                obs, _, done, _ = env.step(
                    action, observe_transition=observe_transition,
                    set_next_command=lambda env: env.set_low_load_command(next_command),
                    physics_observer=probe,
                )
                if not args.headless and step % 5 == 0:
                    x, y, z = env.robot.data.root_pos_w[0].tolist()
                    env.sim.set_camera_view((x + 3.2, y - 3.8, z + 1.5), (x, y, z + 0.2))
                if bool(done[0]):
                    break

            vx_error = [abs(row["actual_vx_m_s"] - row["cmd_vx_m_s"]) for row in case_rows]
            if not all(math.isfinite(error) for error in vx_error):
                raise RuntimeError(f"{case}: non-finite base velocity")
            rows.extend(case_rows)
            report = {
                "case": case, "checkpoint": str(args.checkpoint.resolve()), "seed": args.seed,
                "bar_mass_kg": BAR_MASS_KG if probe is not None else 0.0,
                "human_force_limit_n": MAX_HUMAN_FORCE_N if probe is not None else 0.0,
                "steps": len(case_rows), "planned_steps": steps,
                "falls": sum(row["fall"] for row in case_rows),
                "timeouts": sum(row["timeout"] for row in case_rows),
                "vx_mae_m_s": float(np.mean(vx_error)),
            }
            if probe is not None:
                physics = np.concatenate(case_substeps)
                tilt = np.abs(physics[:, 0])
                force = physics[:, 4]
                report.update(
                    abs_tilt_mean_deg=float(tilt.mean()), abs_tilt_p95_deg=float(np.percentile(tilt, 95)),
                    abs_tilt_peak_deg=float(tilt.max()), constraint_force_mean_n=float(force.mean()),
                    constraint_force_p95_n=float(np.percentile(force, 95)), constraint_force_peak_n=float(force.max()),
                    left_anchor_gap_peak_mm=float(physics[:, 6].max() * 1000.0),
                    right_anchor_gap_peak_mm=float(physics[:, 7].max() * 1000.0),
                )
                startup.extend({"case": case, **sample} for sample in probe.startup)
            late = [row for row in case_rows if row["time_s"] > 2.0]
            report.update(
                post_2s_steps=len(late),
                post_2s_actual_vx_mean_m_s=float(np.mean([row["actual_vx_m_s"] for row in late])) if late else None,
                post_2s_vx_mae_m_s=float(np.mean([
                    abs(row["actual_vx_m_s"] - row["cmd_vx_m_s"]) for row in late
                ])) if late else None,
            )
            summary.append(report)
            args.output_dir.mkdir(parents=True, exist_ok=True)
            write_csv(args.output_dir / "oli_low_load_steps.csv", rows)
            write_csv(args.output_dir / "oli_low_load_summary.csv", summary)
            if startup:
                write_csv(args.output_dir / "oli_low_load_startup.csv", startup)

    print(f"OLI_LOW_LOAD_COMPLETE steps={len(rows)} falls={sum(row['fall'] for row in rows)} "
          f"output={args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
