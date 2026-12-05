"""Train only the OLI Phase 2 residual teacher on one GPU."""

import argparse
from datetime import datetime
import math
from pathlib import Path

from isaaclab.app import AppLauncher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="OLI Phase 1 checkpoint, or Phase 2 with --resume-phase2.")
    parser.add_argument("--resume-phase2", action="store_true", help="Resume residual and optimizer state and write per-iteration diagnostics.")
    parser.add_argument("--static-mix", action="store_true", help="Train all three OLI populations in one Isaac Sim process.")
    parser.add_argument("--num_envs", type=int, default=128, help="Total number of environments on this GPU.")
    parser.add_argument("--max_iterations", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_name")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if args.num_envs < 1 or (args.max_iterations is not None and args.max_iterations < 1):
        parser.error("Environment and iteration counts must be positive")
    if args.static_mix:
        if args.resume_phase2:
            parser.error("--static-mix starts a fresh Phase 2 run from a Phase 1 checkpoint")
        if args.num_envs < 3:
            parser.error("--static-mix needs at least one environment in each of its three populations")
    launcher = AppLauncher(args)
    from legged_lab.utils.app import run_with_simulation_app

    run_with_simulation_app(launcher.app, lambda: train(args))


def load_frozen_backbone(runner, checkpoint, *, resume_phase2=False):
    import torch

    policy = runner.alg.policy
    saved = torch.load(checkpoint, map_location=runner.device, weights_only=False)
    state = saved["model_state_dict"]
    has_residual = any(name.startswith(("residual_actor.", "residual_critic.")) for name in state)
    if has_residual != resume_phase2:
        raise ValueError("Use --resume-phase2 only with a trained OLI Phase 2 checkpoint")
    for name, tensor in policy.state_dict().items():
        if name.startswith(("actor.", "critic.")) and (name not in state or tensor.shape != state[name].shape):
            raise ValueError(f"Incompatible or missing Phase 1 tensor: {name}")
    if policy.load_state_dict(state) != resume_phase2:
        raise RuntimeError("Phase 2 policy loader did not recognize the requested checkpoint type")
    if resume_phase2:
        if runner.empirical_normalization:
            raise RuntimeError("This OLI resume path expects training without empirical normalization")
        runner.alg.optimizer.load_state_dict(saved["optimizer_state_dict"])
        learning_rates = {group["lr"] for group in runner.alg.optimizer.param_groups}
        if len(learning_rates) != 1:
            raise ValueError("Expected a single shared optimizer learning rate in the checkpoint")
        learning_rate = float(learning_rates.pop())
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Invalid saved learning rate")
        runner.alg.learning_rate = learning_rate
        # Checkpoints are saved after the update for their recorded iteration.
        runner.current_learning_iteration = int(saved["iter"]) + 1

    residual_ids = {
        id(param) for network in (policy.residual_actor, policy.residual_critic) for param in network.parameters()
    }
    optimized_ids = {id(param) for group in runner.alg.optimizer.param_groups for param in group["params"]}
    if optimized_ids != residual_ids:
        raise RuntimeError("Unexpected Phase 2 optimizer parameter set")
    for param in policy.parameters():
        param.requires_grad_(id(param) in residual_ids)
    print(f"OLI_PHASE2_BACKBONE_LOADED {checkpoint} frozen=True residual_only=True", flush=True)
    if resume_phase2:
        print(f"OLI_PHASE2_RESUMED next_iteration={runner.current_learning_iteration} "
              f"optimizer_lr={runner.alg.learning_rate}", flush=True)


def _static_mix_counts(total):
    """Convert the official 3:3:2 rank split to counts on one GPU."""
    weights = (3, 3, 2)
    counts = [total * weight // 8 for weight in weights]
    by_remainder = sorted(range(3), key=lambda index: (total * weights[index]) % 8, reverse=True)
    for index in by_remainder[:total - sum(counts)]:
        counts[index] += 1
    return counts


def train(args):
    import torch
    from isaaclab.utils.io import dump_yaml
    from rsl_rl.runners import OnPolicyRunnerWholePipeResi

    from legged_lab.envs import OLI_PHASE2_STATIC_TASKS, task_registry
    from legged_lab.envs.oli_phase_2_config import OLI_PHASE2_TASK

    if args.static_mix:
        from legged_lab.envs.oli_phase_2_mixed_env import OliPhase2MixedEnv

        configs = {}
        for (topology, task), count in zip(OLI_PHASE2_STATIC_TASKS.items(), _static_mix_counts(args.num_envs)):
            cfg, agent = task_registry.get_cfgs(task)
            cfg.scene.num_envs = count
            configs[topology] = cfg
        run_name = "oli_phase2_static_mix_1gpu"
    else:
        cfg, agent = task_registry.get_cfgs(OLI_PHASE2_TASK)
        cfg.scene.num_envs = args.num_envs
        configs = {"low_load": cfg}
        run_name = "oli_phase2_low_load"

    for cfg in configs.values():
        cfg.scene.seed = args.seed
        cfg.device = cfg.sim.device = args.device
    agent.seed = args.seed
    agent.device = args.device
    if args.max_iterations is not None:
        agent.max_iterations = args.max_iterations
    agent.logger = "tensorboard"
    agent.run_name = args.run_name or run_name
    if args.static_mix:
        allocation = " ".join(f"{name}={cfg.scene.num_envs}" for name, cfg in configs.items())
        print(f"[OLI STATIC-MIX] Starting populations {allocation}", flush=True)
        env = OliPhase2MixedEnv(configs, args.headless)
    else:
        env = task_registry.get_task_class(OLI_PHASE2_TASK)(configs["low_load"], args.headless)

    suffix = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    run_dir = Path("logs") / agent.experiment_name / f"{suffix}_{agent.run_name}"
    runner_type = OnPolicyRunnerWholePipeResi
    if args.resume_phase2:
        from legged_lab.utils.oli_phase2_diagnostics import OliPhase2DiagnosticRunner

        runner_type = OliPhase2DiagnosticRunner
    runner = runner_type(env, agent.to_dict(), log_dir=str(run_dir), device=env.device)
    if (runner.num_obs, runner.num_privileged_obs, env.num_actions) != (1310, 1360, 29):
        raise RuntimeError("OLI Phase 2 expects actor=1310, critic=1360 and 29 actions")
    if args.static_mix:
        print(f"OLI_PHASE2_STATIC_MIX_PASS {allocation} obs=1310 critic=1360 actions=29", flush=True)
    load_frozen_backbone(runner, args.checkpoint, resume_phase2=args.resume_phase2)
    policy = runner.alg.policy
    if not args.resume_phase2:
        with torch.inference_mode():
            obs, _ = env.get_observations()
            _, initial_residual = policy.actor_forward(obs)
            if not torch.equal(initial_residual, torch.zeros_like(initial_residual)):
                raise RuntimeError("New Phase 2 residual actor must start at zero")
    frozen = {name: param.detach().clone() for name, param in policy.named_parameters() if not param.requires_grad}
    if args.resume_phase2:
        print(f"[OLI Phase 2] Diagnostics: {runner.diagnostics_path}", flush=True)
        print(f"[OLI Phase 2] Peak samples: {runner.peaks_path}", flush=True)

    for topology, cfg in configs.items():
        config_file = f"env_{topology}.yaml" if args.static_mix else "env.yaml"
        dump_yaml(str(run_dir / "params" / config_file), cfg)
    dump_yaml(str(run_dir / "params" / "agent.yaml"), agent)
    print(f"[OLI Phase 2] Logging to {run_dir}", flush=True)
    runner.learn(num_learning_iterations=agent.max_iterations, init_at_random_ep_len=args.static_mix)
    if any(not torch.equal(param.detach(), frozen[name]) for name, param in policy.named_parameters() if name in frozen):
        raise RuntimeError("Frozen Phase 1 parameters changed during training")
    if args.resume_phase2:
        print(f"OLI_PHASE2_DIAGNOSTICS_COMPLETE frozen_unchanged=True csv={runner.diagnostics_path}", flush=True)
    elif args.static_mix:
        print(f"OLI_PHASE2_STATIC_MIX_COMPLETE frozen_unchanged=True output={run_dir}", flush=True)


if __name__ == "__main__":
    main()
