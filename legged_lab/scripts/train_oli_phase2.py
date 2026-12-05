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
    parser.add_argument("--num_envs", type=int, default=128)
    parser.add_argument("--max_iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_name", default="oli_phase2_low_load")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if args.num_envs < 1 or args.max_iterations < 1:
        parser.error("Environment and iteration counts must be positive")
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


def train(args):
    import torch
    from isaaclab.utils.io import dump_yaml
    from rsl_rl.runners import OnPolicyRunnerWholePipeResi

    from legged_lab.envs import task_registry
    from legged_lab.envs.oli_phase_2_config import OLI_PHASE2_TASK

    cfg, agent = task_registry.get_cfgs(OLI_PHASE2_TASK)
    cfg.scene.num_envs = args.num_envs
    cfg.scene.seed = agent.seed = args.seed
    cfg.device = cfg.sim.device = agent.device = args.device
    agent.max_iterations = args.max_iterations
    agent.logger = "tensorboard"
    agent.run_name = args.run_name
    env = task_registry.get_task_class(OLI_PHASE2_TASK)(cfg, args.headless)

    suffix = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    run_dir = Path("logs") / agent.experiment_name / f"{suffix}_{agent.run_name}"
    runner_type = OnPolicyRunnerWholePipeResi
    if args.resume_phase2:
        from legged_lab.utils.oli_phase2_diagnostics import OliPhase2DiagnosticRunner

        runner_type = OliPhase2DiagnosticRunner
    runner = runner_type(env, agent.to_dict(), log_dir=str(run_dir), device=env.device)
    if (runner.num_obs, runner.num_privileged_obs, env.num_actions) != (1310, 1360, 29):
        raise RuntimeError("OLI Phase 2 expects actor=1310, critic=1360 and 29 actions")
    load_frozen_backbone(runner, args.checkpoint, resume_phase2=args.resume_phase2)
    policy = runner.alg.policy
    if not args.resume_phase2:
        with torch.inference_mode():
            obs, _ = env.get_observations()
            _, initial_residual = policy.actor_forward(obs)
            if not torch.equal(initial_residual, torch.zeros_like(initial_residual)):
                raise RuntimeError("New Phase 2 residual actor must start at zero")
    else:
        frozen = {name: param.detach().clone() for name, param in policy.named_parameters() if not param.requires_grad}
        print(f"[OLI Phase 2] Diagnostics: {runner.diagnostics_path}", flush=True)
        print(f"[OLI Phase 2] Peak samples: {runner.peaks_path}", flush=True)

    dump_yaml(str(run_dir / "params" / "env.yaml"), cfg)
    dump_yaml(str(run_dir / "params" / "agent.yaml"), agent)
    print(f"[OLI Phase 2] Logging to {run_dir}", flush=True)
    runner.learn(num_learning_iterations=agent.max_iterations, init_at_random_ep_len=False)
    if args.resume_phase2:
        if any(not torch.equal(param.detach(), frozen[name]) for name, param in policy.named_parameters() if name in frozen):
            raise RuntimeError("Frozen Phase 1 state changed during resume")
        print(f"OLI_PHASE2_DIAGNOSTICS_COMPLETE frozen_unchanged=True csv={runner.diagnostics_path}", flush=True)


if __name__ == "__main__":
    main()
