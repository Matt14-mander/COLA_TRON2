"""Train only the OLI Phase 2 residual teacher on one GPU."""

import argparse
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained OLI Phase 1 checkpoint.")
    parser.add_argument("--num_envs", type=int, default=128)
    parser.add_argument("--max_iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_name", default="oli_phase2_low_load")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Phase 1 checkpoint not found: {args.checkpoint}")
    if args.num_envs < 1 or args.max_iterations < 1:
        parser.error("Environment and iteration counts must be positive")
    launcher = AppLauncher(args)
    from legged_lab.utils.app import run_with_simulation_app

    run_with_simulation_app(launcher.app, lambda: train(args))


def load_frozen_backbone(runner, checkpoint):
    import torch

    policy = runner.alg.policy
    state = torch.load(checkpoint, map_location=runner.device, weights_only=False)["model_state_dict"]
    if any(name.startswith(("residual_actor.", "residual_critic.")) for name in state):
        raise ValueError("--checkpoint must point to OLI Phase 1, not a residual teacher")
    for name, tensor in policy.state_dict().items():
        if name.startswith(("actor.", "critic.")) and (name not in state or tensor.shape != state[name].shape):
            raise ValueError(f"Incompatible or missing Phase 1 tensor: {name}")
    if policy.load_state_dict(state):
        raise RuntimeError("Expected a Phase 1 backbone initialization")

    residual_ids = {
        id(param) for network in (policy.residual_actor, policy.residual_critic) for param in network.parameters()
    }
    optimized_ids = {id(param) for group in runner.alg.optimizer.param_groups for param in group["params"]}
    if optimized_ids != residual_ids:
        raise RuntimeError("Unexpected Phase 2 optimizer parameter set")
    for param in policy.parameters():
        param.requires_grad_(id(param) in residual_ids)
    print(f"OLI_PHASE2_BACKBONE_LOADED {checkpoint} frozen=True residual_only=True", flush=True)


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
    runner = OnPolicyRunnerWholePipeResi(env, agent.to_dict(), log_dir=str(run_dir), device=env.device)
    if (runner.num_obs, runner.num_privileged_obs, env.num_actions) != (1310, 1360, 29):
        raise RuntimeError("OLI Phase 2 expects actor=1310, critic=1360 and 29 actions")
    load_frozen_backbone(runner, args.checkpoint)
    with torch.inference_mode():
        policy = runner.alg.policy
        obs, _ = env.get_observations()
        _, initial_residual = policy.actor_forward(obs)
        if not torch.equal(initial_residual, torch.zeros_like(initial_residual)):
            raise RuntimeError("New Phase 2 residual actor must start at zero")

    dump_yaml(str(run_dir / "params" / "env.yaml"), cfg)
    dump_yaml(str(run_dir / "params" / "agent.yaml"), agent)
    print(f"[OLI Phase 2] Logging to {run_dir}", flush=True)
    runner.learn(num_learning_iterations=agent.max_iterations, init_at_random_ep_len=False)


if __name__ == "__main__":
    main()
