"""Per-rollout diagnostics for resuming the frozen-backbone OLI teacher."""

import csv
from pathlib import Path
from statistics import mean

import torch
from rsl_rl.runners import OnPolicyRunnerWholePipeResi


def tensor_statistics(values, prefix):
    values = values.detach().flatten()
    finite = values[torch.isfinite(values)]
    result = {f"{prefix}_nonfinite_count": values.numel() - finite.numel()}
    result.update({
        f"{prefix}_{name}": value for name, value in zip(
            ("mean", "min", "max", "abs_p95", "abs_peak"),
            (
                float(finite.mean()), float(finite.min()), float(finite.max()),
                float(torch.quantile(finite.abs(), 0.95)), float(finite.abs().max()),
            ) if finite.numel() else (None,) * 5,
            strict=True,
        )
    })
    return result


class OliPhase2DiagnosticRunner(OnPolicyRunnerWholePipeResi):
    """Observe the existing runner without changing its PPO updates."""

    def __init__(self, env, train_cfg, log_dir, device):
        super().__init__(env, train_cfg, log_dir=log_dir, device=device)
        self.diagnostics_path = Path(log_dir) / "phase2_resume_diagnostics.csv"
        self._action_samples = []
        self._action_total = 0
        self._residual_head = None
        self._residual_hook = self.alg.policy.residual_actor.register_forward_hook(self._capture_residual)
        self.env.action_diagnostics = self._capture_actions

    def _capture_residual(self, _module, _inputs, output):
        if torch.is_inference_mode_enabled():
            self._residual_head = output.detach()

    def _capture_actions(self, delayed_actions, clip):
        residual = self._residual_head
        if residual is None:
            raise RuntimeError("Missing residual output for rollout action")
        self._residual_head = None
        self._action_total += delayed_actions.numel()
        self._action_samples.append(torch.stack((
            residual.abs().amax(), (delayed_actions.abs() > clip).sum(),
            (~torch.isfinite(residual)).sum(), (~torch.isfinite(delayed_actions)).sum(),
            delayed_actions.abs().amax(),
        )))

    def log(self, locs, width=80, pad=35):
        # The pinned runner's storage.clear() resets the index only. These
        # tensors are still the sampled critic outputs and GAE return targets
        # computed before PPO updated the networks for this iteration.
        storage = self.alg.storage
        if self._action_total != storage.actions.numel():
            raise RuntimeError("Action diagnostics did not capture one complete rollout")
        samples = torch.stack(self._action_samples)
        row = {
            "iteration": locs["it"],
            "mean_episode_length_steps": mean(locs["lenbuffer"]) if locs["lenbuffer"] else None,
            "value_loss": locs["loss_dict"]["value_function"],
            "learning_rate": self.alg.learning_rate,
            "residual_preclip_abs_peak": float(samples[:, 0].max()),
            "action_components_clipped_fraction": float(samples[:, 1].sum()) / self._action_total,
            "residual_nonfinite_count": int(samples[:, 2].sum()),
            "action_nonfinite_count": int(samples[:, 3].sum()),
            "delayed_action_preclip_abs_peak": float(samples[:, 4].max()),
            "action_clip_limit": self.env.clip_actions,
            **tensor_statistics(storage.values, "critic_pred"),
            **tensor_statistics(storage.returns, "return_target"),
        }
        exists = self.diagnostics_path.exists()
        with self.diagnostics_path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if not exists:
                writer.writeheader()
            writer.writerow(row)
        self._action_samples.clear()
        self._action_total = 0
        super().log(locs, width, pad)
