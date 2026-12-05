"""Per-rollout diagnostics for resuming the frozen-backbone OLI teacher."""

import csv
from dataclasses import dataclass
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


@dataclass
class ActionFrame:
    sampled: torch.Tensor
    delayed: torch.Tensor
    base: torch.Tensor
    residual: torch.Tensor
    lag: torch.Tensor
    episode_step: torch.Tensor


def finite_abs_argmax(values):
    finite = torch.isfinite(values).flatten()
    if not finite.any():
        return None
    return int(values.abs().flatten().masked_fill(~finite, -torch.inf).argmax())


def peak_sample_rows(frames, values, returns, previous, joint_names, iteration, clip):
    """Match each peak to an action decision, even across rollout boundaries."""
    steps, envs, joints = values.shape[0], *frames[0].sampled.shape
    value_index = finite_abs_argmax(values)
    critic_key = divmod(value_index, envs) if value_index is not None else None
    action_index = finite_abs_argmax(torch.stack([frame.delayed for frame in frames]))
    if action_index is None:
        action_key = None
    else:
        time_env, joint = divmod(action_index, joints)
        time, env = divmod(time_env, envs)
        action_key = time, env, joint

    def source(step, env):
        if step >= 0:
            return frames[step], iteration, step, values[step, env, 0], returns[step, env, 0]
        if step != -1 or previous is None:
            raise RuntimeError("Cannot resolve the delayed action's source")
        old_iter, old_step, frame, old_values, old_returns = previous
        return frame, old_iter, old_step, old_values[env, 0], old_returns[env, 0]

    action_source = None
    if action_key is not None:
        time, env, _ = action_key
        action_source = (time - int(frames[time].lag[env]), env)

    same_applied = critic_key is not None and action_key is not None and critic_key == action_key[:2]
    same_source = critic_key is not None and critic_key == action_source
    rows = []
    peaks = []
    if critic_key is not None:
        time, env = critic_key
        joint = finite_abs_argmax(frames[time].sampled[env])
        if joint is not None:
            peaks.append(("critic_abs_peak", time, env, joint, time, "largest_sampled_action_at_critic_state"))
    if action_key is not None:
        time, env, joint = action_key
        peaks.append(("total_action_abs_peak", time, env, joint, action_source[0], "peak_delayed_action"))
    for peak, time, env, joint, source_step, joint_role in peaks:
        frame, source_iter, source_index, source_value, source_return = source(source_step, env)
        sampled = frame.sampled[env, joint]
        applied = frames[time].delayed[env, joint]
        if peak == "total_action_abs_peak" and not torch.equal(sampled, applied):
            raise RuntimeError("Action delay source does not reproduce the recorded pre-clip action")
        base = frame.base[env, joint]
        residual = frame.residual[env, joint]
        rows.append({
            "iteration": iteration, "peak": peak, "env_id": env, "rollout_step": time + 1,
            "episode_step": int(frames[time].episode_step[env]),
            "joint_index": joint, "joint_name": joint_names[joint], "joint_role": joint_role,
            "critic_pred_at_peak_step": float(values[time, env, 0]),
            "return_target_at_peak_step": float(returns[time, env, 0]),
            "action_source_iteration": source_iter, "action_source_rollout_step": source_index + 1,
            "action_source_episode_step": int(frame.episode_step[env]),
            "action_source_lag_steps": time - source_step,
            "critic_pred_at_action_source": float(source_value), "return_target_at_action_source": float(source_return),
            "base_action": float(base), "residual_action": float(residual),
            "exploration_noise": float(sampled - (base + residual)), "sampled_total_action": float(sampled),
            "delayed_total_preclip_at_peak_step": float(applied), "clipped_at_peak_step": float(applied.clamp(-clip, clip)),
            "same_critic_and_action_application_state": int(same_applied),
            "same_critic_and_action_source_state": int(same_source),
        })
    assert steps == len(frames)
    return rows


def append_csv(path, rows):
    if not rows:
        return
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


class OliPhase2DiagnosticRunner(OnPolicyRunnerWholePipeResi):
    """Observe the existing runner without changing its PPO updates."""

    def __init__(self, env, train_cfg, log_dir, device):
        super().__init__(env, train_cfg, log_dir=log_dir, device=device)
        self.diagnostics_path = Path(log_dir) / "phase2_resume_diagnostics.csv"
        self.peaks_path = Path(log_dir) / "phase2_peak_samples.csv"
        if env.cfg.domain_rand.action_delay.params["max_delay"] > 1:
            raise ValueError("OLI peak tracing supports up to one policy step of action delay")
        self._joint_names = [env.robot.data.joint_names[i] for i in env.policy_joint_ids]
        self._action_samples = []
        self._frames = []
        self._previous = None
        self._action_total = 0
        self._base_head = None
        self._residual_head = None
        self._base_hook = self.alg.policy.actor.register_forward_hook(self._capture_base)
        self._residual_hook = self.alg.policy.residual_actor.register_forward_hook(self._capture_residual)
        self.env.action_diagnostics = self._capture_actions

    def _capture_residual(self, _module, _inputs, output):
        if torch.is_inference_mode_enabled():
            self._residual_head = output.detach()

    def _capture_base(self, _module, _inputs, output):
        if torch.is_inference_mode_enabled():
            self._base_head = output.detach()

    def _capture_actions(self, actions, delayed_actions, clip):
        base = self._base_head
        residual = self._residual_head
        if base is None or residual is None:
            raise RuntimeError("Missing actor outputs for rollout action")
        self._base_head = self._residual_head = None
        episode_step = self.env.episode_length_buf + 1
        # A reset clears the delay buffer. Its first push has no effective lag.
        lag = torch.minimum(self.env.action_buffer.time_lags, episode_step - 1)
        self._frames.append(ActionFrame(actions.detach().clone(), delayed_actions.detach().clone(),
                                        base, residual, lag, episode_step))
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
        append_csv(self.diagnostics_path, [row])
        peaks = peak_sample_rows(self._frames, storage.values, storage.returns, self._previous,
                                 self._joint_names, locs["it"], self.env.clip_actions)
        append_csv(self.peaks_path, peaks)
        self._previous = (locs["it"], len(self._frames) - 1, self._frames[-1],
                          storage.values[-1].clone(), storage.returns[-1].clone())
        self._frames.clear()
        self._action_samples.clear()
        self._action_total = 0
        super().log(locs, width, pad)
