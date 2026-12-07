"""Fixed OLI Phase 1 playback and CSV tracking metrics."""

import csv
import math
from pathlib import Path

import numpy as np
import torch

from legged_lab.utils.oli_phase1_control import OliPhase1Control


SEGMENT_SECONDS = 4.0
# vx, vy, world wz, root height offset from nominal, hand excursion.
SEGMENTS = (
    ("stand", 0.0, 0.0, 0.0, 0.0, False),
    ("forward", 0.35, 0.0, 0.0, 0.0, False),
    ("backward", -0.25, 0.0, 0.0, 0.0, False),
    ("lateral", 0.0, 0.22, 0.0, 0.0, False),
    ("turn", 0.0, 0.0, 0.45, 0.0, False),
    ("lower", 0.0, 0.0, 0.0, -0.12, False),
    ("hands_standing", 0.0, 0.0, 0.0, 0.0, True),
    ("walk_and_move_hands", 0.25, 0.0, 0.0, 0.0, True),
    ("stop", 0.0, 0.0, 0.0, 0.0, False),
)
BASE_COMMAND_TEST = (
    ("stand", 0.0, 0.0, 0.0, 0.0, False),
    ("crouch_in_place", 0.0, 0.0, 0.0, -0.12, False),
    ("crouched_forward", 0.20, 0.0, 0.0, -0.12, False),
    ("stand_up", 0.0, 0.0, 0.0, 0.0, False),
)
BASE_FIELDS = ("vx_m_s", "vy_m_s", "wz_rad_s", "height_m")
ERROR_FIELDS = (
    *(f"{field}_abs_err" for field in BASE_FIELDS),
    "left_hand_pos_err_m", "right_hand_pos_err_m",
    "left_hand_rot_err_deg", "right_hand_rot_err_deg",
)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, checkpoint, seed):
    segments = {"all": rows}
    for row in rows:
        segments.setdefault(row["segment"], []).append(row)
    summary = []
    for name, samples in segments.items():
        result = {
            "segment": name, "checkpoint": str(checkpoint), "seed": seed, "samples": len(samples),
            "falls": sum(row["fall"] for row in samples),
            "timeouts": sum(row["timeout"] for row in samples),
        }
        for field in ERROR_FIELDS:
            values = [row[field] for row in samples]
            result[f"{field}_mean"] = float(np.mean(values))
            result[f"{field}_p95"] = float(np.percentile(values, 95))
        for field in ("vx_m_s", "height_m"):
            for kind in ("cmd", "actual"):
                key = f"{kind}_{field}"
                result[f"{key}_mean"] = float(np.mean([row[key] for row in samples]))
        summary.append(result)
    return summary


class FixedPhase1Evaluation:
    def __init__(self, env, segments):
        from isaaclab.utils import math as math_utils

        self.math = math_utils
        self.segments = segments
        self.steps_per_segment = round(SEGMENT_SECONDS / env.step_dt)
        self.total_steps = self.steps_per_segment * len(self.segments)
        self.root_height = env.cfg.scene.robot.init_state.pos[2]
        self.control = OliPhase1Control(env)
        self.hand_ids, _ = env.robot.find_bodies(
            ["left_hand_manip", "right_hand_manip"], preserve_order=True
        )
        if len(self.hand_ids) != 2:
            raise RuntimeError("Expected both OLI hand_manip bodies")
        self.hand_offset = torch.tensor([[0.04, 0.0, 0.05], [0.04, 0.0, 0.05]], device=env.device)

    def set_command(self, env, step):
        index, offset = divmod(step, self.steps_per_segment)
        _, vx, vy, wz, height_delta, moving_hands = self.segments[index]
        self.control.set_command((vx, vy, wz, self.root_height + height_delta))
        if not moving_hands:
            return

        # Smooth out and back, with opposite pitch offsets on the two hands.
        phase = offset / max(self.steps_per_segment - 1, 1)
        excursion = math.sin(math.pi * phase) ** 2
        pose = env.pose_command_generator
        xyz = self.control.center_xyz + excursion * self.hand_offset
        angle = math.radians(12.0) * excursion / 2.0
        delta = self.control.center_quat.new_tensor([
            [math.cos(angle), 0.0, math.sin(angle), 0.0],
            [math.cos(angle), 0.0, -math.sin(angle), 0.0],
        ])
        quat = self.math.quat_mul(delta, self.control.center_quat)
        pose.left_xyz[0], pose.right_xyz[0] = xyz
        pose.left_quat[0], pose.right_quat[0] = quat

    def measure(self, env, trial, step):
        robot = env.robot.data
        base_command = env.command_generator.command[0]
        root_quat = robot.root_quat_w[0:1]
        yaw_frame_velocity = self.math.quat_apply_inverse(
            self.math.yaw_quat(root_quat), robot.root_lin_vel_w[0:1]
        )[0]
        actual = torch.stack((yaw_frame_velocity[0], yaw_frame_velocity[1],
                              robot.root_ang_vel_w[0, 2], robot.root_pos_w[0, 2]))
        hand_command = env.pose_command_generator.command[0]
        hand_root_quat = root_quat.expand(2, -1).contiguous()
        hand_xyz = self.math.quat_apply(hand_root_quat, hand_command[8:14].reshape(2, 3)) + robot.root_pos_w[0]
        hand_quat = self.math.quat_mul(hand_root_quat, hand_command[:8].reshape(2, 4))
        pos_error = torch.linalg.vector_norm(robot.body_link_pos_w[0, self.hand_ids] - hand_xyz, dim=-1)
        rot_error = torch.rad2deg(self.math.quat_error_magnitude(robot.body_link_quat_w[0, self.hand_ids], hand_quat))
        errors = torch.cat(((actual - base_command).abs(), pos_error, rot_error))
        values = torch.cat((base_command, actual, errors, env.reset_buf[:1], env.time_out_buf[:1])).tolist()
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError(f"Non-finite Phase 1 measurement at trial {trial}, step {step}")
        index, offset = divmod(step, self.steps_per_segment)
        row = {
            "trial": trial, "step": step + 1, "time_s": (step + 1) * env.step_dt,
            "segment": self.segments[index][0], "segment_time_s": (offset + 1) * env.step_dt,
        }
        row.update(zip((f"cmd_{field}" for field in BASE_FIELDS), values[:4], strict=True))
        row.update(zip((f"actual_{field}" for field in BASE_FIELDS), values[4:8], strict=True))
        row.update(zip(ERROR_FIELDS, values[8:-2], strict=True))
        terminated, timeout = map(bool, values[-2:])
        row.update(fall=int(terminated and not timeout), timeout=int(timeout))
        return row


def run_fixed_phase1(env, policy, metrics_dir, repeats, checkpoint, seed, frame_robot=None, *, segments=SEGMENTS):
    evaluation = FixedPhase1Evaluation(env, segments)
    rows = []
    env_ids = torch.arange(1, device=env.device)
    with torch.inference_mode():
        for trial in range(1, repeats + 1):
            env.reset(env_ids)
            evaluation.set_command(env, 0)
            obs, _ = env.get_observations()
            for step in range(evaluation.total_steps):
                if step % evaluation.steps_per_segment == 0:
                    name = segments[step // evaluation.steps_per_segment][0]
                    print(f"[Phase 1 evaluation] trial {trial}/{repeats} {name}", flush=True)
                obs, _, _, _ = env.step(
                    policy(obs),
                    observe_transition=lambda env: rows.append(evaluation.measure(env, trial, step)),
                    set_next_command=lambda env: evaluation.set_command(env, (step + 1) % evaluation.total_steps),
                )
                if frame_robot is not None and step % 5 == 0:
                    frame_robot(env)

    metrics_dir = Path(metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows, checkpoint, seed)
    write_csv(metrics_dir / "phase1_steps.csv", rows)
    write_csv(metrics_dir / "phase1_summary.csv", summary)
    print(f"PHASE1_EVAL_COMPLETE steps={len(rows)} falls={summary[0]['falls']} output={metrics_dir}", flush=True)
