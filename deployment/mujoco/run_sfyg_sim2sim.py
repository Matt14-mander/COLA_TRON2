#!/usr/bin/env python3
"""Run a Phase-1 or Phase-3 SFYG policy in the bundled robot-only MJCF."""

from __future__ import annotations

import argparse
from collections import deque
import csv
import json
from pathlib import Path
import sys
import time
import os

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from legged_lab.assets.tron2.sfyg import (
    SFYG_COLA_ACTION_CLIP, SFYG_COLA_ACTION_SCALE, SFYG_COLA_HEIGHT_OFFSETS, SFYG_LEG_JOINTS,
)

DEFAULT_MODEL = ROOT / "assets/tron2/tron2/SFYG_TRON2A/xml/robot.xml"
DEFAULT_PROFILE = ROOT / "assets/tron2/sfyg_profile.json"
SIM_DT = .001
POLICY_DT = .02
ANGULAR_VELOCITY_SCALE = .25
JOINT_VELOCITY_SCALE = .05


def native_path(path):
    """Use an ASCII 8.3 path for native Windows loaders."""
    resolved = str(path.resolve())
    if os.name != "nt" or resolved.isascii():
        return resolved
    import ctypes
    buffer = ctypes.create_unicode_buffer(32768)
    if not ctypes.windll.kernel32.GetShortPathNameW(resolved, buffer, len(buffer)):
        raise OSError(f"Could not create a Windows short path for {resolved}")
    return buffer.value


def rotate_inverse(q, vector):
    w, x, y, z = q
    rotation = np.array([
        [1 - 2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y)],
    ])
    return rotation.T @ vector


class Simulation:
    def __init__(self, args):
        self.profile = json.loads(args.profile.read_text(encoding="utf-8"))
        self.model = mujoco.MjModel.from_xml_path(native_path(args.model))
        self.data = mujoco.MjData(self.model)
        self.device = torch.device(args.device)
        with args.policy.open("rb") as stream:
            self.policy = torch.jit.load(stream, map_location=self.device).eval()
        self.kind, self.history_length, self.frame_width, self.num_actions = self.detect_contract()
        self.base_policy = self.kind == "phase1_base"
        self.cola_base = self.base_policy and args.base_config == "cola"
        self.policy_names = list(SFYG_LEG_JOINTS) if self.base_policy else self.profile["policy_joint_names"]
        self.physics_dt = 0.0025 if self.base_policy else SIM_DT
        self.model.opt.timestep = self.physics_dt
        self.decimation = round(POLICY_DT / self.physics_dt)

        movable = []
        for joint_id in range(self.model.njnt):
            kind = self.model.jnt_type[joint_id]
            if kind in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                movable.append(joint_id)
        names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in movable]
        if set(names) != set(self.profile["joint_parameters"]):
            raise RuntimeError("MJCF movable joints do not match the SFYG profile")
        name_to_id = dict(zip(names, movable))
        control_names = list(self.policy_names)
        if self.base_policy:
            control_names.extend(name for name in names if name not in self.policy_names)
        control_ids = [name_to_id[name] for name in control_names]
        self.control_qpos = self.model.jnt_qposadr[control_ids]
        self.control_dof = self.model.jnt_dofadr[control_ids]
        self.qpos = self.control_qpos[:self.num_actions]
        self.dof = self.control_dof[:self.num_actions]
        self.policy_limits = self.model.jnt_range[control_ids[:self.num_actions]]
        actuator_by_joint = {int(self.model.actuator_trnid[i, 0]): i for i in range(self.model.nu)}
        self.actuators = np.array([actuator_by_joint[i] for i in control_ids])
        if self.base_policy and not np.allclose(self.model.actuator_gear[self.actuators, 0], 1.0):
            raise RuntimeError("SFYG base PD expects unit-gear motors")
        free = [i for i in range(self.model.njnt) if self.model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE]
        if len(free) != 1:
            raise RuntimeError("SFYG MJCF must have exactly one floating-base joint")
        self.base_qpos = int(self.model.jnt_qposadr[free[0]])
        self.base_dof = int(self.model.jnt_dofadr[free[0]])
        self.base_body = int(self.model.jnt_bodyid[free[0]])
        self.foot_ids = {self.model.body(name).id for name in self.profile["feet_body_names"]}
        self.contact_wrench = np.zeros(6)
        self.body_velocity = np.zeros(6)

        parameters = self.profile["joint_parameters"]
        self.defaults = np.array([parameters[n]["default_position"] for n in control_names])
        self.kp = np.array([parameters[n]["stiffness"] for n in control_names])
        self.kd = np.array([parameters[n]["damping"] for n in control_names])
        self.effort = np.array([parameters[n]["effort_limit"] for n in control_names])
        self.action_scale = SFYG_COLA_ACTION_SCALE if self.cola_base else float(self.profile["action_scale"])
        self.action_clip = SFYG_COLA_ACTION_CLIP if self.cola_base else 5.0
        self.pose = np.asarray(self.profile["ee_quaternion_base"] + self.profile["ee_position_base"], dtype=np.float32)
        default_command = (0., 0., 0., self.profile["base_position"][2])
        self.mass = float(args.mass_observation_kg)
        height = default_command[3]
        self.command_limits = ((-.3, .5), (-.2, .2), (-.5, .5), (height - .04, height + .04))
        if self.base_policy:
            self.command_limits = ((.20, .45), (0., 0.), (0., 0.), (height, height))
        if self.cola_base:
            self.command_limits = (
                (-.75, 1.05), (-.5, .5), (-1.2, 1.2),
                tuple(height + offset for offset in SFYG_COLA_HEIGHT_OFFSETS),
            )
        if self.kind == "student":
            if args.command is not None:
                raise ValueError("Phase-3 students use their masked training command; omit --command")
            self.command = np.array(default_command, dtype=np.float32)
        else:
            self.set_command(args.command or default_command)
        mass_lower, mass_upper = self.profile["bar_mass_range"]
        if not mass_lower - .5 <= self.mass <= mass_upper + .5:
            raise ValueError(
                f"mass observation {self.mass:g} is outside the training support "
                f"[{mass_lower - .5:g}, {mass_upper + .5:g}] kg"
            )
        self.history = deque(maxlen=self.history_length)
        self.previous_action = np.zeros(self.num_actions, dtype=np.float32)
        self.target = self.defaults.copy()
        self.reset()

    @torch.inference_mode()
    def detect_contract(self):
        candidates = (("phase1_base", 10, 40, 10), ("phase1", 10, 65, 16), ("student", 25, 66, 16))
        matches = []
        for item in candidates:
            try:
                result = self.policy(torch.zeros(1, item[1]*item[2], device=self.device))
                if tuple(result.shape) == (1, item[3]):
                    matches.append(item)
            except (RuntimeError, ValueError):
                pass
        if len(matches) != 1:
            raise RuntimeError(f"Expected one SFYG policy input contract; matched {matches}")
        return matches[0]

    def set_command(self, command):
        values = np.asarray(command, dtype=np.float64)
        if values.shape != (4,) or not np.isfinite(values).all():
            raise ValueError("Expected finite [vx, vy, wz, h]")
        for axis, (value, (lower, upper)) in enumerate(zip(values, self.command_limits, strict=True)):
            if axis == 0 and self.base_policy and value == 0.0:
                continue
            if not lower - 1e-7 <= value <= upper + 1e-7:
                raise ValueError(f"Command axis {axis}: {value:g} is outside [{lower:g}, {upper:g}]")
        self.command = values.astype(np.float32)

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.base_qpos:self.base_qpos+7] = (*self.profile["base_position"], 1., 0., 0., 0.)
        for name, values in self.profile["joint_parameters"].items():
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            self.data.qpos[self.model.jnt_qposadr[joint_id]] = values["default_position"]
        self.data.qvel.fill(0.)
        self.data.ctrl.fill(0.)
        mujoco.mj_forward(self.model, self.data)
        self.previous_action.fill(0.)
        self.target[:] = self.defaults
        self.history.clear()

    def frame(self):
        q = self.data.qpos[self.qpos] - self.defaults[:self.num_actions]
        dq = self.data.qvel[self.dof]
        quat = self.data.qpos[self.base_qpos+3:self.base_qpos+7]
        omega = self.data.qvel[self.base_dof+3:self.base_dof+6]
        pieces = [self.command]
        if not self.base_policy:
            pieces.append(self.pose)
        pieces.extend([omega*ANGULAR_VELOCITY_SCALE,
                  rotate_inverse(quat, np.array([0., 0., -1.])), q,
                  dq*JOINT_VELOCITY_SCALE, self.previous_action])
        if self.kind == "student":
            pieces.append(np.array([self.mass]))
        frame = np.concatenate(pieces).astype(np.float32)
        if frame.shape != (self.frame_width,):
            raise RuntimeError(f"Unexpected observation frame: {frame.shape}")
        return frame

    @torch.inference_mode()
    def policy_step(self):
        frame = self.frame()
        if not self.history:
            self.history.extend(frame.copy() for _ in range(self.history_length))
        else:
            self.history.append(frame)
        obs = torch.from_numpy(np.clip(np.concatenate(self.history), -100., 100.)).unsqueeze(0).to(self.device)
        action = self.policy(obs).squeeze(0).cpu().numpy()
        if action.shape != (self.num_actions,) or not np.isfinite(action).all():
            raise RuntimeError("Policy returned an invalid action")
        clipped = np.clip(action, -self.action_clip, self.action_clip)
        # Isaac's action history records the action before the control clamp.
        self.previous_action[:] = action if self.base_policy else clipped
        target = self.defaults[:self.num_actions] + self.action_scale * clipped
        if self.base_policy:
            target = np.clip(target, self.policy_limits[:, 0], self.policy_limits[:, 1])
        self.target[:self.num_actions] = target

    def physics_step(self):
        torque = self.kp*(self.target-self.data.qpos[self.control_qpos]) - self.kd*self.data.qvel[self.control_dof]
        self.data.ctrl[self.actuators] = np.clip(torque, -self.effort, self.effort)
        mujoco.mj_step(self.model, self.data)

    def measure(self):
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.base_body, self.body_velocity, 0,
        )
        w, x, y, z = self.data.qpos[self.base_qpos+3:self.base_qpos+7]
        yaw = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        vx, vy = self.body_velocity[3:5]
        return np.array([
            np.cos(yaw)*vx + np.sin(yaw)*vy, -np.sin(yaw)*vx + np.cos(yaw)*vy,
            self.body_velocity[2], self.data.qpos[self.base_qpos + 2],
        ])

    def nonfoot_contact(self):
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            bodies = self.model.geom_bodyid[[contact.geom1, contact.geom2]]
            if any(body != 0 and body not in self.foot_ids for body in bodies):
                mujoco.mj_contactForce(self.model, self.data, index, self.contact_wrench)
                if np.linalg.norm(self.contact_wrench[:3]) > 1.0:
                    return True
        return False


def run_sequence(sim, viewer, output):
    """Run the same continuous, flat-ground sequence as the Isaac evaluation."""
    if not sim.cola_base:
        raise ValueError("--summary-csv requires the 10-action SFYG COLA base policy")
    height = sim.profile["base_position"][2]
    cases = (
        ("forward", (0.35, 0., 0., height), 8),
        ("stop", (0., 0., 0., height), 4),
        ("crouch", (0., 0., 0., height - .06), 4),
        ("crouched_forward", (0.35, 0., 0., height - .06), 8),
    )
    rows = []
    deadline = time.perf_counter()
    for name, command, seconds in cases:
        sim.set_command(command)
        target = np.asarray(command)
        samples, steady = [], []
        falls = 0
        planned_steps = round(seconds / POLICY_DT)
        for step in range(planned_steps):
            sim.policy_step()
            nonfoot = False
            for substep in range(sim.decimation):
                sim.physics_step()
                if substep >= sim.decimation - 3:
                    nonfoot |= sim.nonfoot_contact()
            actual = sim.measure()
            if not np.isfinite(actual).all() or not np.isfinite(sim.data.qpos).all() or not np.isfinite(sim.data.qvel).all():
                raise RuntimeError(f"MuJoCo state became non-finite during {name}, step {step + 1}")
            if nonfoot:
                falls += 1
                sim.reset()
            else:
                samples.append(actual)
                if step * POLICY_DT >= 2.0:
                    steady.append(actual)
            if viewer is not None and viewer.is_running():
                viewer.sync()
                deadline += POLICY_DT
                time.sleep(max(0., deadline - time.perf_counter()))

        actual = np.mean(samples, axis=0) if samples else np.full(4, np.nan)
        mae = np.mean(np.abs(np.asarray(samples) - target), axis=0) if samples else np.full(4, np.nan)
        row = {"segment": name, "planned_steps": planned_steps, "samples": len(samples), "falls": falls}
        for field, cmd, value, error in zip(("vx", "vy", "wz", "height"), target, actual, mae, strict=True):
            row.update({f"target_{field}": cmd, f"actual_{field}": value, f"{field}_mae": error})
        row["after_2s_samples"] = len(steady)
        row["after_2s_vx"] = np.mean(steady, axis=0)[0] if steady else np.nan
        row["after_2s_height"] = np.mean(steady, axis=0)[3] if steady else np.nan
        row["after_2s_height_err_p95"] = (
            np.percentile(np.abs(np.asarray(steady)[:, 3] - target[3]), 95) if steady else np.nan
        )
        rows.append(row)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"SFYG_SIM2SIM_COMPLETE cases={len(rows)} falls={sum(row['falls'] for row in rows)} output={output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--duration", type=float, default=20.)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--command", nargs=4, type=float)
    parser.add_argument("--base-config", choices=("cola", "pilot"), default="cola")
    parser.add_argument("--summary-csv", type=Path, help="Run the four-case SFYG COLA sequence and save its summary.")
    parser.add_argument("--mass-observation-kg", type=float, default=1.4)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.duration <= 0:
        parser.error("--duration must be positive")
    if args.command is not None and args.summary_csv is not None:
        parser.error("--command and --summary-csv are mutually exclusive")
    sim = Simulation(args)
    viewer = None
    if not args.headless:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
    if args.summary_csv is not None:
        try:
            run_sequence(sim, viewer, args.summary_csv)
        finally:
            if viewer is not None:
                viewer.close()
        return
    steps = round(args.duration / sim.physics_dt)
    start = time.perf_counter()
    for step in range(steps):
        if step % sim.decimation == 0:
            sim.policy_step()
        sim.physics_step()
        if viewer is not None:
            viewer.sync()
            target = start + (step + 1) * sim.physics_dt
            time.sleep(max(0., target - time.perf_counter()))
    if not np.isfinite(sim.data.qpos).all() or not np.isfinite(sim.data.qvel).all():
        raise RuntimeError("MuJoCo state became non-finite")
    base_height = float(sim.data.qpos[sim.base_qpos + 2])
    if viewer is not None:
        viewer.close()
    print(
        f"SFYG_SIM2SIM_PASS kind={sim.kind} steps={steps} "
        f"actions={sim.num_actions} base_height={base_height:.4f}"
    )


if __name__ == "__main__":
    main()
