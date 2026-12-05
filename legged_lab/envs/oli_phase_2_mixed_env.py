"""Single-GPU rollout batch containing all three OLI teacher populations."""

from copy import copy
from functools import partial

import torch
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext
from rsl_rl.env import VecEnv

from legged_lab.envs.base.collaboration_env import FixedBarCollaborationEnv
from legged_lab.envs.base.no_object_env import NoObjectEnv
from legged_lab.utils.env_utils.no_object_scene import NoObjectSceneCfg


def _terrain_view(terrain, cfg):
    """Share the ground mesh while giving this population its own spawn origins."""
    view = copy(terrain)
    view.cfg = cfg
    view.configure_env_origins(terrain.terrain_origins)
    return view


class _PopulationScene(InteractiveScene):
    def __init__(self, topology, cfg, terrain=None):
        self._env_ns = f"/World/oli_{topology}/envs"
        cfg.replicate_physics = False
        # Install one filter spanning all populations after composing the stage.
        cfg.filter_collisions = False
        if terrain is not None:
            cfg.terrain.class_type = partial(_terrain_view, terrain)
            cfg.light = cfg.sky_light = None
        attachments = getattr(cfg, "fixed_bar_attachments", None)
        if attachments is not None:
            cfg.fixed_bar_attachments = None
        super().__init__(cfg)
        if attachments is not None:
            # Cloning only the joint prim cannot remap its sibling robot and
            # bar targets. Author the joints separately in every environment.
            name = attachments.prim_path.rsplit("/", 1)[-1]
            for env_path in self.env_prim_paths:
                attachments.spawn.func(f"{env_path}/{name}", attachments.spawn)

    @property
    def env_ns(self):
        return self._env_ns


class OliPhase2MixedEnv(VecEnv):
    """Advance all populations together and expose one PPO vector environment."""

    def __init__(self, configs, headless):
        self.cfg = configs["left"]
        self.headless = headless
        self.device = self.cfg.device
        self.physics_dt = self.cfg.sim.dt
        self.decimation = self.cfg.sim.decimation
        self.num_envs = sum(cfg.scene.num_envs for cfg in configs.values())
        FixedBarCollaborationEnv.seed(self.cfg.scene.seed)
        self.sim = SimulationContext(FixedBarCollaborationEnv._simulation_cfg(self.cfg))

        scenes = {}
        for topology, cfg in configs.items():
            if topology == "no_object":
                scene_cfg = NoObjectSceneCfg(cfg.scene, self.physics_dt, self.decimation * self.physics_dt)
            else:
                scene_cfg = FixedBarCollaborationEnv._scene_cfg(cfg)
            terrain = scenes["left"].terrain if scenes else None
            scenes[topology] = _PopulationScene(topology, scene_cfg, terrain)

        left_scene = scenes["left"]
        left_scene.cloner.filter_collisions(
            left_scene.physics_scene_path,
            "/World/collisions",
            [path for scene in scenes.values() for path in scene.env_prim_paths],
            global_paths=[left_scene.terrain.cfg.prim_path],
        )
        self.sim.reset()

        self.populations = {}
        for topology, cfg in configs.items():
            env_cls = NoObjectEnv if topology == "no_object" else FixedBarCollaborationEnv
            self.populations[topology] = env_cls(cfg, headless, shared_world=(self.sim, scenes[topology]))

        left = self.populations["left"]
        self.num_actions = left.num_actions
        self.max_episode_length = left.max_episode_length
        self._episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._slices = {}
        start = 0
        for topology, env in self.populations.items():
            if env.num_actions != self.num_actions or env.max_episode_length != self.max_episode_length:
                raise RuntimeError(f"OLI {topology} population violates the shared action or episode contract")
            stop = start + env.num_envs
            self._slices[topology] = slice(start, stop)
            env.episode_length_buf = self._episode_length_buf[start:stop]
            start = stop

    @property
    def episode_length_buf(self):
        return self._episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, values):
        # The runner assigns randomized initial lengths. Preserve each population's view.
        self._episode_length_buf.copy_(values)

    def reset(self):
        for env in self.populations.values():
            env.reset(torch.arange(env.num_envs, device=self.device))
        return self.get_observations()

    def get_observations(self):
        obs, extras = zip(*(env.get_observations() for env in self.populations.values()))
        critic = torch.cat([info["observations"]["critic"] for info in extras])
        return torch.cat(obs), {"observations": {"critic": critic}}

    def step(self, actions):
        targets = {
            name: env._process_actions(actions[self._slices[name]])
            for name, env in self.populations.items()
        }
        for _ in range(self.decimation):
            for name, env in self.populations.items():
                env._write_physics_step(targets[name])
            self.sim.step(render=False)
            for env in self.populations.values():
                env.scene.update(dt=self.physics_dt)
        if not self.headless:
            self.sim.render()

        transitions = {name: env._finish_step() for name, env in self.populations.items()}
        obs, rewards, dones, infos = zip(*transitions.values())
        return torch.cat(obs), torch.cat(rewards), torch.cat(dones), {
            "observations": {"critic": torch.cat([info["observations"]["critic"] for info in infos])},
            "time_outs": torch.cat([env.time_out_buf for env in self.populations.values()]),
            "log": {
                f"{name}/{key}": value
                for name, (_, _, _, info) in transitions.items()
                for key, value in info.get("log", {}).items()
            },
        }
