"""SFYG simulation profile. Gains are tunable simulation defaults, not calibration."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROFILE_PATH = ROOT / "assets" / "tron2" / "sfyg_profile.json"
SFYG_LEG_JOINTS = tuple(
    f"{joint}_{side}_Joint"
    for side in ("L", "R")
    for joint in ("proximal_pitch", "proximal_roll", "proximal_yaw", "knee", "ankle_pitch")
)
SFYG_COLA_ACTION_SCALE = 0.25
SFYG_COLA_ACTION_CLIP = 100.0
SFYG_COLA_HEIGHT_OFFSETS = (-0.245, 0.005)


def load_profile():
    path = Path(os.environ.get("COLA_TRON2_PROFILE", PROFILE_PATH))
    return json.loads(path.read_text(encoding="utf-8"))


def description_root():
    return Path(os.environ.get("COLA_TRON2_DESCRIPTION_ROOT", ROOT / "assets" / "tron2"))


def make_sfyg_asset():
    from legged_lab.assets.tron2 import make_tron2_asset
    from legged_lab.assets.tron2.sfyg_isaac import spawn_sfyg

    profile = load_profile()
    asset = make_tron2_asset(
        description_root(), "SFYG_TRON2A",
        joint_parameters=profile["joint_parameters"],
        base_position=profile["base_position"],
    )
    asset.spawn.func = spawn_sfyg
    return asset
