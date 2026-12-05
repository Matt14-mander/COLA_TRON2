"""Isaac Sim entry-point lifecycle helpers."""

from __future__ import annotations

from collections.abc import Callable
from inspect import signature
import os
import sys
import traceback
from typing import Any


def simulation_log_options(simulation_cfg_type: type) -> dict[str, str]:
    """Pass the simulation log directory only on IsaacLab builds that accept it."""
    if "log_dir" not in signature(simulation_cfg_type).parameters:
        return {}
    return {"log_dir": os.environ.get("COLA_ISAACLAB_LOG_DIR", os.path.abspath("logs/isaaclab"))}


def physx_external_force_options(physx_cfg_type: type) -> dict[str, bool]:
    """Enable per-iteration external-force handling when exposed by IsaacLab."""
    if "enable_external_forces_every_iteration" in signature(physx_cfg_type).parameters:
        return {"enable_external_forces_every_iteration": True}
    return {}


def run_with_simulation_app(simulation_app: Any, entrypoint: Callable[[], None]) -> None:
    """Run an entry point and terminate Kit without hiding Python failures.

    Isaac Sim 5.1 cleanup can obscure an active exception and can stall when
    another Kit process owns the shared key-value database. Each COLA entry
    point is a standalone process, so fast cleanup is sufficient here.
    """

    try:
        entrypoint()
    except BaseException:
        # Isaac Sim's skip-cleanup path performs an immediate successful
        # process exit, so calling it here hides both the traceback and the
        # non-zero status.  Emit the complete failure first, then terminate
        # this standalone worker process with an unambiguous error code.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    else:
        try:
            simulation_app.close(skip_cleanup=True)
        except TypeError:
            # Isaac Sim 4.5 has no skip_cleanup keyword. The released target is
            # 5.1, but accepting 4.5 here keeps local smoke tests usable.
            simulation_app.close()
