"""Visual skins for the G1. A skin only adds visual geoms and swaps materials on visual geoms,
so the physics (masses, inertias, contacts, trajectories) stays identical to the plain robot.

    spec = mujoco.MjSpec.from_file(str(ensure_g1()))
    skins.apply(spec, "yash")
"""
import importlib

SKINS = ("yash",)


def apply(spec, name):
    """Dress the G1 in `spec` (loaded from robot.ensure_g1()) in skin `name`; None does nothing."""
    if name is None:
        return
    if name not in SKINS:
        raise ValueError(f"unknown skin {name!r}; choose from {SKINS}")
    importlib.import_module(f"{__name__}.{name}").apply(spec)
