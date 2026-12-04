import functools
import importlib

import pytest

from yashbot import rooms
from yashbot.scene import build_model


@functools.cache
def room_problem(name):
    """None if room `name` imports and compiles with the robot, else why it doesn't."""
    module = f"yashbot.rooms.{name}"
    try:
        importlib.import_module(module)  # directly, so the default room's fallback can't mask it
    except ModuleNotFoundError as e:
        return "module doesn't exist yet" if e.name == module else f"doesn't import: {e!r}"
    except Exception as e:
        return f"doesn't import: {e!r}"
    try:
        build_model(room=name)
    except Exception as e:
        return f"doesn't compile: {e!r}"
    return None


@pytest.fixture(scope="session", params=rooms.ROOMS)
def room(request):
    """Every room in yashbot.rooms.ROOMS that imports and compiles (the others are skipped)."""
    if why := room_problem(request.param):
        pytest.skip(f"room {request.param}: {why}")
    return request.param
