import numpy as np
import pytest

from yashbot import viz
from yashbot.scene import build_model

CAMERAS = ("cam_door", "cam_window", "cam_corner", "cam_plan")


@pytest.fixture(scope="module")
def scene(room):
    m = build_model(room=room)
    return m, viz.standing_data(m, settle=0.0)


@pytest.mark.parametrize("cam", CAMERAS)
def test_named_camera_renders(scene, cam, room):
    m, d = scene
    img = viz.render(m, d, cam, width=160, height=120, hide_ceiling=cam == "cam_plan", room=room)
    assert img.shape == (120, 160, 3) and img.dtype == np.uint8
    assert img.std() > 5, f"{cam} rendered a blank frame"
