"""Clearance and physical contact checks in the assembled HD room."""
import mujoco
import numpy as np
import pytest

from scripts.press_shelf import press_shelf
from yashbot import YashBotEnv
from yashbot.scene import build_model


@pytest.fixture(scope="module")
def model():
    return build_model(robot=False, room="yash_room_hd")


def test_centered_door_swings_clockwise_clear_of_shelf_and_closet(model):
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    assert d.geom("door_leaf").xpos[0] == pytest.approx(0)
    assert d.body("door").xpos[0] > 0
    assert d.site("door_handle").xpos[0] < 0
    assert model.joint("door_hinge").range == pytest.approx([0, np.pi / 2])
    for angle in np.linspace(0, np.pi / 2, 181):
        d.joint("door_hinge").qpos = angle
        mujoco.mj_forward(model, d)
        assert model.body("door").id not in model.geom_bodyid[d.contact.geom], angle
    assert d.site("door_handle").xpos[0] > 0
    assert d.site("door_handle").xpos[1] > d.body("door").xpos[1] + 0.75
    # The long axis of the leaf is now parallel to the shelf and points back toward the hinge.
    np.testing.assert_allclose(d.geom("door_leaf").xmat.reshape(3, 3)[:, 0], [0, -1, 0], atol=1e-8)
    assert model.geom("shelf_back").size[1] > model.geom("shelf_back").size[0]


def test_outlet_and_switch_in_middle_shelf(model):
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    center = d.geom("shelf_faceplate").xpos
    assert center[0] < 0
    assert center[1] == pytest.approx(d.geom("shelf_back").xpos[1])
    assert d.geom("shelf_board_2").xpos[2] < center[2] < d.geom("shelf_board_3").xpos[2]
    assert d.geom("outlet_0").xpos[2] < center[2] < d.geom("outlet_1").xpos[2]
    assert np.linalg.norm(d.site("light_switch_paddle").xpos - center) < 0.06


def test_g1_press_and_release():
    with YashBotEnv("lights_off", room="yash_room_hd") as env:
        assert press_shelf(env, seed=0)


def test_loose_shelf_props_rest_on_board(model):
    d = mujoco.MjData(model)
    mujoco.mj_step(model, d, nstep=1000)
    for body in ("shelf_deodorant", "shelf_spray"):
        assert model.joint(body + "_free").type[0] == mujoco.mjtJoint.mjJNT_FREE
        np.testing.assert_allclose(d.body(body).xpos, model.body(body).pos, atol=0.001)
