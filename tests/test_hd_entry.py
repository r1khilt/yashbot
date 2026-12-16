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
    # The faceplate touches the shelf back with the whole center bay open.
    rear = d.geom("shelf_back").xpos[0] + model.geom("shelf_back").size[0]
    assert center[0] - model.geom("shelf_faceplate").size[0] == pytest.approx(rear)
    assert rear < d.geom("shelf_board_2").xpos[0] - 0.08
    assert not any(model.geom(i).name == "shelf_center" for i in range(model.ngeom))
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


def _vertical_extent(model, data, label):
    # Check the rendered vertices, even when the contact proxy is well seated.
    geom = model.geom(label)
    world = data.geom(label)
    mesh = model.mesh(geom.dataid[0])
    start = mesh.vertadr[0]
    points = model.mesh_vert[start:start + mesh.vertnum[0]]
    z = points @ world.xmat.reshape(3, 3)[2] + world.xpos[2]
    return z.min(), z.max()


def test_fan_mesh_support_and_swivel(model):
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    fans = ["loft_clip_fan", "bunk_clip_fan", "window_desk_fan"]
    for side in ("loft", "bunk"):
        guard, pad, clamp, tray, foot = [_vertical_extent(model, d, side + suffix) for suffix in
                                         ("_guard", "_clamp_pad", "_clamp", "_fan_tray", "_clip_fan_base")]
        assert pad[0] == pytest.approx(guard[1], abs=1e-5)
        assert tray[0] == pytest.approx(clamp[1], abs=1e-5)
        assert foot[0] == pytest.approx(tray[1], abs=1e-5)
    top = d.geom("window_desk_top").xpos[2] + model.geom("window_desk_top").size[2]
    assert _vertical_extent(model, d, "window_desk_fan_base")[0] == pytest.approx(top, abs=1e-5)
    for angle in np.linspace(-np.pi/3, np.pi/3, 13):
        for fan in fans:
            d.joint(fan + "_swivel").qpos = angle
        mujoco.mj_forward(model, d)
        for fan in fans:
            assert model.body(fan + "_head").id not in model.geom_bodyid[d.contact.geom]


def test_purifier_grounded_next_to_post(model):
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    floor = d.geom("purifier_contact").xpos[2] - model.geom("purifier_contact").size[2]
    assert floor == pytest.approx(0)
    assert d.body("air_purifier").xpos[1] < d.body("backpack").xpos[1]
    for name in ("backpack", "bunk_power_strip"):
        for i in np.flatnonzero((model.geom_bodyid == model.body(name).id) & (model.geom_contype != 0)):
            assert mujoco.mj_geomDistance(model, d, model.geom("purifier_contact").id, i, 1., None) > 0


def test_opposing_mirrors_and_towel_rails(model):
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    for side, sign in (("loft", -1), ("bunk", 1)):
        mirror = side + "_mirror_glass"
        glass = d.geom(mirror).xpos
        rail = d.geom(side + "_towel_rail").xpos
        assert 2 < sign*rail[0] < sign*glass[0] < 2.12
        assert abs(rail[1]-glass[1]) < .005
        assert rail[2] + .05 < glass[2] - model.geom(mirror).size[2]


def test_rolling_cart_and_plant_seating(model):
    d = mujoco.MjData(model)
    initial = model.body("cart").pos.copy()
    mujoco.mj_step(model, d, nstep=1000)
    np.testing.assert_allclose(d.body("cart").xpos, initial, atol=.001)
    for i in range(1, 6):
        plant = "loft_plant_" + str(i)
        assert model.joint(plant + "_free").type[0] == mujoco.mjtJoint.mjJNT_FREE
        np.testing.assert_allclose(d.body(plant).xpos, model.body(plant).pos, atol=.001)
    # A horizontal push at the cart body must translate the caster assembly.
    d.xfrc_applied[model.body("cart").id, 0] = -11
    mujoco.mj_step(model, d, nstep=200)
    assert d.body("cart").xpos[0] < initial[0] - .01
    assert not d.warning.number.any()


def test_window_appliances_and_room_labels(model):
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    assert all(model.geom(i).name for i in range(model.ngeom))
    for foot in ("lamp_foot", "tower_foot"):
        assert d.geom(foot).xpos[2] == pytest.approx(model.geom(foot).size[1])
    assert d.geom("lamp_shade").xpos[2] > d.geom("tower_casing").xpos[2]
    for angle in np.linspace(*model.joint("tower_swivel").range, 9):
        d.joint("tower_swivel").qpos = angle
        mujoco.mj_forward(model, d)
        assert model.body("tower_column").id not in model.geom_bodyid[d.contact.geom]
