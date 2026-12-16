"""The browser and Cycles must use the simulated pose, including after a task step."""
import json
from itertools import product

import mujoco
import numpy as np

from scripts import preview_dorm
from scripts.export_dorm import snapshot
from yashbot.scene import build_model


def test_snapshot_tracks_pose_and_mesh_indices(tmp_path, monkeypatch):
    m = build_model(robot=False, room="yash_room_hd")
    d = mujoco.MjData(m)
    d.joint("door_hinge").qpos = 0.77
    d.joint("light_switch").qpos = -0.25
    d.joint("loft_clip_fan_swivel").qpos = -0.38
    snapshot(m, d, tmp_path)
    monkeypatch.setattr(preview_dorm, "FRAME", tmp_path)
    preview_dorm.geometry()
    state = json.loads((tmp_path / "scene.json").read_text())
    assert not state["lights_on"]
    assert "cam_slides" not in state["cameras"]
    assert len(state["parts"]) == np.sum(m.geom_group < 3)
    for body in ("door", "loft_clip_fan_head"):
        exported = state["bodies"][m.body(body).id]
        assert exported["name"] == body
        np.testing.assert_allclose(exported["quat"], d.body(body).xquat)
        joint = exported["joints"][0]
        np.testing.assert_allclose(joint["qpos"], d.joint(joint["name"]).qpos)
    np.testing.assert_allclose(state["cameras"]["cam_switch"]["pos"], d.cam("cam_switch").xpos)
    stream = np.memmap(tmp_path / "geometry.bin", dtype="<f4", mode="r")
    assert np.isfinite(stream).all()
    assert stream.size == sum(mesh["count"] * 8 for mesh in state["meshes"].values())
    for index, mesh in state["meshes"].items():
        assert mesh["count"] == 3 * m.mesh_facenum[int(index)]
        assert mesh["offset"] + mesh["count"] * 8 <= stream.size


def test_slides_camera_follows_both_ankles(tmp_path):
    # Stand-ins at G1 stance width keep this test independent of the robot assets.
    spec = mujoco.MjSpec()
    pelvis = spec.worldbody.add_body(name="pelvis", pos=[.4, -.3, .035])
    pelvis.add_joint(name="light_switch", axis=[0, 0, 1])
    for side, y in (("left", .119), ("right", -.119)):
        foot = pelvis.add_body(name=side+"_ankle_roll_link", pos=[0, y, 0])
        foot.add_geom(name="yash_slide_"+side, type=mujoco.mjtGeom.mjGEOM_BOX,
                      pos=[.04, 0, .0085], size=[.124, .056, .0435], group=2)
    m = spec.compile()
    d = mujoco.MjData(m)

    def cameras():
        snapshot(m, d, tmp_path)
        return json.loads((tmp_path / "scene.json").read_text())["cameras"]

    for yaw in np.radians([-115, 72]):
        d.qpos[0] = yaw
        cam = cameras()["cam_slides"]
        rot = np.asarray(cam["rot"])
        assert not cam["ortho"]
        np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-10)
        for i in range(2):
            corners = np.array(list(product([-1, 1], repeat=3))) * m.geom_size[i]
            world = d.geom_xpos[i] + corners @ d.geom_xmat[i].reshape(3, 3).T
            xyz = (world - cam["pos"]) @ rot
            assert (xyz[:, 2] < 0).all()
            frame = -xyz[:, 2:] * np.tan(np.radians(cam["fovy"] / 2)) * [16/9, 1]
            assert (np.abs(xyz[:, :2]) < frame).all()
    m.geom_group[0] = 3
    assert "cam_slides" not in cameras()
