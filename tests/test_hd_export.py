"""The browser and Cycles must use the simulated pose, including after a task step."""
import json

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
