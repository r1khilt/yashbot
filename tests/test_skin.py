"""Skins are purely visual: the skinned G1 has the same masses, inertias, contacts and trajectory as
the plain one, and it renders."""
import mujoco
import numpy as np
import pytest

from yashbot import skins
from yashbot.robot import ensure_g1


def build(skin):
    """The G1 as scene.py loads it, dressed in `skin`, standing on a floor."""
    spec = mujoco.MjSpec.from_file(str(ensure_g1()))
    skins.apply(spec, skin)
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    return spec.compile()


@pytest.fixture(scope="module")
def plain():
    return build(None)


@pytest.fixture(scope="module", params=skins.SKINS)
def skinned(request):
    return build(request.param)


def rollout(m, seconds=2.0):
    """qpos and contacts (body1, body2, pos) after every step, from the stand keyframe and its ctrl."""
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
    qpos, contacts = [], []
    for _ in range(round(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
        qpos.append(d.qpos.copy())
        c = d.contact
        contacts.append(np.column_stack([m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2], c.pos]))
    return np.array(qpos), contacts


def test_skin_adds_only_visual_geoms(plain, skinned):
    collides = lambda m: (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    assert skinned.ngeom > plain.ngeom
    assert collides(skinned).sum() == collides(plain).sum()
    assert skinned.nbody == plain.nbody and skinned.nv == plain.nv and skinned.nu == plain.nu


def test_mass_and_inertia_unchanged(plain, skinned):
    np.testing.assert_array_equal(skinned.body_mass, plain.body_mass)
    np.testing.assert_array_equal(skinned.body_inertia, plain.body_inertia)
    np.testing.assert_array_equal(skinned.body_ipos, plain.body_ipos)
    np.testing.assert_array_equal(skinned.body_iquat, plain.body_iquat)


def test_slides_follow_ankles_and_meet_the_stock_contact_plane():
    m = build("yash")
    for side in ("left", "right"):
        ankle = m.body(f"{side}_ankle_roll_link").id
        shoe = m.geom(f"yash_slide_{side}").id
        assert m.geom_bodyid[shoe] == ankle
        assert m.geom_group[shoe] == 2 and not (m.geom_contype[shoe] or m.geom_conaffinity[shoe])
        # MuJoCo recenters mesh coordinates at compile time. Recover ankle-local vertices.
        mesh = m.geom_dataid[shoe]
        first = m.mesh_vertadr[mesh]
        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot, m.geom_quat[shoe])
        vertices = m.mesh_vert[first:first+m.mesh_vertnum[mesh]] @ rot.reshape(3, 3).T + m.geom_pos[shoe]
        pads = (m.geom_bodyid == ankle) & (m.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
        floor = m.geom_pos[pads, 2] - m.geom_size[pads, 0]
        assert len(floor) == 4
        np.testing.assert_allclose(vertices[:, 2].min(), floor, atol=1e-6)
        assert vertices[:, 0].min() < -.065 and vertices[:, 0].max() > .142


def test_trajectory_and_contacts_unchanged(plain, skinned):
    q0, c0 = rollout(plain)
    q1, c1 = rollout(skinned)
    np.testing.assert_allclose(q1, q0, rtol=0, atol=1e-9)
    assert sum(len(c) for c in c0) > 0, "the feet never touched the floor; the contact check is vacuous"
    for step, (a, b) in enumerate(zip(c0, c1)):
        assert a.shape == b.shape, f"step {step}: {len(a)} contacts plain vs {len(b)} skinned"
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-9, err_msg=f"step {step}")


def test_none_and_unknown():
    spec = mujoco.MjSpec.from_file(str(ensure_g1()))
    ngeom = spec.compile().ngeom
    skins.apply(spec, None)
    assert spec.compile().ngeom == ngeom
    with pytest.raises(ValueError):
        skins.apply(spec, "not_a_skin")


def test_yash_renders():
    """Front close-up of the head and chest: his face is skin-toned, the jersey is yellow."""
    m = build("yash")
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
    mujoco.mj_forward(m, d)
    torso = m.body("torso_link").id

    def look(z, dist):  # from straight in front of the torso, at height z in its frame
        cam = mujoco.MjvCamera()
        cam.lookat[:] = d.xpos[torso] + d.xmat[torso].reshape(3, 3) @ [0.06, 0, z]
        cam.distance, cam.azimuth, cam.elevation = dist, 180, 0
        with mujoco.Renderer(m, 120, 120) as r:
            r.update_scene(d, cam)
            return r.render().astype(int)

    face = look(0.38, 0.25)[40:80, 40:80].reshape(-1, 3).mean(0)  # cheeks, nose
    chest = look(0.12, 0.25)[40:80, 40:80].reshape(-1, 3).mean(0)  # below the BRAZIL decal
    assert face[0] > face[2] + 30, f"face isn't skin-toned: mean rgb {face}"
    assert chest[0] > chest[2] + 30 and chest[1] > chest[2] + 30, f"jersey isn't yellow: {chest}"
