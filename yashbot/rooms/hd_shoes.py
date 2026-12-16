"""Under-bunk footwear and wire stand from the walkthrough at 59–61 seconds.

Each shoe has a fixed body with one convex contact hull. The profiles below
are in millimetres, with toes pointing toward local +x.
"""
from math import cos, sin

import mujoco
import numpy as np

from .hd_props import _triangles
from .yash_room import MESH, _img_tex, _local, _mat
from .yash_room_common import Body


def _mesh(spec, name, grids, uv=()):
    points, faces = [], []
    start = 0
    for g in grids:
        ids = np.arange(g.shape[0] * g.shape[1]).reshape(g.shape[:2])
        points.append(g.reshape(-1, 3))
        faces.append(_triangles(ids + start))
        start += ids.size
    spec.add_mesh(name=name, uservert=np.vstack(points).ravel() / 1000, userface=np.concatenate(faces),
                  usertexcoord=np.asarray(uv).ravel(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)


def _tube(path, width, depth, axis=(0, 0, 1)):
    """Round wire or flat braided lace along a centreline."""
    p = np.asarray(path, float)
    tangent = np.gradient(p, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    side = np.cross(tangent, axis)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    angle = np.linspace(0, 2*np.pi, 9)[:, None]
    return (p[:, None] + width * np.cos(angle) * side[:, None]
            + depth * np.sin(angle) * np.cross(tangent, side)[:, None])


def _materials(spec):
    # Stitching, reinforced heel and perforated toe on the upper's own UVs.
    t, a = np.mgrid[0:1:384j, -np.pi:np.pi:1024j]
    a = np.abs(a)
    shade = np.ones_like(a)
    edge = 2.23 + .13*np.sin(t*4)
    # The steep heel rises rapidly in t. Keep a dark leather panel below
    # the padded opening, with a centre seam down the lower heel counter.
    shade[(a > edge) & (t > .135 + .018*np.cos(4*a))] = .17
    shade[a > np.pi-.017] *= .65
    shade[(a < .31) & (t > .29)] = .79
    shade[(a < 1.25) & (t < .24) & (np.cos(a*98) + np.cos(t*132) > 1.38)] = .38
    for i in range(3):
        shade[(abs(a - .80 - i*.18 - .25*t) < .056) & (t < .72)] = .16
    for seam in (t - .112, t - .94, a - edge, a - .34):
        shade[abs(seam) < .007] *= .72
    for t0 in np.linspace(.33, .91, 7):
        shade[((a - .32)/.052)**2 + ((t - t0)/.035)**2 < 1] = .25
    shade *= np.random.default_rng(80).normal(1, .045, a.shape)
    _img_tex(spec, "hd_shoe_panels", shade[..., None]*[247, 246, 241])
    stripes = np.full((128, 32, 3), (32, 32, 34), np.uint8)
    for row in (25, 55, 85):
        stripes[row:row+18] = [238, 236, 226]
    _img_tex(spec, "hd_slide_stripes", stripes)
    for name, color in (("court", (1, 1, 1)), ("sand", (.82, .77, .69)), ("slate", (.29, .31, .36))):
        _mat(spec, "hd_shoe_" + name, [*color, 1], texture="hd_shoe_panels", specular=.08)
    _mat(spec, "hd_slide_band", [1]*4, texture="hd_slide_stripes", specular=.09)
    _mat(spec, "hd_shoe_sole", [.87, .85, .80, 1], specular=.04)
    _mat(spec, "hd_shoe_rubber", [.12, .12, .13, 1], specular=.055)
    _mat(spec, "hd_shoe_lining_cloth", [.22, .215, .21, 1], specular=.025)
    _mat(spec, "hd_shoe_lace_cloth", [.93, .91, .86, 1], specular=.03)


def _shapes(spec, hand):
    """Sweep a handed footprint through the sole, vamp, collar and inner lining."""
    def outline(a):
        c, s = np.cos(a), np.sin(a)
        x = 144*c
        y = np.sign(s) * abs(s)**.52 * (52 + 7*c - 7*np.exp(-12*(c+.26)**2))
        return x, y + hand*6*np.maximum(c, 0)**2

    def upper(t, a):
        ox, oy = outline(a)
        x = (1-t)*ox*.96 + t*(-76 + 51*np.cos(a))
        y = (1-t)*oy*.94 + t*31*np.sin(a)
        crown = 66 + 46/(1 + np.exp((x-21)/18)) - 16*np.exp(-((x+76)/35)**2)
        z = 26 + (crown-26)*np.sqrt(1-(1-t)**8)
        return np.stack((x, y, z), axis=-1)

    prefix = "hd_foot_l_" if hand == 1 else "hd_foot_r_"
    a = np.linspace(-np.pi, np.pi, 97)
    x, y = outline(a)
    profile = np.array([(.001, 0), (.97, 0), (.998, 3), (1, 7), (.988, 8), (.999, 10),
                        (1, 21), (.987, 23), (.99, 25), (.963, 29), (.01, 29)], float)
    r, h = profile.T[:, :, None]
    rise = 14*np.maximum(x/144, 0)**6
    sole = np.stack([r*x, r*y, h + rise*(1-h/38)*r], -1)
    _mesh(spec, prefix+"sole", [sole])
    v, theta = np.meshgrid(np.linspace(0, 1, 24), a, indexing="ij")
    outer = upper(v, theta)
    _mesh(spec, prefix+"upper", [outer], np.stack([theta/(2*np.pi)+.5, v], -1))
    collar = outer[-1] - [-76, 0, 0]
    lining = [collar*[s, s, d] + [-76, 0, z] for s, d, z in
              [(1, 1, 0), (.97, 1, 1), (.87, 1, -2), (.81, 1, -7), (.83, 0, 35), (.01, 0, 33)]]
    _mesh(spec, prefix+"insert", [np.stack(lining)])

    laces = []
    u = np.linspace(0, 1, 19)
    for t in np.linspace(.33, .91, 7)[:-1]:
        for side in (-1, 1):
            path = upper(t + .097*u, side*.32*(2*u-1))
            path[:, 2] += (4 + side*1.4)*np.sin(np.pi*u) - .6
            laces.append(_tube(path, 2.4, 1.0))
    knot = upper(.863, 0.)
    loop = np.linspace(0, 2*np.pi, 29)
    for side in (-1, 1):
        bow = np.stack((7*np.sin(loop) + 4*hand*side*(1-np.cos(loop)),
                        side*15*(1-np.cos(loop)), 5 + 4*np.sin(loop/2) + 2*side*np.sin(loop)), -1)
        laces.append(_tube(knot + bow, 2.2, 1.1))
    _mesh(spec, prefix+"laces", laces)

    v, u = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 25), indexing="ij")
    strap = np.stack((14 + 78*v + 4*np.sin(np.pi*u), 52*np.cos(np.pi*u) + hand,
                      19 + (67-14*v)*np.sin(np.pi*u)), -1)
    inside = strap * [1, .92, .91]
    band = np.concatenate((strap, inside[::-1], strap[:1]))
    uv = np.stack((u, v), -1)
    _mesh(spec, prefix+"strap", [band], np.concatenate((uv, uv[::-1], uv[:1])))

    for part, points in (("sneaker", outer[::3, ::6]), ("slide", strap[::2, ::3])):
        hull = np.vstack((sole[1:10:3, ::6].reshape(-1, 3), points.reshape(-1, 3)))
        spec.add_mesh(name=prefix+part, uservert=hull.ravel()/1000)
    return prefix


def _rack(spec, w):
    stand = Body(w, "shoe_rack", (1.385, 1.031, 0))
    local = _local(stand.b)
    rails = [_tube([(-155, y, 196), (155, y, 196)], 1.45, 1.45) for y in np.arange(-252, 253, 18)]
    for x in (-153, 0, 153):
        rails.append(_tube([(x, -263, 192), (x, 263, 192)], 2.8, 2.8))
    for side in (-1, 1):
        y = 263*side
        rails.append(_tube([(x, y, z) for x, z in ((-153, 192), (-157, 14), (-150, 3),
                            (150, 3), (157, 14), (153, 192))], 3, 3, axis=(0, 1, 0)))
        for x in (-.155, .155):
            local.cyl((x, y/1000, 0), (x, y/1000, .189), .005, name=f"rack_leg_{side}_{x:+.3f}")
    _mesh(spec, "hd_shoe_rack", rails)
    local._add("vis", "yr_white", "shoe_rack_wire", True, None, type=MESH, meshname="hd_shoe_rack")
    local.box(-.155, .155, -.263, .263, .189, .197, name="rack_deck")


def build_shoes(spec, w):
    _materials(spec)
    _rack(spec, w)
    shapes = {hand: _shapes(spec, hand) for hand in (-1, 1)}
    for label, x, y, z, angle, upper, sole in (
        ("court", 1.306, .354, 0, -.025, "hd_shoe_court", "hd_shoe_sole"),
        ("canvas", 1.318, .622, 0, .045, "hd_shoe_sand", "hd_shoe_sole"),
        ("striped_slide", 1.315, .902, 0, -.02, "hd_slide_band", "hd_shoe_rubber"),
        ("black_slide", 1.416, 1.16, 0, .008, "hd_shoe_rubber", "hd_shoe_rubber"),
        ("runner", 1.395, .902, .1975, .025, "hd_shoe_slate", "hd_shoe_sole"),
        ("trainer", 1.377, 1.16, .1975, -.035, "hd_shoe_court", "hd_shoe_rubber"),
    ):
        slide = label.endswith("slide")
        for hand, prefix in shapes.items():
            name = label + ("_left" if hand == 1 else "_right")
            yaw = angle + .032*hand
            shoe = _local(w.b.add_body(name=name, pos=[x+.008*hand, y+.063*hand, z],
                                       quat=[cos(yaw/2), 0, 0, sin(yaw/2)]))
            parts = {"sole": sole}
            if slide:
                parts["strap"] = upper
            else:
                parts.update(upper=upper, insert="hd_shoe_lining_cloth", laces="hd_shoe_lace_cloth")
            for part, material in parts.items():
                shoe._add("vis", material, name+"_"+part, True, None, type=MESH, meshname=prefix+part)
            shoe._add("proxy", "yr_proxy", name+"_contact", False, None, type=MESH,
                      meshname=prefix+("slide" if slide else "sneaker"))
