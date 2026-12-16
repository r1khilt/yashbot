"""Painted Ganesha on the loft desk, from IMG_2639 at 29.96 seconds.

The silhouette, black plinth, vermilion dhoti, green shawl and gilt halo
follow the video. Small ornaments and the hidden back are interpretations.
Profiles are in millimetres with the figure facing local +x.
"""
from collections import defaultdict

import mujoco
import numpy as np

from .hd_props import _mesh, _triangles
from .yash_room import MESH, _local, _mat


def build_figurine(spec, w):
    b = _local(w.b.add_body(name="loft_ganesha", pos=[-1.915, .321, .780]))
    ivory, gold, lacquer, jade, red, coral = range(6)
    shells = defaultdict(list)

    def lathe(color, x, y, profile, ratio=1, flutes=0):
        z, r = np.asarray(profile).T[..., None]
        a = np.linspace(0, np.pi * 2, 49)
        r = r * (1 + .065 * np.cos(flutes*a)) if flutes else r
        shells[color].append(np.stack(np.broadcast_arrays(x + ratio*r*np.cos(a), y + r*np.sin(a), z), -1))

    def oval(color, x, y, z, rx, ry=None, rz=None):
        n = 8 if rx < 2 else 16
        a, t = np.meshgrid(np.linspace(0, np.pi*2, n+1), np.linspace(-1.565, 1.565, n//2 + 1))
        shells[color].append(np.stack([x + rx*np.cos(a)*np.cos(t), y + (ry or rx)*np.sin(a)*np.cos(t),
                                       z + (rz or rx)*np.sin(t)], -1))

    def curve(color, path, radius, axis=(1, 0, 0)):
        """Sweep a tapered circular section through a corner-cutting spline."""
        p = np.c_[path, np.broadcast_to(radius, len(path))]
        for _ in range(2):
            l, r = p[:-1], p[1:]
            p = np.vstack([p[0], np.stack([.75*l+.25*r, .25*l+.75*r], 1).reshape(-1, 4), p[-1]])
        t = np.gradient(p[:, :3], axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        side = np.cross(t, axis)
        side /= np.linalg.norm(side, axis=1, keepdims=True)
        a = np.linspace(0, np.pi*2, 13)[:, None]
        circle = np.cos(a)*side[:, None] + np.sin(a)*np.cross(t, side)[:, None]
        shells[color].append(p[:, None, :3] + p[:, None, 3:] * circle)

    lathe(lacquer, 0, 0, [(0, .2), (0, 32), (1, 35), (7, 35), (9, 33), (9, .2)], .82)
    lathe(gold, 0, 0, [(7, 34.8), (7.6, 35), (8.3, 34.3)], .82)
    # Cushion, folded legs, feet, abdomen and the sash over both shoulders.
    oval(red, -2, 0, 14, 24, 32, 8)
    oval(jade, -8, 0, 42, 13, 24, 29)
    oval(ivory, 2, 0, 42, 15, 17, 23)
    for s in (-1, 1):
        oval(red, 4, 20*s, 22, 18, 13, 11)
        curve(red, [(4, 22*s, 23), (19, 17*s, 20), (21, -5*s, 19)], [10, 8, 6])
        # Undulating gold border of each trouser cuff, crossed over the seat.
        curve(gold, [(23, 12*s, 26), (26, 12*s, 24), (28, 12*s, 20), (27, 12*s, 16),
                     (24, 12*s, 13)], 1.35)
        oval(ivory, 25, -7*s, 19 + 3*s, 3.8, 8, 3.8)
        for j in range(4):
            oval(ivory, 28, -(j+1.4)*s, 18 + 3*s + j*.65, 1.2, 1.8, .9)
        curve(jade, [(1, 12*s, 58), (3, 21*s, 53), (5, 27*s, 37), (8, 26*s, 24)], 6)
        curve(gold, [(5, 12*s, 58), (9, 20*s, 52), (10, 25*s, 39), (12, 25*s, 30)], 1)
        # Rear hands hold lotus blossoms. The lower right is raised in blessing.
        curve(ivory, [(-3, 13*s, 49), (-2, 28*s, 42), (1, 31*s, 58)], [5, 4, 3])
        oval(gold, 1, 31*s, 55, 4, 4, 1.7)
        oval(ivory, 1, 31*s, 60, 4, 4, 5)
        for j in (-1, 0, 1):
            oval(gold, 0, 31*s + j*2.9, 66-abs(j), 2.9, 2.1, 4.4)
        curve(ivory, [(1, 15*s, 50), (10, 24*s, 34), (17, 21*s, 37)], [5, 4.6, 3])
        oval(gold, 16, 21*s, 36, 4.2, 4.3, 2)
        oval(ivory, 18, 20*s, 39, 3.1, 4.8, 5.6 if s == -1 else 3)
    for j in range(4):
        oval(ivory, 18, -23+j*1.9, 44, 1.2, 1.2, 3.4-.5*abs(j-1))
    oval(red, 21, -20, 40, .5, 1.1, 1.1)
    lathe(gold, 18, 20, [(40, 3), (43, 6), (44, 6), (44, 1)])
    oval(coral, 18, 20, 45, 3, 3, 3)
    # Gilt aureole, scalloped rim and tiered crown.
    oval(gold, -11, 0, 94, 2.5, 20, 20)
    for a in np.linspace(0, 2*np.pi, 32, endpoint=False):
        oval(gold, -10, 19*np.cos(a), 94+19*np.sin(a), 1.7)
    lathe(gold, 0, 0, [(83, 9), (84, 15), (87, 15), (88, 12), (93, 12), (94, 9),
                       (96, 10), (98, 6), (105, 1)], flutes=12)
    oval(gold, 0, 0, 105, 2.7)
    for a in np.linspace(-1.6, 1.6, 15):
        oval(gold, 15.3*np.cos(a), 15.3*np.sin(a), 85.4, 1.55)
    for a in (-1.04, -.52, .52, 1.04):
        oval(jade, 12*np.cos(a), 12*np.sin(a), 90.5, 1.5, 1.5, 1.9)
    oval(red, 13, 0, 90, 1.3, 2, 2.5)
    for s in (-1, 1):
        oval(gold, 0, 17*s, 73, 5, 10, 12)
        oval(coral, 2, 17*s, 73, 4, 9, 10.4)
        curve(ivory, [(4, 15*s, 80), (5, 22*s, 80), (6, 24*s, 74), (6, 21*s, 68),
                      (7, 17*s, 71), (6, 19*s, 75)], [1.6, 1.2, 1, 1.1, .9, .1])
        oval(gold, 3, 20*s, 62, 2.5, 2.5, 4)
    oval(ivory, 3, 0, 72, 13, 14, 17)
    for s in (-1, 1):
        oval(lacquer, 14.7, 6*s, 72, .95, 1.7, 1.1)
        oval(ivory, 15.5, 6*s, 72.35, .32)
        curve(lacquer, [(13.4, 7.8*s, 75.5), (14.4, 6*s, 76), (15.2, 4*s, 75)], .45)
        curve(ivory, [(11, 8*s, 65), (15, 9*s, 59), (18, 10*s, 57)], [2, 1.7, .12])
    oval(red, 14.6, 0, 79.5, .6, 1, 2.8)
    curve(ivory, [(11, 0, 70), (18, 0, 63), (21, -3, 54), (23, 1, 48),
                  (23, 11, 46), (23, 14, 52), (23, 11, 55)], [6, 5, 4.6, 4, 3, 2, 1.8])
    oval(ivory, 23, 11, 55, 1.9)
    oval(lacquer, 23, 9.4, 55.4, .7)
    for t in np.linspace(-1, 1, 23):
        z = 33+22*t*t
        y = 13*t
        x = 2.6+15*np.sqrt(1-(y/17)**2-((z-42)/23)**2)
        oval(gold, x, y, z, 1.48)
    oval(gold, 17, 0, 30, 1.8, 4, 4.3)
    oval(red, 18.5, 0, 30, 1, 2, 2)

    # Collapse details by paint color for a single draw call per finish.
    hull = []
    for i, (finish, rgb) in enumerate([("porcelain", (.98, .88, .73)), ("brass", (.97, .72, .28)),
                                       ("lacquer", (.085, .074, .095)), ("jade", (.045, .32, .21)),
                                       ("red", (.74, .105, .095)), ("coral", (.94, .56, .36))]):
        name = "hd_ganesha_" + finish
        _mat(spec, name, [*rgb, 1], specular=.62 if i == gold else .24, shininess=.65)
        verts, faces, stride = [], [], 0
        for g in shells[i]:
            ids = np.arange(g.size//3).reshape(g.shape[:2])
            verts.append(g.reshape(-1, 3))
            faces.append(_triangles(ids + stride))
            stride += ids.size
        points = np.vstack(verts) / 1000
        hull.append(points)
        _mesh(spec, b.b, name, points, np.concatenate(faces), name)
    spec.add_mesh(name="figurine_hull", uservert=np.vstack(hull).ravel(), maxhullvert=48,
                  inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX)
    b._add("proxy", "yr_proxy", "figurine_contact", False, None, type=MESH, meshname="figurine_hull")
