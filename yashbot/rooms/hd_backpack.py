"""Dark daypack beside the purifier. The shoulder harness faces the aisle."""
import mujoco
import numpy as np

from .hd_props import _triangles
from .yash_room import MESH, _img_tex, _local, _mat


def _section(t, depth, pocket=False):
    """Cross sections normal to x. A tapered crown, heavy base, and
    diagonal creases near the bottom give the nylon its unloaded shape."""
    def round_corner(a, n):
        return np.sign(a) * np.abs(a)**n

    s, c = np.sin(t), np.cos(t)
    sy = round_corner(c, .68)
    sz = round_corner(s, np.where(s < 0, .39, .89))
    edge = (1 - depth**6)**.34
    fold = .004*np.sin(15*t+depth*5) + .002*np.cos(22*t-7*depth)
    if pocket:
        x = .086 + .04*depth + .008*sz*edge
        y = .111 * sy * edge
        z = .125 + .11 * sz * edge
    else:
        x = .082 * depth + .023*sz*edge
        y = .139 * (1-.13*sz) * sy * edge
        z = .179 + .179 * sz * edge
    x += edge**4 * (.013*sy*sz + fold*depth)
    y += edge * (.009*sz + fold * c)
    z += edge * (.011*sy + fold) * ((1+sz)/2)
    return np.stack([x, y, z], -1)


def _band(path, width, thickness, axis):
    """Sweep an oval cross section along webbing, piping or a pull cord."""
    path = np.asarray(path)
    tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    narrow = np.cross(tangent, axis)
    narrow /= np.linalg.norm(narrow, axis=1, keepdims=True)
    across = np.cross(narrow, tangent)
    a = np.linspace(0, 2*np.pi, 13)[:, None]
    return path[:, None] + width*np.cos(a)*across[:, None] + thickness*np.sin(a)*narrow[:, None]


def build_backpack(spec, w):
    b = _local(w.b.add_body(name="backpack", pos=[.926, .407, 0]))

    def part(label, material, grids, uv=()):
        name = "pack_" + label
        points, faces, start = [], [], 0
        for grid in grids:
            ids = np.arange(grid.shape[0]*grid.shape[1]).reshape(grid.shape[:2])
            faces.append(_triangles(ids+start))
            points.append(grid.reshape(-1, 3))
            start += ids.size
        spec.add_mesh(name=name, uservert=np.vstack(points).ravel(), userface=np.concatenate(faces),
                      usertexcoord=np.asarray(uv).ravel(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        b._add("vis", material, name, True, None, type=MESH, meshname=name)

    # Woven shell and recessed back padding. Texture coordinates follow
    # the seams around the pack, including the puckers at the corners.
    v, u = np.indices((320, 768))
    grain = np.random.default_rng(42).normal(0, .08, v.shape) + .11*np.cos(2.1*(u+v))
    weave = 1 + grain * np.minimum(1, np.minimum(v, 320-v)/30)
    weave[(v < 51) | (v > 270)] *= .69
    weave[(np.abs(np.abs(v-160)-103) < 2) & (u % 7 < 4)] *= 1.6
    _mat(spec, "hd_pack_cloth", [1]*4, specular=.1,
         texture=_img_tex(spec, "pack_tex", weave[..., None]*[48, 47, 50]))
    t, d = np.meshgrid(np.linspace(-np.pi/2, 1.5*np.pi, 89), np.linspace(-1, 1, 29))
    uv = np.stack([t/(2*np.pi)+.25, .5*d+.5], -1)
    shell = _section(t, d)
    pocket = _section(t, d, True)
    part("shell", "hd_pack_cloth", [shell], uv)
    part("pocket", "hd_pack_cloth", [pocket], uv)
    # Two zipped compartments and the outer pouch. A fabric welt runs
    # either side of each tape, with a steel pull and a knotted cord.
    t = np.linspace(-.32, np.pi+.32, 95)
    tape, welt, pulls, cords = [], [], [], []
    for i, (pouch, depth) in enumerate(((False, -.41), (False, .29), (True, .13))):
        path = _section(t, depth, pouch)
        tape.append(_band(path, .0065, .002, [1, 0, 0]))
        for dx in (-.0065, .0065):
            welt.append(_band(path + [dx, 0, 0], .0018, .0026, [1, 0, 0]))
        p = path[[69, 79, 19][i]]
        s = np.sign(p[1])
        a = np.linspace(0, 2*np.pi, 21)
        loop = np.stack([.004*np.cos(a), s*(.007-.004*np.sin(a)), .009*np.sin(a)-.007], -1)
        pulls.append(_band(p+loop, .0014, .0014, [0, 1, 0]))
        cords.append(_band(p+[[0, .011*s, -.014], [.001, .015*s, -.029], [-.004, .018*s, -.047]],
                           .002, .002, [1, 0, 0]))
    part("zip_tapes", "yr_black_matte", tape)
    part("piping", "yr_charcoal", welt)
    part("pulls", "yr_brushed", pulls)
    part("cords", "yr_shadow", cords)

    straps, bindings, tails, pads = [], [], [], []
    a = np.linspace(0, 1, 47)
    for side in (-1, 1):
        # Raised foam pads flank the ventilation channel down the back.
        pad = np.stack([-.102+.038*a+.04*(2*a-1)**8, side*(.054+.009*np.cos(a*np.pi)), .047+.261*a], -1)
        pads.append(_band(pad, .042, .011, [0, 1, 0]))
        y = side*(.043 + .061*a + .012*np.sin(4*a))
        strap = np.stack([-.027 - .107*np.sin(a*2.17)**.86, y, .343-.234*a**1.48], -1)
        straps.append(_band(strap, .029, .009, [0, 1, 0]))
        for dy in (-.027, .027):
            bindings.append(_band(strap+[0, dy, 0], .0028, .004, [0, 1, 0]))
        # Long adjustment webbing returns to the lower side seam.
        tail = np.array([strap[-1], [-.12, side*.097, .084], [-.11, side*.135, .061],
                         [-.084, side*.144, .041], [-.047, side*.141, .032]])
        tails.append(_band(tail, .011, .0018, [0, 1, 0]))
        b.cyl((-.126, side*.08, .107), (-.126, side*.117, .107), .005, "yr_laptop", "vis")
    part("shoulder_pads", "yr_charcoal", straps)
    part("foam", "yr_black_cloth", pads)
    part("binding", "yr_black_cloth", bindings)
    part("webbing", "yr_shadow", tails)
    handle = np.stack([-.03-.006*np.sin(a*np.pi), .111*a-.055, .325+.068*np.sin(np.pi*a)**.65], -1)
    part("handle", "yr_black_cloth", [_band(handle, .012, .003, [1, 0, 0])])

    # A coarse hull lets the G1 contact the bag without simulating every seam.
    hull = np.vstack([g[::4, ::4].reshape(-1, 3) for g in (shell, pocket, *straps)])
    spec.add_mesh(name="pack_hull", uservert=hull.ravel())
    b._add("proxy", "yr_proxy", "backpack_contact", False, None, type=MESH, meshname="pack_hull")
