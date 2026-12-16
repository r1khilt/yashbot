"""Visual skins for the measured room's rigid chore objects, in body-local meters."""
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .yash_room import MESH, _img_tex, _mat
from .yash_room_common import CYL, HAMPER, ROLE, props


def _triangles(grid):
    a, b = grid[:-1, :-1], grid[:-1, 1:]
    c, d = grid[1:, 1:], grid[1:, :-1]
    return np.stack((a, b, c, a, c, d), axis=-1).ravel()


def _mesh(spec, body, name, points, faces, material, uv=(), z=0):
    if spec.mesh(name) is None:
        spec.add_mesh(name=name, uservert=points.ravel(), userface=faces.astype(np.int32),
                      usertexcoord=np.asarray(uv).ravel(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    body.add_geom(type=MESH, meshname=name, material=material, pos=[0, 0, z], density=0, **ROLE["vis"])


def _textile(spec, fabric):
    """Fold details follow the garment's UVs, including the selvage and stitching."""
    base = spec.material("yr_" + fabric).rgba[:3] * 255
    im = Image.new("RGB", (512, 384), tuple(base.astype(int)))
    pen = ImageDraw.Draw(im)
    if fabric == "shirt":
        # The back panel and tag show through the cut-out front neckline.
        collar = [(512-103*max(0, 1-((y-192)/88)**2)**.72, y) for y in range(104, 281)]
        pen.polygon(collar, fill="#751721")
        for dx, c, weight in ((9, "#8f1a21", 15), (17, "#d15855", 1), (20, "#cb4f4c", 1)):
            pen.line([(x-dx, y) for x, y in collar], c, weight)
        pen.rounded_rectangle((480, 174, 506, 210), 3, fill="#e9e1d8")
        for x in (486, 490, 494):
            pen.line((x, 181, x, 202), "#51454a")
        for d in (12, 17):
            pen.line((d, 0, d, 384), "#861d24", 2)
    elif fabric == "denim":
        pen.rectangle((452, 0, 511, 383), "#253b61")
        pen.polygon([(389, 64), (389, 282), (225, 269), (193, 169), (234, 55)], "#324c75")
        for i in (0, 7):
            pen.line([(385-i, 67+i), (385-i, 277-i), (230+i, 265-i),
                      (198+i, 169), (238+i, 59+i), (385-i, 67+i)], "#c69e66", 2)
            for x in (456+i, 496+i):
                pen.line((x, 0, x, 384), "#c69e66", 2)
        for y in (53, 279):
            pen.rectangle((438, y, 510, y+19), "#355989", outline="#c69e66", width=2)
        for y in (70, 266):
            pen.ellipse((378, y-5, 388, y+5), fill="#955b32", outline="#efbd80")
        pen.rounded_rectangle((458, 113, 502, 189), 4, fill="#a87c56", outline="#e1bc93", width=2)
        pen.rounded_rectangle((464, 119, 496, 183), 2, outline="#89603e", width=2)
    else:
        for x in (48, 464):
            for d, width in ((0, 22), (-22, 4), (22, 4)):
                pen.line((x+d, 0, x+d, 383), "#437f92", width)
    y, x = np.indices((384, 512))
    yarn = np.random.default_rng(332).normal(1, .14 if fabric == "towel" else .075, y.shape)
    yarn += .055 * np.cos(2.1 * (y + x if fabric == "denim" else y))
    name = "hd_" + fabric
    return _mat(spec, name, [1, 1, 1, 1], specular=.035,
                texture=_img_tex(spec, name, np.asarray(im) * yarn[..., None]))


def _laundry(spec, body, fabric, phase):
    """Folded layers with rolled edges, resting on the rigid contact's lower plane."""
    mat = _textile(spec, fabric)
    u, v = np.meshgrid(np.linspace(-1, 1, 65), np.linspace(-1, 1, 49))
    ids = np.arange(u.size).reshape(u.shape)
    rim = np.r_[ids[0], ids[1:, -1], ids[-1, -2::-1], ids[-2::-1, 0]]
    ring = np.arange(5*rim.size).reshape(5, -1) + 2*u.size
    edges = np.vstack((rim + u.size, ring, rim))
    faces = np.r_[_triangles(ids), _triangles(ids[::-1]+u.size), _triangles(edges)]
    arc = np.pi/6 * np.arange(-2, 3)[:, None, None]

    layers = 3 if fabric == "towel" else 2
    fold = .0016*np.sin(8*v + 2*np.sin(3*u + phase)) + .0011*np.cos(12*u + 4*v + phase)
    fold += .00065*np.sin(18*u - 14*v + phase) + .0005*np.cos(25*v + 7*u)
    fold += .004*np.exp(-85*(v + .41*u + .21*np.cos(5*u + phase))**2)
    base = np.full_like(u, -.015)
    for layer in range(layers):
        top = -.015 + (layer+1)/layers * (.028 + fold - .003*u**8*v**8)
        p = u
        if fabric == "shirt" and layer:
            cut = .401*np.maximum(0, 1-(v/.458)**2)**.72
            p = u - cut*((u+1)/2)**3
            top += .0021*np.exp(-250*(p-1+cut+.033)**2)
        if fabric == "denim" and layer:
            # Follow the pocket edge, waistband and belt loops in texture space.
            px, py = 256*(1+u), 192*(1-v)
            pocket = (px < 389) & (abs(py-169) < np.minimum(102, 2.5*(px-193)))
            top += .0017*pocket + .002*(px > 452)
            top += .0026*((px > 438) & ((abs(py-62) < 10) | (abs(py-288) < 10)))
        if fabric == "towel":
            top += .0006*np.sin(102*u + 15*v) + .00045*np.cos(98*v)
        # The rims turn under in a half ellipse, leaving a shadow at each fold.
        x = .131*p*(1-.055*v**8) + .0035*np.sin(4*v + phase + layer) + .003*v
        y = .089*v*(1-.08*u**8) + .004*np.sin(5*p + phase + layer) + .002*p
        front = np.stack([x, y, top], -1).reshape(-1, 3)
        back = np.stack([x, y, base], -1).reshape(-1, 3)
        mid, dz = (front[rim]+back[rim])/2, (front[rim]-back[rim])/2
        normal = np.stack([u**13, v**13, np.zeros_like(u)], -1).reshape(-1, 3)[rim]
        edge = mid + .005*np.cos(arc)*normal + np.sin(arc)*dz
        points = np.vstack((front, back, edge.reshape(-1, 3)))
        uv = np.stack([.5+.499*p, .5-.499*v], -1).reshape(-1, 2)
        edge_uv = uv[rim] - .02*np.cos(arc)*normal[:, :2]*[1, -1]
        _mesh(spec, body, f"{fabric}_fold_{layer}", points, faces, mat,
              np.vstack((uv, uv, edge_uv.reshape(-1, 2))))
        base = top - .0005


def _lathe(spec, body, name, material, radius, height, z=0, crinkle=False):
    """Revolve a profile with optional pinched folds for the tied refuse sack."""
    a = np.arange(96) * (2*np.pi / 96)
    r, h, a = np.broadcast_arrays(np.asarray(radius)[:, None], np.asarray(height)[:, None], a)
    if crinkle:
        r = r * (1 + .048*np.sin(12*a + 50*h) + .037*np.sin(7*a - 30*h)
                 + .021*np.cos(29*a + 18*h) + .018*np.sin(310*h + 5*a))
    points = np.stack((r*np.cos(a), (.85 if crinkle else 1)*r*np.sin(a), h), -1)
    idx = np.arange(r.size).reshape(r.shape)
    _mesh(spec, body, name, points, _triangles(np.c_[idx, idx[:, 0]]), material, z=z)


def _bag(spec, body):
    z = np.linspace(-.075, .105, 56)
    r = np.interp(z, [-.075, -.072, -.052, -.018, .012, .045, .067, .075, .084, .105],
                  [.001, .045, .074, .094, .091, .073, .033, .010, .012, .026])
    _lathe(spec, body, "bag_film", "yr_bag", r, z, crinkle=True)
    body.add_geom(type=CYL, size=[.013, .003, 0], pos=[0, 0, .08], material="yr_shirt_dark",
                  density=0, **ROLE["vis"])


def _lattice(spec, body, r, h, material):
    """Staggered diamond perforations in a tapered wall, with rounded edges on both faces."""
    pitch = np.pi / 24
    rows, cols = np.indices((20, 24)).reshape(2, -1)
    center = (2*cols + rows%2) * pitch
    height = .070 + rows*.020
    # In the unrolled sheet each diamond meets its four neighbours at its
    # perimeter. Round the aperture corners, keeping the outer edges straight.
    a = np.arange(16) * np.pi/8
    x, y = np.cos(a), np.sin(a)
    edge = 1/(abs(x) + abs(y))
    hole = .77 / ((x+y)**6 + (x-y)**6)**(1/6)
    s = np.stack([edge, hole+.045, hole, hole, hole+.045, edge])
    thickness = np.array([0, 0, .001, .004, .005, .005])[:, None]

    def wrap(t, z, depth):
        radius = r - .009 + .011*z/h - depth
        return np.stack([radius*np.cos(t), radius*np.sin(t), np.broadcast_to(z, radius.shape)], -1)

    p = wrap(center[:, None, None] + pitch*x*s, height[:, None, None] + .020*y*s, thickness)
    index = np.arange(s.size).reshape(s.shape)
    faces = _triangles(np.c_[index, index[:, 0]]) + np.arange(len(p))[:, None]*s.size
    _mesh(spec, body, "basket_perforations", p, faces.ravel(), material)
    # Transition from the zig-zag edges to flat moulded bands at each end.
    for sign, z, name in ((-1, height[0], "base"), (1, height[-1], "collar")):
        t = np.arange(48)[:, None]*pitch
        # Use the same edge subdivisions as the cutouts above.
        v = np.r_[0, abs(x[1:4]*edge[1:4])[::-1]]
        angle = np.r_[(t + v*pitch).ravel(), 2*np.pi]
        saw = abs(np.mod(angle/pitch, 2)-1)
        heights = np.stack((z + sign*.020*(saw if sign < 0 else 1-saw),
                            np.full_like(angle, z + sign*.022)))
        ids = np.arange(heights.size).reshape(heights.shape)
        walls = np.stack([wrap(angle, heights, d) for d in (0, .005)])
        if sign < 0:
            ids = ids[::-1]
        _mesh(spec, body, "basket_"+name, walls, np.r_[_triangles(ids), _triangles(ids[::-1]+ids.size)], material)


def _drape(spec, body, h):
    """The charcoal garment over the lip at 50.3 s stays outside the usable opening."""
    u = np.linspace(-1, 1, 51)
    arc = np.linspace(0, np.pi, 19)
    side = np.r_[np.ones(30), np.cos(arc), -np.ones(10)][:, None]
    drop = np.r_[np.linspace(.18, .006, 30), -.016*np.sin(arc), np.linspace(.006, .055, 10)][:, None]
    folds = np.sin(11*u + drop*6) + .41*np.cos(17*u - drop*13) + .18*np.sin(32*u)
    sag = np.clip(drop/.18, 0, 1)
    angle = 3.62 + (.41 + .04*sag)*u + .09*np.sin(7*drop)
    radius = .188 + .015*side + (.0013 + .008*sag)*folds + .006*sag
    z = h-.003 - drop + sag*(.027*u + .011*folds + .017*u**2) + .002*folds
    surface = np.stack([radius*np.cos(angle), radius*np.sin(angle), z], -1)
    inner = surface - .002*np.stack([side*np.cos(angle), side*np.sin(angle),
                                   np.broadcast_to(np.sqrt(1-side**2), angle.shape)], -1)
    ids = np.arange(angle.size).reshape(angle.shape)
    rim = np.r_[ids[0], ids[1:, -1], ids[-1, -2::-1], ids[-2::-1, 0]]
    faces = np.r_[_triangles(ids), _triangles(ids[::-1] + ids.size), _triangles(np.stack([rim+ids.size, rim]))]
    y, x = np.indices((384, 256))
    yarn = np.random.default_rng(722).normal(1, .095, y.shape) + .06*np.cos(2.4*x)
    yarn[np.isin(y, [9, 13, 369, 373])] *= 1.65
    yarn[np.isin(x, [6, 249])] *= 1.3
    mat = _mat(spec, "hd_hamper_cloth", [1]*4, specular=.025,
               texture=_img_tex(spec, "hamper_knit", yarn[..., None]*[40, 42, 47]))
    uv = np.stack(np.broadcast_arrays(.5 + .5*u, np.linspace(0, 1, len(drop))[:, None]), -1)
    _mesh(spec, body, "basket_drape", np.stack([surface, inner]), faces, mat, (uv, uv))


def _basket(spec, body):
    # The scan and the walkthrough at 38.9 s show warm white moulded plastic
    # with through-holes, a solid kick band and a rolled upper lip.
    r, h = HAMPER["r"], HAMPER["h"]
    material = _mat(spec, "hd_hamper", [.895, .851, .786, 1], specular=.28, shininess=.42)
    _lattice(spec, body, r, h, material)
    _lathe(spec, body, "basket_foot", material,
           [.0001, .153, .161, .165, .174, .179, .181, .1822, .1768, .176, .173, .167, .0001],
           [.007, .007, .004, .000, .000, .003, .010, .049, .049, .023, .018, .015, .015])
    _lathe(spec, body, "basket_rim", material,
           [.1912, .192, .194, .197, .198, .197, .195, .183, .180, .179, .181, .186, .1858],
           [.471, h-.017, h-.015, h-.015, h-.010, h-.004, h, h, h-.002, h-.006, h-.012, h-.018, .471])
    _drape(spec, body, h)


def build_props(spec, w):
    props(w)
    # Keep the original contacts, inertias and task sites, including the
    # hamper floor and its fourteen wall staves. Only their visuals change.
    for name in ("hamper", "trash_bag", "laundry_0", "laundry_1", "laundry_2"):
        for g in spec.body(name).geoms:
            g.group, g.castshadow = 3, False
    for i, fabric in enumerate(("shirt", "denim", "towel")):
        _laundry(spec, spec.body(f"laundry_{i}"), fabric, i * 1.9)
    _bag(spec, spec.body("trash_bag"))
    _basket(spec, spec.body("hamper"))
