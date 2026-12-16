"""Five small square nursery pots under the loft monitor, left to right at 29.96s.

The silhouettes, pot colours and spacing follow the walkthrough. Individual
leaves and soil are procedural. Profile and shoot dimensions below are in mm.
"""
from math import cos, pi, sin

import numpy as np

from .hd_props import _mesh, _triangles
from .yash_room import _img_tex, _local, _mat, _smooth
from .yash_room_common import LOFT_DESK


def _textures(spec, rng):
    # Dark humus, flecks of bark and small pieces of perlite.
    coarse = _smooth(rng, 256, 256, 55)
    grit = _smooth(rng, 256, 256, 122)
    light = .31 + .84*coarse + .5*grit + rng.normal(0, .16, grit.shape)
    soil = light[..., None] * [64, 44, 30]
    soil += np.clip((grit-.68)*6, 0, 1)[..., None] * [47, 23, 9]
    soil += np.clip((coarse-.875)*10, 0, 1)[..., None] * [120, 117, 109]
    _mat(spec, "hd_soil", [1]*4, specular=.01, texture=_img_tex(spec, "pot_mix", soil))

    # Each row is one plant. Across each row are three ages of leaf and
    # a strip for the stem. Texture coordinates follow the curved lamina.
    palette = [
        ((154, 192, 115), (226, 235, 161), (155, 178, 100)),
        ((132, 171, 95), (218, 223, 156), (131, 152, 73)),
        ((61, 112, 81), (129, 159, 108), (88, 107, 57)),
        ((60, 109, 59), (143, 174, 92), (139, 134, 79)),
        ((132, 153, 132), (204, 136, 131), (143, 145, 85)),
    ]
    t, u = np.mgrid[1:0:160j, -1:1:160j]
    edge = np.abs(u)
    rows = []
    for base, rim, stem in palette:
        rib = np.exp(-460*u*u) * (1-t**2)
        veins = np.sin(51*t - 11*edge + 1.5*np.sin(17*t))**14
        tint = .08 + .31*edge**6 + .71*t**8 + .48*edge**9*t
        col = np.array(base) + np.subtract(rim, base)*np.minimum(1, tint)[..., None]
        col += (.20*rib + .058*veins*(1-edge))[..., None] * [181, 184, 119]
        col *= (.57 + .44*np.sin(2.23*t) + .07*t)[..., None]
        tiles = [col*.87, col, col*1.09, np.array(stem)*(.85+.28*t+.043*np.sin(26*u))[..., None]]
        for tile in tiles:
            tile *= (1 + .1*(_smooth(rng, 160, 160, 12)-.5) + rng.normal(0, .025, t.shape))[..., None]
        rows.append(np.hstack(tiles))
    _mat(spec, "hd_succulent", [1]*4, specular=.16, shininess=.38,
         texture=_img_tex(spec, "loft_foliage", np.vstack(rows)))

    # Moulded plastic has a fine grain, with soil stains near the base.
    h = np.linspace(60, -1, 256)[:, None]
    grain = 240 + 12*(_smooth(rng, 256, 256, 17)-.5) + rng.normal(0, 5, (256, 256))
    grain -= 32*np.exp(-((h-52)/1.7)**2)
    grain -= 56*np.exp(-h/5)*_smooth(rng, 256, 256, 9)
    skin = _img_tex(spec, "nursery_pot_grain", np.repeat(grain[..., None], 3, axis=2))
    _mat(spec, "hd_pot_plastic_black", [.105, .115, .13, 1], specular=.28, texture=skin)
    _mat(spec, "hd_pot_plastic_russet", [.58, .25, .18, 1], specular=.26, texture=skin)


def _cap(ring):
    return np.c_[np.full(len(ring)-2, ring[0]), ring[1:-1], ring[2:]].ravel()


def _pot(spec, pot, black, rng):
    # Rounded-square cross sections from the underside, over the moulded
    # rolled lip, then back down the inside. The tapered wall is 1 mm thick.
    profile = [(21, 0), (23, 0), (23.8, .6), (24, 1.3), (27, 53), (27.1, 53.3),
               (28.6, 53.3), (29, 53.7), (29, 58.4), (28.5, 59), (26.6, 59),
               (26, 58.5), (26, 53), (25.6, 45)]
    a = np.arange(4)[:, None]*pi/2 + np.linspace(0, pi/2, 7)
    curve = np.stack([np.cos(a), np.sin(a)], -1)
    corner = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])[:, None, :]
    rings = []
    for width, z in profile:
        xy = ((width-3.7)*corner + 3.7*curve).reshape(-1, 2)
        rings.append(np.c_[xy, np.full(len(xy), z)])
    rings = np.stack(rings)
    ids = np.arange(rings.size//3).reshape(rings.shape[:2])
    faces = _triangles(np.c_[ids, ids[:, 0]])
    uv = np.stack([.5+(rings[..., 0]+rings[..., 1])/120, (60-rings[..., 2])/61], -1)
    material = "hd_pot_plastic_black" if black else "hd_pot_plastic_russet"
    _mesh(spec, pot.b, "loft_nursery_pot", rings*.001, np.r_[faces, _cap(ids[0, ::-1])], material, uv)
    pot.box(-.026, .026, -.026, .026, 0, .059, name=pot.b.name+"_contact", mass=.103)

    # Keep the uneven surface slightly below the inner lip.
    y, x = np.mgrid[-1:1:29j, -1:1:29j]
    z = 51.4 + .95*np.sin(6*x+3*y) + rng.normal(0, .79, x.shape)
    width = .026 - .0016*(x*y)**16
    points = np.stack((x*width, y*width, z*.001), -1)
    uv = np.stack([(1+x)/2, (1+y)/2], -1) + rng.random(2)
    _mesh(spec, pot.b, pot.b.name+"_soil", points, _triangles(np.arange(x.size).reshape(x.shape)),
          "hd_soil", uv)


def _foliage(spec, pot, row, rng):
    """Sweep solid tapered blades and stems. One textured mesh per crown."""
    surfaces, faces, texcoords = [], [], []

    def sweep(vertices, u, t, tile):
        index = np.arange(u.size).reshape(u.shape) + sum(len(p) for p in surfaces)
        faces.extend((_triangles(np.c_[index, index[:, 0]]), _cap(index[0, ::-1]), _cap(index[-1])))
        surfaces.append(vertices.reshape(-1, 3))
        texcoords.append(np.stack([(tile+.5+.46*u)/4, (row+.96-.92*t)/5], -1).reshape(-1, 2))

    t, a = np.meshgrid(np.linspace(0, 1, 13), np.arange(14)*pi/7, indexing="ij")
    u = np.cos(a)

    def blade(origin, az, reach, rise, arch, radius, plump=.25, tilt=0):
        # Bow along the midrib, then fold and twist the elliptical sections
        # in the local tangent frame. Older leaves curl downward at the tip.
        slope = rise + 4*arch*(1-2*t)
        angle = np.arctan2(slope, reach)
        width = radius*(.025 + np.sin(pi*t)**.64)*(.67+.66*t)
        side = width*u
        depth = width*(plump*np.sin(a) + .19*u**2)
        twist = tilt*t + .12*np.sin(pi*t)
        across = side*np.cos(twist) - depth*np.sin(twist)
        up = depth*np.cos(twist) + side*np.sin(twist)
        r = reach*t - up*np.sin(angle)
        z = rise*t + 4*arch*t*(1-t) + up*np.cos(angle)
        xyz = np.stack((r*cos(az)-across*sin(az), r*sin(az)+across*cos(az), z), -1)
        sweep(xyz + origin, u, t, rng.integers(3))

    def stalk(root, bend, height, radius, nodes):
        # A node's centre is shared by the stem and each attached blade.
        def point(f):
            x, y = bend
            return root + np.stack([f*x + 1.7*np.sin(4*f), f*y - 2.1*np.sin(5*f), f*height], -1)

        f, theta = np.meshgrid(np.linspace(0, 1, 41 if nodes else 5), np.arange(10)*pi/5, indexing="ij")
        r = radius*(1-.44*f)
        for h, az, length, rise, arch, halfwidth in nodes:
            r += .22*radius*np.exp(-((f-h)/.025)**2)
            blade(point(h), az, length, rise, arch, halfwidth, .2, rng.uniform(-.48, .48))
        r[-1] *= .16
        sweep(point(f) + np.stack((r*np.cos(theta), r*np.sin(theta), 0*r), -1),
              np.cos(theta), f, 3)

    def rosette(center, count, radius, height, width, thickness):
        stalk(np.subtract(center, [0, 0, 6]), (0, 0), 13, 3.2, [])
        for i in range(count):
            # Successive whorls stand more upright and overlap at the base.
            f = i/(count-1)
            az = 2.4*i + .27*row + rng.uniform(-.15, .15)
            length = radius*(1-.92*f)*rng.uniform(.92, 1.07)
            rise = (height-5*f)*(.35+.7*f)*rng.uniform(.92, 1.09)
            blade(np.add(center, [0, 0, 5*f]), az, length, rise, 4-6*f,
                  width*(1-.53*f), thickness, rng.uniform(-.3, .3))

    if row == 0:
        # Pair of tall, pale shoots. The near one leans to the left.
        stalk((8, -11, 47), (4, -14), 94, 2.25, [
            (.16, -1.65, 22, 1, 3, 5), (.25, 1.58, 33, -9, 6, 6.1), (.50, -.7, 23, -19, 3, 7),
            (.76, -1.56, 15, -9, 5, 5.7), (.88, 1.43, 17, -6, 3, 5), (.98, -.5, 9, 6, 2, 3.6)])
        stalk((-6, 11, 47), (8, 1), 105, 2.15, [
            (.13, 1.46, 25, 5, 3, 5), (.34, .1, 23, -11, 4, 5), (.52, 1.4, 30, -14, 4, 4.8),
            (.62, -1.4, 21, -11, 5, 5), (.90, 2.5, 14, -3, 3, 4), (.99, .41, 10, 5, 1, 3)])
    elif row == 1:
        stalk((4, 3, 47), (1, 5), 47, 2.7, [
            (.15, .35, 20, 7, 2, 7), (.21, -1.9, 19, 8, 3, 7), (.28, 2.4, 18, 7, 3, 8),
            (.39, 1.3, 18, 8, 2, 7), (.47, -.95, 19, 13, 3, 7), (.61, 3, 17, 13, 2, 6),
            (.71, 1.28, 12, 11, 2, 6), (.79, -.45, 9, 12, 1, 6), (.9, -1.6, 4, 15, 0, 6)])
    elif row == 2:
        rosette((3, -8, 51), 15, 26, 25, 8, .42)
        rosette((-5, 13, 51), 12, 19, 32, 6, .48)
    elif row == 3:
        stalk((2, 4, 47), (6, 3), 104, 2.3, [
            (.36, 1.65, 38, -6, 8, 6.5), (.54, -.68, 23, -13, 5, 8),
            (.79, 1.96, 24, -14, 6, 6), (.87, -1.21, 18, -6, 5, 7),
            (.94, 1.23, 19, -8, 6, 6), (.99, -.16, 9, 5, 1, 4.5)])
    else:
        rosette((0, -1, 51), 17, 24, 22, 7.1, .45)
    _mesh(spec, pot.b, pot.b.name+"_crown", np.vstack(surfaces)*.001, np.concatenate(faces),
          "hd_succulent", np.vstack(texcoords))


def build_plants(spec, w):
    rng = np.random.default_rng(2639)
    _textures(spec, rng)
    for i, (y, yaw) in enumerate(((-.255, -.045), (-.133, .11), (-.014, .05), (.105, -.08), (.215, .09))):
        name = f"loft_plant_{i+1}"
        plant = _local(w.b.add_body(name=name, pos=[-1.914, y, LOFT_DESK["z1"]],
                                    quat=[cos(yaw/2), 0, 0, sin(yaw/2)]))
        plant.b.add_freejoint(name=name+"_free")
        _pot(spec, plant, i in (0, 2), rng)
        _foliage(spec, plant, i, rng)
