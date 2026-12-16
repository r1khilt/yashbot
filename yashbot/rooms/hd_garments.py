"""Hanging wardrobe rebuilt from the two IMG_2639 closet crops.

Each row is a separate garment with sleeves, collar and a hanger. The shell
sections follow EECS Time's drape convention, in metres below the rod. Shape,
fabric, spacing and sleeve fall are estimates from the aisle-facing view.
"""
from functools import cache
from math import cos, pi, sin
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from .yash_room import MESH, ROD_Y, ROD_Z, _mat
from .yash_room_common import ROLE, Body

# Rows in wardrobe.webp use dewarped sleeve and chest strips from the
# original IMG_2639.mov at 10.18 s (cells 0–8 and 23) and 39.78 s (9–22).
# We reconstructed the hidden sides, jersey binding and quilt stitching.
COLS, ROWS = 8, 3
BAFFLES = {10: 14, 13: 8, 14: 11}

# Coordinates are intentionally uneven: the T-shirts bunch together, leaving
# an open patch of rod above the microwave. At its far end a pale quarter-zip
# faces the aisle. (Rod x, twist, swatch, style, hem drop, sleeve drop.)
RAILS = {
    "left": (
        (-.757, -.04, 0, "tee", .68, .41), (-.809, -.025, 1, "tee", .699, .46),
        (-.849, .018, 2, "sweatshirt", .695, .606), (-.913, .010, 3, "jacket", .75, .57),
        (-.976, .053, 4, "tee", .752, .425), (-1.024, .091, 5, "tee", .705, .455),
        (-1.076, .120, 6, "tee", .695, .42), (-1.133, .174, 7, "tee", .69, .48),
        (-1.202, .255, 23, "tee", .653, .399), (-1.295, .385, 8, "tee", .673, .36),
        (-1.771, .685, 23, "fleece", .65, .688), (-1.967, .369, 19, "tee", .70, .422),
        (-2.032, .1, None, "", 0, 0), (-2.052, .1, None, "", 0, 0),
    ),
    "right": (
        (2.057, .018, 9, "tee", .757, .44), (2.003, .022, 18, "tee", .771, .400),
        (1.953, -.025, 15, "sweatshirt", .869, .808), (1.906, -.04, 9, "jacket", .833, .749),
        (1.848, -.116, 9, "tee", .774, .375), (1.817, -.07, None, "", 0, 0),
        (1.793, -.06, None, "", 0, 0), (1.635, -.336, 10, "puffer", .854, .865),
        (1.519, -.160, 11, "jacket", .828, .855), (1.453, -.124, 12, "tee", .762, .48),
        (1.376, -.105, 13, "puffer", .878, .789), (1.298, -.031, 14, "puffer", .841, .801),
        (1.241, .033, 15, "jacket", .808, .793), (1.192, .044, 16, "tee", .722, .382),
        (1.140, .005, 17, "tee", .785, .453), (1.096, .003, 18, "tee", .814, .382),
        (1.046, -.024, 19, "jacket", .841, .802), (.986, -.026, 20, "tee", .749, .43),
        (.943, -.053, 21, "tee", .742, .469), (.894, -.045, 22, "sweatshirt", .805, .754),
        (.843, -.039, 2, "tee", .737, .381),
    ),
}


@cache
def _atlas():
    path = Path(__file__).resolve().parents[2] / "assets/dorm_hd/wardrobe.webp"
    with Image.open(path) as source:
        return source.size, source.convert("RGB").tobytes()


def _surface(spec, name, parts, swatch=None):
    """Connect cross sections in each fabric panel, keeping one mesh per item."""
    points, coords, faces = [], [], []
    offset = 0
    for vertices, uv in parts:
        n, k, _ = vertices.shape
        a = np.arange((n - 1) * k).reshape(-1, k) + offset
        b = np.roll(a, -1, axis=1)
        faces.append(np.stack([a, b, a + k, b, b + k, a + k], axis=-1).ravel())
        points.append(vertices.reshape(-1, 3))
        offset += n*k
        if swatch is not None:
            row, col = divmod(swatch, COLS)
            coords.append((uv.reshape(-1, 2) + (col, row)) / (COLS, ROWS))
    spec.add_mesh(name=name, uservert=np.concatenate(points).ravel(), smoothnormal=True,
                  userface=np.concatenate(faces).astype(np.int32),
                  usertexcoord=np.concatenate(coords).ravel() if coords else [],
                  inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)


def _tube(path, width, across=(1, 0, 0)):
    """Parallel rings along a hanger or zipper."""
    tangent = np.gradient(np.asarray(path), axis=0)
    out = np.cross(tangent, across)
    out /= np.linalg.norm(out, axis=-1, keepdims=True)
    right = np.cross(out, tangent)
    right /= np.linalg.norm(right, axis=-1, keepdims=True)
    a = np.arange(8)[:, None] * (pi / 4)
    return np.asarray(path)[:, None] + width * (np.cos(a)*right[:, None] + np.sin(a)*out[:, None]), None


def _setup(spec):
    (width, height), pixels = _atlas()
    t = spec.add_texture(name="hd_cloth_swatch", type=mujoco.mjtTexture.mjTEXTURE_2D,
                         width=width, height=height, nchannel=3)
    t.data = pixels
    for cloth, shine in (("cotton", .04), ("puffer_shell", .32), ("twill", .07), ("fleece", .02)):
        _mat(spec, "hd_cloth_" + cloth, [1]*4, texture=t.name, specular=shine, shininess=.25)
    # The coat rail in the walkthrough mixes black, white, blue and lilac
    # hangers. Several nests of spares fit between neighboring shoulders.
    _mat(spec, "hd_hanger_lilac", [.73, .56, .68, 1], specular=.42)
    arc = np.linspace(-.4, 1.29*pi, 19)
    hook = np.vstack([np.column_stack((0*arc, .018*np.cos(arc), .018*np.sin(arc))),
                      [[0, -.005, -.019], [0, 0, -.034], [0, 0, -.095]]])
    _surface(spec, "wardrobe_hook", [_tube(hook, .0038)])
    half = np.array([[0, 0, -.093], [0, .039, -.097], [0, .090, -.117], [0, .150, -.145],
                     [0, .162, -.150], [0, .169, -.160], [0, .165, -.168], [0, .156, -.171]])
    shoulders = np.vstack([half[::-1] * (1, -1, 1), half[1:], [0, -.156, -.171]])
    _surface(spec, "wardrobe_hanger", [_tube(shoulders, .0065)])


def _garment(spec, tag, dye, style, drop, sleeve, rng):
    """Loose panels drape under gravity. Shoulder, sleeve and placket seams
    hold tension while elbows, hems and cuffs bunch up and turn out.
    """
    quilted = style == "puffer"
    jacket = style in ("jacket", "fleece") or quilted
    wide = style in ("fleece", "sweatshirt") or quilted
    phase, twist, skew = rng.uniform(0, 2*pi), rng.uniform(-.58, .58), rng.uniform(-.024, .024)
    width = rng.uniform(.93, 1.045)
    thickness = .033 if wide else rng.uniform(.010, .017)
    # Knit cuffs and waistband get denser sampling at the turn-back.
    cuff = .89 if wide else .96
    fleece = style == "fleece"
    collar = .042 if fleece else .078 if quilted else .095 + .005*sin(phase)

    def panel(side):
        arm = bool(side)
        start = .137 if arm else collar
        end = sleeve + side*skew if arm else drop
        if quilted:
            # Sample the actual stitch rows, including the abrupt depression
            # at each seam, so the shape lines up with the photographed nylon.
            rows = np.linspace(.120, .89, BAFFLES[dye]*6 + 1)
        else:
            rows = np.linspace(.065, .912, 49 if fleece else 26 if arm else 33)
        count = 24 if arm else 64 if fleece else 40
        t = np.r_[0, .005, .014, .028, .044, rows, .928, .934, .941, .978, .985, .997, 1, .996][:, None]
        a = np.arange(count) * (2*pi/count)
        d = start + t*(end - start)
        loose = np.clip((d - .13) / .24, 0, 1)
        # Slope of the hanger fixes the shoulder. Sleeves flatten, twist
        # around the forearm and flare at a T-shirt hem or gather at a cuff.
        if arm:
            p = np.interp(d, [.137, .16, .25, end], [.147, .172, .197, .191 if wide else .205])
            p += .012 * np.sin(4*t+phase) * loose
            radius = np.interp(t, [0, .08, .29, .6, .8, cuff, 1],
                               [.013, .036, .049, .052, .055, .035 if wide else .066, .033 if wide else .072])
            depth = np.interp(t, [0, .16, .72, cuff, 1], [.007, thickness, thickness, thickness*.78, thickness*.8])
            center = side * p
            if fleece:
                center += side * .016*t
                radius *= 1.25
                depth *= 1.29
            # Dropped shoulders on one side and turned-up cuffs on the other.
            angle = a + (twist + .45*side) * t
        else:
            center = .010 * t * np.sin(4*t + phase)
            radius = width * np.interp(d, [start, .104, .139, .173, .31, end - .09, end],
                                      [.078, .103, .174, .191, .183, .194, .171 if wide else .206])
            depth = np.interp(d, [start, .108, .22, .47, end],
                              [.012, .019, thickness, thickness*.77, thickness])
            angle = a + twist*t*.34
            if fleece:
                depth *= 1.68
                radius += .021*np.exp(-((d - .57)/.053)**2)
        # Arc-length irregularity keeps adjacent cuffs from matching. The
        # pressed seam is flanked by soft gathers and diagonal stress folds.
        seam = np.exp(-((t - cuff) / .009)**2)
        gathers = np.exp(-((t - .795) / .126)**2)
        u = 5*angle + 5*t + phase + side
        crease = np.sin(5*angle + np.sin(3*t+phase) + phase) + .51*np.sin(8*angle - 7*t)
        pinch = np.exp(-((t - .31 - .105*np.cos(angle+phase))/.043)**2)
        ripples = (np.sin(26*t + 2*angle + phase) + .49*np.cos(43*t - 3*angle)) * gathers
        depth = depth * (1.0 - .12*seam - .31*pinch + .095*ripples)
        radius = radius - .002*seam + .003*ripples - .006*pinch
        if quilted:
            ridge = np.sin(pi * (t - .12) * BAFFLES[dye] / .77)**2
            pad = ((t > .12) & (t < .89)) * ridge**.25
            radius += .004 * pad
            depth += .005 * pad
        # Turn fabric back inside each opening, leaving a visible hem.
        radius[-1] -= .0024
        depth[-1] -= .0024
        # Fold lines follow the load from shoulder to hem. A shirt hanging
        # freely flattens into two plies below the armhole.
        x = depth*np.sin(angle) + loose*(.006*crease + .004*np.sin(4*t + phase + side))
        if arm:
            x += side * t * (.013 + .014*sin(phase))
            if dye == 10:
                x += .068*t**1.4 * side
        ripple = (.003 if arm else .006) * (np.sin(u - 2*t) + .27*np.cos(2*u))
        y = center + radius*np.cos(angle) + loose*ripple
        z = -d + loose*(.009*np.sin(2*angle+phase+3*t) + .004*np.sin(6*angle-4*t+side) + skew*np.cos(angle))
        if arm and not jacket:
            z += side * t**1.5 * .026*np.cos(angle)
        if not arm:
            # Drop the front neckline while leaving the back supported.
            opening = np.maximum(0, np.sin(a))**(6 if fleece else 2)
            z -= (.118 if fleece else .037) * opening * (1-t)**4
            # An open neck with thin edging, and two splayed corners on the fleece.
            y += (.026 if fleece else .001)*np.cos(a)*np.exp(-(t/.045)**2)
            x += (.016 if fleece else .003)*np.sin(a)*np.exp(-(t/.038)**2)
            if fleece:
                # Pleats descending from the shoulder caps and the folds
                # that collapse against the zip, above the elastic waist.
                tension = np.sin(9*a + 2*np.cos(4*t + a)) + .43*np.sin(15*a - 4*t)
                x += .011 * tension * np.sin(pi*t)**.6
                x -= .014 * np.exp(-((y - .013)/.039)**2) * np.sin(angle)**3
                y += .026 * t**1.5
                z += .032 * t * np.cos(2*a + .4)
        # Keep the far sleeve in front of the rear wall.
        y = np.where(y < -.22, -.22 + (y + .22)*.6, y)
        # Keep sleeve joins off the visible face. On the quarter-zip the
        # entire chest faces the aisle, so both joins go under the sleeves.
        u = np.arcsin(np.sin(a + .61 + .11*np.sin(8*t + phase))) * (2/pi)
        if fleece and not arm:
            u = np.cos(angle)
        uv = np.stack((.5 - .46*u, np.broadcast_to(np.clip(t, .009, .991), x.shape)), axis=-1)
        return np.stack((x, y, z), axis=-1), uv

    torso = panel(0)
    near = panel(1)
    _surface(spec, tag, [torso, near, panel(-1)], dye)
    if quilted:
        # A piping seam through the baffles, along the outside sleeve.
        line = near[0][5:-3, -1] + [0, .001, 0]
        _surface(spec, tag + "_piping", [_tube(line, .0014)])
    return torso[0][:, torso[0].shape[1]//4]  # jacket centerline


def hang_clothes(spec, closet, side):
    if spec.mesh("wardrobe_hook") is None:
        _setup(spec)
    rng = np.random.default_rng(26 if side == "right" else 5)
    for i, (x, yaw, dye, style, drop, sleeve) in enumerate(RAILS[side]):
        tag = f"wardrobe_{side}_{i}"
        b = Body(closet, tag, (x, ROD_Y, ROD_Z), quat=[cos(yaw/2), 0, 0, sin(yaw/2)])

        def add(suffix, mesh, mat, offset=0):
            b.b.add_geom(name=tag + "_" + suffix, type=MESH, meshname=mesh, material=mat,
                         pos=[offset, 0, 0], density=0, **ROLE["vis"])

        color = "yr_chair_black" if side == "left" else rng.choice(("yr_black_matte", "yr_white", "yr_royal"))
        add("hook", "wardrobe_hook", color)
        add("hanger", "wardrobe_hanger", color)
        if side == "right" and i in (0, 3, 5, 6, 12, 13, 14, 18, 19):
            shade = "yr_royal" if i < 7 else "hd_hanger_lilac" if i < 15 else "yr_white"
            for j in range(2 if i in (3, 5, 12, 14) else 1):
                add(f"spare_{j}_hook", "wardrobe_hook", shade, -.013*(j + 1))
                add(f"spare_{j}_frame", "wardrobe_hanger", shade, -.013*(j + 1))
        if dye is None:
            continue
        zipper = _garment(spec, tag, dye, style, drop, sleeve, rng)
        fabric = {"puffer": "puffer_shell", "tee": "cotton", "jacket": "twill"}.get(style, "fleece")
        add("fabric", tag, "hd_cloth_" + fabric)
        if style == "puffer":
            add("piping", tag + "_piping", "yr_charcoal")
        if style in ("fleece", "jacket", "puffer"):
            path = zipper[:-1] + [.002, 0, 0]
            if style == "fleece":
                path = path[:len(path)//2]
                slider = path[0] + [[.001, 0, 0], [.009, 0, -.002], [.012, .002, -.024]]
                _surface(spec, tag + "_slider", [_tube(slider, .0036, (0, 1, 0))])
                add("slider", tag + "_slider", "yr_brushed")
            _surface(spec, tag + "_zip", [_tube(path, .0041, (0, 1, 0))])
            add("zip", tag + "_zip", "yr_charcoal")
        b.box(x - .026, x + .026, ROD_Y - .237, ROD_Y + .237, ROD_Z - max(drop, sleeve), ROD_Z - .1)


def _textile(spec, b, panels, color):
    name = b.b.name
    _surface(spec, name, panels, 7)
    _mat(spec, "hd_cloth_" + name, spec.material("yr_" + color).rgba,
         texture="hd_cloth_swatch", specular=.04)
    b.b.add_geom(name=name, type=MESH, meshname=name, material="hd_cloth_" + name, density=0, **ROLE["vis"])


def folded_shirt(spec, w, i, color, x, y, z):
    """A folded-over double layer with thin rolled edges and a tucked sleeve."""
    b = Body(w, f"folded_shirt_{i}", (x, y, z))
    u = np.linspace(-1, 1, 39)[:, None]
    v = np.linspace(0, 1, 29)
    panels = []
    for j in range(2):
        angle = np.linspace(-pi/2, pi/2, 9)
        depth = .161 - .011*j + .009*cos(5*i + j)
        p = np.r_[-depth + 2*depth*v[:-1], depth + .014*np.cos(angle), depth - 2*depth*v[1:]]
        h = np.r_[-np.ones(28), np.sin(angle), np.ones(28)]
        t = (p / depth + 1) / 2
        wave = np.sin(7*u + 3*t + 4*i + j) + .37*np.sin(28*u - 4*t + i)
        px = (.131 - .004*j)*u + .005*np.cos(8*t + i)*u + .009*i*(t - .5)
        py = p + .005*wave - .009*np.abs(u)**6
        pz = .0135 + .027*j + .013*h*(1 - .9*u**12) + .002*wave
        # The unsupported corners sag and the folded seam undulates.
        pz += .003*np.sin(10*t + 11*u + 2*i) * (.31 + .69*j) * (1 + h) * (1-u**8) / 2
        uv = np.broadcast_arrays(.5 + .46*u, .07 + .78*t + .07*h)
        panels.append((np.stack([px, py, pz], axis=-1), np.stack(uv, axis=-1)))
    _textile(spec, b, panels, color)
    b.box(x - .13, x + .13, y - .17, y + .17, z, z + .054)


def hanging_towel(spec, w, i, color, x, y, z, low):
    """Wrap a thick hemmed towel over the bar with staggered tails."""
    b = Body(w, f"hanging_towel_{i}", (x, y, z))
    u = np.linspace(-1, 1, 45)[:, None]
    v = np.linspace(0, 1, 29)
    arc = np.linspace(-pi/2, pi/2, 13)
    d = np.r_[.79*v[:0:-1], -.023*np.cos(arc), v[1:]]
    side = np.r_[-np.ones(28), np.sin(arc), np.ones(28)]
    sag = np.clip(3*d, 0, 1)
    folds = np.sin(8*u + i + 1.25*d) + .37*np.cos(15*u + 2*i - d)
    px = .016*side + sag*(.009*folds + .004*np.cos(5*d + i))
    py = u*(.101 + .009*sag) + .004*np.cos(5*d+i)
    pz = -(z - low)*d + sag*(.009*folds + .018*u*(1-2*i))
    # Return down the inside of the terry fabric. The two tails need both
    # faces visible when looking up at the towel bar from below.
    path = np.stack((px, py, pz), -1)
    inner = path.copy()
    inner[..., 0] -= .003*side
    inner[..., 2] -= .003*(1-abs(side))
    uv = np.stack(np.broadcast_arrays(.5 + .46*u, .11 + .88*d), axis=-1)
    _textile(spec, b, [(np.hstack((path, inner[:, ::-1])), np.hstack((uv, uv[:, ::-1])))], color)
    b.box(x - .026, x + .026, y - .11, y + .11, low, z + .02)
