"""Hanging wardrobe rebuilt from the two IMG_2639 closet crops.

Each row is a separate garment with sleeves, collar and a hanger. The shell
sections follow EECS Time's drape convention, in metres below the rod. Shape,
fabric, spacing and sleeve fall are estimates from the aisle-facing view.
"""
from functools import cache
from math import cos, pi, sin

import mujoco
import numpy as np
from PIL import Image

from .yash_room import MESH, PHOTOS, ROD_Y, ROD_Z, _mat
from .yash_room_common import ROLE, Body

# Sampler rectangles on individual pieces of fabric. Keep only the folds and
# dye within each garment. The contrasting edges between shirts are geometry.
SWATCHES = (
    (0, 31, 36, 144, 610), (0, 160, 261, 193, 651), (0, 210, 222, 266, 731),
    (0, 264, 74, 323, 556), (0, 352, 16, 423, 616), (0, 447, 67, 521, 657),
    (0, 527, 168, 578, 539), (0, 624, 126, 705, 643), (0, 750, 63, 819, 467),
    (1, 26, 343, 76, 770), (1, 137, 359, 251, 773), (1, 285, 361, 333, 792),
    (1, 368, 326, 402, 431), (1, 442, 495, 500, 810), (1, 524, 395, 554, 757),
    (1, 583, 338, 621, 789), (1, 665, 378, 680, 526), (1, 697, 422, 718, 642),
    (1, 731, 460, 759, 768), (1, 787, 398, 829, 735), (1, 863, 503, 891, 635),
    (1, 911, 305, 934, 544), (1, 969, 420, 1004, 743), (0, 590, 190, 655, 632),
)
COLS, ROWS, WIDTH, HEIGHT = 8, 3, 192, 512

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
        (-1.842, .894, 23, "fleece", .65, .688), (-1.984, .256, 10, "tee", .70, .422),
        (-2.032, .1, None, "", 0, 0), (-2.052, .1, None, "", 0, 0),
    ),
    "right": (
        (2.057, .018, 9, "tee", .757, .44), (2.003, .022, 18, "tee", .771, .400),
        (1.953, .013, 15, "sweatshirt", .869, .808), (1.906, .043, 9, "jacket", .833, .749),
        (1.833, .114, 9, "tee", .774, .375), (1.765, .12, None, "", 0, 0),
        (1.726, .12, None, "", 0, 0), (1.655, .245, 10, "puffer", .854, .865),
        (1.523, .142, 11, "jacket", .828, .855), (1.447, .078, 12, "tee", .762, .48),
        (1.372, .079, 13, "puffer", .878, .789), (1.298, .058, 14, "puffer", .841, .801),
        (1.241, .033, 15, "jacket", .808, .793), (1.192, .044, 16, "tee", .722, .382),
        (1.140, .005, 17, "tee", .785, .453), (1.096, .003, 18, "tee", .814, .382),
        (1.046, -.024, 19, "jacket", .841, .802), (.986, -.026, 20, "tee", .749, .43),
        (.943, -.053, 21, "tee", .742, .469), (.894, -.045, 22, "sweatshirt", .805, .754),
        (.843, -.039, 2, "tee", .737, .381),
    ),
}


@cache
def _atlas():
    """Walkthrough dye fields plus knit ribs, twin stitching and cuff welts."""
    photos = [Image.open(PHOTOS / f"closet_{side}_clothes.jpg").convert("RGB") for side in ("left", "right")]
    rng = np.random.default_rng(39)
    atlas = np.empty((ROWS * HEIGHT, COLS * WIDTH, 3), dtype=np.uint8)
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    for i, (source, *rect) in enumerate(SWATCHES):
        crop = photos[source].crop(rect).resize((WIDTH, HEIGHT), Image.Resampling.BICUBIC)
        pixels = np.asarray(crop, np.float32)
        # Dampen baked lighting at the swatch boundaries. Keep the creases
        # running down the material and variation within the dye.
        median = np.median(pixels[::4, ::4], axis=(0, 1))
        rgb = (median + 8) * np.clip((pixels + 6) / (median + 6), .58, 1.45)**.72
        # The phone exposed to the lamps, clipping one side and leaving the
        # shaded folds underexposed. Restore the midtones before relighting.
        rgb = 255 * (rgb / 255)**.88
        weave = 1 + .034 * rng.normal(size=x.shape) + .019 * np.sin(2.6*x + y)
        rib = (y > 465) | (y < 34)
        weave[rib] *= (.90 + .055 * np.cos(x[rib] * pi / 2))
        for line in (34, 37, 464, 467, 489, 492):
            weave[line-1:line+1] *= .84
            weave[line, x[line] % 4 < 3] *= 1.34
        r, c = divmod(i, COLS)
        atlas[r*HEIGHT:(r+1)*HEIGHT, c*WIDTH:(c+1)*WIDTH] = np.clip(rgb * weave[..., None], 0, 248)
    return atlas.tobytes()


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
    t = spec.add_texture(name="hd_cloth_swatch", type=mujoco.mjtTexture.mjTEXTURE_2D,
                         width=WIDTH*COLS, height=HEIGHT*ROWS, nchannel=3)
    t.data = _atlas()
    for cloth, shine in (("cotton", .05), ("puffer_shell", .27)):
        _mat(spec, "hd_cloth_" + cloth, [1]*4, texture=t.name, specular=shine, shininess=.25)
    # Separate hook and molded shoulder frame so the hangers can be mixed
    # black, clear, white and blue as in the right-hand rack of the video.
    arc = np.linspace(-.4, 1.29*pi, 19)
    hook = np.vstack([np.column_stack((0*arc, .018*np.cos(arc), .018*np.sin(arc))),
                      [[0, -.005, -.019], [0, 0, -.034], [0, 0, -.095]]])
    _surface(spec, "wardrobe_hook", [_tube(hook, .0028)])
    half = np.array([[0, 0, -.093], [0, .039, -.097], [0, .090, -.117], [0, .150, -.145],
                     [0, .162, -.150], [0, .169, -.160], [0, .165, -.168], [0, .156, -.171]])
    shoulders = np.vstack([half[::-1] * (1, -1, 1), half[1:], [0, -.156, -.171]])
    _surface(spec, "wardrobe_hanger", [_tube(shoulders, .0055)])


def _garment(spec, tag, dye, style, drop, sleeve, rng):
    """Loose panels drape under gravity. Shoulder, sleeve and placket seams
    hold tension while elbows, hems and cuffs bunch up and turn out.
    """
    quilted = style == "puffer"
    jacket = style in ("jacket", "fleece") or quilted
    wide = style in ("fleece", "sweatshirt") or quilted
    phase, twist, skew = rng.uniform(0, 2*pi), rng.uniform(-.58, .58), rng.uniform(-.024, .024)
    width = rng.uniform(.93, 1.045)
    thickness = .031 if wide else rng.uniform(.015, .022)
    # Knit cuffs and waistband get denser sampling at the turn-back.
    cuff = .89 if wide else .96
    collar = .033 if jacket else .077
    fleece = style == "fleece"

    def panel(side):
        arm = bool(side)
        start = .123 if arm else collar
        end = sleeve + side*skew if arm else drop
        rows = 53 if quilted or fleece else 28 if arm else 35
        count = 24 if arm else 64 if fleece else 36
        t = np.r_[0, .007, .021, .044, np.linspace(.067, cuff - .033, rows),
                  cuff - .009, cuff, cuff + .008, .984, .996, 1, .999][:, None]
        a = np.arange(count) * (2*pi/count)
        d = start + t*(end - start)
        loose = np.clip((d - .13) / .24, 0, 1)
        # Slope of the hanger fixes the shoulder. Sleeves flatten, twist
        # around the forearm and flare at a T-shirt hem or gather at a cuff.
        if arm:
            p = np.interp(d, [.123, .15, .22, end], [.140, .170, .195, .211 if wide else .216])
            p += .009 * np.sin(6*t+phase) * loose
            radius = np.interp(t, [0, .08, .29, .6, .8, cuff, 1],
                               [.012, .036, .048, .044, .048, .032 if wide else .045, .031 if wide else .047])
            depth = np.interp(t, [0, .16, .72, cuff, 1], [.007, thickness, thickness, thickness*.78, thickness*.8])
            center = side * p
            if fleece:
                center += side * .016*t
                radius *= 1.25
                depth *= 1.29
            # Dropped shoulders on one side and turned-up cuffs on the other.
            angle = a + (twist + .45*side) * t
        else:
            center = .009 * t * np.sin(4*t + phase)
            radius = width * np.interp(d, [start, .088, .139, .173, .31, end - .09, end],
                                      [.061, .074, .182, .196, .182, .186, .169 if wide else .198])
            depth = np.interp(d, [start, .108, .22, .47, end],
                              [.025, .024, thickness, thickness*.84, thickness])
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
        depth = depth * (1.0 - .17*seam - .34*pinch + .16*ripples)
        radius = radius - .002*seam + .005*ripples - .008*pinch
        if quilted:
            # Chevron-shaped baffles narrow at the quilt stitches and puff
            # out across the sleeve. Hide the stitch beneath the cuff rib.
            ridge = np.sin(pi*(9*t + .26*np.cos(angle+phase) + .16*np.sin(7*t)))**2
            pad = np.clip((.91 - t)*26, 0, 1) * np.clip(t*12, 0, 1) * ridge**.36
            radius += .010 * pad
            depth += .009 * pad
        # Turn fabric back inside each opening, leaving a visible hem.
        radius[-1] -= .0024
        depth[-1] -= .0024
        x = depth*np.sin(angle) + loose*(.006*crease + .007*np.sin(9*t + phase + side))
        if arm:
            x += side * t * (.010 + .012*sin(phase))
        ripple = (.003 if arm else .007) * (np.sin(u - 2*t) + .27*np.cos(2*u))
        y = center + radius*np.cos(angle) + loose*ripple
        z = -d + loose*(.015*np.sin(2*angle+phase+3*t) + .004*np.sin(6*angle-4*t+side) + skew*np.cos(angle))
        if not arm:
            # Drop the front neckline while leaving the back supported.
            z -= (.043 if jacket else .021) * np.maximum(0, np.sin(a))**2 * np.exp(-((d-start)/.060)**2)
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
        # Mirror at a diagonal bias instead of pinching the photo at the
        # front or sides of a shirt. Only the back seam repeats.
        u = np.arcsin(np.sin(a + .61 + .11*np.sin(8*t + phase))) * (2/pi)
        uv = np.stack((.5 - .46*u,
                       np.broadcast_to(.012 + .976*t, x.shape)), axis=-1)
        return np.stack((x, y, z), axis=-1), uv

    torso = panel(0)
    _surface(spec, tag, [torso, panel(1), panel(-1)], dye)
    return torso[0][:, torso[0].shape[1]//4]  # jacket centerline


def hang_clothes(spec, closet, side):
    if spec.mesh("wardrobe_hook") is None:
        _setup(spec)
    rng = np.random.default_rng(26 if side == "right" else 5)
    for i, (x, yaw, dye, style, drop, sleeve) in enumerate(RAILS[side]):
        tag = f"wardrobe_{side}_{i}"
        b = Body(closet, tag, (x, ROD_Y, ROD_Z), quat=[cos(yaw/2), 0, 0, sin(yaw/2)])

        def add(suffix, mesh, mat):
            b.b.add_geom(name=tag + "_" + suffix, type=MESH, meshname=mesh, material=mat,
                         density=0, **ROLE["vis"])

        color = "yr_chair_black" if side == "left" else rng.choice(("yr_black_matte", "yr_white", "yr_royal"))
        add("hook", "wardrobe_hook", color)
        add("hanger", "wardrobe_hanger", color)
        if dye is None:
            continue
        zipper = _garment(spec, tag, dye, style, drop, sleeve, rng)
        add("fabric", tag, "hd_cloth_puffer_shell" if style == "puffer" else "hd_cloth_cotton")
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
