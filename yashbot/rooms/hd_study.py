"""EECS Time study furniture, fitted to the two work surfaces in the phone scan.

In a desk's local frame the sitter faces +y, x runs to their right. The slab,
apron, lock and drawer proportions follow unit-triple/modules/study.js. The
long desk shares one pedestal between the knee spaces, as in the walkthrough
at 19.5s. Window-desk layout and props follow the view at 57.6s.
"""
from math import cos, pi, sin
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .hd_beds import build_woozoo
from .hd_props import _lathe, _mesh, _triangles
from .yash_room import MESH, _beam, _ell, _img_tex, _local, _mat, _quad, _soft
from .yash_room_common import LOFT_DESK, WINDOW_DESK


def _item(parent, name, pos, yaw=0, loose=False):
    body = parent.b.add_body(name=name, pos=pos, quat=[cos(yaw / 2), 0, 0, sin(yaw / 2)])
    if loose:
        body.add_freejoint(name=name + "_free")
    return _local(body)


def _desk(w, name, pos, yaw, width, depth, height, center):
    d = _item(w, name, pos, yaw)
    edge = width / 2 - .008
    under = height - .035
    case = under - (.064 if name == "window_desk" else .048)
    front, back = .028, depth - .028
    d.box(-width / 2, width / 2, 0, depth, under, height, "yr_wood", "col", name=name + "_top")
    d.box(-edge, edge, .005, depth - .005, under - .004, under, "yr_maple_dark", "vis")
    d.box(-edge, edge, .006, .027, case + .004, under - .004, "yr_wood", "col")
    z = (under + case) / 2
    d.cyl((center, .002, z), (center, .006, z), .012, "yr_brushed", "vis")
    d.box(center - .0015, center + .0015, .001, .002, z - .006, z + .006, "yr_shadow", "vis")
    for x in (-edge + .063, edge - .063):
        d.cyl((x, .055, height), (x, .055, height + .0004), .005, "yr_brushed", "vis")
        d.box(x - .003, x + .003, .0544, .0556, height + .0004, height + .0006, "yr_shadow", "vis")
    # Modesty rail, end panels and pedestal, with a recessed plinth on glides.
    d.box(-edge, edge, back - .02, back, .35, under - .004, "yr_wood", "col")
    legs = [-edge + .012]
    if name == "loft_desk":
        legs.append(edge - .012)
    for x in legs:
        d.box(x - .012, x + .012, front, back, .012, under - .004, "yr_wood", "col")
    for x in (center - .1905, center + .1905):
        d.box(x - .0095, x + .0095, front, back - .02, .036, case, "yr_wood", "col")
    d.box(center - .181, center + .181, front, back - .02, .036, .055, "yr_wood", "col")
    d.box(center - .188, center + .188, .065, back, .012, .036, "yr_maple_dark", "col")
    for x in (center - .16, center + .16, *legs):
        for y in (front + .05, back - .05):
            d.cyl((x, y, 0), (x, y, .012), .011, "yr_chair_black", "col")

    # Hollow drawers, each with a separate slide and projecting finger lip.
    top = case
    for i, fraction in enumerate((.19, .35, .46)):
        h = (case - .055) * fraction
        b = _item(d, f"{name}_drawer_{i}", (center, front, top - .006))
        top -= h
        b.b.add_joint(name=b.b.name + "_slide", type=mujoco.mjtJoint.mjJNT_SLIDE,
                      axis=[0, -1, 0], range=[0, .34], damping=4, frictionloss=1.2)
        bottom = .011 - h
        b.box(-.178, .178, 0, .021, bottom, 0, "yr_wood", "col", mass=.7)
        b.box(-.174, .174, -.016, 0, -.018, -.005, "yr_wood", "col", mass=.05)
        b.box(-.165, .165, .021, .545, bottom, bottom + .012, "yr_white", "col", mass=.65)
        b.box(-.165, .165, .53, .545, bottom + .012, -.026, "yr_wood", "col", mass=.3)
        for x in (-.172, .172):
            b.box(x - .007, x + .007, .021, .545, bottom, -.026, "yr_wood", "col", mass=.35)


def _keycaps(spec):
    """One shared visual mesh for the keycaps. The chassis handles contacts."""
    image = Image.new("RGB", (960, 360), "#191d22")
    draw = ImageDraw.Draw(image)
    vertices, faces, uv = [], [], []
    for row, letters in enumerate(("", "`1234567890-=", " QWERTYUIOP[]", " ASDFGHJKL;'",
                                   " ZXCVBNM,./", "    ")):
        units = [1 + .23 * row] + [1] * 12 + [2 - .23 * row] if row < 5 else [1, 1, 1, 1, 6, 1, 1, 1, 1, 1]
        left = 0
        for col, width in enumerate(units):
            right = left + 64 * width
            top = row * 60
            mark = letters[col:col + 1] if row else ("esc" if col == 0 else f"F{col}" if col <= 12 else "")
            draw.rounded_rectangle((left + 2, top + 2, right - 2, top + 58), 7, fill="#292d34", outline="#555a60")
            draw.text(((left + right) / 2, top + 30), mark, anchor="mm", font_size=21, fill="#e3e5e9")
            i = len(vertices)
            for z, pad in ((0, 1), (.0022, 3)):
                for u, v in ((left + pad, top + 60 - pad), (right - pad, top + 60 - pad),
                             (right - pad, top + pad), (left + pad, top + pad)):
                    vertices.append(((u / 960 - .5) * .275, (.5 - v / 360) * .105, z))
                    uv.append((u / 960, v / 360))
            for j in range(4):
                a, b = i + j, i + (j + 1) % 4
                faces.extend(((a, b, b + 4), (b + 4, a + 4, a)))
            faces.extend(((i + 4, i + 5, i + 6), (i + 6, i + 7, i + 4)))
            left = right
    _mat(spec, "hd_study_keys", [1] * 4, texture=_img_tex(spec, "study_keys_tex", np.asarray(image)))
    spec.add_mesh(name="study_caps", uservert=np.ravel(vertices), userface=np.ravel(faces),
                  usertexcoord=np.ravel(uv), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)


def _laptop(spec, w, name, pos, yaw, screen):
    b = _item(w, name, pos, yaw)
    metal = "yr_laptop" if name == "loft_laptop" else "yr_brushed"
    b.box(-.178, .178, -.12, .12, 0, .014, metal, "col")
    for x in [-.178, .178]:
        for y in (.054, .075, .096):
            b.box(x - .0002, x + .0002, y - .0045, y + .0045, .006, .009, "yr_shadow", "vis")
    b.box(-.025, .025, -.1204, -.12, .01, .014, "yr_chair_black", "vis")
    b.cyl((-.145, .114, .014), (.145, .114, .014), .005, "yr_black_matte", "vis")
    b.box(-.14, .14, -.012, .095, .014, .0145, "yr_black_matte", "vis")
    b._add("vis", "hd_study_keys", None, True, None, type=MESH, meshname="study_caps", pos=[0, .041, .0145])
    b.box(-.076, .076, -.113, -.024, .014, .0143, "yr_chair_black", "vis")
    b.box(-.075, .075, -.112, -.025, .0143, .0146, metal, "vis")
    up = np.array([0, sin(.26), cos(.26)])
    face = np.array([0, -cos(.26), sin(.26)])
    mid = [0, .114, .014] + .12 * up
    _beam(b, mid - [.178, 0, 0], mid + [.178, 0, 0], .24, .007, up, "yr_laptop")
    _quad(spec, b, name, mid - [.173, 0, 0] - .115 * up + .004 * face,
          [.346, 0, 0], .23 * up, screen)


def _monitors(spec, w, z):
    # Both displays are asleep in the scan. Only the left has the light bar.
    for left, y, rise, yaw in ((True, -.055, .14, .075), (False, .98, .10, -.08)):
        m = _item(w, "monitor_left" if left else "monitor_right", (-1.925, y, z), pi / 2 + yaw)
        m.box(-.325, .325, 0, .03, rise, rise + .37, "yr_chair_black", "col")
        m.box(-.319, .319, -.001, 0, rise + .012, rise + .365, "yr_screen_off", "vis")
        m.box(-.009, .009, -.001, 0, rise + .004, rise + .007, "yr_brushed", "vis")
        pole = 0 if left else .378
        m.box(pole - .05, pole + .05, .03, .135, 0, .014, "yr_laptop", "col")
        m.cyl((pole, .086, .014), (pole, .086, .34), .016, "yr_chair_black", "col")
        m.cyl((pole, .086, .29), (0, .03, .29), .024, "yr_chair_black", "col")
        if left:
            m.box(-.024, .024, -.03, .024, rise + .366, rise + .39, "yr_laptop", "vis")
            m.box(-.217, .217, -.04, -.012, rise + .382, rise + .401, "yr_white", "col")
            m.box(-.208, .208, -.038, -.014, rise + .38, rise + .382, "yr_lamp_globe", "vis")
        _cord(spec, m, "yr_black_matte", "lead", [
            (.18, .03, .21), (.208, .064, .13), (.218, .052, .04),
            (.221, .04, .003), (.19, -.03, .003), (.102, -.069, .003),
            (.04, -.065, .003), (-.02, .01, .003), (-.10, .135, .003),
            (-.146, .097, .003), (-.1, .054, .01), (pole, .086, .034)])


def _cord(spec, body, material, label, path, radius=.003):
    """Sweep a thin tube around the rounded bends. One mesh per cable."""
    path = np.asarray(path)
    for _ in range(2):
        a, b = path[:-1], path[1:]
        path = np.vstack([path[0], np.stack([.75*a + .25*b, .25*a + .75*b], axis=1).reshape(-1, 3), path[-1]])
    tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    side = np.cross(tangent, [.1, -.15, 1])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    angle = np.arange(8)[:, None] * pi / 4
    ring = np.cos(angle) * side[:, None] + np.sin(angle) * np.cross(tangent, side)[:, None]
    vertices = path[:, None] + radius * ring
    a = np.arange(len(path) * 8 - 8).reshape(-1, 8)
    b = np.roll(a, -1, axis=1).ravel()
    a = a.ravel()
    faces = np.vstack([np.c_[a, b, a + 8], np.c_[b, b + 8, a + 8]])
    name = f"{body.b.name}_{label}"
    spec.add_mesh(name=name, uservert=vertices.ravel(), userface=faces.ravel(),
                  inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    body._add("vis", material, name, True, None, type=MESH, meshname=name)


def _power_strip(spec, w, name, pos, yaw):
    s = _item(w, name, pos, yaw)
    s.box(-.16, .16, -.027, .027, 0, .03, "yr_white", "col")
    s.box(-.15, -.13, -.012, .012, .03, .033, "yr_red", "vis")
    for i, mat in enumerate(("yr_white", "yr_black_matte", "yr_white")):
        x = -.084 + i * .093
        s.box(x - .023, x + .023, -.019, .019, .03, .083, mat, "col")
        reach = x + (.24 if i == 1 else .30)
        _cord(spec, s, mat, f"lead_{i}", [
            (x, 0, .083), (x, -.008, .103), (x + .02, -.032, .107),
            (x + .04, -.064, .071), (x + .07, -.079, .006),
            (x + .133, -.09, .004), (reach - .1, -.063, .004), (reach, -.071, .004),
            (reach - .03, -.17 + i * .024, .004), (reach - .15, -.115, .004),
            (reach - .04, -.04, .011), (reach, .076, .05), (reach, .11, .36)])


def _plant(spec, w, z):
    # Arching succulent leaves, individually curved across a central keel.
    p = _item(w, "loft_plant", (-1.847, -.263, z))
    _lathe(spec, p.b, "plant_pot", "yr_chair_black", [.001, .034, .042, .044, .044, .037, .035],
           [0, 0, .071, .072, .08, .08, .073])
    p.cyl((0, 0, .067), (0, 0, .073), .036, "yr_shadow", "vis")
    p.cyl((0, 0, 0), (0, 0, .081), .043)
    u, t = np.meshgrid(np.linspace(-1, 1, 7), np.linspace(0, 1, 15))
    for k, color in enumerate(((.24, .36, .17), (.43, .51, .26), (.19, .32, .23))):
        mat = _mat(spec, f"hd_plant_{k}", [*color, 1], specular=.4)
        leaves, faces = [], []
        for i in range(k, 21, 3):
            a = 2.4 * i
            f = i / 21
            reach = (.061 - .042*f) * t
            blade = .011 * (.1 + np.sin(t*pi)**.76) * u
            h = .072 + (.043 + .055*f) * np.sin(t * (2.58 - f)) + abs(blade) * .53
            x, y = reach*cos(a) - blade*sin(a), .68*(reach*sin(a) + blade*cos(a))
            grid = np.arange(t.size).reshape(t.shape) + len(leaves) * t.size
            leaves.extend([np.stack([x, y, h], -1), np.stack([x, y, h - .00095], -1)])
            faces.extend([_triangles(grid[::-1]), _triangles(grid + t.size)])
        _mesh(spec, p.b, f"rosette_{k}", np.stack(leaves), np.concatenate(faces), mat)


def _stands(spec, w, z):
    # Bent sheet-metal riser between the two displays. The centre is empty.
    b = _item(w, "laptop_stand", (-1.79, .446, z), pi/2 - .14)
    for sign in (-1, 1):
        x = sign*.106
        b.box(x-.021, x+.021, -.105, .108, 0, .003, "yr_laptop", "col")
        for edge in (-.014, .014):
            b.box(x+edge-.006, x+edge+.006, .105, .108, .003, .144, "yr_laptop", "col")
        for h in (.003, .085):
            b.box(x-.01, x+.01, .105, .108, h, h+.042, "yr_laptop", "vis")
        _beam(b, (x, .107, .144), (x, -.096, .088), .042, .004, [1, 0, 0], "yr_laptop")
        _beam(b, (x, .097, .145), (x, -.088, .094), .034, .002, [1, 0, 0], "yr_gray_cloth", "vis")
        b.box(x-.021, x+.021, -.098, -.094, .086, .099, "yr_laptop", "vis")
    b.box(-.087, .087, -.105, -.082, 0, .003, "yr_laptop", "col")
    # Perforated tray cantilevered from the right-hand monitor arm.
    t = _item(w, "monitor_tray", (-1.761, 1.326, z), pi/2 - .4)
    t.cyl((-.133, .172, .151), (0, .03, .151), .014, "yr_chair_black", "col")
    _beam(t, (0, -.099, .091), (0, .101, .217), .262, .005, [1, 0, 0], "yr_laptop")
    for x in (-.05, .05):
        for y in (-.045, .045):
            h = .154 + y*.63
            t.cyl((x, y, h), (x, y-.003, h+.004), .003, "yr_brushed", "vis")
    im = Image.new("RGB", (600, 540), "#222528")
    draw = ImageDraw.Draw(im)
    for i in range(10, 600, 13):
        for j in range(10, 540, 13):
            draw.ellipse((i-3, j-3, i+3, j+3), fill="#07090b", outline="#42464a")
    _mat(spec, "hd_tray", [1]*4, texture=_img_tex(spec, "tray_tex", np.asarray(im)))
    _quad(spec, t, "tray", (-.129, -.10, .094), (.258, 0, 0), (0, .20, .126), "hd_tray")


def _desk_bits(spec, w, z):
    # Walkthrough 24.5s and 64.13s. On the right, a crinkled paper wrapper,
    # a pair of contact-lens wells and a small hinged earbud case.
    p = _item(w, "paper_packet", (-1.516, .625, z), -.53)
    a, t = np.meshgrid(np.linspace(0, 2*pi, 49), np.linspace(0, 1, 29))
    wrinkle = np.sin(12*a+7*t) * np.cos(9*t) + .55*np.cos(16*a-4*t)
    y = (.046 + .004*wrinkle) * np.cos(a) * (1 + .1*np.sin(12*t))
    h = .034 + (.03+.004*wrinkle)*np.sin(a)
    h = .012 + (h-.012) * (1 - .86*t**6 - .84*(1-t)**7)
    x = .131*t - .063 + .008*np.sin(8*a+t)*t**4
    v = np.stack([x, y, np.maximum(h, 0)], -1)
    grid = np.arange(t.size).reshape(t.shape)
    _mesh(spec, p.b, "wrapper", v, _triangles(grid), "yr_khaki")
    p.box(-.064, .064, -.044, .044, 0, .056)
    lens = _item(w, "lens_case", (-1.47, .508, z), pi/2-.09)
    lens.box(-.016, .016, -.005, .005, 0, .008, "yr_white", "col")
    for x, color in ((-.015, "yr_white"), (.015, "yr_sage")):
        lens.cyl((x, 0, 0), (x, 0, .013), .012, "yr_white", "col")
        lens.cyl((x, 0, .013), (x, 0, .018), .014, color, "col")
    case = _item(w, "earbud_case", (-1.29, .664, z+.012), pi/2+.13, loose=True)
    _soft(spec, case, (0, 0, 0), (.031, .023, .011), "yr_plastic", e=.58)
    case.box(-.029, .029, -.021, .021, -.011, .011, mass=.058)
    case.box(-.013, .013, .001, .003, .0109, .0113, "yr_brushed", "vis")
    b = _item(w, "wired_mouse", (-1.72, -.373, z), -.15)
    _soft(spec, b, (0, 0, .019), (.056, .032, .021), "yr_plastic", e=.84)
    b.box(-.05, .05, -.031, .031, 0, .036)
    b.cyl((-.017, -.003, .038), (-.017, .003, .038), .007, "yr_charcoal", "vis")
    _cord(spec, b, "yr_plastic", "usb", [(-.054, 0, .012), (-.092, 0, .002), (-.11, -.027, .002),
                                        (-.1, -.082, .002), (-.063, -.102, .002), (.014, -.108, .002),
                                        (.066, -.10, .002), (.18, -.091, .002), (.268, -.091, .002)], .0016)


def _loft_props(spec, w, z, photos):
    _monitors(spec, w, z)
    _plant(spec, w, z)
    _stands(spec, w, z)
    _desk_bits(spec, w, z)
    # Frame 3844 rectified at both exposed ends. Graphic underneath the
    # computer is estimated, since the laptop obscures that part of the mat.
    path = Path(__file__).resolve().parents[2] / "assets/dorm_hd/loft_mat.webp"
    with Image.open(path) as img:
        _mat(spec, "hd_mousepad_cloth", [1]*4, texture=_img_tex(spec, "hd_mousepad_tex", np.asarray(img)))
    b = _item(w, "loft_mousepad", (-1.40, .02, z))
    b.box(-.152, .152, -.44, .44, 0, .003, "yr_mousepad", "col")
    _quad(spec, b, "mat_print", (.152, -.44, .0033), (0, .88, 0), (-.304, 0, 0), "hd_mousepad_cloth")
    _laptop(spec, w, "loft_laptop", (-1.31, .05, z + .003), pi / 2 + .08,
            "yr_desk_laptop" if "desk_laptop" in photos else "yr_screen_on")
    b = _item(w, "loft_keyboard", (-1.665, .762, z), pi / 2 - .07)
    b.box(-.151, .151, -.061, .061, 0, .019, "yr_laptop", "col")
    b._add("vis", "hd_study_keys", None, True, None, type=MESH, meshname="study_caps", pos=[0, 0, .019])
    b = _item(w, "loft_mousepad_right", (-1.67, 1.1, z), .12)
    b.box(-.093, .093, -.109, .109, 0, .003, "yr_mousepad", "col")
    m = _item(w, "loft_mouse", (-1.68, 1.078, z + .003), pi / 2 + .16)
    _ell(m, (0, 0, .017), (.033, .058, .02), "yr_chair_black", "col")
    m.cyl((-.004, .018, .036), (.004, .018, .036), .006, "yr_gray_cloth", "vis")
    lamp = _item(w, "loft_task_lamp", (-1.16, 1.415, z))
    lamp.box(-.06, .06, -.05, .05, 0, .018, "yr_white", "col")
    lamp.box(-.015, .015, -.011, .011, .018, .38, "yr_white", "col")
    lamp.box(-.27, .015, -.018, .018, .38, .399, "yr_white", "col")
    lamp.box(-.26, -.035, -.015, .015, .378, .38, "yr_lamp_globe", "vis")
    lamp.cyl((.045, 0, .018), (.045, 0, .021), .008, "yr_brushed", "vis")
    _power_strip(spec, w, "loft_strip", (-1.98, -.23, 0), pi / 2)
    ball = _item(w, "loft_ball", (-1.96, .39, .111), loose=True)
    _ell(ball, (0, 0, 0), .11, "yr_ball", "col", mass=.42)
    a = np.linspace(0, 2*pi, 48)
    for i in range(3):
        arc = np.stack([.11*np.cos(a), .11*np.sin(a), 0*a], 1)
        _cord(spec, ball, "yr_shadow", f"seam_{i}", np.roll(arc, i, axis=1), .002)


def _wallpaper(spec):
    """The illustrated hills from EECS Time's study-props.js, on the window laptop."""
    colors = np.array([[53, 85, 116], [235, 178, 148], [247, 198, 148], [99, 133, 160]])
    sky = np.array([np.interp(np.arange(800), [0, 360, 504, 800], c) for c in colors.T]).T
    image = Image.fromarray(np.repeat(sky[:, None].astype(np.uint8), 1280, axis=1))
    draw = ImageDraw.Draw(image)
    draw.ellipse((794, 320, 918, 444), fill="#fff3d7")
    for i, color in enumerate(("#b7796a", "#735568", "#40455b", "#172c46")):
        points = [(x, 486 + i*64 + 52*sin(x*.007 + 3*i) + 18*cos(x*.0185 + i) + 4*sin(x*.085))
                  for x in range(1281)]
        draw.polygon([(0, 800), *points, (1280, 800)], fill=color)
    mat = spec.material("yr_screen_on")
    channels = [""] * int(mujoco.mjtTextureRole.mjNTEXROLE)
    channels[1] = _img_tex(spec, "study_landscape", np.asarray(image))
    mat.textures = channels
    mat.rgba = [1, 1, 1, 1]


def _window_accessories(spec, w, z):
    # The dark water bottle on the window desk has a tapered shoulder and
    # a carry loop. The collision cylinder supports the bottle if tipped.
    flask = _item(w, "study_flask", (.808, 1.458, z + .001), loose=True)
    flask.cyl((0, 0, 0), (0, 0, .204), .035, mass=.4)
    _mat(spec, "hd_flask", [.085, .11, .19, 1], specular=.47)
    _lathe(spec, flask.b, "flask_body", "hd_flask",
           [.001, .031, .034, .035, .035, .034, .031, .027, .026, .026, .001],
           [0, 0, .002, .005, .163, .17, .177, .183, .187, .207, .207])
    flask.cyl((0, 0, .202), (0, 0, .208), .027, "yr_brushed", "vis")
    flask.cyl((0, 0, .208), (0, 0, .232), .028, "yr_black_matte", "col", mass=.04)
    _cord(spec, flask, "yr_black_matte", "handle",
          [(-.02, 0, .229), (-.024, 0, .251), (-.015, 0, .26),
           (.015, 0, .26), (.024, 0, .251), (.02, 0, .229)], .004)
    phone = _item(w, "study_phone", (.433, 1.36, z + .001), .46, loose=True)
    phone.box(-.036, .036, -.075, .075, 0, .009, mass=.19)
    _soft(spec, phone, (0, 0, .0045), (.036, .075, .0045), "yr_charcoal", e=.15)
    _soft(spec, phone, (0, 0, .007), (.035, .074, .002), "yr_laptop", e=.16)
    for x, y in ((.009, .048), (.021, .061)):
        phone.cyl((x, y, .009), (x, y, .011), .008, "yr_brushed", "vis")
        phone.cyl((x, y, .011), (x, y, .012), .007, "yr_screen_off", "vis")
    # Wired earbuds, folded tissue and the blue-lid jar visible at 57.6s.
    ear = _item(w, "window_earbuds", (-.075, 1.299, z))
    a = np.linspace(0, 6*pi, 64)
    loop = np.stack([.045*np.cos(a)+.006*np.sin(2.33*a), .027*np.sin(a), .002+.0002*a], axis=1)
    _cord(spec, ear, "yr_plastic", "wire", [(-.043, .068, .003), *loop, (.014, .074, .002)], .0012)
    for x, y in ((-.043, .066), (.014, .072)):
        ear.cyl((x, y, .004), (x, y+.023, .004), .0025, "yr_plastic", "vis")
        _ell(ear, (x, y+.023, .007), (.008, .009, .006), "yr_plastic")
    ear.box(-.056, .056, -.035, .102, 0, .007)
    tissue = _item(w, "window_tissue", (.806, 1.316, z), -.21)
    u, v = np.meshgrid(np.linspace(-1, 1, 37), np.linspace(-1, 1, 35))
    fold = .002*np.sin(5*u + 2*v) + .003*np.cos(7*v - 2*u**2)
    ridge = .022*np.exp(-53 * (u+.25*v-.4*v**2+.18)**2)
    h = .001 + (1-u**4)*(1-v**6)*(.013-.006*np.sin(5*u-1.5*v)+ridge+fold)
    face = np.stack([.067*u+.009*v**2, .053*v+fold, h+.5*abs(fold)], -1)
    _mesh(spec, tissue.b, "tissue", face, _triangles(np.arange(u.size).reshape(u.shape)), "yr_white_cloth")
    tissue.box(-.062, .062, -.042, .042, 0, .016)
    jar = _item(w, "window_jar", (.652, 1.368, z+.001), -.14, loose=True)
    jar.cyl((0, 0, 0), (0, 0, .089), .046, mass=.24)
    _lathe(spec, jar.b, "jar_body", "yr_plastic", [.001, .04, .046, .047, .047, .046, .04, .001],
           [0, 0, .005, .01, .054, .058, .065, .065])
    _lathe(spec, jar.b, "jar_lid", "yr_royal", [.0001, .047, .047, .045, .036, .0001],
           [.064, .064, .081, .085, .088, .09])
    im = Image.new("RGB", (384, 164), "#1d3054")
    pen = ImageDraw.Draw(im)
    pen.ellipse((78, 13, 306, 95), outline="#78acdc", width=3)
    pen.text((192, 53), "Vaseline", font_size=44, anchor="mm", fill="#f3f6fd")
    pen.text((192, 110), "HEALING JELLY", font_size=17, anchor="mm", fill="#d9f0ff")
    pen.text((192, 137), "ORIGINAL", font_size=13, anchor="mm", fill="#8fcae4")
    _mat(spec, "hd_jar_label", [1]*4, texture=_img_tex(spec, "jar_tex", np.asarray(im)))
    a, h = np.meshgrid(np.linspace(-1.01, 1.01, 35), [.012, .052])
    face = np.stack([.0473*np.sin(a), -.0473*np.cos(a), h], -1)
    uv = np.stack([a/2.02+.5, (.052-h)/.04], -1)
    _mesh(spec, jar.b, "jar_print", face, _triangles(np.arange(h.size).reshape(h.shape)), "hd_jar_label", uv)
    wallet = _item(w, "window_wallet", (.39, 1.626, z+.003), -.21)
    _soft(spec, wallet, (0, 0, .007), (.052, .036, .007), "yr_shadow", e=.24)
    wallet.box(-.052, .052, -.036, .036, 0, .014)
    for j, mat in enumerate(("yr_royal", "yr_teal", "yr_laptop")):
        wallet.box(-.044, .044, -.027, .032 - .009*j, .014 + .001*j, .015 + .001*j, mat, "vis")
    keys = _item(w, "window_keys", (.521, 1.61, z+.003), -.22)
    a = np.linspace(0, 2*pi, 21)
    _cord(spec, keys, "yr_chrome", "ring", np.stack([.012*np.sin(a), .012*np.cos(a), 0*a+.004], 1), .001)
    keys.box(-.014, .014, -.039, .043, 0, .007)
    for s, metal in ((-1, "yr_brass"), (1, "yr_brushed")):
        keys.cyl((0, s*.016, 0), (0, s*.016, .003), .008, metal, "vis")
        keys.box(-.003, .003, .019*s, .041*s, 0, .002, metal, "vis")
        for y in (.03, .035, .039):
            keys.box(.003, .006, y*s, (y+.002)*s, 0, .002, metal, "vis")


def _window_props(spec, w, z):
    _wallpaper(spec)
    _laptop(spec, w, "window_laptop", (.142, 1.342, z), .13, "yr_screen_on")
    _window_accessories(spec, w, z)
    monitor = _item(w, "window_monitor", (.135, 1.815, z))
    monitor.box(-.26, .26, -.013, .013, .106, .406, "yr_white", "col")
    monitor.box(-.255, .255, -.015, -.013, .117, .4, "yr_screen_off", "vis")
    monitor.cyl((0, .026, 0), (0, .026, .255), .012, "yr_brushed", "col")
    monitor.box(-.072, .072, -.014, .04, 0, .007, "yr_brushed", "col")
    _power_strip(spec, w, "window_strip", (.055, 1.71, 0), 0)
    mat = _item(w, "window_mousepad", (.385, 1.64, z))
    mat.box(-.191, .191, -.089, .089, 0, .003, "yr_mousepad", "col")
    fan = build_woozoo(spec, w, "window_desk_fan", (.711, 1.695, z), pi - .42)
    _cord(spec, fan, "yr_white", "plug", [(0, -.09, .014), (0, -.11, .003), (.056, -.128, .003),
                                          (.091, -.132, .003), (.129, -.127, .003), (.195, -.115, .003),
                                          (.234, -.12, .003)], .0022)
    cup = _item(w, "pencil_cup", (-.094, 1.506, z + .001), loose=True)
    cup.cyl((0, 0, 0), (0, 0, .10), .04, "yr_red", "col", mass=.21)
    cup.cyl((0, 0, .10), (0, 0, .101), .036, "yr_shadow", "vis")
    for i, color in enumerate(("navy", "rust", "gold", "royal", "charcoal", "brushed")):
        a = i * 2.39
        tip = np.array([.037 * cos(a), .037 * sin(a), .158 + .014 * sin(4 * i)])
        cup.cyl(tip * .55, tip, .004, "yr_" + color, "vis")
        cup.cyl(tip, tip * 1.04, .004, "yr_white", "vis")
    # Three slightly skewed, individually pickable textbooks, spine facing the chair.
    for i, (h, yaw, mat) in enumerate(((.041, -.07, "yr_navy"), (.026, .07, "yr_mustard"), (.016, -.13, "yr_teal"))):
        b = _item(w, f"study_book_{i}", (.028 + i * .007, 1.692, z + .001), yaw, loose=True)
        x, y = .124 - i * .008, .092 - i * .006
        b.box(-x, x, -y, y, 0, h, mass=2 * x * 2 * y * h * 680)
        b.box(.003 - x, x - .003, .003 - y, y - .003, .002, h - .002, "yr_cream", "vis")
        for t in (0, h - .002):
            b.box(-x, x, -y, y, t, t + .002, mat, "vis")
        b.box(-x, x, -y, .003 - y, .002, h - .002, mat, "vis")
        for u in (-x + .02, x - .025):
            b.box(u, u + .004, -y - .0005, -y, 0, h, "yr_gold", "vis")
        z += h + .001


def build_study(spec, w, photos):
    """Install desks and independent desk accessories into the HD room."""
    _keycaps(spec)
    d = LOFT_DESK
    _desk(w, "loft_desk", (d["x1"], (d["y0"] + d["y1"]) / 2, 0), pi / 2,
          d["y1"] - d["y0"], d["x1"] - d["x0"], d["z1"], .236)
    _loft_props(spec, w, d["z1"], photos)
    d = WINDOW_DESK
    _desk(w, "window_desk", ((d["x0"] + d["x1"]) / 2, d["y0"], 0), 0,
          d["x1"] - d["x0"], d["y1"] - d["y0"], d["z1"], .317)
    _window_props(spec, w, d["z1"])
