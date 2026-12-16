"""Appliances by the window. Reference: IMG_2639.mov 26.4–27.8 and 34–36.8 s.

Floor positions are fitted to scan slices. The fan grille, control icons and
covered sides are estimates. Local molded profiles and swept cords use mm.
"""
from math import pi

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .hd_storage import _linens, _mesh
from .hd_toiletries import _Item
from .yash_room import MESH, _img_tex, _mat, _quad, _soft
from .yash_room_common import ROLE


def _slats(part, name, centers, size, mat):
    """Batch the parallel molded louvers of each grille into one indexed part."""
    p = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    unit = np.vstack([np.c_[p, -np.ones(4)], np.c_[p, np.ones(4)]])
    vertices = np.asarray(centers)[:, None] + unit * np.asarray(size)/2
    faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]] +
                     [[i, (i+1)%4, 4+i] for i in range(4)] +
                     [[(i+1)%4, 4+(i+1)%4, 4+i] for i in range(4)])
    faces = faces + np.arange(len(vertices))[:, None, None]*8
    part.spec.add_mesh(name=name, uservert=vertices.ravel()/1000, userface=faces.ravel(),
                       inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    part.local.b.add_geom(name=name, meshname=name, type=MESH, material=mat, density=0, **ROLE["vis"])


def _buttons(spec):
    im = Image.new("RGB", (192, 640), "#222831")
    d = ImageDraw.Draw(im)
    for y, label in zip(range(64, 640, 128), ("TIMER", "MODE", "SWING", "SPEED", "POWER")):
        d.rounded_rectangle((6, y-61, 185, y+61), 14, outline="#50555c", width=2)
        d.text((96, y+31), label, font_size=16, fill="#c7d1db", anchor="mm")
        color = {"POWER": "#ff7051", "SPEED": "#85c9fe", "TIMER": "#a0dda7"}.get(label, "#c8cdd2")
        d.arc((73, y-39, 119, y+7), -57 if label == "POWER" else -90, 237 if label == "POWER" else 270,
              color, 4)
        if label == "POWER":
            d.line((96, y-44, 96, y-17), color, width=5)
        elif label == "TIMER":
            d.line(((96, y-32), (96, y-16), (107, y-11)), color, width=3)
        else:
            for offset in (-8, 0, 8):
                d.line((84, y-16+offset, 106, y-16+offset), color, width=3)
    _mat(spec, "hd_device_control", [1]*4, texture=_img_tex(spec, "hd_device_controls", np.asarray(im)),
         specular=.55, shininess=.75)
    _mat(spec, "hd_device_led", [1, .16, .08, 1], emission=.75)
    _mat(spec, "hd_device_grid", [.165, .173, .188, 1], specular=.36, shininess=.52)
    _mat(spec, "hd_device_graphite", [.22, .23, .24, 1], specular=.45, shininess=.56)


def _tower(spec, w):
    x, y = -.899, 1.678
    base = _Item(spec, w, "tower_fan", x, y, 0)
    base.shell([(0, 1, 1), (0, 103, 103), (4, 111, 111), (9, 112, 112),
                (12, 110, 110), (21, 81, 81), (27, 54, 54), (27, 1, 1)], "yr_fan")
    base.cap(26, 8, 50, "yr_heater_slot")
    base.cap(33, 18, 43, "yr_fan")
    base.local.cyl((0, 0, 0), (0, 0, .027), .112, name="tower_foot")
    base.local.cyl((0, 0, .027), (0, 0, .05), .044, name="tower_mount")
    base.trim([(0, 75, 11), (52, 115, 3), (172, 142, 3), (249, 125, 3), (357, 150, 3),
               (563, 127, 3), (735, 130, 3), (870, 32, 15)], (2.3, 2.3), "yr_white_cloth")

    head = _Item(spec, base.body, "tower_column", x, y, 0, .29)
    head.local.b.add_joint(name="tower_swivel", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1],
                           range=[-.75, .75], damping=.32, frictionloss=.1)
    head.local.cyl((0, 0, .051), (0, 0, .973), .077, mass=3.37, name="tower_casing")
    # Twin curved cheeks leave a real opening in front of the cross-flow rotor.
    # The narrower rear slits follow the air inlet on the back.
    for side in (-1, 1):
        a, z = np.meshgrid(np.linspace(.44, pi-.61, 43)[::side], [.061, .063, .96, .964])
        sx, sy = np.sin(a), np.cos(a)
        d = (abs(sx)**2.8 + abs(sy)**2.8)**(1/2.8)
        p = np.stack((side*.066*sx/d, -.076*sy/d, z), -1)
        # Turn the plastic back on itself to give the openings a solid rim.
        inside = p[:, ::-1] * [.933, .922, 1]
        _mesh(spec, head.body, f"cover_{side}", np.concatenate((p, inside, p[:, :1]), axis=1), "yr_fan")
    head.shell([(51, 1, 1), (51, 59, 70), (53, 64, 74), (58, 66, 76), (61, 66, 76),
                (61, 1, 1)], "yr_fan", power=2.8)
    head.shell([(964, 1, 1), (964, 66, 76), (969, 66, 76), (972, 63, 73),
                (973, 57, 67), (973, 1, 1)], "yr_fan", power=2.8)
    # The cage, transverse braces, rotor fins and shroud have separate depths.
    head.cap(112, 767, 48, "yr_black")
    _slats(head, "tower_rotor_vanes", [(x, -50, 496) for x in range(-25, 26, 5)], (2, 8, 758), "yr_alu")
    _slats(head, "tower_outlet", [(x, -70, 496) for x in range(-27, 28, 3)], (1.35, 5, 757), "hd_device_grid")
    _slats(head, "tower_braces", [(0, -72, z) for z in range(118, 875, 63)], (59, 5, 2.2), "hd_device_graphite")
    _slats(head, "tower_inlet", [(0, 65, z) for z in range(125, 879, 6)], (81, 7, 3), "yr_heater_slot")
    h = head.local
    h.box(-.039, .039, .047, .064, .059, .966, "yr_shadow", "vis")
    h.box(-.029, .029, -.074, -.053, .058, .119, "yr_black_matte", "vis")
    h.box(-.029, .029, -.074, -.035, .874, .964, "yr_screen_off", "vis")
    # The black surround wraps continuously over the rounded front shoulder.
    bezel = np.array([(-.074, .874), (-.077, .875), (-.077, .965), (-.076, .970),
                      (-.073, .973), (-.068, .974), (.067, .974), (.072, .972), (.074, .969)])
    side = [-.0295, -.029, .029, .0295]
    cross = np.array([1, 0, 0, 1])[None, :]
    bx = np.broadcast_to(side, (len(bezel), 4))
    by, bz = bezel.T[:, :, None]
    _mesh(spec, head.body, "bezel", np.stack((bx, by+.003*cross, bz-.002*cross), -1), "yr_screen_off")
    h.box(-.028, .028, -.0775, -.077, .901, .903, "hd_device_graphite", "vis")
    h.box(-.010, .010, -.0777, -.077, .916, .919, "hd_device_led", "vis")
    _quad(spec, h, "tower_controls", (-.027, -.066, .9746), (.054, 0, 0), (0, .132, 0), "hd_device_control")


def _lamp(spec, w):
    # The reflection at 35.62 s resolves the overexposed shade as a flat disc.
    lamp = _Item(spec, w, "floor_lamp", -.588, 1.675, 0)
    lamp.shell([(0, .1, .1), (0, 118, 118), (3, 125, 125), (14, 125, 125),
                (17, 122, 122), (18, 21, 21), (19, 18, 18), (29, 17, 17), (29, 1, 1)], "yr_fan")
    lamp.cap(18, 894, 11, "yr_fan")
    lamp.cap(904, 16, 12, "yr_brushed")
    lamp.cap(919, 643, 8, "yr_fan")
    lamp.cap(1548, 21, 10, "yr_chrome")
    lamp.shell([(1564, 18, 18), (1566, 120, 120), (1568, 131, 131), (1571, 133, 133),
                (1582, 133, 133), (1585, 130, 130), (1586, 18, 18), (1586, .1, .1)], "yr_fan")
    lamp.cap(1572, 8, 133.4, "yr_lamp_globe")
    lamp.cap(1585, 2.5, 127, "yr_lamp_globe")
    lamp.local.cyl((0, 0, 0), (0, 0, .018), .125, name="lamp_foot")
    lamp.local.cyl((0, 0, .018), (0, 0, 1.565), .011, name="lamp_pole")
    lamp.local.cyl((0, 0, 1.565), (0, 0, 1.587), .133, name="lamp_shade")
    lamp.trim([(8, 120, 7), (28, 139, 4), (114, 119, 3), (215, 118, 3),
               (414, 102, 3), (652, 35, 21)], (2.4, 2.4), "yr_plastic")


def _heater(spec, w):
    # The short black unit sits further into the aisle than the white tower.
    unit = _Item(spec, w, "space_heater", -.232, .866, 0, -.42)
    unit.shell([(0, 1, 1), (0, 99, 103), (5, 104, 111), (12, 100, 106), (17, 51, 51),
                (25, 46, 46), (25, 1, 1)], "yr_black_matte")
    unit.shell([(25, 1, 1), (25, 64, 66), (34, 71, 74), (443, 71, 74), (452, 67, 68),
                (452, 1, 1)], "hd_device_grid", power=2.55)
    h = unit.local
    h.cyl((0, 0, 0), (0, 0, .024), .106, name="heater_foot")
    h.cyl((0, 0, .024), (0, 0, .452), .074, name="heater_shell")
    h.box(-.037, .037, -.075, -.056, .076, .34, "yr_black", "vis")
    _slats(unit, "heater_mesh", [(0, -76, z) for z in range(76, 339, 4)], (74, 3, 1.7), "hd_device_graphite")
    _slats(unit, "heater_ribs", [(x, -76, 206) for x in range(-36, 37, 6)], (1.2, 4, 266), "hd_device_grid")
    _soft(spec, h, (0, -.073, .394), (.035, .003, .043), "yr_screen_off", e=.29)
    _soft(spec, h, (0, .022, .45), (.055, .03, .004), "yr_screen_off", e=.31)
    # Small curved appliance sticker at the bottom of the grille.
    angle, t = np.meshgrid(np.linspace(-.36, .36, 14), [0, 1])
    r = .0746/(np.abs(np.sin(angle))**2.55+np.cos(angle)**2.55)**(1/2.55)
    _mesh(spec, unit.body, "sticker", np.stack((.96*r*np.sin(angle), -r*np.cos(angle), .039+.023*t), -1),
          "yr_white")
    for x in (-.028, 0, .028):
        h.cyl((x, .021, .454), (x, .021, .4545), .003, "yr_alu", "vis")
    unit.trim([(0, 102, 8), (-131, 238, 3), (-132, 431, 3), (-155, 589, 3),
               (-45, 721, 3), (-55, 885, 16)], (2.6, 2.6), "yr_black")


def _organizer(spec, w):
    # The thin three-tier trolley tucked into the gap at the left of the desk.
    _mat(spec, "hd_organizer", [.43, .416, .391, 1], specular=.38, shininess=.54)
    _mat(spec, "hd_scrub", [.95, .57, .73, 1], specular=.07)
    x, y = -.279, 1.398
    cart = _Item(spec, w, "window_organizer", x, y, 0)
    for z in (80, 350, 620):
        cart.shell([(z, 1, 1), (z, 96, 196), (z+4, 103, 202), (z+54, 107, 207), (z+58, 108, 208),
                    (z+60, 106, 206), (z+59, 104, 204), (z+6, 100, 199), (z+5, 95, 195), (z+5, 1, 1)],
                   "hd_organizer", power=9)
        z0 = z / 1000
        cart.local.box(-.105, .105, -.205, .205, z0, z0+.005)
        for sign in (-1, 1):
            cart.local.box(sign*.102, sign*.107, -.204, .204, z0+.005, z0+.06)
            cart.local.box(-.102, .102, sign*.202, sign*.207, z0+.005, z0+.06)
    for side in (-1, 1):
        end = side * 210
        cart.trim([(-68, side*186, 61), (-68, end, 61), (-68, end, 95), (-68, end, 663),
                   (-65, end, 728), (0, end, 743), (65, end, 728), (68, end, 663),
                   (68, end, 95), (68, end, 61), (68, side*186, 61)], (6, 6), "hd_organizer")
        for u in (-.068, .068):
            v = side * .186
            cart.local.cyl((u-.01, v, .021), (u+.01, v, .021), .021, "yr_chair_black", "col")
            cart.local.cyl((u, v, .038), (u, v, .08), .009, "yr_chrome", "col")
            cart.local.cyl((u, end/1000, .08), (u, end/1000, .705), .006)

    for i, (z, fabric) in enumerate(((.085, "yr_cream"), (.154, "yr_black_cloth"),
                                     (.355, "yr_white_cloth"), (.424, "yr_cream"))):
        _linens(spec, cart.body, f"window_linen_{i}", x, y, z, (.179, .362, .069), fabric, .03*(-1)**i)
    # The middle shelf has a blue-sealed translucent bag around the towels.
    wrap = _Item(spec, cart.body, "linen_wrap", x, y, .355)
    wrap.shell([(0, 92, 184), (37, 94, 189), (119, 93, 186), (140, 83, 178), (149, 74, 20),
                (152, 71, 1)], "yr_clear_bin", power=6, fabric=True)
    wrap.shell([(119, 94, 187), (135, 87, 181)], "yr_royal", power=6, fabric=True)

    # Upright travel bags with edge piping, zipper pulls and webbing handles.
    for i, offset in enumerate((-.048, .048)):
        case = _Item(spec, cart.body, f"window_washbag_{i}", x+offset, y+.073, .625, .04*(-1)**i)
        h = 194 - i*25
        case.shell([(0, 1, 1), (1, 33, 88), (12, 44, 109), (76, 46, 115),
                    (h-30, 43, 110), (h-8, 36, 99), (h, 14, 90), (h, 1, 1)],
                   "yr_black_cloth", power=6, fabric=True)
        case.trim([(0, -114, 37), (0, -115, h-37), (0, -108, h), (0, 105, h),
                   (0, 114, h-36), (0, 114, 30)], (4, 4), "yr_charcoal")
        case.trim([(0, -66, h-4), (3, -53, h+32), (-4, 52, h+38), (0, 65, h-4)],
                  (2, 12), "yr_chair_black")
        case.trim([(0, -106, h-16), (0, -120, h-24), (4, -118, h-53)],
                  (3, 1.5), "yr_chrome")
        case.contact(.043, .107, h/1000)

    # White aerosol with a circular navy label, pump bottle, scrub and jar.
    spray = _Item(spec, cart.body, "window_spray", x-.058, y-.098, .625, -.1)
    spray.shell([(0, 1, 1), (0, 26, 26), (4, 27, 27), (148, 27, 27),
                 (152, 25, 25), (156, 19, 19), (156, 1, 1)], "yr_fan")
    spray.cap(154, 27, 24, "yr_white")
    art = Image.new("RGB", (256, 384), "#f2f2ef")
    d = ImageDraw.Draw(art)
    d.ellipse((15, 21, 241, 247), "#1a2347")
    d.text((128, 132), "NIVEA", font_size=62, fill="white", anchor="mm")
    d.text((128, 286), "FRESH", font_size=33, fill="#135781", anchor="mm")
    _mat(spec, "hd_spray", [1]*4, texture=_img_tex(spec, "hd_spray_print", np.asarray(art)))
    angle, t = np.meshgrid(np.linspace(-1, 1, 28), (0, 1))
    _mesh(spec, spray.body, "label", np.stack((.0273*np.sin(angle), -.0273*np.cos(angle), .067+.081*t), -1),
          "hd_spray", np.stack((.5+.5*angle, 1-t), -1))
    spray.local.cyl((0, 0, 0), (0, 0, .181), .027)
    pump = _Item(spec, cart.body, "window_pump", x+.012, y-.088, .625, -.76)
    pump.shell([(0, 1, 1), (2, 26, 26), (9, 28, 28), (117, 28, 28), (129, 24, 24),
                (132, 18, 18), (133, 1, 1)], "yr_clear_bin")
    pump.cap(130, 17, 17, "yr_mustard", flutes=True)
    pump.trim([(0, 0, 143), (0, 0, 165), (14, 0, 168), (30, 0, 164)],
              (6, 6), "yr_fan")
    pump.local.cyl((0, 0, 0), (0, 0, .165), .028)
    jar = _Item(spec, cart.body, "organizer_jar", x+.062, y-.154, .625)
    jar.cap(0, 78, 29, "yr_white")
    jar.cap(76, 24, 30, "yr_chair_black", flutes=True)
    jar.local.cyl((0, 0, 0), (0, 0, .1), .029)
    scrub = _Item(spec, cart.body, "window_scrub", x-.024, y-.161, .625)
    _soft(spec, scrub.local, (0, 0, .041), (.05, .029, .04), "hd_scrub", e=.75, yaw=.12)
    scrub.contact(.048, .026, .08)


def build_window_devices(spec, w):
    _buttons(spec)
    _tower(spec, w)
    _lamp(spec, w)
    _heater(spec, w)
    _organizer(spec, w)
