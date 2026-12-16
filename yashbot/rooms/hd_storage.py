"""Upper closet shelves reconstructed from IMG_2639.mov at 15.07, 15.82 and 40.78 s.

The atlas contains rectified package crops from these frames and newly set
lettering for the mug. Product depths, backs and covered surfaces are inferred.
All shelf items are separate fixed bodies with simple contacts, in metres.
"""
from math import cos, sin, pi
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from .yash_room import MESH, SHELF_Z, _img_tex, _mat, _soft
from .yash_room_common import Body, ROLE


def _item(parent, name, x, y, z, size, yaw=0):
    b = Body(parent, name, (x, y, z), quat=[cos(yaw/2), 0, 0, sin(yaw/2)])
    width, depth, height = size
    if width == depth:
        b.cyl((x, y, z), (x, y, z+height), width/2, name=name+"_contact")
    else:
        b.box(x-width/2, x+width/2, y-depth/2, y+depth/2, z, z+height, name=name+"_contact")
    return b


def _mesh(spec, b, tag, xyz, mat, uv=(), sectors=1):
    name = b.b.name + "_" + tag
    ids = np.arange(np.prod(xyz.shape[:2])).reshape(len(xyz), sectors, -1)
    a, c = ids[:-1, :, :-1], ids[1:, :, 1:]
    faces = np.stack((a, a+1, c, a, c, c-1), -1)
    spec.add_mesh(name=name, uservert=xyz.ravel(), userface=faces.ravel(), usertexcoord=np.asarray(uv).ravel(),
                  inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    b.b.add_geom(name=name, type=MESH, meshname=name, material=mat, density=0, **ROLE["vis"])


# Profiles run from the underside, up the outside, then across the rim.
# Radius is relative to half the object's width and depth. Exponent 2 gives
# a circle; higher exponents round the corners of cartons and molded trays.
EDGE = ((.005, 0), (.95, 0), (1, .015), (1, .985), (.95, 1), (.005, 1))


def _shape(spec, b, tag, size, mat, profile=EDGE, power=2, z0=0, rumple=0):
    w, d, h = size
    radius, z = np.asarray(profile).T[:, :, None]
    if rumple:
        t = np.linspace(0, 1, 21)[:, None]
        radius, z = np.interp(t, z[:, 0], radius[:, 0]), t
    # Duplicate the join between faces to give each side its own label UVs.
    count = 2 if power == 2 else 4
    angle = np.linspace(-pi/count, pi/count, (96 if rumple else 48)//count + 1)
    a = angle + 2*pi/count * np.arange(count)[:, None]
    x, y = -np.sin(a), np.cos(a)
    length = (abs(x)**power + abs(y)**power)**(1/power)
    x, y = (x/length).ravel(), (y/length).ravel()
    if rumple:
        turn = a.ravel()
        phase = b.o[0]*17
        radius = radius * (1 + rumple*(np.sin(8*turn + 2*z + phase) + .51*np.cos(13*turn - 9*z)))
        z = z + rumple * np.sin(4*turn + 10*z + phase) * np.sin(pi*z)
    points = np.stack(np.broadcast_arrays(w/2*radius*x, d/2*radius*y, z0+h*z), -1)
    uv = ()
    if isinstance(mat, tuple):
        # Atlas cells by face, in order front/left/back/right. Leave a gutter
        # inside each label so filtering never borrows the neighboring print.
        cell = np.repeat(mat, len(angle))
        u = np.tile(.5 - .5*x[:len(angle)], count)
        uv = np.stack(np.broadcast_arrays((cell%4 + .025 + .95*u)/4,
                                           (cell//4 + .025 + .95*(1-z))/4), -1)
        mat = "hd_pantry"
    _mesh(spec, b, tag, points, mat, uv, count)


def _cable(spec, b, tag, path, radius, mat):
    # Smooth round cross section along a bent handle or charging cable.
    p = np.asarray(path)
    tangent = np.gradient(p, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    n = np.cross(tangent, (0, 1, 0))
    n /= np.linalg.norm(n, axis=1)[:, None]
    a = np.linspace(0, 2*pi, 11)[:, None]
    offsets = n[:, None]*np.cos(a) + np.cross(tangent, n)[:, None]*np.sin(a)
    _mesh(spec, b, tag, p[:, None] + radius*offsets, mat)


def _linens(spec, parent, name, x, y, z, size, fabric, yaw):
    b = _item(parent, name, x, y, z, size, yaw)
    # A tucked fold, with a crease at the join of the two layers.
    fold = ((.5, 0), (.96, .12), (1, .28), (.95, .45), (.87, .5), (.99, .63), (.98, .8), (.91, .92), (.03, 1))
    _shape(spec, b, "fabric", size, fabric, fold, 6, rumple=.047)


def _paper(spec, parent, name, x, z, w, h):
    b = _item(parent, name, x, -1.639, z, (w, w, h))
    _shape(spec, b, "roll", (w, w, h), "yr_white_cloth",
           ((.3, 0), (.97, 0), (1, .01), (1, .99), (.98, 1), (.3, 1), (.3, 0)))
    _shape(spec, b, "cardboard", (w*.299, w*.299, h), "yr_khaki", ((1, 1), (.92, 1), (.92, 0)))
    t, v = np.meshgrid(np.linspace(-.99, .31, 17), np.linspace(0, 1, 13))
    r = w/2 + .001 + .007*(.31-t)**2*(1-v)
    _mesh(spec, b, "loose_end", np.stack((-r*np.sin(t), r*np.cos(t), h*v), -1), "yr_white_cloth")


def _left(spec, root, z, top):
    # Looking at this shelf from the room, image right is world -x.
    b = _item(root, "cereal_carton", -1.551, -1.765, z, (.177, .073, .253), .37)
    _shape(spec, b, "print", (.177, .073, .253), (0, 1, 0, 1), power=25)
    b.box(-1.64, -1.62, -1.797, -1.735, z+.25, z+.262, "yr_navy", "vis")
    b = _item(root, "engineering_mug", -1.335, -1.646, z, (.088, .088, .103), -.13)
    _shape(spec, b, "cup", (.088, .088, .103), (14, 14),
           ((.01, 0), (.87, 0), (.98, .04), (1, .988), (.96, 1), (.92, .986), (.91, .08), (.01, .08)))
    t = np.linspace(0, pi, 25)
    _cable(spec, b, "handle", np.c_[-.041-.031*np.sin(t), 0*t, .052+.032*np.cos(t)], .006, "yr_navy")
    b = _item(root, "charger", -1.495, -1.615, z, (.045, .053, .031))
    _soft(spec, b, b.o + [0, 0, .0155], (.0225, .0265, .0155), "yr_plastic", e=.22)
    t = np.linspace(0, 1, 68)
    _cable(spec, b, "cord", np.c_[.018+.121*t, .027*np.sin(t*6), .004+.056*np.sin(3.1*t)**2],
           .0021, "yr_trim")
    for i in range(2):
        size = (.076, .184, .161 - .022*i)
        b = _item(root, f"controller_carton_{i}", -1.217+.085*i, -1.705-.028*i, z, size, .02-.04*i)
        _shape(spec, b, "print", size, (13, 13, 13, 13), power=32)
    for name, x, y, w, height, label, neck in (
        ("peanut_butter", -1.048, -1.732, .084, .117, 5, .96),
        ("protein_shake", -.971, -1.634, .073, .189, 4, .62),
    ):
        b = _item(root, name, x, y, z, (w, w, height + .021))
        _shape(spec, b, "sleeve", (w, w, height), (label, label),
               ((.01, 0), (.93, 0), (1, .05), (.94, .54), (1, .64), (1, .91), (.91, .95), (neck, 1)))
        _shape(spec, b, "lid", (w*neck, w*neck, .021), "yr_trim", z0=height)
    for i in range(2):
        b = _item(root, f"macaroni_{i}", -.866, -1.656, z+.081*i, (.106, .106, .081), -.11+.2*i)
        _shape(spec, b, "print", (.102, .102, .079), (3-i, 2+i), ((.01, 0), (.84, 0), (1, 1)))
        _shape(spec, b, "foil", (.107, .107, .003), "yr_brushed", z0=.078)
    _paper(spec, root, "pantry_roll", -.748, z, .092, .104)

    b = _item(root, "fan_carton", -1.307, -1.818, top, (.302, .221, .202), -.06)
    _shape(spec, b, "print", (.302, .221, .202), (11, 13, 11, 13), power=28)
    b = _item(root, "paper_grocery_bag", -.943, -1.798, top, (.325, .237, .192), .075)
    _shape(spec, b, "kraft", (.306, .234, .192), (12, 12, 12, 12),
           ((.7, 0), (1, .12), (.84, .39), (.98, .78), (.81, 1)), 7, rumple=.079)
    _linens(spec, root, "pantry_tote", -1.91, -1.814, z, (.329, .317, .17), "yr_white_cloth", -.07)
    _linens(spec, root, "pantry_scarf", -1.91, -1.84, z+.17, (.22, .212, .088), "yr_rust", .25)


def _bin(spec, root, x, top, index):
    b = _item(root, f"cubby_bin_{index}", x, -1.813, top, (.265, .384, .191))
    _shape(spec, b, "tub", (.26, .374, .179), "yr_clear_bin",
           ((.01, 0), (.88, 0), (.92, .043), (.978, .87), (1, .89), (1, 1)), 14)
    _shape(spec, b, "lid", (.268, .383, .018), "yr_clear_bin", power=16, z0=.173)
    _soft(spec, b, (x, -1.619, top+.177), (.069, .008, .012), "yr_charcoal", e=.15)
    if index == 0:
        for i in range(3):
            _linens(spec, b, f"cubby_towel_{i}", x, -1.804, top+.008+.054*i, (.202, .29, .054),
                    ("yr_white_cloth", "yr_cream", "yr_white_cloth")[i], .028*sin(i*3.8))
    else:
        for i in range(2):
            size = (.168, .154, .067)
            p = _item(b, f"pantry_tea_{i}", x+.014, -1.746, top+.01+.067*i, size, -.024+i*.045)
            _shape(spec, p, "print", size, (10+5*i, 9, 10, 9), power=21)


def _right(spec, root, z, top):
    _bin(spec, root, 1.376, top, 0)
    _bin(spec, root, .957, top, 1)
    _linens(spec, root, "cubby_hat", 1.165, -1.784, top, (.121, .188, .104), "yr_black_cloth", .044)
    b = _item(root, "disinfecting_wipes", 1.577, -1.666, top, (.096, .096, .172))
    _shape(spec, b, "label", (.096, .096, .149), (6, 6))
    _shape(spec, b, "lid", (.097, .097, .023), "yr_plastic", z0=.149)
    for i, (x, y, h, mat) in enumerate(((1.822, -1.663, .23, "yr_charcoal"),
                                       (1.62, -1.805, .202, "yr_black_matte"),
                                       (1.293, -1.685, .235, "yr_olive"))):
        b = _item(root, f"pantry_flask_{i}", x, y, z, (.078, .078, h+.027))
        _shape(spec, b, "bottle", (.078, .078, h), mat,
               ((.01, 0), (.92, 0), (1, .02), (1, .84), (.95, .89), (.72, .93), (.69, 1)))
        _shape(spec, b, "ring", (.059, .059, .005), "yr_brushed", z0=h-.004)
        _shape(spec, b, "lid", (.058, .058, .027), "yr_black", z0=h)
    for i in range(2):
        b = _item(root, f"noodle_cup_{i}", 1.181+.005*i, -1.646, z+.108*i, (.102, .091, .108), .105-.047*i)
        _shape(spec, b, "print", (.102, .091, .108), (8-i, 9, 8-i, 9),
               ((.01, 0), (.91, 0), (.924, .03), (.968, .79), (1, .974), (.995, 1), (.035, 1)), 18)
    _paper(spec, root, "paper_towels", 1.035, z, .115, .266)
    for i, mat in enumerate(("yr_royal", "yr_navy")):
        b = _item(root, f"cubby_bowl_{i}", 1.47, -1.693, z+.047*i, (.195, .195, .056))
        _shape(spec, b, "ceramic", (.195, .195, .056), mat,
               ((.01, 0), (.63, 0), (.66, .08), (.78, .18), (.98, .92), (1, .98),
                (.98, 1), (.95, .94), (.75, .21), (.64, .11), (.01, .11)))
    jar = _item(root, "glass_jar", 1.632, -1.712, z, (.078, .078, .159))
    _shape(spec, jar, "glass", (.078, .078, .147), "yr_clear_bin",
           ((.01, 0), (.94, 0), (1, .05), (.99, .69), (.93, .79), (.67, .90), (.67, 1)))
    _shape(spec, jar, "lid", (.060, .060, .014), "yr_plastic", z0=.145)
    scrub = _item(root, "bath_brush", 1.63, -1.609, z, (.11, .086, .078))
    _shape(spec, scrub, "mesh", (.102, .081, .078), "yr_cream",
           ((.19, 0), (.87, .17), (.93, .48), (.81, .78), (.03, 1)), 2, rumple=.121)
    t = np.linspace(0, 1, 27)
    _cable(spec, scrub, "grip", np.c_[-.32*t, t*.036, .007 + .023*(1-2*t)**2], .004, "yr_khaki")
    _linens(spec, root, "cubby_bag", 1.99, -1.75, z, (.177, .272, .21), "yr_white_cloth", -.05)
    b = _item(root, "picnic_set", .9, -1.75, z, (.135, .252, .21), -.05)
    _shape(spec, b, "pack", (.126, .241, .21), "yr_royal",
           ((.57, 0), (.96, .12), (.86, .42), (.92, .68), (.33, 1)), 5, rumple=.059)
    _shape(spec, b, "sleeve", (.14, .255, .195), "yr_clear_bin", power=11)


def build_storage(spec, w):
    atlas = Path(__file__).resolve().parents[2] / "assets/dorm_hd/pantry.webp"
    with Image.open(atlas) as im:
        _mat(spec, "hd_pantry", [1]*4, texture=_img_tex(spec, "hd_pantry", np.asarray(im)), specular=.19)
    z, top = SHELF_Z, SHELF_Z + .303
    for name, x0, x1, contents in (("left_cubby", -1.692, -.70, _left), ("closet_cubby", .80, 1.738, _right)):
        root = Body(w, name, ((x0+x1)/2, -1.81, z))
        for x in (x0, x1-.018):
            root.box(x, x+.018, -2.05, -1.581, z, top-.018, "yr_white", "col")
        root.box(x0, x1, -2.05, -1.581, top-.018, top, "yr_white", "col")
        contents(spec, root, z, top)
