"""Bunk-foot utility cart, fitted to the walkthrough at 43.18–44.0 s.

The four low-friction contacts approximate swivel casters. The contents
ride with the cart. The top shelf has an open, colliding basin for placing
objects. The print on the yellow liner and the lower-tier items are estimates.
"""
from math import cos, sin

import numpy as np
from PIL import Image, ImageDraw

from .hd_props import _mesh, _triangles
from .yash_room import _ell, _img_tex, _local, _mat, _soft


def _child(parent, name, pos, yaw=0):
    return _local(parent.b.add_body(name=name, pos=pos, quat=[cos(yaw/2), 0, 0, sin(yaw/2)]))


def _caster(parent, i, x, y, yaw):
    wheel = _child(parent, f"cart_caster_{i}", (x, y, 0), yaw)
    _ell(wheel, (.009, 0, .022), .022, "yr_proxy", "proxy", mass=.075,
         friction=[.075, .005, .0001], priority=1)
    wheel.cyl((0, 0, .043), (0, 0, .066), .009, "yr_chrome", "vis")
    wheel.cyl((0, 0, .046), (0, 0, .05), .015, "yr_brushed", "vis")
    wheel.cyl((.009, -.008, .022), (.009, .008, .022), .022, "yr_chair_black", "vis")
    for s in (-1, 1):
        wheel.cyl((.009, .008*s, .022), (.009, .009*s, .022), .014, "yr_charcoal", "vis")
        wheel.cyl((.009, .009*s, .022), (.009, .014*s, .022), .006, "yr_chrome", "vis")
        wheel.cyl((0, .011*s, .046), (.009, .011*s, .022), .0046, "yr_brushed", "vis")


def _bend(spec, cart, sign, side, handle=False):
    """Sweep a circular tube through two perpendicular quarter-turns."""
    height, reach, radius, up = (.841, .162, .032, 1) if handle else (.062, .098, .02, -1)
    arc = np.linspace(0, np.pi/2, 17)
    c, s = np.cos(arc), np.sin(arc)
    first = np.stack((np.full_like(c, sign*.195), side*(.031+radius*(1-c)),
                      height+up*radius*(s-1)), -1)
    second = np.stack((sign*(.195-radius*(1-c)), side*(reach+radius*(s-1)),
                       np.full_like(c, height)), -1)
    centers = np.vstack((first, second, [0, side*reach, height]))
    tangent = np.vstack((np.stack((0*s, side*s, up*c), -1),
                         np.stack((-sign*s, side*c, 0*s), -1), [-sign, 0, 0]))
    radial = np.vstack((np.tile([1, 0, 0], (len(c), 1)),
                        np.stack((c, sign*side*s, 0*s), -1), [0, sign*side, 0]))
    a = np.arange(32)[None, :, None] * (2*np.pi/32)
    rings = radial[:, None]*np.cos(a) + np.cross(tangent, radial)[:, None]*np.sin(a)
    ids = np.arange(len(centers)*32).reshape(-1, 32)
    name = f"cart_{'handle' if handle else 'foot'}_{sign}_{side}"
    _mesh(spec, cart.b, name, centers[:, None] + .009*rings, _triangles(np.c_[ids, ids[:, 0]]), "yr_cart")


def _chassis(spec, cart):
    # Paired centre posts bend into two U-shaped feet. Only the
    # hamper-side pair continues into the offset push handle.
    for sign in (-1, 1):
        for side in (-1, 1):
            x, y = sign*.195, side*.031
            top = .766 if side < 0 else .809
            cart.cyl((x, y, .082), (x, y, top), .009, "yr_cart", "col", mass=.28)
            _bend(spec, cart, sign, side)
            if side < 0:
                _ell(cart, (x, y, .766), .0091, "yr_plastic")
            for z in (.16, .445, .723):
                cart.cyl((sign*.18, y, z), (sign*.205, y, z), .004, "yr_brushed", "vis")
            i = (1 if sign > 0 else 0) + (2 if side > 0 else 0)
            _caster(cart, i, sign*.17, side*.098, (2.63, .81, 1.14, -.4)[i])
        _bend(spec, cart, sign, 1, True)
        cart.cyl((sign*.195, .049, .841), (sign*.195, .14, .841), .009, mass=.04)
        cart.cyl((-.174, sign*.098, .062), (.174, sign*.098, .062), .009, mass=.13)
    cart.cyl((-.172, .162, .841), (.172, .162, .841), .009, mass=.13, name="cart_grip")
    cart.site("cart_handle", (0, .162, .841), .012)


def _outline(inset):
    """Four quarter-circles and straight runs around a rolled sheet-metal tray."""
    a = np.linspace(0, np.pi/2, 12) + np.arange(4)[:, None]*np.pi/2
    c = np.arange(4)[:, None]*np.pi/2 + np.pi/4
    x = .158*np.sign(np.cos(c)) + (.026-inset)*np.cos(a)
    y = .087*np.sign(np.sin(c)) + (.026-inset)*np.sin(a)
    ring = np.stack([x, y], -1).reshape(-1, 2)
    return np.vstack([ring, ring[0]])


def _trays(spec, cart):
    # Revolve the lip profile around the rectangular perimeter. The outer
    # wall flares toward the rim, then curls back over the inner surface.
    contour = []
    for inset, z, scale in [(.01, 0, .001), (.011, 0, 1), (.006, .001, 1), (.004, .005, 1),
                            (.002, .052, 1), (0, .055, 1), (.001, .057, 1), (.003, .0575, 1),
                            (.005, .056, 1), (.007, .01, 1), (.01, .006, 1), (.013, .005, 1),
                            (.013, .005, .001)]:
        xy = scale*_outline(inset)
        contour.append(np.c_[xy, np.full(len(xy), z)])
    faces = _triangles(np.arange(len(contour)*len(xy)).reshape(len(contour), -1))
    for i, z in enumerate((.13, .416, .704)):
        b = _child(cart, f"cart_shelf_{i}", (0, 0, z))
        _mesh(spec, b.b, "cart_basin", np.array(contour), faces, "yr_cart")
        b.box(-.175, .175, -.104, .104, 0, .005, name=f"cart_level_{i}", mass=.50)
        for s in (-1, 1):
            b.box(s*.176, s*.184, -.099, .099, .005, .057, mass=.07)
            b.box(-.166, .166, s*.105, s*.113, .005, .057, mass=.10)


def _liner(spec, cart):
    """Printed liner turned up inside the rim, with gathered corners."""
    im = Image.new("RGB", (256, 256), "#f7e1a1")
    draw = ImageDraw.Draw(im)
    ink = "#5c4931"
    for x, y in ((63, 63), (191, 191)):
        for sign in (-1, 1):
            draw.ellipse((x+sign*14-11, y-16, x+sign*14+10, y+3),
                         fill="#fff5d9", outline=ink, width=3)
        draw.ellipse((x-10, y-9, x+10, y+19), fill="#dfaa38", outline=ink, width=3)
        draw.ellipse((x-7, y-17, x+7, y-4), fill=ink)
        for h in (-2, 6, 13):
            draw.line((x-8, y+h, x+8, y+h), fill=ink, width=4)
    for x, y in ((63, 191), (191, 63)):
        for a in np.arange(5)*np.pi*.4:
            cx, cy = x+6*cos(a), y+6*sin(a)
            draw.ellipse((cx-3, cy-3, cx+3, cy+3), fill=ink)
    _mat(spec, "hd_cart_liner", [1]*4, specular=.04,
         texture=_img_tex(spec, "cart_liner", np.asarray(im)))
    u, v = np.meshgrid(np.linspace(-1, 1, 81), np.linspace(-1, 1, 57))
    x, y = .176*u*(1-.038*v**20), .105*v*(1-.064*u**18)
    rim = 1 - (1-u**22)*(1-v**18)
    wrinkle = .002*(np.sin(23*u+v)+np.cos(24*v+5*u))
    z = .006 + .0005*np.cos(14*u-5*v) + rim*(.04+wrinkle)
    uv = np.stack([(x+u*rim*.037)*9.5, (y+v*rim*.037)*9.5], -1)
    liner = _child(cart, "cart_liner", (0, 0, .704))
    _mesh(spec, liner.b, "cart_liner", np.stack([x, y, z], -1),
          _triangles(np.arange(u.size).reshape(u.shape)), "hd_cart_liner", uv)
    liner.b.geoms[0].name = "cart_tray"


def _parcel(spec, cart):
    """Puffed kraft mailer with pinched side seams and folded, printed seal."""
    b = _child(cart, "cart_mailer", (0, 0, .487))
    image = Image.new("RGB", (768, 512), "#bea06e")
    ink = "#44362a"
    draw = ImageDraw.Draw(image)
    for y in (12, 474):
        for x in range(35, 750, 182):
            draw.text((x, y), "PAPER MAILER", fill=ink, font_size=18)
        draw.line((0, y+19, 768, y+19), fill=ink)
    draw.arc((270, 123, 488, 331), 26, 152, fill=ink, width=11)
    draw.polygon([(437, 274), (482, 247), (470, 298)], fill=ink)
    for x in (17, 745):
        for y in range(29, 492, 10):
            draw.line((x, y, x, y+5), fill=ink, width=2)
    grain = np.random.default_rng(13).normal(1, .038, (512, 768, 1))
    _mat(spec, "hd_kraft", [1]*4, specular=.06,
         texture=_img_tex(spec, "cart_paper", np.asarray(image)*grain))
    u, v = np.meshgrid(np.linspace(-1, 1, 65), np.linspace(-1, 1, 43))
    x = .177*u + .002*v*np.sin(12*v)
    y = .123*v + .002*np.sin(11*u)
    seal = np.maximum(0, (1-u**8)*(1-v**10))**.45
    crease = np.sin(21*u+v*7)*.003 + np.sin(33*v+4*u)*.002
    h = .02 + .008*np.sin(4*u+5*v) + (1-seal)*(.013*np.cos(8*u)+crease)
    folded_edge = u**18 * (.012+.006*np.cos(22*v+2*u))
    top = h + seal*(.064 + .012*np.sin(4*u+1) + crease) + folded_edge
    bottom = np.maximum(0, h - seal*.02) + folded_edge
    x -= np.sign(u)*folded_edge*.52
    points = np.stack([np.stack([x, y, z], -1) for z in (top, bottom)])
    grid = np.arange(u.size).reshape(u.shape)
    faces = np.r_[_triangles(grid), _triangles(grid[::-1]+u.size)]
    uv = np.stack([(u+1)*.5, (1-v)*.5], -1)
    _mesh(spec, b.b, "mailer_wrap", points, faces, "hd_kraft", (uv, uv))
    b.box(-.166, .166, -.107, .107, 0, .08, name="cart_bag", mass=.38)
    tray = _child(cart, "cart_folio", (0, 0, .421))
    _soft(spec, tray, (0, 0, .033), (.165, .10, .033), "yr_black_cloth", e=.22)
    tray.box(-.165, .165, -.1, .1, 0, .066, mass=.56)


def _foil(spec, cart, i, pos, length, width, height):
    """Glossy, crimped wrappers partly hanging out over the front rim."""
    name = f"cart_packet_{i}"
    b = _child(cart, name, pos, .05 if i else -.06)
    image = Image.new("RGB", (384, 144), "#251e1d" if i else "#b92820")
    d = ImageDraw.Draw(image)
    d.polygon([(95, 0), (121, 144), (263, 144), (228, 0)], fill="#eee5d9")
    d.ellipse((123, 42, 180, 99), fill="#874420" if i else "#cc4a27")
    for y in range(44, 102, 9):
        d.line((188, y, 224, y), fill="#625034", width=4)
    for x in (0, 342):
        d.rectangle((x, 0, x+42, 144), fill="#bcbbb9")
        for n in range(3, 42, 9):
            d.line((x+n, 0, x+n, 144), fill="#71332b", width=3)
    _mat(spec, name, [1]*4, specular=.68, shininess=.53,
         texture=_img_tex(spec, name, np.asarray(image)))
    u, v = np.meshgrid(np.linspace(-1, 1, 49), np.linspace(-1, 1, 29))
    pinch = np.maximum(0, 1-(u/.83)**8)**.44 * (1-v**4)**.48
    wrinkle = .0018*(np.sin(11*v+7*u)+np.sin(23*v-10*u)) + .001*np.cos(36*v)*u**4
    x = length*u + .001*np.cos(40*v)*u**12
    y = width*v
    z = height + wrinkle - (.016 if i else .012)*u**8
    uv = np.stack([.5+.5*u, .5-.5*v], -1)
    top = np.stack([x, y, z + pinch*height], -1)
    bottom = np.stack([x, y, np.maximum(0, z - pinch*height)], -1)
    grid = np.arange(u.size).reshape(u.shape)
    faces = np.r_[_triangles(grid), _triangles(grid[::-1]+u.size)]
    _mesh(spec, b.b, name, np.stack([top, bottom]), faces, name, (uv, uv))
    b.box(-length*.82, length*.82, -width, width, 0, 2*height, mass=.14)


def _lower(spec, cart):
    case = _child(cart, "cart_case", (0, 0, .135))
    _soft(spec, case, (0, 0, .032), (.169, .102, .032), "yr_chair_black", e=.18)
    case.box(-.164, .164, -.098, .098, 0, .064, mass=1.1)
    for y in (-.064, .064):
        case.box(-.172, -.168, y-.012, y+.012, .022, .052, "yr_brushed", "vis")
    box = _child(cart, "cart_box", (-.079, .057, .199))
    box.box(-.073, .073, -.036, .036, 0, .037, "yr_clear_bin", "col", mass=.22)
    box.box(-.075, .075, -.038, .038, .037, .041, "yr_clear_bin", "vis")
    box.box(-.075, -.073, -.012, .012, .024, .037, "yr_brushed", "vis")
    for i in range(7):
        x = -.055 + .018*i
        box.cyl((x, -.025, .011), (x, .025, .011), .007, "yr_chrome", "vis")
    _foil(spec, cart, 0, (-.055, -.013, .199), .105, .026, .032)
    _foil(spec, cart, 1, (-.068, -.078, .199), .135, .024, .022)


def build_cart(spec, w):
    cart = _child(w, "cart", (1.81, -.99, 0))
    cart.b.add_freejoint(name="cart_free")
    _chassis(spec, cart)
    _trays(spec, cart)
    _liner(spec, cart)
    _parcel(spec, cart)
    _lower(spec, cart)
