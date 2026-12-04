"""Our actual dorm room, rebuilt as clean parametric geometry (the default room).

Same room as the phone scan (yash_room_scan): every element sits at its measured position and size
(shared numbers, LAYOUT and moving parts in yash_room_common), but it is modeled from primitives,
lit by real lights with shadows, and textured with photos from the walkthrough video where
assets/yash_room_photos/manifest.json has them (plain colors otherwise). MuJoCo world coordinates
(m): +x toward the bunk wall, +y toward the window, z up, floor at z = 0.

  window wall (+y): three-pane window over a heater box (black night glass reflecting the room),
                    pleated curtains stacked at both jambs; the window desk in front of it, tower fan
                    + floor lamp beside it
  loft wall (-x):   maple loft bed over a long desk (two monitors, laptop, drawer pedestal); its end
                    frames are rung ladders; mirror + towel bar toward the entry
  bunk wall (+x):   maple bunk (two decks, rung-ladder end frames), pennants + poster above it;
                    lattice laundry basket, wire cart and a bag at its foot
  entry wall (-y):  lime-green door in an alcove between the closet runs. Left (-x) run: open white
                    shelving facing the alcove, dresser, black mini fridge + microwave, blue recycling
                    bin. Right (+x) run: two dressers. Both: hanging rod with clothes under an upper
                    shelf (open cubby on the right one), dropped ceiling above.

Photos (assets/yash_room_photos/manifest.json; each optional, with a modeled / procedural fallback;
its "colors" tint everything untextured):
  tiled      carpet, wood + dresser_front (white-balanced to MAPLE), wall, wall_tackboard (the fabric
             lining above the beds), bedding_*, window_view (that's the pleated curtain)
  decals     door_front (paint recolored to DOOR_RGBA), closet_{left,right}_clothes (just in front of
             the modeled clothes), dresser_front (all three dressers are that model), shelves_left,
             fridge_front, microwave_front, desk_monitors, desk_laptop (the loft laptop's screen),
             poster_* and any other photo, wherever its entry's "center ~ (x, y, z) ... facing
             +-x/y" puts it

CONTRACT -- as yash_room_scan (names and semantics as units_triple.py), plus:
    chair_loft_window_free, chair_loft_foot_free, chair_window_free   freejoints (bodies of the
                       same names without _free): ~8.8 kg task chairs on low-friction casters
sync_lights(model, data): with the switch OFF the ceiling light (and its bounce + fill), the lens
glow and the floor lamp go out; only the night glow through the window and the laptop screens
remain.

Geom groups: 0 drawn + colliding, 1 all ceiling geometry (visual), 2 visual detail, 3 invisible
collision proxies (soft clutter: hanging clothes, towels, bags; chair casters/base/seat/back;
the window glazing). Static furniture lives in jointless child bodies of the world.
"""
import json
import re
from math import cos, pi, sin
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .yash_room_common import (ALCOVE, BACKPACK, BEAM_W, BEAM_Z, BEAMS_X, BOX, BUNK, BUNK_HEAD_BAGS, CART,
                               CEIL_Z, CHAIRS, CLOSET_CLOTHES, CLOSET_Y, CORNER_BAG, DOOR, ELLIPSOID, FRIDGE,
                               LAYOUT, LEFT_DRESSER, LIGHT, LOFT, LOFT_DESK, MICROWAVE, PLANE, RIGHT_DRESSERS, ROLE,
                               SOFFIT_Y, SOFFIT_Z, SPHERE, TOWELS, WINDOW, WINDOW_CLUTTER, WINDOW_DESK, X0, X1, Y0,
                               Y1, Body, cameras, door, fridge, part_materials, props, switch)

PHOTOS = Path(__file__).resolve().parents[2] / "assets" / "yash_room_photos"
MESH = mujoco.mjtGeom.mjGEOM_MESH
T = 0.15                                   # wall thickness
ROD_Z, ROD_Y, SHELF_Z = 1.80, -1.81, 1.86  # closet hanging rod + upper shelf (top face)
# the free chairs: nudge (dx, dy) from the scan's seat centers so their backs clear the desks, heading
CHAIR_POSE = dict(chair_loft_window=(0.15, 0.0, 0.25), chair_loft_foot=(0.12, 0.0, -0.30),
                  chair_window=(0.0, -0.16, -pi / 2 - 0.2))

# the door's paint: the camera reads it golden chartreuse (#AA9401, as does the scan), in person it's
# lime; a muted yellow-green between the two. door_front's paint pixels are recolored to it.
DOOR_RGBA = (0.62, 0.64, 0.18)
# maple, as it should render under the room's warm light: the extracted wood photos run orange (their
# blue is crushed), so they're white-balanced to it (the video's camera shows it a bit yellower)
MAPLE = (0.76, 0.60, 0.38)
# photos this module puts somewhere specific (the rest are placed where their manifest entry says)
_USED_PHOTOS = {"carpet", "wood", "wall", "wall_tackboard", "bedding_loft", "bedding_bunk_upper", "bedding_bunk_lower",
                "window_view", "closet_left_clothes", "closet_right_clothes", "dresser_front", "fridge_front",
                "microwave_front", "desk_monitors", "desk_laptop", "door_front", "shelves_left"}

# material -> emission with the switch ON / OFF (sync_lights); everything else is lit, not self-lit
# (the curtains: a little, for the ceiling light's bounce, which the bed heads otherwise shadow)
_EMISSION = {"lightbox_lens": (1.0, 0.0), "yr_lamp_globe": (0.9, 0.0), "yr_curtain": (0.35, 0.03)}


# ---------------------------------------------------------------------------- helpers
def _local(body):
    """A Body view whose geom helpers take coordinates in `body`'s own (possibly rotated) frame."""
    v = Body.__new__(Body)
    v.o, v.b = np.zeros(3), body
    return v


def _beam(body, p0, p1, w, t, wdir, mat, role="col", **kw):
    """Box running from p0 to p1 (its length), width w along wdir (made orthogonal), thickness t."""
    a, b = np.asarray(p0, float) - body.o, np.asarray(p1, float) - body.o
    zax = b - a
    length = np.linalg.norm(zax)
    zax /= length
    xax = np.asarray(wdir, float) - zax * (np.asarray(wdir, float) @ zax)
    xax /= np.linalg.norm(xax)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([xax, np.cross(zax, xax), zax]).flatten())
    return body._add(role, mat, kw.pop("name", None), kw.pop("shadow", True), kw.pop("mass", None), type=BOX,
                     pos=(a + b) / 2, quat=q, size=[w / 2, t / 2, length / 2], **kw)


def _ell(body, c, r, mat, role="vis", **kw):
    """Axis-aligned ellipsoid (a sphere if r is a number)."""
    if np.isscalar(r):
        return body._add(role, mat, None, kw.pop("shadow", True), kw.pop("mass", None), type=SPHERE,
                         pos=np.asarray(c, float) - body.o, size=[r, 0, 0], **kw)
    return body._add(role, mat, None, kw.pop("shadow", True), kw.pop("mass", None), type=ELLIPSOID,
                     pos=np.asarray(c, float) - body.o, size=list(r), **kw)


def _quad(spec, body, name, p0, ex, ey, mat, corners=None, uv=((0, 1), (1, 1), (1, 0), (0, 0))):
    """Flat textured quad (visual, one-sided: seen only from its front, the +ex x ey side): p0 is
    the image's bottom-left corner, ex / ey run along the image's right / up edges as seen from the front.
    corners: explicit (bottom-left, bottom-right, top-right, top-left) instead of p0 / ex / ey."""
    if corners is None:
        p0, ex, ey = (np.asarray(v, float) for v in (p0, ex, ey))
        corners = (p0, p0 + ex, p0 + ex + ey, p0 + ey)
    V = np.asarray(corners, float) - body.o
    spec.add_mesh(name=f"yr_quad_{name}", uservert=V.ravel(), userface=[0, 1, 2, 0, 2, 3],
                  usertexcoord=np.asarray(uv, float).ravel(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    return body._add("vis", mat, None, False, None, type=MESH, meshname=f"yr_quad_{name}")


def _pennant(spec, body, name, x, y_left, y_right, z_top, z_tip, mat):
    """Triangular pennant on the +x wall facing -x (a quad whose bottom edge is pinched to 6 mm)."""
    yc = (y_left + y_right) / 2
    return _quad(spec, body, name, None, None, None, mat,
                 corners=((x, yc + 0.003, z_tip), (x, yc - 0.003, z_tip), (x, y_right, z_top), (x, y_left, z_top)),
                 uv=((0.49, 1), (0.51, 1), (1, 0), (0, 0)))


_CENTER = re.compile(r"center\s*~?\s*\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)")
_FACING = re.compile(r"facing\s*([+-])([xy])")


def _decal(spec, body, photos, key, c, normal, size=None, name=None, crop_top=0.0):
    """Photo `key` as an upright quad centered at c, its front facing the horizontal `normal`; size
    (w, h) defaults to the manifest's size_m; crop_top cuts that fraction off the image's top (and the
    quad's). Draws nothing and returns False if there's no photo."""
    if key not in photos:
        return False
    sw, sh = size or photos[key]["size_m"]
    r = np.cross(-np.asarray(normal, float), [0, 0, 1])
    ex, ey = r / np.linalg.norm(r) * sw, np.array([0, 0, sh * (1 - crop_top)])
    _quad(spec, body, name or key, np.asarray(c, float) - ex / 2 - [0, 0, sh / 2], ex, ey, f"yr_{key}",
          uv=((0, 1), (1, 1), (1, crop_top), (0, crop_top)))
    return True


def _where(photos, key, default):
    """The 'center ~ (x, y, z)' in a photo's manifest 'where', else default."""
    m = _CENTER.search(photos.get(key, {}).get("where", ""))
    return np.array([float(v) for v in m.groups()]) if m else np.asarray(default, float)


def _soft(spec, body, c, half, mat, e=0.3, tile=None, yaw=0.0, role="vis", n=10, **kw):
    """Rounded box (superellipsoid, exponent e: 0 = box, 1 = ellipsoid) centered at c with half sizes
    `half`, turned yaw about z. Its UVs project the top view: `tile` = (w, h) m per texture repeat, or
    None to stretch the whole texture over the footprint (use non-texuniform materials on meshes).
    Meshes are shared between equal shapes."""
    half = np.round(np.asarray(half, float), 3)
    tile = None if tile is None else tuple(np.broadcast_to(np.asarray(tile, float), 2))
    key = f"yr_soft_{half[0]}_{half[1]}_{half[2]}_{e}_{tile}_{n}"
    if spec.mesh(key) is None:
        f = lambda w, m: np.sign(w) * np.abs(w) ** m                      # noqa: E731
        v = np.linspace(-pi / 2, pi / 2, n + 1)[1:-1]
        u = np.linspace(-pi, pi, 2 * n, endpoint=False)
        V, U = np.meshgrid(v, u, indexing="ij")
        ring = np.stack([half[0] * f(np.cos(V), e) * f(np.cos(U), e), half[1] * f(np.cos(V), e) * f(np.sin(U), e),
                         half[2] * f(np.sin(V), e)], -1).reshape(-1, 3)
        P = np.vstack([ring, [[0, 0, -half[2]], [0, 0, half[2]]]])
        nr, nu = len(v), 2 * n
        bot, top = nr * nu, nr * nu + 1
        F = []
        for i in range(nr):
            for j in range(nu):
                a, b = i * nu + j, i * nu + (j + 1) % nu
                if i == 0:
                    F.append((bot, b, a))
                if i == nr - 1:
                    F.append((a, b, top))
                else:
                    F += [(a, b, b + nu), (a, b + nu, a + nu)]
        uv = (np.c_[P[:, 0] / tile[0], -P[:, 1] / tile[1]] if tile else
              np.c_[P[:, 0] / (2 * half[0]) + 0.5, 0.5 - P[:, 1] / (2 * half[1])])
        spec.add_mesh(name=key, uservert=P.ravel(), userface=np.asarray(F, np.int32).ravel(),
                      usertexcoord=uv.ravel(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    return body._add(role, mat, kw.pop("name", None), kw.pop("shadow", True), kw.pop("mass", None), type=MESH,
                     meshname=key, pos=np.asarray(c, float) - body.o, quat=[cos(yaw / 2), 0, 0, sin(yaw / 2)], **kw)


# ---------------------------------------------------------------------------- textures + materials
def _mat(spec, name, rgba, emission=None, specular=0.15, shininess=0.2, reflectance=0.0, texture=None,
         texrepeat=(1, 1), texuniform=False):
    """Material; emission defaults to its switch-ON value in _EMISSION (0 for lit surfaces)."""
    if emission is None:
        emission = _EMISSION.get(name, (0.0,))[0]
    spec.add_material(name=name, rgba=list(rgba), emission=emission, specular=specular, shininess=shininess,
                      reflectance=reflectance, texrepeat=list(texrepeat), texuniform=texuniform,
                      textures=["", texture] if texture else [])
    return name


def _img_tex(spec, name, img):
    img = np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8))
    t = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=img.shape[1], height=img.shape[0],
                         nchannel=3)
    t.data = img.tobytes()
    return name


def _smooth(rng, h, w, cells):
    """Tileable smooth noise in [0, 1] (bicubic-upsampled random grid, wrapped)."""
    g = rng.random((cells, cells))
    big = np.asarray(Image.fromarray((np.tile(g, (3, 3)) * 255).astype(np.uint8)).resize((3 * w, 3 * h),
                                                                                       Image.BICUBIC), float)
    return big[h:2 * h, w:2 * w] / 255.0


def _procedural(spec):
    """Fallback textures (tileable, deterministic) for what the photo manifest doesn't cover. Carpet,
    maple and wall are neutral (the material color tints them); the bedding patterns are colored."""
    rng = np.random.default_rng(7)
    n = 256
    # carpet: gray-brown loop pile with light and dark flecks
    v = 1 + 0.10 * rng.normal(0, 1, (n, n)).clip(-2, 2) + 0.10 * (_smooth(rng, n, n, 8) - 0.5)
    v *= np.where(rng.random((n, n)) < 0.10, 0.72, 1.0) * np.where(rng.random((n, n)) < 0.07, 1.25, 1.0)
    _img_tex(spec, "yr_carpet_tex", v[..., None] * [228, 228, 228])
    # maple: fine grain streaks along the texture rows
    y = np.arange(n)[:, None] / n
    warp = _smooth(rng, n, n, 4)
    grain = np.sin(2 * pi * (y * 23 + 1.5 * warp)) + 0.5 * np.sin(2 * pi * (y * 61 + 3 * warp))
    v = 1 + 0.035 * grain + 0.05 * (_smooth(rng, n, n, 16) - 0.5) + 0.02 * rng.normal(0, 1, (n, n))
    _img_tex(spec, "yr_maple_tex", v[..., None] * [240, 236, 230])
    # painted block wall: barely-there mottling
    v = 1 + 0.025 * (_smooth(rng, n, n, 6) - 0.5) + 0.012 * rng.normal(0, 1, (n, n))
    _img_tex(spec, "yr_wall_tex", v[..., None] * [255, 255, 255])
    # upper bunk comforter: white chevrons on gray
    im = Image.new("RGB", (n, n), (104, 106, 112))
    d = ImageDraw.Draw(im)
    for i in range(4):
        for j in range(4):
            cx, cy = 32 + 64 * i + (32 if j % 2 else 0), 32 + 64 * j
            for dx in (-n, 0, n):
                d.line([(cx + dx - 18, cy + 8), (cx + dx, cy - 8), (cx + dx + 18, cy + 8)], fill=(232, 232, 228),
                       width=5)
    _img_tex(spec, "yr_chevron_tex", np.asarray(im, float))
    # lower bunk sheet: white with thin gray-blue stripes
    v = np.full((n, n, 3), [226, 229, 233], float)
    for k in range(0, n, 16):
        v[:, k:k + 3] = [118, 132, 160]
        v[:, k + 7:k + 8] = [170, 180, 198]
    _img_tex(spec, "yr_stripes_tex", v)


def _hex(c):
    c = c.lstrip("#")
    return [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)] + [1.0]


def _photos():
    """(textures, colors) from the photo manifest. textures: name -> its entry, plus "img" (RGB
    float array, at most 1024 px); entries whose image is missing or unreadable are left out."""
    try:
        man = json.loads((PHOTOS / "manifest.json").read_text())
    except (OSError, ValueError):
        return {}, {}
    tex = {}
    for k, v in (man.get("textures") or {}).items():
        try:
            img = Image.open(PHOTOS / str(v["file"])).convert("RGB")
            img.thumbnail((1024, 1024))
            img = np.asarray(img, float)
            if k in ("wood", "dresser_front"):
                img = img * (np.array(MAPLE) * 255 / np.median(img.reshape(-1, 3), 0).clip(8))
            if k == "door_front":     # paint (yellow: blue far below red/green) -> DOOR_RGBA, shading kept
                paint = np.clip((img[..., :2].min(-1) - img[..., 2]) / 80, 0, 1)[..., None]
                lum = img[..., :2].mean(-1, keepdims=True)
                ref = np.median(lum[paint[..., 0] > 0.9]) if (paint > 0.9).any() else 1.0
                img = paint * (lum / ref * np.array(DOOR_RGBA) * 255) + (1 - paint) * img
            tex[k] = {**v, "img": img}
        except (OSError, KeyError, TypeError, ValueError):
            continue
    colors = {}
    for k, c in (man.get("colors") or {}).items():
        try:
            colors[k] = _hex(c)
        except (ValueError, AttributeError):
            pass
    return tex, colors


def _materials(spec):
    """Materials. Returns the photo manifest entries used (name -> entry) and the tile sizes for
    mesh-textured materials (see photo() below)."""
    photos, colors = _photos()
    _procedural(spec)

    def photo(key, fallback_rgba, fallback_tex=None, fallback_tile=1.0, tint=True, mesh=False, **kw):
        """Material yr_<key>: the photo texture if the manifest has it, else the fallback texture
        (tinted with the manifest color or fallback_rgba, if tint) or plain color. Tileable textures
        repeat every size_m (fallback_tile) m: via texuniform on primitives, or (mesh=True) via the
        mesh's UVs, with tiles[key] the (w, h) tile size to build them with (None: stretch)."""
        rgba = colors.get(key, fallback_rgba) if tint else [1, 1, 1, 1]
        if key in photos:
            info = photos[key]
            tex, rgba = _img_tex(spec, f"yp_{key}", info["img"]), [1, 1, 1, 1]
            tile = tuple(info.get("size_m", (1.0, 1.0))) if info.get("tileable") else None
        elif fallback_tex:
            tex, tile = fallback_tex, (fallback_tile, fallback_tile)
        else:
            return _mat(spec, f"yr_{key}", rgba, **kw)
        tiles[key] = tile
        if mesh or tile is None:
            return _mat(spec, f"yr_{key}", rgba, texture=tex, **kw)
        return _mat(spec, f"yr_{key}", rgba, texture=tex, texuniform=True,
                    texrepeat=(1 / max(tile[0], 0.05), 1 / max(tile[1], 0.05)), **kw)

    tiles = {}

    # surfaces
    C = colors.get
    photo("carpet", [0.50, 0.47, 0.43, 1], "yr_carpet_tex", 0.45, specular=0.0, shininess=0.0)
    photo("wall", [0.84, 0.83, 0.80, 1], "yr_wall_tex", 1.0, specular=0.05, shininess=0.05)
    photo("wood", [0.84, 0.67, 0.44, 1], "yr_maple_tex", 0.67, specular=0.25, shininess=0.35)
    photo("wall_tackboard", C("tackboard", [0.66, 0.63, 0.58, 1]), "yr_wall_tex", 1.0, specular=0.0, shininess=0.0)
    _mat(spec, "yr_ceiling", C("ceiling", [0.95, 0.94, 0.92, 1]), specular=0.0)
    _mat(spec, "yr_white", C("shelving", [0.93, 0.92, 0.89, 1]), specular=0.15, shininess=0.25)   # closet laminate
    _mat(spec, "yr_cove", [0.20, 0.20, 0.21, 1], specular=0.2)
    _mat(spec, "yr_maple_dark", [0.34, 0.24, 0.14, 1], specular=0.1)
    _mat(spec, "yr_shadow", [0.10, 0.09, 0.08, 1], specular=0.0)
    _mat(spec, "yr_hallway", [0.42, 0.41, 0.39, 1], emission=0.35)
    _mat(spec, "yr_proxy", [1.0, 0.25, 0.2, 0.35])
    # window
    _mat(spec, "yr_alu", C("window_frame", [0.44, 0.40, 0.36, 1]), specular=0.5, shininess=0.6)
    # night glass: black, reflecting the lit room (as in the video)
    _mat(spec, "yr_glass", C("window_glass_night", [0.18, 0.16, 0.16, 1]), specular=0.9, shininess=0.95,
         reflectance=0.22)
    _mat(spec, "yr_heater", C("trim", [0.88, 0.87, 0.84, 1]), specular=0.3, shininess=0.4)
    _mat(spec, "yr_heater_slot", [0.62, 0.62, 0.60, 1], specular=0.1)
    # the manifest's "window_view" is the pleated curtain (a tile with its folds along v)
    tiles["curtain"] = tuple(photos["window_view"]["size_m"]) if "window_view" in photos else None
    _mat(spec, "yr_curtain", [1, 1, 1, 1] if "window_view" in photos else C("curtain", [0.68, 0.75, 0.84, 1]),
         specular=0.05, shininess=0.1, texture=_img_tex(spec, "yp_window_view", photos["window_view"]["img"])
         if "window_view" in photos else None)
    # beds + bedding
    photo("bedding_loft", [0.80, 0.81, 0.83, 1], mesh=True)
    photo("bedding_bunk_upper", [0.50, 0.51, 0.54, 1], "yr_chevron_tex", 0.55, tint=False, mesh=True)
    photo("bedding_bunk_lower", [0.86, 0.87, 0.90, 1], "yr_stripes_tex", 0.40, tint=False, mesh=True)
    _mat(spec, "yr_sheet_gray", [0.70, 0.71, 0.74, 1], specular=0.05)
    _mat(spec, "yr_sheet_loft", C("bedding_loft_sheet", [0.39, 0.42, 0.47, 1]), specular=0.05)
    _mat(spec, "yr_blanket_navy", C("bedding_blanket_navy", [0.06, 0.11, 0.18, 1]), specular=0.05)
    _mat(spec, "yr_pillow", [0.93, 0.89, 0.72, 1], specular=0.05)
    # chairs (navy seat, black slotted back, black base)
    _mat(spec, "yr_chair_seat", C("chair", [0.16, 0.19, 0.30, 1]), specular=0.35, shininess=0.5)
    _mat(spec, "yr_chair_black", [0.06, 0.06, 0.07, 1], specular=0.35, shininess=0.5)
    _mat(spec, "yr_chrome", [0.80, 0.81, 0.83, 1], specular=0.9, shininess=0.9)
    # electronics + desk things
    _mat(spec, "yr_screen_off", [0.03, 0.03, 0.04, 1], specular=0.8, shininess=0.9)
    _mat(spec, "yr_screen_on", [0.55, 0.62, 0.78, 1], emission=0.85, specular=0.5)
    _mat(spec, "yr_laptop", [0.20, 0.21, 0.23, 1], specular=0.6, shininess=0.7)
    _mat(spec, "yr_mousepad", [0.08, 0.08, 0.09, 1], specular=0.05)
    _mat(spec, "yr_fan", [0.95, 0.95, 0.94, 1], specular=0.4, shininess=0.5)
    _mat(spec, "yr_lamp_globe", [1.0, 0.98, 0.93, 1], specular=0.3)
    # (no reflectance: MuJoCo renders one reflective surface per frame, and that's the window)
    _mat(spec, "yr_mirror", [0.62, 0.67, 0.70, 1], specular=1.0, shininess=1.0)
    _mat(spec, "yr_cart", [0.86, 0.86, 0.86, 1], specular=0.5, shininess=0.5)
    _mat(spec, "yr_tray", [0.93, 0.87, 0.56, 1], specular=0.2)
    _mat(spec, "yr_ball", [0.95, 0.95, 0.93, 1], specular=0.3)
    _mat(spec, "yr_clear_bin", [0.90, 0.92, 0.93, 0.55], specular=0.6, shininess=0.7)
    # fabric / clutter colors
    for name, rgb in (("navy", (0.11, 0.14, 0.25)), ("black_cloth", (0.07, 0.07, 0.08)),
                      ("charcoal", (0.22, 0.23, 0.25)), ("gray_cloth", (0.55, 0.56, 0.58)),
                      ("cream", (0.88, 0.86, 0.80)), ("white_cloth", (0.93, 0.93, 0.92)),
                      ("rust", (0.62, 0.30, 0.18)), ("royal", (0.18, 0.30, 0.66)), ("olive", (0.36, 0.38, 0.24)),
                      ("mustard", (0.85, 0.70, 0.22)), ("red", (0.70, 0.12, 0.13)), ("khaki", (0.66, 0.60, 0.46)),
                      ("sage", (0.70, 0.80, 0.66)), ("teal", (0.18, 0.45, 0.48)), ("gold", (0.88, 0.70, 0.22)),
                      ("sole", (0.95, 0.95, 0.93))):
        _mat(spec, f"yr_{name}", [*rgb, 1], specular=0.05, shininess=0.1)
    part_materials(spec, _mat)
    _mat(spec, "yr_microwave", C("microwave", [0.21, 0.20, 0.22, 1]), specular=0.6, shininess=0.8)
    # the shared parts in this room's colors (the door: see DOOR_RGBA)
    for name, key in (("yr_black", "fridge"), ("yr_trim", "trim"), ("yr_bin", "bin"), ("yr_bin_label", "bin_label"),
                      ("yr_hamper", "hamper")):
        if key in colors:
            spec.material(name).rgba = colors[key]
    spec.material("yr_hamper_rim").rgba = [0.85 * c for c in spec.material("yr_hamper").rgba[:3]] + [1]
    spec.material("yr_door").rgba = list(DOOR_RGBA) + [1]
    # decals: the rest of the manifest (fronts, clothes, screens, posters) gets plain materials
    for key, info in photos.items():
        if spec.material(f"yr_{key}") is None and key != "window_view":   # (that one is yr_curtain)
            lit = key.startswith("desk_laptop")                   # a screen: self-lit
            _mat(spec, f"yr_{key}", [1, 1, 1, 1], texture=_img_tex(spec, f"yp_{key}", info["img"]),
                 emission=0.85 if lit else 0.0, specular=0.1, shininess=0.1)
    return photos, tiles


# ---------------------------------------------------------------------------- shell
def _shell(w):
    # the room's only plane (the env treats planes as the floor): carpet
    w.b.add_geom(name="floor", type=PLANE, size=[(X1 - X0) / 2 + T, (Y1 - Y0) / 2 + T, 0.05],
                 material="yr_carpet", **ROLE["col"])
    wl = Body(w, "walls")
    top = CEIL_Z + 0.02
    a0, a1, wn = ALCOVE["x0"], ALCOVE["x1"], WINDOW
    wl.box(X0 - T, X0, Y0 - T, Y1 + T, 0, top, "yr_wall", "col")            # loft wall
    wl.box(X1, X1 + T, Y0 - T, Y1 + T, 0, top, "yr_wall", "col")            # bunk wall
    wl.box(X0, a0, Y0 - T, Y0, 0, top, "yr_wall", "col")                    # entry wall, both sides
    wl.box(a1, X1, Y0 - T, Y0, 0, top, "yr_wall", "col")
    wl.box(a0, a1, Y0 - T, Y0 - 0.05, SOFFIT_Z, top, "yr_wall", "col")      # over the door
    wl.box(a0, a1, Y0 - T, Y0 - T + 0.02, 0, SOFFIT_Z, "yr_hallway", "vis", shadow=False)   # corridor
    wl.box(X0, wn["x0"], Y1, Y1 + T, 0, top, "yr_wall", "col")              # window wall
    wl.box(wn["x1"], X1, Y1, Y1 + T, 0, top, "yr_wall", "col")
    wl.box(wn["x0"], wn["x1"], Y1, Y1 + T, 0, wn["z0"], "yr_wall", "col")
    wl.box(wn["x0"], wn["x1"], Y1, Y1 + T, wn["z1"], top, "yr_wall", "col")
    # dark vinyl cove base along the open walls
    b, h = 0.012, 0.10
    wl.box(X0, X0 + b, CLOSET_Y, Y1, 0, h, "yr_cove", "vis")
    wl.box(X1 - b, X1, CLOSET_Y, Y1, 0, h, "yr_cove", "vis")
    wl.box(X0, wn["x0"], Y1 - b, Y1, 0, h, "yr_cove", "vis")
    wl.box(wn["x1"], X1, Y1 - b, Y1, 0, h, "yr_cove", "vis")


def _ceiling(w):
    """Main slab, the dropped soffits over the closets and the window head, beams along y (group 1)."""
    c = dict(role="ceil", shadow=False)
    w.box(X0 - T, X1 + T, Y0 - T, Y1 + T, CEIL_Z, CEIL_Z + 0.10, "yr_ceiling", **c)
    w.box(X0, X1, Y0, SOFFIT_Y[0], SOFFIT_Z, CEIL_Z, "yr_ceiling", **c)
    w.box(X0, X1, SOFFIT_Y[1], Y1, SOFFIT_Z, CEIL_Z, "yr_ceiling", **c)
    for x in BEAMS_X:
        w.box(x - BEAM_W / 2, x + BEAM_W / 2, SOFFIT_Y[0], SOFFIT_Y[1], BEAM_Z, CEIL_Z, "yr_ceiling", **c)
    for x0, x1 in ((X0, X0 + 0.10), (X1 - 0.10, X1)):                      # perimeter beams on the side walls
        w.box(x0, x1, SOFFIT_Y[0], SOFFIT_Y[1], BEAM_Z, CEIL_Z, "yr_ceiling", **c)
    # sprinkler heads + the caged strobe over the right closet
    for x, y, z in ((-1.65, 0.40, CEIL_Z), (0.75, 0.90, CEIL_Z), (-0.95, -1.75, SOFFIT_Z), (1.10, -1.75, SOFFIT_Z)):
        w.cyl((x, y, z - 0.012), (x, y, z), 0.030, "yr_chrome", **c)
        w.cyl((x, y, z - 0.045), (x, y, z - 0.012), 0.008, "yr_chrome", **c)
        w.cyl((x, y, z - 0.052), (x, y, z - 0.048), 0.016, "yr_chrome", **c)
    w.cyl((1.75, -1.80, SOFFIT_Z - 0.10), (1.75, -1.80, SOFFIT_Z), 0.04, "yr_red", **c)


# ---------------------------------------------------------------------------- window
def _window(spec, w, tiles):
    wn = WINDOW
    x0, x1, z0, z1, ys = wn["x0"], wn["x1"], wn["z0"], wn["z1"], wn["sill_y"]
    yg = Y1 + 0.05                                    # glass plane, set into the wall
    v = dict(role="vis")
    # white reveal liners in the opening
    w.box(x0 - 0.02, x0, Y1, yg + 0.04, z0, z1, "yr_white", **v)
    w.box(x1, x1 + 0.02, Y1, yg + 0.04, z0, z1, "yr_white", **v)
    # anodized frame: perimeter, two mullions (three tall panes), a low rail
    f = 0.045
    for a, b_, c, d in ((x0, x1, z0, z0 + f), (x0, x1, z1 - f, z1), (x0, x0 + f, z0, z1), (x1 - f, x1, z0, z1)):
        w.box(a, b_, yg - 0.03, yg + 0.03, c, d, "yr_alu", **v)
    pane = (x1 - x0) / 3
    for k in (1, 2):
        xm = x0 + k * pane
        w.box(xm - 0.03, xm + 0.03, yg - 0.035, yg + 0.03, z0, z1, "yr_alu", **v)
    w.box(x0, x1, yg - 0.025, yg + 0.02, z0 + 0.38, z0 + 0.42, "yr_alu", **v)
    # the pane: a box turned so its +z face looks into the room (MuJoCo reflects about a box's +z face)
    w._add("vis", "yr_glass", None, False, None, type=BOX, pos=[(x0 + x1) / 2, yg, (z0 + z1) / 2],
           quat=[cos(pi / 4), sin(pi / 4), 0, 0], size=[(x1 - x0) / 2 - f, (z1 - z0) / 2 - f, 0.002])
    # the opening is closed by an invisible proxy (contract-style name, as in the scan room)
    w.box(x0, x1, Y1, Y1 + 0.10, z0, z1, role="proxy", name="window_glazing")

    # heater box under the window (its top is the sill): front louvers, top grille
    hb = Body(w, "heater")
    hb.box(x0 - 0.03, x1 + 0.03, ys, Y1, 0, z0, "yr_heater", "col")
    hb.box(x0, x1, ys - 0.004, ys, 0.10, z0 - 0.12, "yr_heater", "vis")
    for k in range(7):
        z = 0.20 + k * 0.075
        hb.box(x0 + 0.05, x1 - 0.05, ys - 0.006, ys - 0.002, z, z + 0.012, "yr_heater_slot", "vis")
    hb.box(x0 + 0.06, x1 - 0.06, ys + 0.05, Y1 - 0.04, z0, z0 + 0.003, "yr_shadow", "vis")

    # steel-blue pleated curtains stacked back at both jambs: zig-zag panels, soffit to the floor,
    # the curtain photo tiled along them (its folds vertical)
    tw, th = tiles.get("curtain") or (1.0, 1.0)
    zb, zt = 0.03, SOFFIT_Z - 0.01
    for side, (xa, sgn) in enumerate(((x0 - 0.02, -1), (x1 + 0.02, 1))):
        nf, fw, depth = 7, 0.055, 0.035
        for i in range(nf):
            xa_i, xb_i = xa + sgn * i * fw, xa + sgn * (i + 1) * fw
            ya, yb = (Y1 - 0.10, Y1 - 0.10 + depth) if i % 2 == 0 else (Y1 - 0.10 + depth, Y1 - 0.10)
            (pa, pb) = sorted(((xa_i, ya), (xb_i, yb)))           # left to right, so the panel faces -y
            u0 = i * np.hypot(fw, depth) / tw
            u1 = u0 + np.hypot(fw, depth) / tw
            _quad(spec, w, f"curtain_{side}_{i}", None, None, None, "yr_curtain",
                  corners=((*pa, zb), (*pb, zb), (*pb, zt), (*pa, zt)),
                  uv=((u0, (zt - zb) / th), (u1, (zt - zb) / th), (u1, 0), (u0, 0)))
        w.box(min(xa, xa + sgn * 0.45), max(xa, xa + sgn * 0.45), Y1 - 0.12, Y1 - 0.10, SOFFIT_Z - 0.03,
              SOFFIT_Z - 0.005, "yr_alu", **v)


# ---------------------------------------------------------------------------- closets
def _dresser(spec, b, photos, x0, x1, yf, h, depth=0.50):
    """Maple wardrobe-dresser against the entry wall, front at y = yf (facing +y): two doors over
    two drawers. The dresser_front photo if there is one, else modeled fronts with routed pulls."""
    zd = 0.38                                                      # drawers below, doors above
    if _decal(spec, b, photos, "dresser_front", ((x0 + x1) / 2, yf + 0.003, h / 2), (0, 1, 0), size=(x1 - x0, h),
              name=f"dresser_front_{x0:+.2f}"):
        b.box(x0, x1, yf - depth, yf, 0, h, "yr_wood", "col")
        return
    yb, t = yf - depth, 0.02
    b.box(x0, x1, yb, yf - t - 0.004, 0, h - 0.025, "yr_wood", "col")
    b.box(x0, x1, yf - t - 0.004, yf - t - 0.001, 0.04, h - 0.025, "yr_shadow", "vis")      # reveal behind the fronts
    b.box(x0 - 0.006, x1 + 0.006, yb, yf + 0.008, h - 0.025, h, "yr_wood", "col")          # top
    b.box(x0, x0 + 0.018, yf - t - 0.004, yf, 0, h - 0.025, "yr_wood", "vis")              # side stiles
    b.box(x1 - 0.018, x1, yf - t - 0.004, yf, 0, h - 0.025, "yr_wood", "vis")
    b.box(x0 + 0.018, x1 - 0.018, yf - t - 0.004, yf - 0.012, 0, 0.045, "yr_maple_dark", "vis")   # toe kick
    g, xm = 0.006, (x0 + x1) / 2
    xa, xb = x0 + 0.02, x1 - 0.02
    for z0, z1 in ((0.05, 0.20), (0.20 + g, zd)):                                         # drawers
        b.box(xa, xb, yf - t, yf, z0, z1, "yr_wood", "vis")
        b.box(xm - 0.07, xm + 0.07, yf, yf + 0.002, z1 - 0.032, z1 - 0.016, "yr_maple_dark", "vis")
    for a, c in ((xa, xm - g / 2), (xm + g / 2, xb)):                                     # doors
        b.box(a, c, yf - t, yf, zd + g, h - 0.03, "yr_wood", "vis")
        px = c - 0.035 if c < xm + 0.01 else a + 0.035
        b.box(px - 0.008, px + 0.008, yf, yf + 0.002, 0.55, 0.72, "yr_maple_dark", "vis")


def _clothes(spec, b, x0, x1, hem, palette, rng):
    """Garments on hangers along the rod: soft slabs with varied thickness, length, color and turn."""
    x = x0 + 0.02
    while x < x1 - 0.04:
        th = round(rng.uniform(0.03, 0.07), 2)
        z0 = round(rng.uniform(*hem) / 0.04) * 0.04
        m = palette[rng.integers(len(palette))]
        zc, hz = (z0 + ROD_Z - 0.03) / 2, (ROD_Z - 0.03 - z0) / 2
        _soft(spec, b, (min(x + th / 2, x1 - th / 2), ROD_Y + rng.uniform(-0.02, 0.02), zc), (th / 2, 0.22, hz), m,
              e=0.35, yaw=rng.uniform(-0.12, 0.12), n=6)
        x += th * rng.uniform(0.75, 1.0)
    # hanger hooks over the rod
    for xh in np.arange(x0 + 0.04, x1 - 0.03, 0.05):
        b.box(xh - 0.002, xh + 0.002, ROD_Y - 0.005, ROD_Y + 0.005, ROD_Z - 0.03, ROD_Z + 0.025, "yr_chrome", "vis",
              shadow=False)


def _rod_and_shelf(b, x0, x1):
    b.cyl((x0, ROD_Y, ROD_Z), (x1, ROD_Y, ROD_Z), 0.013, "yr_chrome", "vis")
    b.box(x0, x1, Y0, CLOSET_CLOTHES["front"], SHELF_Z - 0.022, SHELF_Z, "yr_white", "col")
    b.box(x0, x1, CLOSET_CLOTHES["front"] - 0.02, CLOSET_CLOTHES["front"], SHELF_Z - 0.06, SHELF_Z - 0.022,
          "yr_white", "vis")


def _closet_left(spec, w, rng, photos):
    b = Body(w, "closet_left")
    ax0, ax1, ay = ALCOVE["x0"], ALCOVE["left"], ALCOVE["y"]
    # open white shelving: the alcove's left side wall, open toward the door (+x); its room-facing
    # end panel carries the light switch
    b.box(ax1, ax1 + 0.02, Y0, ay, 0, SOFFIT_Z, "yr_white", "col")
    b.box(ax1, ax0, ay - 0.025, ay, 0, SOFFIT_Z, "yr_white", "col")
    b.box(ax1 + 0.02, ax0, Y0, ay - 0.025, 0, 0.07, "yr_white", "col")
    shelves = (0.07, 0.40, 0.78, 1.18, 1.58, 1.98, 2.38)              # 0.40 m pitch, as in the photo
    for z in shelves[1:]:
        b.box(ax1 + 0.02, ax0 - 0.005, Y0, ay - 0.025, z - 0.02, z, "yr_white", "col")
    # what's on them: the shelves_left photo over the two middle bays (toiletries, a duffel), on the
    # open face; books and bottles on the rest
    photo = _decal(spec, b, photos, "shelves_left", (ax0 + 0.003, (Y0 + 0.055 + ay) / 2, 1.12), (1, 0, 0),
                   size=(ay - Y0 - 0.055, 0.72))
    books = ("yr_navy", "yr_rust", "yr_mustard", "yr_teal", "yr_charcoal", "yr_cream", "yr_royal", "yr_red")
    for z in shelves[:-1]:
        if photo and 0.76 < z < 1.48:
            continue
        y = Y0 + 0.04 + rng.uniform(0.0, 0.08)
        while y < ay - 0.10:
            if rng.random() < 0.55:                                   # a run of books, spines out
                for _ in range(rng.integers(3, 9)):
                    t = rng.uniform(0.018, 0.04)
                    if y + t > ay - 0.06:
                        break
                    hb = rng.uniform(0.17, 0.27)
                    b.box(ax1 + 0.05, ax1 + 0.05 + rng.uniform(0.15, 0.22), y, y + t, z, z + hb,
                          books[rng.integers(len(books))], "vis")
                    y += t + 0.002
            else:                                                     # bottles
                r = rng.uniform(0.025, 0.04)
                b.cyl((ax0 - 0.12, y + r, z), (ax0 - 0.12, y + r, z + rng.uniform(0.12, 0.22)), r,
                      ("yr_white_cloth", "yr_sage", "yr_cream", "yr_royal")[rng.integers(4)], "vis")
                y += 2 * r + 0.02
            y += rng.uniform(0.04, 0.12)

    # dresser, mini fridge (+ microwave) and the recycling bin are under the rod
    ld = LEFT_DRESSER
    _dresser(spec, b, photos, ld["x0"], ld["x1"] - 0.005, CLOSET_Y, ld["h"])
    _rod_and_shelf(b, X0, ax1)
    _clothes(spec, b, ld["x0"], ax1 - 0.01, (1.08, 1.28), ("yr_navy", "yr_black_cloth", "yr_royal", "yr_charcoal",
                                                          "yr_navy", "yr_white_cloth", "yr_black_cloth", "yr_gray_cloth"),
             rng)
    _clothes(spec, b, X0 + 0.02, ld["x0"] - 0.02, (1.12, 1.30), ("yr_white_cloth", "yr_cream", "yr_gray_cloth",
                                                                "yr_white_cloth"), rng)
    cc = CLOSET_CLOTHES
    # the real clothes, photographed head-on, just in front of the modeled ones
    _decal(spec, b, photos, "closet_left_clothes", _where(photos, "closet_left_clothes", (-1.41, 0, 1.40)) *
           [1, 0, 1] + [0, cc["front"] + 0.005, 0], (0, 1, 0))
    b.box(X0, ax1, cc["back"], cc["front"], cc["left_z0"], SOFFIT_Z)               # proxy: clothes + shelf
    b.box(X0, FRIDGE["x0"] - 0.005, Y0, -1.615, 0, cc["left_z0"])                  # proxy: corner behind the bin
    # upper shelf: cereal box, mug, paper towels, a bag, a clear bin
    sz = SHELF_Z
    b.box(-1.62, -1.45, -1.90, -1.83, sz, sz + 0.30, "yr_mustard", "vis")
    b.cyl((-1.32, -1.78, sz), (-1.32, -1.78, sz + 0.11), 0.045, "yr_navy", "vis")
    b.cyl((-1.05, -1.85, sz), (-1.05, -1.85, sz + 0.27), 0.065, "yr_white_cloth", "vis")
    _soft(spec, b, (-1.90, -1.85, sz + 0.10), (0.16, 0.13, 0.10), "yr_cream", e=0.6)
    b.box(-0.98, -0.74, -2.02, -1.70, sz, sz + 0.20, "yr_clear_bin", "vis")

    # mirror + towel bar on the loft wall, toward the entry
    tw = TOWELS
    b.box(X0, X0 + 0.008, tw["y0"] + 0.06, tw["y1"] - 0.06, 1.12, 1.78, "yr_white", "vis")
    b.box(X0 + 0.008, X0 + 0.011, tw["y0"] + 0.08, tw["y1"] - 0.08, 1.14, 1.76, "yr_mirror", "vis")
    zb = tw["z1"] - 0.08
    b.cyl((X0 + 0.06, tw["y0"] + 0.02, zb), (X0 + 0.06, tw["y1"] - 0.02, zb), 0.010, "yr_chrome", "vis")
    for y in (tw["y0"] + 0.02, tw["y1"] - 0.02):
        b.cyl((X0, y, zb), (X0 + 0.06, y, zb), 0.012, "yr_chrome", "vis")
    for yc, hy, z0, m in ((-1.10, 0.13, 0.36, "yr_gray_cloth"), (-0.86, 0.11, 0.50, "yr_charcoal")):
        _soft(spec, b, (X0 + 0.06, yc, (z0 + zb + 0.02) / 2), (0.022, hy, (zb + 0.02 - z0) / 2), m, e=0.3, n=6)
    b.box(X0, X0 + 0.08, tw["y0"], tw["y1"], tw["z0"], tw["z1"])                  # proxy: towels
    # pale green slides by the dresser
    for dx in (0.0, 0.11):
        _soft(spec, b, (-0.975 + dx, -1.33, 0.015), (0.045, 0.13, 0.015), "yr_sage", e=0.4, n=6)


def _closet_right(spec, w, rng, photos):
    b = Body(w, "closet_right")
    a1, ar, ay = ALCOVE["x1"], ALCOVE["right"], ALCOVE["y"]
    b.box(a1, ar, Y0, ay, 0, SOFFIT_Z, "yr_white", "col")                         # end wall at the alcove
    rd = RIGHT_DRESSERS
    xm = (rd["x0"] + rd["x1"]) / 2
    _dresser(spec, b, photos, rd["x0"] + 0.003, xm - 0.003, CLOSET_Y - 0.01, rd["h"])
    _dresser(spec, b, photos, xm + 0.003, rd["x1"], CLOSET_Y - 0.01, rd["h"])
    _rod_and_shelf(b, ar, X1)
    _clothes(spec, b, ar + 0.01, X1 - 0.02, (0.92, 1.24), ("yr_navy", "yr_black_cloth", "yr_charcoal", "yr_rust",
                                                           "yr_navy", "yr_khaki", "yr_black_cloth", "yr_royal",
                                                           "yr_gray_cloth"), rng)
    cc = CLOSET_CLOTHES
    _decal(spec, b, photos, "closet_right_clothes", _where(photos, "closet_right_clothes", (1.39, 0, 1.37)) *
           [1, 0, 1] + [0, cc["front"] + 0.005, 0], (0, 1, 0), crop_top=0.09)   # the photo's top is the shelf
    b.box(ar, X1, cc["back"], cc["front"], cc["right_z0"], SOFFIT_Z)               # proxy: clothes + shelf
    # white open cubby on the shelf (two bays, one shelf): supplies inside, clear bins on top
    sz, cx0, cx1, cy0, cy1 = SHELF_Z, 0.86, 1.80, Y0 + 0.02, -1.60
    cm, top = (cx0 + cx1) / 2, sz + 0.40
    for x in (cx0, cm - 0.009, cx1 - 0.018):
        b.box(x, x + 0.018, cy0, cy1, sz, top, "yr_white", "vis")
    for z in (sz, sz + 0.19, top - 0.018):
        b.box(cx0, cx1, cy0, cy1, z, z + 0.018, "yr_white", "vis")
    b.box(cx0 + 0.02, cx1 - 0.02, cy0, cy0 + 0.006, sz, top, "yr_white", "vis")
    z1 = sz + 0.208                                              # the upper bays' floor
    b.cyl((0.95, -1.75, z1), (0.95, -1.75, z1 + 0.15), 0.045, "yr_teal", "vis")       # bottles, bowl
    b.cyl((1.03, -1.78, z1), (1.03, -1.78, z1 + 0.11), 0.035, "yr_charcoal", "vis")
    b.cyl((1.16, -1.76, z1), (1.16, -1.76, z1 + 0.05), 0.09, "yr_navy", "vis")
    b.box(1.37, 1.48, -1.82, -1.72, z1, z1 + 0.14, "yr_mustard", "vis")                # soup boxes
    b.cyl((1.58, -1.76, z1), (1.58, -1.76, z1 + 0.17), 0.055, "yr_white_cloth", "vis")  # paper towels
    _soft(spec, b, (1.70, -1.78, z1 + 0.08), (0.06, 0.10, 0.08), "yr_clear_bin", e=0.6)
    _soft(spec, b, (1.00, -1.80, sz + 0.07), (0.10, 0.12, 0.05), "yr_cream", e=0.6)    # lower bays: towels
    b.box(1.40, 1.70, -1.95, -1.70, sz + 0.018, sz + 0.12, "yr_navy", "vis")
    b.box(0.90, 1.30, -2.02, -1.66, top, top + 0.15, "yr_clear_bin", "vis")            # bins + a cap on top
    b.box(1.36, 1.76, -2.02, -1.66, top, top + 0.14, "yr_clear_bin", "vis")
    b.cyl((0.82, -1.72, sz), (0.82, -1.72, sz + 0.20), 0.04, "yr_teal", "vis")
    _soft(spec, b, (1.98, -1.82, sz + 0.09), (0.12, 0.14, 0.09), "yr_black_cloth", e=0.6)

    # corner: duffel + a towel; wire cart with a tray at the bunk foot (proxies collide)
    cb, ct = CORNER_BAG, CART
    _soft(spec, b, ((cb["x0"] + X1) / 2, -1.42, 0.21), (0.14, 0.27, 0.21), "yr_black_cloth", e=0.55)
    _soft(spec, b, (1.98, -1.20, 0.36), (0.07, 0.09, 0.10), "yr_white_cloth", e=0.7)
    b.box(cb["x0"], X1, Y0, cb["y1"], 0, cb["h"])
    c = Body(w, "cart")
    for x in (ct["x0"] + 0.02, ct["x1"] - 0.02):
        for y in (ct["y0"] + 0.02, ct["y1"] - 0.02):
            c.cyl((x, y, 0.03), (x, y, ct["h"] - 0.04), 0.010, "yr_cart", "vis")
            _ell(c, (x, y, 0.025), 0.025, "yr_chair_black")
    for z in (0.12, 0.42):
        c.box(ct["x0"] + 0.01, ct["x1"] - 0.01, ct["y0"] + 0.01, ct["y1"] - 0.01, z, z + 0.012, "yr_cart", "vis")
    c.box(ct["x0"], ct["x1"], ct["y0"], ct["y1"], ct["h"] - 0.06, ct["h"] - 0.045, "yr_cart", "vis")
    c.box(ct["x0"] + 0.02, ct["x1"] - 0.02, ct["y0"] + 0.02, ct["y1"] - 0.02, ct["h"] - 0.045, ct["h"], "yr_tray",
          "vis")
    _soft(spec, c, ((ct["x0"] + ct["x1"]) / 2, (ct["y0"] + ct["y1"]) / 2, 0.23), (0.19, 0.11, 0.09), "yr_khaki",
          e=0.4)
    c.box(ct["x0"], ct["x1"], ct["y0"], ct["y1"], 0, ct["h"])                    # proxy
    # sneakers lined up in front of the dressers
    for k, x in enumerate((0.70, 0.92, 1.14, 1.36)):
        _shoe_pair(spec, b, x, -1.36, ("yr_white_cloth", "yr_black_cloth", "yr_white_cloth", "yr_charcoal")[k])


def _shoe_pair(spec, b, x, y, upper):
    for dx in (-0.055, 0.055):
        _soft(spec, b, (x + dx, y, 0.015), (0.045, 0.14, 0.015), "yr_sole", e=0.25, n=6)
        _soft(spec, b, (x + dx, y - 0.025, 0.058), (0.042, 0.11, 0.035), upper, e=0.5, n=6)


# ---------------------------------------------------------------------------- beds
def _end_frame(b, x0, x1, ya, yb, rungs, boards):
    """Slats between a bed's end posts (x0..x1 between the posts, ya..yb the frame's thickness)."""
    for z in rungs:
        b.box(x0, x1, ya + 0.025, yb - 0.025, z - 0.04, z + 0.04, "yr_wood", "col")
    for z0, z1 in boards:
        b.box(x0, x1, ya + 0.015, yb - 0.015, z0, z1, "yr_wood", "col")


def _deck(spec, b, x0, x1, y0, y1, z, post, sheet, tile=None):
    """Side + end rails, platform and mattress (soft-edged, under a sheet) for a bed deck whose rails
    top out at z. Returns the mattress top."""
    p = post
    b.box(x0 + 0.015, x0 + 0.055, y0 + p, y1 - p, z - 0.14, z, "yr_wood", "col")           # long rails
    b.box(x1 - 0.055, x1 - 0.015, y0 + p, y1 - p, z - 0.14, z, "yr_wood", "col")
    for ya in (y0 + 0.015, y1 - 0.055):
        b.box(x0 + p, x1 - p, ya, ya + 0.04, z - 0.14, z, "yr_wood", "col")
    b.box(x0 + 0.055, x1 - 0.055, y0 + p, y1 - p, z - 0.09, z - 0.07, "yr_maple_dark", "vis")
    mx0, mx1, my0, my1, mz0, mz1 = x0 + 0.06, x1 - 0.06, y0 + p + 0.01, y1 - p - 0.01, z - 0.07, z + 0.10
    b.box(mx0, mx1, my0, my1, mz0, mz1)                                                   # proxy
    _soft(spec, b, ((mx0 + mx1) / 2, (my0 + my1) / 2, (mz0 + mz1) / 2), ((mx1 - mx0) / 2, (my1 - my0) / 2,
                                                                          (mz1 - mz0) / 2), sheet, e=0.12, tile=tile)
    return mz1


def _loft(spec, w, photos, tiles):
    lf, ld = LOFT, LOFT_DESK
    x0, x1, y0, y1, p = lf["x0"], lf["x1"], lf["y0"], lf["y1"], lf["post"]
    b = Body(w, "loft")
    for xa in (x0, x1 - p):
        for ya in (y0, y1 - p):
            b.box(xa, xa + p, ya, ya + p, 0, lf["h"], "yr_wood", "col")
    for ya in (y0, y1 - p):                                       # end frames: rung ladders under the deck
        _end_frame(b, x0 + p, x1 - p, ya, ya + p, (0.92, 1.08, 1.24), ((1.86, 1.98),))
    dz = 1.54                                                     # rail top
    top = _deck(spec, b, x0, x1, y0, y1, dz, p, "yr_sheet_loft")
    b.box(X0, X0 + 0.012, y0 + p, y1 - p, 1.42, 2.45, "yr_wall_tackboard", "vis")         # tackboard lining
    # rumpled white duvet over a gray-blue sheet, pillow at the window end
    tl = tiles.get("bedding_loft")
    _soft(spec, b, (-1.57, 0.30, top + 0.035), (0.42, 0.78, 0.04), "yr_bedding_loft", e=0.35, yaw=0.04, tile=tl)
    _soft(spec, b, (-1.66, 0.75, top + 0.07), (0.30, 0.26, 0.06), "yr_bedding_loft", e=0.6, yaw=0.3, tile=tl)
    _soft(spec, b, (-1.50, -0.12, top + 0.06), (0.26, 0.20, 0.05), "yr_bedding_loft", e=0.6, yaw=-0.2, tile=tl)
    _soft(spec, b, (-1.60, 1.33, top + 0.05), (0.30, 0.13, 0.06), "yr_pillow", e=0.4)
    # room-side guard rail along the deck, on two uprights
    b.box(x1 - 0.06, x1 - 0.025, y0 + p, y1 - p, lf["top"] + 0.10, lf["rail"], "yr_wood", "col")
    for y in (0.15, 0.85):
        b.box(x1 - 0.06, x1 - 0.025, y - 0.035, y + 0.035, dz, lf["top"] + 0.10, "yr_wood", "col")

    # the long desk under it: two tops on a shared pedestal + end panels
    zt = ld["z1"] - 0.035
    for ya, yb in ((ld["y0"], 0.97), (0.975, ld["y1"])):
        b.box(ld["x0"], ld["x1"], ya, yb, zt, ld["z1"], "yr_wood", "col")
    b.box(ld["x0"], ld["x1"] - 0.02, ld["y0"], ld["y0"] + 0.025, 0, zt, "yr_wood", "col")
    b.box(ld["x0"], ld["x1"] - 0.02, ld["y1"] - 0.025, ld["y1"], 0, zt, "yr_wood", "col")
    b.box(ld["x0"], ld["x0"] + 0.02, ld["y0"], ld["y1"], 0.35, zt, "yr_wood", "col")          # modesty panel
    py0, py1, xf = 0.55, 0.95, ld["x1"] - 0.03                    # 3-drawer pedestal facing the room
    b.box(ld["x0"] + 0.02, xf - 0.02, py0, py1, 0, zt, "yr_wood", "col")
    b.box(xf - 0.022, xf - 0.02, py0, py1, 0.0, 0.70, "yr_shadow", "vis")
    for z0, z1 in ((0.06, 0.30), (0.305, 0.545), (0.55, zt - 0.01)):
        b.box(xf - 0.02, xf, py0 + 0.01, py1 - 0.01, z0, z1, "yr_wood", "vis")
        yc = (py0 + py1) / 2
        b.box(xf, xf + 0.002, yc - 0.07, yc + 0.07, z1 - 0.032, z1 - 0.016, "yr_maple_dark", "vis")
    # desk things: two monitors, laptop, keyboard, mouse pads, lamp, a ball underneath
    z = ld["z1"]
    # the monitors: the photo of that wall (bottom edge on the desk top), else modeled ones
    if not _decal(spec, b, photos, "desk_monitors", _where(photos, "desk_monitors", (-1.95, 0.52, 1.09)) * [0, 1, 1]
                  + [-1.95, 0, 0], (1, 0, 0)):
        for yc in (0.05, 0.80):
            b.box(-2.00, -1.95, yc - 0.10, yc + 0.10, z, z + 0.01, "yr_chair_black", "vis")
            b.box(-1.99, -1.97, yc - 0.02, yc + 0.02, z, z + 0.12, "yr_chair_black", "vis")
            b.box(-1.995, -1.965, yc - 0.31, yc + 0.31, z + 0.11, z + 0.46, "yr_chair_black", "vis")
            b.box(-1.966, -1.964, yc - 0.295, yc + 0.295, z + 0.125, z + 0.445, "yr_screen_off", "vis")
    _laptop(spec, b, "loft", -1.50, 0.05, z, yaw=0.10, screen="yr_desk_laptop" if "desk_laptop" in photos else None)
    b.box(-1.82, -1.66, 0.48, 0.92, z, z + 0.018, "yr_chair_black", "vis")             # keyboard
    b.box(-1.85, -1.38, -0.20, 0.42, z, z + 0.003, "yr_mousepad", "vis")
    b.box(-1.85, -1.50, 0.50, 1.10, z, z + 0.003, "yr_mousepad", "vis")
    b.cyl((-1.98, 1.35, z), (-1.98, 1.35, z + 0.02), 0.07, "yr_fan", "vis")              # LED desk lamp
    b.cyl((-1.98, 1.35, z), (-1.98, 1.35, z + 0.45), 0.012, "yr_fan", "vis")
    b.box(-1.98, -1.75, 1.33, 1.37, z + 0.43, z + 0.46, "yr_fan", "vis")
    b.cyl((-1.40, -0.35, z), (-1.40, -0.35, z + 0.20), 0.035, "yr_teal", "vis")         # bottle
    _ell(b, (-1.90, -0.30, 0.11), 0.11, "yr_ball")


def _laptop(spec, b, name, x, y, z, yaw, screen=None):
    """Open laptop: base on the desk, screen tilted back (lit; the `screen` photo material if given),
    facing direction yaw."""
    f = np.array([cos(yaw), sin(yaw), 0.0])
    r = np.array([sin(yaw), -cos(yaw), 0.0])
    c = np.array([x, y, z])
    _beam(b, c - 0.16 * r + [0, 0, 0.008], c + 0.16 * r + [0, 0, 0.008], 0.22, 0.016, f, "yr_laptop", "vis")
    hinge = c - 0.11 * f + [0, 0, 0.016]
    up = -0.30 * f + [0, 0, 1]
    up /= np.linalg.norm(up)
    mid = hinge + 0.105 * up
    _beam(b, mid - 0.16 * r, mid + 0.16 * r, 0.21, 0.008, up, "yr_laptop", "vis")
    _beam(b, mid - 0.15 * r + 0.0045 * f, mid + 0.15 * r + 0.0045 * f, 0.19, 0.002, up, "yr_screen_on", "vis")
    if screen:                       # the user's right is -r; the quad's front faces the user (+f)
        _quad(spec, b, f"laptop_{name}", mid + 0.15 * r - 0.095 * up + 0.006 * f, -0.30 * r, 0.19 * up, screen)


def _fan(spec, b, c, face, mat="yr_fan"):
    """Small round white fan, its grille facing direction `face` (unit xy)."""
    c, f = np.asarray(c, float), np.array([*face, 0.0])
    yaw = np.arctan2(f[1], f[0])
    _soft(spec, b, c, (0.06, 0.10, 0.10), mat, e=0.7, yaw=yaw)
    b.cyl(c + 0.04 * f, c + 0.065 * f, 0.105, mat, "vis")
    b.cyl(c + 0.065 * f, c + 0.067 * f, 0.03, "yr_charcoal", "vis")


def _bunk(spec, w, photos, tiles):
    bk = BUNK
    x0, x1, y0, y1, p = bk["x0"], bk["x1"], bk["y0"], bk["y1"], bk["post"]
    b = Body(w, "bunk")
    for xa in (x0, x1 - p):
        for ya in (y0, y1 - p):
            b.box(xa, xa + p, ya, ya + p, 0, bk["h"], "yr_wood", "col")
    for ya in (y0, y1 - p):                                       # end frames: rungs between the decks
        _end_frame(b, x0 + p, x1 - p, ya, ya + p, (0.98, 1.16), ((1.80, 1.90),))
    lo = _deck(spec, b, x0, x1, y0, y1, 0.74, p, "yr_bedding_bunk_lower", tiles.get("bedding_bunk_lower"))
    hi = _deck(spec, b, x0, x1, y0, y1, 1.52, p, "yr_sheet_gray")
    b.box(X1 - 0.012, X1, y0 + p, y1 - p, 1.42, 2.45, "yr_wall_tackboard", "vis")         # tackboard lining
    # lower: navy clothes heap + a pillow
    for c, r, m, yaw in (((1.60, 0.42, lo + 0.03), (0.24, 0.30, 0.04), "yr_blanket_navy", 0.3),
                         ((1.74, 0.66, lo + 0.04), (0.14, 0.16, 0.04), "yr_royal", -0.4),
                         ((1.52, 0.18, lo + 0.03), (0.12, 0.18, 0.03), "yr_black_cloth", 0.8),
                         ((1.62, 1.40, lo + 0.05), (0.30, 0.13, 0.06), "yr_white_cloth", 0.0)):
        _soft(spec, b, c, r, m, e=0.6, yaw=yaw)
    # upper: rumpled chevron comforter, a navy hoodie, pillow
    tile = tiles.get("bedding_bunk_upper")
    _soft(spec, b, (1.63, 0.45, hi + 0.04), (0.44, 0.82, 0.045), "yr_bedding_bunk_upper", e=0.3, tile=tile)
    _soft(spec, b, (1.70, 0.90, hi + 0.09), (0.34, 0.32, 0.07), "yr_bedding_bunk_upper", e=0.6, tile=tile, yaw=0.4)
    _soft(spec, b, (1.55, 0.05, hi + 0.08), (0.30, 0.22, 0.06), "yr_bedding_bunk_upper", e=0.6, tile=tile, yaw=-0.3)
    _soft(spec, b, (1.78, 1.02, hi + 0.16), (0.16, 0.20, 0.06), "yr_navy", e=0.6, yaw=0.5)
    _soft(spec, b, (1.62, 1.42, hi + 0.06), (0.30, 0.13, 0.06), "yr_pillow", e=0.4)
    # room-side guard rail on the upper deck, on two uprights
    b.box(x0 + 0.02, x0 + 0.055, y0 + p, y1 - p, bk["top"] + 0.06, bk["rail"], "yr_wood", "col")
    for y in (0.20, 0.95):
        b.box(x0 + 0.02, x0 + 0.055, y - 0.035, y + 0.035, 1.52, bk["top"] + 0.06, "yr_wood", "col")
    # white fan clamped on the rail at the foot, gray caddy hanging on the rail near the head
    fy = -0.10
    b.box(x0 + 0.01, x0 + 0.07, fy - 0.035, fy + 0.035, bk["rail"] - 0.03, bk["rail"] + 0.02, "yr_chair_black", "vis")
    b.cyl((x0 + 0.04, fy, bk["rail"] + 0.02), (x0 + 0.04, fy, bk["rail"] + 0.07), 0.025, "yr_fan", "vis")
    _fan(spec, b, (x0 + 0.04, fy, bk["rail"] + 0.17), (-1, 0))
    _soft(spec, b, (x0 - 0.025, 1.24, 1.40), (0.035, 0.16, 0.12), "yr_charcoal", e=0.25)
    # sneakers under the lower bunk
    for k, y in enumerate((0.05, 0.40, 0.75)):
        _shoe_pair(spec, b, 1.45, y, ("yr_white_cloth", "yr_black_cloth", "yr_white_cloth")[k])

    # pennants, pinned cards and a poster above the upper bunk: the photos where the manifest puts
    # them, else stand-ins
    xw = X1 - 0.014
    for (yc, zc, m) in ((0.82, 2.26, "yr_white_cloth"), (0.90, 2.18, "yr_mustard"), (0.83, 2.08, "yr_red"),
                        (0.92, 2.32, "yr_white_cloth")):
        b.box(xw - 0.002, xw, yc - 0.035, yc + 0.035, zc - 0.045, zc + 0.045, m, "vis")
    if not _posters(spec, b, photos):
        for k, yc in enumerate((1.07, 0.64)):                     # navy pennants with a gold edge
            _pennant(spec, b, f"pennant{k}", xw, yc + 0.08, yc - 0.08, 2.42, 1.98, "yr_gold")
            _pennant(spec, b, f"pennant{k}_in", xw - 0.001, yc + 0.065, yc - 0.065, 2.405, 2.03, "yr_navy")
        b.box(xw - 0.004, xw, 0.06, 0.36, 1.96, 2.40, "yr_black_cloth", "vis")
        b.box(xw - 0.005, xw - 0.004, 0.12, 0.30, 2.08, 2.32, "yr_rust", "vis")


def _posters(spec, b, photos):
    """Every poster_* photo, just in front of the wall its manifest entry hangs it on. Returns how
    many were placed."""
    return _place(spec, b, photos, [k for k in sorted(photos) if k.startswith("poster_")], on_wall=True)


def _place(spec, b, photos, keys, on_wall=False):
    """Photos as decals at the center and facing their manifest entry gives ("center ~ (x, y, z)",
    "facing +-x/y"): snapped 16 mm in front of the room wall they face away from (over the tackboard)
    if on_wall, else 3 mm in front of the given center. Returns how many were placed."""
    n = 0
    for key in keys:
        where = photos[key].get("where", "")
        c, f = _CENTER.search(where), _FACING.search(where)
        if not (c and f):
            continue
        c = np.array([float(v) for v in c.groups()])
        axis, sign = "xy".index(f.group(2)), 1 if f.group(1) == "+" else -1
        normal = np.zeros(3)
        normal[axis] = sign
        c[axis] = (X0, X1, Y0, Y1)[2 * axis + (sign < 0)] + sign * 0.016 if on_wall else c[axis] + sign * 0.003
        n += _decal(spec, b, photos, key, c, normal)
    return n


# ---------------------------------------------------------------------------- window desk + wall
def _window_desk(spec, w):
    wk = WINDOW_DESK
    x0, x1, y0, y1 = wk["x0"], wk["x1"], wk["y0"], wk["y1"]
    b = Body(w, "window_desk")
    zt = wk["z1"] - 0.035
    b.box(x0, x1, y0, y1, zt, wk["z1"], "yr_wood", "col")
    px1 = x0 + 0.40                                               # 3-drawer pedestal on the -x side
    b.box(x0 + 0.02, px1, y0 + 0.03, y1 - 0.02, 0, zt, "yr_wood", "col")
    b.box(x0 + 0.03, px1 - 0.01, y0 + 0.028, y0 + 0.03, 0.0, 0.70, "yr_shadow", "vis")
    for z0, z1 in ((0.06, 0.30), (0.305, 0.545), (0.55, zt - 0.01)):
        b.box(x0 + 0.03, px1 - 0.01, y0 + 0.01, y0 + 0.028, z0, z1, "yr_wood", "vis")
        xc = (x0 + px1) / 2
        b.box(xc - 0.07, xc + 0.07, y0 + 0.008, y0 + 0.01, z1 - 0.032, z1 - 0.016, "yr_maple_dark", "vis")
    b.box(x1 - 0.025, x1, y0 + 0.03, y1 - 0.02, 0, zt, "yr_wood", "col")           # leg panel
    b.box(px1, x1 - 0.025, y1 - 0.04, y1 - 0.02, 0.35, zt, "yr_wood", "col")       # modesty panel
    z = wk["z1"]
    _laptop(spec, b, "window", 0.55, 1.42, z, yaw=-pi / 2 - 0.10)
    b.cyl((0.16, 1.70, z), (0.16, 1.70, z + 0.02), 0.07, "yr_fan", "vis")          # little white desk fan
    b.cyl((0.16, 1.72, z + 0.02), (0.16, 1.72, z + 0.12), 0.02, "yr_fan", "vis")
    _fan(spec, b, (0.16, 1.70, z + 0.22), (0.2, -1))
    b.cyl((0.82, 1.62, z), (0.82, 1.62, z + 0.10), 0.04, "yr_red", "vis")           # cup
    b.box(0.30, 0.37, 1.25, 1.40, z, z + 0.008, "yr_chair_black", "vis")            # phone

    # by the window: white tower fan, globe floor lamp, small black heater (one proxy)
    wc = WINDOW_CLUTTER
    s = Body(w, "window_clutter")
    _soft(spec, s, (-0.865, 1.73, 0.02), (0.10, 0.10, 0.02), "yr_fan", e=0.5)
    _soft(spec, s, (-0.865, 1.73, 0.52), (0.065, 0.07, 0.48), "yr_fan", e=0.3)
    s.box(-0.88, -0.85, 1.655, 1.662, 0.25, 0.88, "yr_charcoal", "vis")
    s.cyl((-0.45, 1.74, 0), (-0.45, 1.74, 0.02), 0.14, "yr_fan", "vis")
    s.cyl((-0.45, 1.74, 0.02), (-0.45, 1.74, 1.34), 0.012, "yr_fan", "vis")
    _ell(s, (-0.45, 1.74, 1.50), 0.17, "yr_lamp_globe", shadow=False)
    _soft(spec, s, (-0.62, 1.70, 0.24), (0.07, 0.10, 0.24), "yr_chair_black", e=0.3)
    s.box(wc["x0"], wc["x1"], wc["y0"], WINDOW["sill_y"], 0, wc["h"])            # proxy
    # suitcase + red bag by the bunk head
    bh = BUNK_HEAD_BAGS
    xc, yc = (bh["x0"] + bh["x1"]) / 2, (bh["y0"] + WINDOW["sill_y"]) / 2
    _soft(spec, s, (xc, yc, 0.35), (0.09, 0.14, 0.31), "yr_black_cloth", e=0.15)
    for y in (yc - 0.10, yc + 0.10):
        _ell(s, (xc, y, 0.025), 0.025, "yr_chair_black")
    _soft(spec, s, (xc, yc, 0.76), (0.10, 0.18, 0.10), "yr_red", e=0.6, yaw=0.2)
    s.box(bh["x0"], bh["x1"], bh["y0"], Y1, 0, bh["h"])                           # proxy


def _backpack(spec, w):
    bp = BACKPACK
    b = Body(w, "backpack")
    cx, cy = (bp["x0"] + bp["x1"]) / 2, (bp["y0"] + bp["y1"]) / 2
    _soft(spec, b, (cx - 0.01, cy, 0.20), (0.11, 0.15, 0.20), "yr_black_cloth", e=0.4, yaw=0.1)
    _soft(spec, b, (cx + 0.10, cy + 0.01, 0.13), (0.04, 0.11, 0.10), "yr_charcoal", e=0.4, yaw=0.1)
    for dy in (-0.07, 0.07):
        _beam(b, (cx - 0.13, cy + dy, 0.05), (cx - 0.13, cy + dy, 0.33), 0.05, 0.015, (0, 1, 0), "yr_charcoal", "vis")
    b.box(bp["x0"], bp["x1"], bp["y0"], bp["y1"], 0, bp["h"])                    # proxy


# ---------------------------------------------------------------------------- chairs
def _chair(spec, w, name, x, y, yaw):
    """Navy task chair as a free body (~8.8 kg), built facing +x in its own frame. Collision: three
    low-friction caster spheres (priority 1, so their friction beats the carpet's and the chair rolls),
    a base disc held clear of the floor, the gas lift, the seat and the back."""
    body = w.b.add_body(name=name, pos=[x, y, 0], quat=[cos(yaw / 2), 0, 0, sin(yaw / 2)])
    body.add_freejoint(name=f"{name}_free")
    b = _local(body)
    rc, vc = 0.027, -0.072                       # caster triangle centered under the COM (equal loads)
    for k in range(3):
        a = pi / 3 + 2 * pi * k / 3
        _ell(b, (vc + 0.25 * cos(a), -0.25 * sin(a), rc), rc, "yr_chair_black", "proxy", mass=0.1,
             friction=[0.08, 0.005, 0.0001], priority=1)
    b.cyl((0, 0, 0.045), (0, 0, 0.09), 0.26, "yr_chair_black", "proxy", mass=1.5)
    for k in range(5):
        a = 2 * pi * k / 5 + 0.3
        ca, sa = cos(a), sin(a)
        _beam(b, (0.03 * ca, 0.03 * sa, 0.088), (0.25 * ca, 0.25 * sa, 0.060), 0.045, 0.03, (-sa, ca, 0),
              "yr_chair_black", "vis")
        _ell(b, (0.26 * ca, 0.26 * sa, rc), rc, "yr_chair_black")
    b.cyl((0, 0, 0.09), (0, 0, 0.40), 0.025, "yr_chrome", "col", mass=1.0)
    b.box(-0.245, 0.205, -0.235, 0.235, 0.395, 0.46, "yr_chair_seat", "proxy", mass=4.0)
    _soft(spec, b, (-0.02, 0, 0.405), (0.20, 0.20, 0.015), "yr_chair_black", e=0.3)
    _soft(spec, b, (-0.02, 0, 0.44), (0.225, 0.235, 0.035), "yr_chair_seat", e=0.3)
    # slotted back shell, tilted back 0.12 rad, on a curved spine
    tilt = 0.12
    ub = np.array([-sin(tilt), 0, cos(tilt)])
    base = np.array([-0.235, 0, 0.50])

    def B(u, s, off=0.0):
        return base + s * ub + [off, u, 0]

    _beam(b, B(-0.22, 0.30), B(0.22, 0.30), 0.44, 0.03, ub, "yr_chair_black", "proxy", mass=2.0)
    for s, hh in ((0.11, 0.12), (0.22, 0.045), (0.29, 0.045), (0.36, 0.045), (0.46, 0.08)):
        _beam(b, B(-0.22, s), B(0.22, s), hh, 0.022, ub, "yr_chair_black", "vis")
    for u in (-0.215, 0.215):
        _beam(b, B(u, 0.05), B(u, 0.50), 0.02, 0.024, (0, 1, 0), "yr_chair_black", "vis")
    _beam(b, (-0.12, 0, 0.41), B(0, 0.12, -0.02), 0.045, 0.02, (0, 1, 0), "yr_chrome", "vis")


# ---------------------------------------------------------------------------- door + fridge
def _fronts(spec, w, photos):
    """The parametric door and fridge, with their photo fronts when the manifest has them."""
    d = door(w)
    x0, x1, yd, h = DOOR["x0"], DOOR["x1"], DOOR["y"], DOOR["h"]
    # the door photo over the leaf (its paint recolored to DOOR_RGBA in _photos); the modeled closer
    # moves onto the photo's (u 0.20..0.58, v 0.003..0.042) and wears it, red label and all
    lw, lh = x1 - x0 - 0.003, h - 0.012
    if _decal(spec, d, photos, "door_front", ((x0 + x1) / 2, yd + 0.0015, (0.012 + h) / 2), (0, 1, 0),
              size=(lw, lh)):
        (u0, v0), (u1, v1) = (0.20, 0.003), (0.58, 0.042)
        cx0, cx1, cz0, cz1 = x1 - u1 * lw, x1 - u0 * lw, h - v1 * lh, h - v0 * lh
        closer = next(g for g in d.b.geoms if g.material == "yr_closer")
        closer.pos = [(cx0 + cx1) / 2 - x1, 0.0275, (cz0 + cz1) / 2]
        closer.size = [(cx1 - cx0) / 2, 0.0275, (cz1 - cz0) / 2]
        _quad(spec, d, "door_closer", (cx1, yd + 0.0555, cz0), (cx0 - cx1, 0, 0), (0, 0, cz1 - cz0),
              "yr_door_front", uv=((u0, v1), (u1, v1), (u1, v0), (u0, v0)))
    body, _ = fridge(w, microwave_front="microwave_front" not in photos)
    spec.geom("microwave").material = "yr_microwave"
    f, mw = FRIDGE, MICROWAVE
    face = f["front"] + f["door_t"]
    # the sticker + logo band is the fixed top section of our two-part door; the microwave front
    c = _where(photos, "fridge_front", ((f["x0"] + f["x1"]) / 2, 0, f["split"] + 0.13))
    _decal(spec, body, photos, "fridge_front", (c[0], face + 0.0015, (f["split"] + 0.006 + f["h"] - 0.004) / 2),
           (0, 1, 0), size=(photos.get("fridge_front", {}).get("size_m", (0, 0))[0], f["h"] - f["split"] - 0.01))
    _decal(spec, body, photos, "microwave_front", ((f["x0"] + f["x1"]) / 2, mw["front"] + 0.0015,
                                                   f["h"] + 0.003 + mw["h"] / 2), (0, 1, 0),
           size=(f["x1"] - f["x0"], mw["h"]))


# ---------------------------------------------------------------------------- lights + cameras
def _lights(spec):
    wb = spec.worldbody
    spot, directional = mujoco.mjtLightType.mjLIGHT_SPOT, mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    lx, ly = LIGHT["x"], LIGHT["y"]
    # the ceiling fixture: the room's main light, casts the shadows
    wb.add_light(name="ceiling_light", type=spot, pos=[lx, ly, CEIL_Z - 0.08], dir=[0, 0, -1],
                 diffuse=[0.80, 0.76, 0.68], specular=[0.15, 0.15, 0.14], ambient=[0.18, 0.175, 0.165],
                 attenuation=[1, 0, 0.03], cutoff=86, exponent=1, castshadow=True)
    # its light bounced off the floor and walls: lifts the ceiling, bed undersides and closets
    wb.add_light(name="ceiling_bounce", type=spot, pos=[lx, ly, 0.10], dir=[0, 0, 1],
                 diffuse=[0.72, 0.70, 0.66], specular=[0, 0, 0], attenuation=[1, 0, 0.01], cutoff=89,
                 exponent=0, castshadow=False)
    wb.add_light(name="room_fill", type=directional, pos=[0, 0, 3], dir=[0.30, 0.40, -0.87],
                 diffuse=[0.14, 0.14, 0.15], specular=[0.02, 0.02, 0.02], castshadow=False)
    # the night outside: a dim blue glow through the window (stays on with the switch OFF)
    wb.add_light(name="window_glow", type=spot, pos=[0.0, Y1 - 0.10, 2.0], dir=[0, -1, -0.5],
                 diffuse=[0.08, 0.10, 0.17], specular=[0.02, 0.02, 0.04], ambient=[0.012, 0.014, 0.025],
                 attenuation=[1, 0, 0.05], cutoff=80, exponent=2, castshadow=False)
    spec.visual.headlight.ambient = [0.035, 0.035, 0.04]
    spec.visual.headlight.diffuse = [0.08, 0.08, 0.08]
    spec.visual.headlight.specular = [0.02, 0.02, 0.02]
    spec.stat.extent = 4.5
    spec.stat.center = [0.0, 0.0, 1.1]
    spec.visual.map.shadowclip = 0.9
    spec.visual.map.znear = 0.005
    spec.visual.global_.fovy = 60      # default free camera: the room is small


# ---------------------------------------------------------------------------- entry points
def build_room(spec: mujoco.MjSpec) -> None:
    photos, tiles = _materials(spec)
    rng = np.random.default_rng(3)
    w = Body(spec.worldbody)
    _shell(w)
    _ceiling(w)
    _window(spec, w, tiles)
    _closet_left(spec, w, rng, photos)
    _closet_right(spec, w, rng, photos)
    _loft(spec, w, photos, tiles)
    _bunk(spec, w, photos, tiles)
    _window_desk(spec, w)
    _backpack(spec, w)
    for name, (dx, dy, yaw) in CHAIR_POSE.items():
        x, y = CHAIRS[name]
        _chair(spec, w, name, x + dx, y + dy, yaw)
    _fronts(spec, w, photos)
    # any other photo the manifest places (e.g. shelves_left), where it says
    _place(spec, w, photos, sorted(k for k in set(photos) - _USED_PHOTOS if not k.startswith("poster_")))
    switch(spec, w)
    props(w)
    w.site("robot_spawn", (*LAYOUT["robot_spawn"], 0.0), 0.03)
    _lights(spec)
    cameras(w)


def sync_lights(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """The ceiling light (+ its bounce and fill), lens glow and floor lamp follow the wall switch."""
    on = data.joint("light_switch").qpos[0] > 0
    for name in ("ceiling_light", "ceiling_bounce", "room_fill"):
        model.light(name).active = on
    for name, (e_on, e_off) in _EMISSION.items():
        model.material(name).emission = e_on if on else e_off
