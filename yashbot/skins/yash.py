"""Yash skin for the Unitree G1: his face, hair, yellow BRAZIL jersey and foam slides.

Purely visual. New geoms are contype=0, conaffinity=0, group 2 and massless; the recolors only
give existing visual geoms a new material. Masses, inertias, contacts and trajectories stay
identical to the plain G1 (tests/test_skin.py checks this).

Upper-body positions are in the torso_link frame (x forward, y left, z up). The G1's head is a
mesh on torso_link, so the face, hair and collar all hang off that one body.

The textures in assets/yash/ are generated once from the reference selfie:
    .venv/bin/python -m yashbot.skins.yash path/to/IMG_1877.png
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .slides import FOAM, slide_mesh

ASSETS = Path(__file__).resolve().parents[2] / "assets" / "yash"

# Colors sampled from the photo (sRGB 0-255).
JERSEY = (228, 225, 161)   # pastel yellow
GREEN = (66, 96, 82)       # dark green lettering (photo median 91,108,97 in bright light)
CREAM = (238, 236, 200)    # lettering outline
COLLAR = (131, 161, 151)   # sage-green ribbed collar
HAIR = (38, 29, 25)        # dark brown, almost black

VISUAL = dict(contype=0, conaffinity=0, group=2, density=0, mass=0)

# --- face: an oval patch over the G1's open face ring and visor ----------------------------------
FACE_OVAL = (662, 1247, 200, 255)  # center x, y and half-width, half-height (px) in IMG_1877.png
FACE_A, FACE_B, FACE_ZC = 0.0533, 0.068, 0.378  # half-width (y), half-height (z), center z (m)


def _face_depth(y, dz):
    # Curved around the head, >= 3 mm in front of the face ring (raycast-checked). Above z ~0.424
    # the forehead tucks under the visor, which the fringe then covers.
    return 0.0622 - 4.0 * y**2


# --- jersey decals: patches that follow the torso shell ------------------------------------------
def _torso_poly(c):
    # Polynomial fit (raycast) of the torso shell's outward distance |x| around (y=0, z=zc), plus
    # 3.5 mm. Fit residual < 3 mm, counting the raised UNITREE logo the decals cover.
    def depth(y, dz):
        return (c[0] + c[1] * dz + c[2] * dz**2 + c[3] * dz**3 + c[4] * y**2 + c[5] * y**4
                + c[6] * y**2 * dz + 0.0035)
    return depth


CHEST = dict(a=0.078, b=0.032, zc=0.218,
             depth=_torso_poly([0.0791, -0.1718, -2.763, -47.3877, -1.1588, -143.1414, 13.3076]))
BACK = dict(a=0.077, b=0.100, zc=0.165,
            depth=_torso_poly([0.0649, 0.0678, -0.4362, -4.9821, 0.0945, -141.1039, -2.4813]))

# --- hair: (pos, half-sizes, euler xyz deg) ellipsoids --------------------------------------------
HAIR_BLOBS = [
    ((-0.010, 0.000, 0.450), (0.075, 0.075, 0.080), (0, 0, 0)),     # mop, fills the hollow head
    ((0.068, 0.024, 0.447), (0.015, 0.044, 0.025), (0, 0, 28)),     # bangs wrapping the visor
    ((0.068, -0.024, 0.447), (0.015, 0.044, 0.025), (0, 0, -28)),
    ((0.078, 0.000, 0.468), (0.008, 0.054, 0.020), (32, 0, -8)),    # the fringe: sheets swooping
    ((0.086, -0.020, 0.442), (0.006, 0.044, 0.015), (45, 0, -12)),  # down to his right
    ((0.082, -0.046, 0.427), (0.005, 0.026, 0.009), (62, 0, -18)),  # tip
    ((-0.035, 0.010, 0.528), (0.006, 0.006, 0.020), (15, -35, 0)),  # cowlick
]

COLLAR_RING = dict(pos=(-0.004, 0.0, 0.290), rx=0.056, ry=0.074, tube=0.008, height=0.012,
                   tilt=0.15)  # radians, front lower


def _load_texture(spec, name, png, **material):
    img = Image.open(ASSETS / png).convert("RGB")
    tx = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D,
                          width=img.width, height=img.height, nchannel=3)
    tx.data = img.tobytes()
    spec.add_material(name=name, textures=["", name], **material)


def _add_mesh_geom(spec, body, name, vert, face, material, texcoord=None, **geom):
    mesh = spec.add_mesh(name=name)
    mesh.uservert = np.asarray(vert, float).ravel().tolist()
    mesh.userface = np.asarray(face, int).ravel().tolist()
    if texcoord is not None:
        mesh.usertexcoord = np.asarray(texcoord, float).ravel().tolist()
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, material=material,
                  **VISUAL, **geom)


def _patch(spec, body, name, a, b, zc, depth, back=False, oval=False, n=24):
    """Textured mesh patch over |y| <= a, |z - zc| <= b on the front (or back) of `body`;
    depth(y, dz) is its outward distance from x=0. oval=True keeps only the inscribed ellipse."""
    s, t = np.meshgrid(np.linspace(-1, 1, n + 1), np.linspace(-1, 1, n + 1))
    if oval:  # squash the square grid onto the unit disk, so the mesh outline is the oval
        s, t = s * np.sqrt(1 - t**2 / 2), t * np.sqrt(1 - s**2 / 2)
    sign = -1 if back else 1
    y, dz = a * s, b * t
    vert = np.stack([sign * depth(y, dz), y, zc + dz], -1).reshape(-1, 3)
    # image left->right runs along +y seen from the front, along -y seen from the back
    uv = np.stack([(1 + sign * s) / 2, (1 - t) / 2], -1).reshape(-1, 2)
    i = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)[:-1, :-1].ravel()
    face = np.concatenate([np.stack([i, i + 1, i + n + 2], -1), np.stack([i, i + n + 2, i + n + 1], -1)])
    if back:
        face = face[:, ::-1]  # keep normals pointing outward
    _add_mesh_geom(spec, body, name, vert, face, name, uv)


def _ring(rx, ry, tube, height, n=64, m=12):
    """Closed elliptical torus around z with an elliptical (tube x height) cross-section."""
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False),
                       np.linspace(0, 2 * np.pi, m, endpoint=False), indexing="ij")
    r = tube * np.cos(v)
    vert = np.stack([(rx + r) * np.cos(u), (ry + r) * np.sin(u), height * np.sin(v)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
    a, b = i * m + j, (i + 1) % n * m + j
    c, d = (i + 1) % n * m + (j + 1) % m, i * m + (j + 1) % m
    face = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    return vert, face


def _rgba(c):
    return [*(np.array(c) / 255), 1.0]


def apply(spec):
    torso = spec.body("torso_link")
    spec.add_material(name="yash_slide_foam", rgba=_rgba(FOAM), specular=.08, shininess=.18)
    sole, triangles = slide_mesh()
    for side, sign in (("left", 1), ("right", -1)):
        ankle = spec.body(f"{side}_ankle_roll_link")
        # Seat the black foot shell inside the foam. Only the visual STL is shortened
        # vertically. The ankle joint and four contact spheres stay at their stock poses.
        for geom in ankle.geoms:
            if geom.group == 2 and geom.meshname == ankle.name:
                spec.mesh(geom.meshname).scale = [1, 1, .65]
                geom.pos = [0, 0, .0095]
        _add_mesh_geom(spec, ankle, f"yash_slide_{side}", sole * [1, sign, 1],
                       triangles[:, ::sign], "yash_slide_foam")

    # Jersey: torso shell, the shoulders (as short sleeves), and the UNITREE lettering, which the
    # decals then cover. (Not spec.delete: in MuJoCo 4.1 that segfaults with the yash_room scan.)
    spec.add_material(name="yash_jersey", rgba=_rgba(JERSEY), specular=0.15, shininess=0.2)
    for body, meshes in [("torso_link", ("torso_link", "logo_link"))] + [
            (f"{s}_shoulder_{j}_link", (f"{s}_shoulder_{j}_link",))
            for s in ("left", "right") for j in ("pitch", "roll")]:
        for g in spec.body(body).geoms:
            if g.group == 2 and g.meshname in meshes:
                g.material = "yash_jersey"

    _load_texture(spec, "yash_brazil", "brazil.png", specular=0.15, shininess=0.2)
    _patch(spec, torso, "yash_brazil", **CHEST)
    _load_texture(spec, "yash_back", "back.png", specular=0.15, shininess=0.2)
    _patch(spec, torso, "yash_back", back=True, **BACK)

    spec.add_material(name="yash_collar", rgba=_rgba(COLLAR), specular=0.1, shininess=0.1)
    c = COLLAR_RING
    vert, face = _ring(c["rx"], c["ry"], c["tube"], c["height"])
    _add_mesh_geom(spec, torso, "yash_collar", vert, face, "yash_collar", pos=c["pos"],
                   quat=[np.cos(c["tilt"] / 2), 0, np.sin(c["tilt"] / 2), 0])

    _load_texture(spec, "yash_face", "face.png", specular=0.2, shininess=0.3, emission=0.4)
    _patch(spec, torso, "yash_face", FACE_A, FACE_B, FACE_ZC, _face_depth, oval=True)

    spec.add_material(name="yash_hair", rgba=_rgba(HAIR), specular=0.15, shininess=0.1)
    for k, (pos, size, euler) in enumerate(HAIR_BLOBS):
        q = np.zeros(4)
        mujoco.mju_euler2Quat(q, np.radians(euler), "xyz")
        torso.add_geom(name=f"yash_hair{k}", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, pos=pos,
                       size=size, quat=q, material="yash_hair", castshadow=False, **VISUAL)


# --- asset generation (run once; needs the photo and the Rockwell font that ships with macOS) -----
FONT = ("/System/Library/Fonts/Supplemental/Rockwell.ttc", 2)  # Rockwell Bold: slab, collegiate


def _lettering(text, arch=0.0):
    """Jersey lettering: dark green, cream outline, thin dark rim; optionally arched."""
    font = ImageFont.truetype(FONT[0], 200, index=FONT[1])
    l, t, r, b = font.getbbox(text, stroke_width=18)
    im = Image.new("RGB", (r - l + 8, b - t + 8), JERSEY)
    d = ImageDraw.Draw(im)
    for color, width in ((GREEN, 18), (CREAM, 12), (GREEN, 0)):
        d.text((4 - l, 4 - t), text, font=font, fill=color, stroke_width=width, stroke_fill=color)
    if arch:  # lift each column by a parabola: the middle letters ride highest
        a = np.asarray(im)
        lift = (arch * a.shape[0] * (1 - np.linspace(-1, 1, a.shape[1]) ** 2)).astype(int)
        out = np.full((a.shape[0] + lift.max(), a.shape[1], 3), JERSEY, np.uint8)
        for col, dy in enumerate(lift):
            out[lift.max() - dy:lift.max() - dy + a.shape[0], col] = a[:, col]
        im = Image.fromarray(out)
    return im


def _place(canvas, im, box, condense=0.8):
    """Paste `im` centered in box=(x0, y0, x1, y1) of `canvas`, squashed horizontally."""
    x0, y0, x1, y1 = box
    k = min((x1 - x0) / (im.width * condense), (y1 - y0) / im.height)
    im = im.resize((round(im.width * condense * k), round(im.height * k)), Image.LANCZOS)
    canvas.paste(im, ((x0 + x1 - im.width) // 2, (y0 + y1 - im.height) // 2))


def make_assets(photo):
    """Write face.png, brazil.png and back.png to assets/yash/ from the reference selfie."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    cx, cy, ax, ay = FACE_OVAL
    face = Image.open(photo).convert("RGB").crop((cx - ax, cy - ay, cx + ax, cy + ay))
    oval = Image.new("L", face.size, 0)
    ImageDraw.Draw(oval).ellipse((-3, -3, face.width + 2, face.height + 2), fill=255)
    # the mesh outline does the cropping; filling outside the oval keeps edge filtering dark
    Image.composite(face, Image.new("RGB", face.size, HAIR), oval).save(ASSETS / "face.png", optimize=True)

    def decal(a, b, height):  # canvas with the patch's aspect ratio
        return Image.new("RGB", (round(height * a / b), height), JERSEY)

    chest = decal(CHEST["a"], CHEST["b"], 200)
    _place(chest, _lettering("BRAZIL", arch=0.25), (10, 8, chest.width - 10, chest.height - 8))
    chest.save(ASSETS / "brazil.png", optimize=True)

    back = decal(BACK["a"], BACK["b"], 400)
    _place(back, _lettering("YASH"), (16, 14, back.width - 16, 110))
    _place(back, _lettering("0"), (30, 130, back.width - 30, back.height - 20), condense=0.9)
    back.save(ASSETS / "back.png", optimize=True)


if __name__ == "__main__":
    make_assets(sys.argv[1])
