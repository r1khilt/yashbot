"""The Units 1-3 triple as MuJoCo geometry.

Full-fidelity port of the Three.js reconstruction (blackwell-dorm/src/unit-triple),
built with MjSpec from the dimensions in spec.py (ROOM frame, converted with to_mj).

CONTRACT -- build_room(spec) adds these to spec.worldbody:
  joints
    door_hinge         hinge, 0 = closed, + opens into the room, range [0, 96 deg]
    fridge_door_hinge  hinge, 0 = closed, + opens, range [0, 110 deg]; hinged on the fridge's -x
                       (entry-side) edge, handle on the +x edge, swings toward the entry
    light_switch       rocker hinge, range [-0.3, 0.3]; qpos > 0 = ON, < 0 = OFF; holds (frictionloss)
    laundry_{0,1,2}_free, trash_bag_free   freejoints (bodies laundry_{0,1,2}, trash_bag)
    chair_{a,b,3}_free  freejoints (bodies chair_a, chair_b, chair_3): ~8.8 kg task chairs on
                        low-friction casters, so the robot can push them out of its way
    fridge_free        freejoint of body `fridge`: the mini fridge + microwave (a geom of it) as one
                       31 kg body (mass center ~0.55 m up) on furniture sliders (floor friction 0.25),
                       resting 5 mm off its wall; its door (body fridge_door) hangs on fridge_door_hinge
  sites (all in site group 4, so default viewers don't draw them)
    door_handle, fridge_handle, light_switch_paddle,
    hamper_opening, trash_bin_opening (center of the open top), robot_spawn (floor)
    fridge_home        (world, floor) the fridge's home pose, LAYOUT["fridge_home"]; +x = its front's heading
    fridge_front       (on the fridge) center of its front (door) face
    fridge_grip_{fl,fr,lf,lb,rf,rb}  (on the fridge) handholds near the top of the cabinet, 2.5 cm off
                       its faces: front face 6 cm in from each side (fl, fr), each side near its front
                       and back (lf, lb, rf, rb); l / r as seen facing the front. The env's grip assist
                       latches a closed hand onto the fridge at these.
  bodies
    hamper, trash_bin (static, open-top containers); fridge (free, see fridge_free)
  lights / geoms / materials
    light ceiling_light, geom lightbox_lens, material lightbox_lens
  cameras
    cam_door, cam_window, cam_corner, cam_plan
    cam_plan looks straight down through the ceiling: renderers MUST hide geom group 1
    (scene_option.geomgroup[1] = 0) or all they see is the ceiling slab.
    cam_door (high in the entry corner, above the door's swing) shows the open floor and the hamper.
sync_lights(model, data): ceiling light (+ its floor-bounce fill, light ceiling_bounce) and the
lens glow follow the switch state. With the switch OFF the room is daylight-only: bright by the
window, dim toward the closets.
LAYOUT: spawn regions, container radii, fridge_home, task cameras and render shots in MuJoCo world
coordinates (the room interface, see yashbot/rooms/__init__.py). No fridge_yash_spot: the MicroChill
already stands at the loft's foot post, so move_fridge / return_fridge don't run in this room.

Geom conventions:
  group 0  collision primitives (boxes / cylinders / one plane), also drawn
  group 1  ALL ceiling geometry (slab, ribs, beam, lightbox, sprinklers, smoke detector), visual only;
           hide it for top-down views (scene_option.geomgroup[1] = 0)
  group 2  pure visual detail (contype = conaffinity = 0, massless)
  group 3  invisible collision stand-ins for shapes drawn with visual detail (chair base/back,
           window glazing); the G1's collision meshes also live in group 3
Static furniture lives in jointless child bodies of the world (no cost: static-static pairs are
never collision-checked). Only the door, fridge, fridge door, switch rocker, chairs and props move.
"""
from math import cos, pi, radians, sin

import mujoco
import numpy as np

from ..spec import (BED, CEIL, CHAIR, CLOSET, CURTAIN, DESK, DOOR, DRESSER, ENTRY,
                   FRIDGE, LADDER, LIGHTBOX, LOFT_DESK_W, MICROWAVE, RADIATOR, ROOM,
                   WINDOW, look_at_quat, rgba, size_mj, to_mj)
from ..spec import LAYOUT as ROOM_LAYOUT  # ROOM frame; LAYOUT below is the MuJoCo-frame interface

BOX, PLANE, CYL = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_CYLINDER
SPHERE, ELLIPSOID = mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ELLIPSOID
HINGE = mujoco.mjtJoint.mjJNT_HINGE
L, W, H, T = ROOM["L"], ROOM["W"], ROOM["H"], ROOM["wallT"]
FRIDGE_FRICTION = 0.25    # the fridge's furniture sliders on the carpet


def _xy(x, z):
    """ROOM-frame floor point (x, z) -> MuJoCo world (x, y)."""
    return tuple(float(v) for v in to_mj(x, 0, z)[:2])


def _rect(x0, x1, z0, z1):
    """ROOM-frame floor rect -> MuJoCo world rect (x0, x1, y0, y1). ROOM +z is MuJoCo -y."""
    (ax, ay), (bx, by) = _xy(x0, z0), _xy(x1, z1)
    return (ax, bx, by, ay)


_FC, _RS = ROOM_LAYOUT["floor_clear"], ROOM_LAYOUT["robot_spawn"]
LAYOUT = dict(
    bounds=(-L / 2, L / 2, -W / 2, W / 2),
    floor_clear=_rect(_FC["x0"], _FC["x1"], _FC["z0"], _FC["z1"]),
    robot_spawn=_xy(_RS["x"], _RS["z"]),
    spawn=dict(
        lights_off=_rect(0.30, 0.65, 0.30, 0.65),    # near the switch by the door
        close_door=_rect(1.15, 1.60, 1.10, 1.60),    # past the open door's free edge, on its handle (push) side
        close_fridge=_rect(0.95, 1.35, 1.15, 1.55),  # entry side of the open fridge door, facing its handle
    ),
    # the fridge's home pose (x, y, yaw): body origin on the floor at its footprint center, yaw = heading
    # of its front face (-y, into the room). No fridge_yash_spot: the MicroChill already stands at the
    # loft's foot post, so move_fridge / return_fridge don't run in this room.
    fridge_home=(*_xy(ROOM_LAYOUT["fridge"]["x"] + FRIDGE["w"] / 2,
                      ROOM_LAYOUT["fridge"]["z"] - 0.025 + FRIDGE["d"] / 2), -pi / 2),
    hamper_r=ROOM_LAYOUT["hamper"]["r"],
    trash_bin_r=ROOM_LAYOUT["trash_bin"]["r"],
    task_camera=dict(lights_off="cam_window", close_door="cam_window", close_fridge="cam_window",
                     laundry="cam_door", trash="cam_corner"),
    # from the bunk-dresser corner (between the closet and the bunk), looking across the robot at
    # the loft, fridge and window
    hero=((-L / 2 + 0.70, -W / 2 + 0.35, 1.55), (0.75, 0.65, 0.75)),
    # dollhouse orbit above wall height, inside the footprint: from the window side, past the bunk,
    # round to the closet side (start/sweep in degrees, CCW from +x)
    tour=dict(center=(-0.3, 0.0, 0.5), radius=2.1, height=3.9, start=25, sweep=-165),
)

_ROLE = {
    "col": dict(contype=1, conaffinity=1, group=0),
    "ceil": dict(contype=0, conaffinity=0, group=1),
    "vis": dict(contype=0, conaffinity=0, group=2),
    "proxy": dict(contype=1, conaffinity=1, group=3),
}


def _dir(v):
    """ROOM direction (x, y-up, z) -> MuJoCo direction."""
    return np.array([v[0], -v[2], v[1]], float)


def _quat_from_axes(xax, yax, zax):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([xax, yax, zax]).flatten())
    return q


class _Body:
    """A MjsBody plus geom helpers that take ROOM-frame coordinates."""

    def __init__(self, parent, name=None, origin=(L / 2, 0.0, W / 2), **kw):
        self.o = to_mj(*origin)
        self.b = parent if name is None else parent.add_body(name=name, pos=self.o, **kw)

    def child(self, name, origin, **kw):
        c = _Body.__new__(_Body)
        c.o = to_mj(*origin)
        c.b = self.b.add_body(name=name, pos=c.o - self.o, **kw)
        return c

    def p(self, x, y, z):
        return to_mj(x, y, z) - self.o

    def _add(self, role, mat, shadow, name, mass, **kw):
        kw.update(_ROLE[role])
        if role in ("vis", "ceil"):
            kw["density"] = 0.0
        if mass is not None:
            kw["mass"] = mass
        g = self.b.add_geom(material=mat, **kw)
        if name:
            g.name = name
        if not shadow:
            g.castshadow = False
        return g

    def box(self, x0, x1, y0, y1, z0, z1, mat, role="col", shadow=True, name=None, mass=None, **kw):
        return self._add(role, mat, shadow, name, mass, type=BOX,
                         pos=self.p((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2),
                         size=size_mj(abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)), **kw)

    def beam(self, p0, p1, w, t, wdir, mat, role="col", shadow=True, name=None, mass=None):
        """Box running from ROOM point p0 to p1; width w along wdir (orthogonalised), thickness t."""
        a, b = self.p(*p0), self.p(*p1)
        zax = b - a
        length = np.linalg.norm(zax)
        zax /= length
        xax = _dir(wdir)
        xax -= zax * (xax @ zax)
        xax /= np.linalg.norm(xax)
        yax = np.cross(zax, xax)
        return self._add(role, mat, shadow, name, mass, type=BOX, pos=(a + b) / 2,
                         quat=_quat_from_axes(xax, yax, zax), size=[w / 2, t / 2, length / 2])

    def cyl(self, p0, p1, r, mat, role="col", shadow=True, name=None, mass=None, **kw):
        a, b = self.p(*p0), self.p(*p1)
        return self._add(role, mat, shadow, name, mass, type=CYL, fromto=np.r_[a, b], size=[r, 0, 0], **kw)

    def ell(self, c, rx, ry, rz, mat, role="vis", shadow=True, name=None, mass=None, **kw):
        """Ellipsoid with ROOM-axis radii (rx, ry-up, rz); a sphere if all equal."""
        if rx == ry == rz:
            return self._add(role, mat, shadow, name, mass, type=SPHERE, pos=self.p(*c), size=[rx, 0, 0], **kw)
        return self._add(role, mat, shadow, name, mass, type=ELLIPSOID, pos=self.p(*c), size=[rx, rz, ry], **kw)

    def site(self, name, x, y, z, r=0.02):
        # group 4: hidden by default viewers (they show site groups 0-2)
        return self.b.add_site(name=name, pos=self.p(x, y, z), size=[r, 0, 0], group=4)


class _Frame:
    """Furniture-local frame on the floor: a across (user's right), b depth from the front face
    (b > 0 goes toward the back), y up. `front` is the ROOM xz direction the front faces."""

    def __init__(self, body, front_center, front):
        self.body = body
        self.c = np.array(front_center, float)
        self.F = np.array(front, float)
        self.r = np.array([self.F[1], -self.F[0]])  # (-F) x up, in (x, z)

    def xz(self, a, b):
        return self.c + a * self.r - b * self.F

    def pt(self, a, y, b):
        x, z = self.xz(a, b)
        return (x, y, z)

    def box(self, a0, a1, b0, b1, y0, y1, mat, role="col", **kw):
        p, q = self.xz(a0, b0), self.xz(a1, b1)
        return self.body.box(min(p[0], q[0]), max(p[0], q[0]), y0, y1,
                             min(p[1], q[1]), max(p[1], q[1]), mat, role, **kw)


# ---------------------------------------------------------------------------- materials
def _materials(spec):
    T2 = mujoco.mjtTexture.mjTEXTURE_2D
    RAND = mujoco.mjtMark.mjMARK_RANDOM
    RGB = mujoco.mjtTextureRole.mjTEXROLE_RGB

    def tex(name, rgb1, markrgb, w=512, h=512, random=0.3, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
            rgb2=None):
        t = spec.add_texture(name=name, type=T2, builtin=builtin, width=w, height=h,
                             rgb1=rgb1, rgb2=rgb2 if rgb2 is not None else rgb1)
        if markrgb is not None:
            t.mark, t.markrgb, t.random = RAND, markrgb, random
        return name

    def c3(name, k=1.0):
        return [min(1.0, v * k) for v in rgba(name)[:3]]

    texs = dict(
        carpet=tex("room_carpet", c3("carpet"), c3("carpet", 1.25), random=0.35),
        lino=tex("room_lino", c3("lino"), c3("lino", 0.9), 256, 256, random=0.08),
        wood=tex("room_wood", c3("wood"), c3("wood", 0.88), 512, 16, random=0.18),
        woodDark=tex("room_wood_dark", c3("woodDark"), c3("woodDark", 0.86), 512, 16, random=0.18),
        doorLeaf=tex("room_door_wood", c3("doorLeaf"), c3("doorLeaf", 0.86), 512, 16, random=0.2),
        cork=tex("room_cork", c3("cork"), c3("cork", 0.7), 128, 128, random=0.25),
        woven=tex("room_woven", [0.80, 0.80, 0.77], None, 64, 64,
                  builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb2=[0.70, 0.70, 0.67]),
        buttons=tex("room_buttons", [0.16, 0.16, 0.17], None, 64, 64,
                    builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb2=[0.04, 0.04, 0.045]),
    )
    spec.add_texture(name="room_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, width=512, height=512,
                     rgb1=[0.50, 0.68, 0.86], rgb2=[0.86, 0.88, 0.86])

    def mat(name, color, spec_=0.15, shine=0.2, refl=0.0, emis=0.0, texture=None, rep=(1, 1),
            uniform=False, alpha=1.0):
        m = spec.add_material(name=name, rgba=rgba(color, alpha) if not isinstance(color, list) else color,
                              specular=spec_, shininess=shine, reflectance=refl, emission=emis,
                              texrepeat=list(rep), texuniform=uniform)
        if texture:
            m.textures[RGB] = texture
            m.rgba = [1, 1, 1, alpha]
        return name

    M = dict(
        carpet=mat("room_carpet", "carpet", 0.02, 0.05, texture=texs["carpet"], rep=(2, 2), uniform=True),
        lino=mat("room_lino", "lino", 0.25, 0.4, texture=texs["lino"], rep=(2, 2), uniform=True),
        wall=mat("room_wall", [0.86, 0.83, 0.78, 1], 0.05, 0.1),
        hallway=mat("room_hallway", [0.42, 0.41, 0.39, 1], 0.05, 0.1, emis=0.35),
        trim=mat("room_trim", "trim", 0.3, 0.5),
        ceiling=mat("room_ceiling", [0.88, 0.86, 0.81, 1], 0.03, 0.1),
        cove=mat("room_cove", "cove", 0.3, 0.4),
        wood=mat("room_wood", "wood", 0.25, 0.35, texture=texs["wood"]),
        woodDark=mat("room_wood_dark", "woodDark", 0.2, 0.3, texture=texs["woodDark"]),
        doorLeaf=mat("room_door_leaf", "doorLeaf", 0.3, 0.4, texture=texs["doorLeaf"]),
        metalDark=mat("room_metal_dark", "metalDark", 0.5, 0.6),
        chrome=mat("room_chrome", "chrome", 0.9, 0.9, refl=0.1),
        brushed=mat("room_brushed", "brushed", 0.6, 0.6),
        alu=mat("room_alu", "alu", 0.5, 0.5),
        glass=mat("room_glass", "glass", 0.8, 0.9, alpha=0.12),
        mirror=mat("room_mirror", [0.80, 0.84, 0.86, 1], 1.0, 1.0, refl=0.65),
        mattress=mat("room_mattress", "mattress", 0.45, 0.6),
        sheet=mat("room_sheet", "sheet", 0.05, 0.1),
        duvet=mat("room_duvet", [0.78, 0.76, 0.72, 1], 0.05, 0.1),
        blanket=mat("room_blanket", "blanket", 0.05, 0.1),
        sage=mat("room_sage", [0.55, 0.62, 0.55, 1], 0.05, 0.1),
        pillow=mat("room_pillow", [0.80, 0.79, 0.76, 1], 0.05, 0.1),
        chairBlack=mat("room_chair_black", "chairBlack", 0.35, 0.5),
        chairBase=mat("room_chair_base", "chairBase", 0.5, 0.6),
        fridge=mat("room_fridge", "fridge", 0.6, 0.8),
        blackGloss=mat("room_black_gloss", [0.03, 0.03, 0.035, 1], 0.9, 0.9),
        curtain=mat("room_curtain", "curtain", 0.03, 0.1),
        partition=mat("room_partition", "partition", 0.15, 0.3),
        cork=mat("room_cork", "cork", 0.02, 0.05, texture=texs["cork"], rep=(4, 4), uniform=True),
        radiator=mat("room_radiator", "radiator", 0.35, 0.5),
        recess=mat("room_recess", [0.17, 0.17, 0.16, 1], 0.05, 0.1),
        whiteSteel=mat("room_white_steel", [0.95, 0.95, 0.93, 1], 0.4, 0.5),
        plastic=mat("room_plastic", [0.96, 0.96, 0.94, 1], 0.3, 0.4),
        slot=mat("room_slot", [0.11, 0.11, 0.12, 1], 0.1, 0.2),
        lens=mat("lightbox_lens", "lightLens", 0.2, 0.3, emis=1.0),
        led=mat("room_led", [0.2, 0.9, 0.4, 1], 0.2, 0.3, emis=0.8),
        bulb=mat("room_bulb", [0.75, 0.15, 0.15, 1], 0.6, 0.8),
        lcd=mat("room_lcd", [0.35, 0.75, 0.45, 1], 0.2, 0.3, emis=0.5),
        buttons=mat("room_buttons", [0.1, 0.1, 0.1, 1], 0.4, 0.5, texture=texs["buttons"], rep=(1.5, 2)),
        hamper=mat("room_hamper", [0.8, 0.8, 0.77, 1], 0.05, 0.1, texture=texs["woven"], rep=(12, 12),
                   uniform=True),
        hamperRim=mat("room_hamper_rim", [0.33, 0.36, 0.42, 1], 0.1, 0.2),
        bin=mat("room_bin", [0.22, 0.23, 0.25, 1], 0.35, 0.5),
        bag=mat("room_bag", [0.05, 0.05, 0.06, 1], 0.9, 0.8),
        shirt=mat("room_shirt", [0.74, 0.16, 0.17, 1], 0.05, 0.1),
        shirtDark=mat("room_shirt_dark", [0.55, 0.10, 0.11, 1], 0.05, 0.1),
        denim=mat("room_denim", [0.22, 0.33, 0.55, 1], 0.05, 0.1),
        denimDark=mat("room_denim_dark", [0.15, 0.23, 0.40, 1], 0.05, 0.1),
        towel=mat("room_towel", [0.93, 0.92, 0.88, 1], 0.02, 0.05),
        towelStripe=mat("room_towel_stripe", [0.30, 0.55, 0.62, 1], 0.02, 0.05),
        laptop=mat("room_laptop", [0.33, 0.35, 0.38, 1], 0.7, 0.8),
        mug=mat("room_mug", [0.92, 0.55, 0.25, 1], 0.6, 0.7),
        paper=mat("room_paper", [0.96, 0.95, 0.90, 1], 0.05, 0.1),
        paperY=mat("room_paper_y", [0.98, 0.88, 0.45, 1], 0.05, 0.1),
        paperB=mat("room_paper_b", [0.55, 0.75, 0.90, 1], 0.05, 0.1),
        clothA=mat("room_cloth_a", [0.20, 0.22, 0.28, 1], 0.05, 0.1),
        clothB=mat("room_cloth_b", [0.80, 0.76, 0.66, 1], 0.05, 0.1),
        clothC=mat("room_cloth_c", [0.42, 0.50, 0.40, 1], 0.05, 0.1),
        storage=mat("room_storage", [0.62, 0.70, 0.76, 1], 0.3, 0.4),
        # exterior view (self-lit so it reads as daylight; never casts shadows)
        tower=mat("room_tower", "neighbor", 0.0, 0.0, emis=0.55),
        towerJoint=mat("room_tower_joint", [0.62, 0.58, 0.52, 1], 0.0, 0.0, emis=0.5),
        treeA=mat("room_tree_a", [0.36, 0.45, 0.30, 1], 0.0, 0.0, emis=0.5),
        treeB=mat("room_tree_b", [0.45, 0.53, 0.38, 1], 0.0, 0.0, emis=0.5),
        treeC=mat("room_tree_c", [0.53, 0.58, 0.47, 1], 0.0, 0.0, emis=0.5),
        brace=mat("room_brace", [0.92, 0.93, 0.93, 1], 0.1, 0.2, emis=0.6),
        braceEdge=mat("room_brace_edge", [0.58, 0.62, 0.64, 1], 0.1, 0.2, emis=0.5),
    )
    return M


# ---------------------------------------------------------------------------- shell
def _shell(w, M):
    # floor: one collision plane (carpet), sized to the walls' outer faces
    w.b.add_geom(name="floor", type=PLANE, size=[L / 2 + T, W / 2 + T, 0.05], material=M["carpet"],
                 **_ROLE["col"])
    # beige lino patch + brushed transition strips at the door corner
    w.box(0, ENTRY["x1"], 0, 0.003, 0, ENTRY["z1"], M["lino"], "vis")
    w.box(ENTRY["x1"] - 0.015, ENTRY["x1"] + 0.015, 0, 0.006, 0.01, ENTRY["z1"] + 0.015, M["brushed"], "vis")
    w.box(0, ENTRY["x1"] - 0.015, 0, 0.006, ENTRY["z1"] - 0.015, ENTRY["z1"] + 0.015, M["brushed"], "vis")

    dz0, dz1 = DOOR["z0"], DOOR["hingeZ"]
    wz0, wz1 = WINDOW["z0"], WINDOW["z0"] + WINDOW["w"]
    wy0, wy1 = WINDOW["y0"], WINDOW["y0"] + WINDOW["h"]
    # entry/closet wall (x = 0) with the door opening
    w.box(-T, 0, 0, H, -T, dz0, M["wall"])
    w.box(-T, 0, DOOR["h"], H, dz0, dz1, M["wall"])
    w.box(-T, 0, 0, H, dz1, W + T, M["wall"])
    # window wall (x = L) with the window opening
    w.box(L, L + T, 0, H, -T, wz0, M["wall"])
    w.box(L, L + T, 0, H, wz1, W + T, M["wall"])
    w.box(L, L + T, 0, wy0, wz0, wz1, M["wall"])
    w.box(L, L + T, wy1, H, wz0, wz1, M["wall"])
    # loft wall (z = 0) and bunk wall (z = W)
    w.box(0, L, 0, H, -T, 0, M["wall"])
    w.box(0, L, 0, H, W, W + T, M["wall"])

    # dark vinyl cove base (skips the door opening and the closet run)
    bH, bT = ROOM["baseH"], 0.01
    w.box(0, bT, 0, bH, 0, dz0 - DOOR["casingW"], M["cove"], "vis")
    w.box(bT, L - bT, 0, bH, 0, bT, M["cove"], "vis")
    w.box(L - bT, L, 0, bH, 0, W, M["cove"], "vis")
    w.box(CLOSET["depth"], L - bT, 0, bH, W - bT, W, M["cove"], "vis")


def _ceiling(w, M):
    w.box(-T, L + T, H, H + 0.12, -T, W + T, M["ceiling"], "ceil")
    rib_x1 = L - CEIL["beamW"] + 0.02
    for rz in CEIL["ribZ"]:
        w.box(-0.01, rib_x1, H - CEIL["ribD"], H + 0.01, rz - CEIL["ribW"] / 2, rz + CEIL["ribW"] / 2,
              M["ceiling"], "ceil")
    w.box(L - CEIL["beamW"], L + 0.01, H - CEIL["beamD"], H + 0.01, -0.01, W + 0.01, M["ceiling"], "ceil")

    # flush light box between the 2.00 / 2.76 ribs: steel housing + acrylic lens (contract names)
    lb = ROOM_LAYOUT["lightbox"]
    hw, hd, hh = LIGHTBOX["w"] / 2, LIGHTBOX["d"] / 2, LIGHTBOX["h"]
    w.box(lb["x"] - hw, lb["x"] + hw, H - hh + 0.008, H, lb["z"] - hd, lb["z"] + hd, M["whiteSteel"], "ceil")
    w.box(lb["x"] - hw + 0.022, lb["x"] + hw - 0.022, H - hh, H - hh + 0.008,
          lb["z"] - hd + 0.022, lb["z"] + hd - 0.022, M["lens"], "ceil", name="lightbox_lens")

    # sprinkler pendents + smoke detector
    for s in ROOM_LAYOUT["sprinklers"]:
        x, z = s["x"], s["z"]
        w.cyl((x, H - 0.014, z), (x, H, z), 0.035, M["chrome"], "ceil")
        w.cyl((x, H - 0.052, z), (x, H - 0.014, z), 0.010, M["chrome"], "ceil")
        w.cyl((x, H - 0.062, z), (x, H - 0.052, z), 0.004, M["bulb"], "ceil")
        w.cyl((x, H - 0.069, z), (x, H - 0.066, z), 0.0165, M["chrome"], "ceil")
    sm = ROOM_LAYOUT["smoke"]
    w.cyl((sm["x"], H - 0.014, sm["z"]), (sm["x"], H, sm["z"]), 0.069, M["plastic"], "ceil")
    w.cyl((sm["x"], H - 0.036, sm["z"]), (sm["x"], H - 0.014, sm["z"]), 0.055, M["plastic"], "ceil")
    w.cyl((sm["x"] + 0.028, H - 0.039, sm["z"]), (sm["x"] + 0.028, H - 0.036, sm["z"]), 0.004,
          M["led"], "ceil")


# ---------------------------------------------------------------------------- door
def _door(w, M):
    z0, zh, h = DOOR["z0"], DOOR["hingeZ"], DOOR["h"]
    lin, cw, ct = 0.014, DOOR["casingW"], DOOR["casingT"]
    # hollow-metal frame liners, stops, room-side casing (the hinge-side casing would sit inside
    # closet partition 0, which starts right at the jamb), threshold
    w.box(-T, 0, 0, h, z0, z0 + lin, M["trim"], "vis")
    w.box(-T, 0, 0, h, zh - lin, zh, M["trim"], "vis")
    w.box(-T, 0, h - lin, h, z0 + lin, zh - lin, M["trim"], "vis")
    w.box(-0.066, -0.05, 0, h - lin, z0 + lin, z0 + lin + 0.012, M["trim"], "vis")
    w.box(-0.066, -0.05, h - lin - 0.012, h - lin, z0 + lin, zh - lin, M["trim"], "vis")
    w.box(0, ct, 0, h + cw, z0 - cw, z0, M["trim"], "vis")
    w.box(0, ct, h, h + cw, z0, zh, M["trim"], "vis")
    w.box(-T + 0.01, -0.005, 0, 0.005, z0 + 0.004, zh - 0.004, M["brushed"], "vis")

    # leaf on the hinge. The pin is DOOR.pivotX proud of the room face (see spec.py) so the
    # leaf clears closet partition 0 over the whole 96 deg range.
    px = DOOR["pivotX"]
    d = w.child("door", (px, 0, zh))
    d.b.add_joint(name="door_hinge", type=HINGE, axis=[0, 0, -1], range=[0, radians(DOOR["maxOpenDeg"])],
                  damping=2.0, frictionloss=0.5)
    gap = 0.004
    room_face, hall_face = -0.005, -0.005 - DOOR["leafT"]
    lz0, lz1 = z0 + lin + gap, zh - lin - gap
    d.box(hall_face, room_face, 0.008, h - lin - 0.006, lz0, lz1, M["doorLeaf"], mass=15, name="door_leaf")
    # lever + rose on the room face (collidable so a hand can catch it), 70 mm backset
    ly, lz = DOOR["leverY"], lz0 + 0.07
    d.cyl((room_face, ly, lz), (room_face + 0.010, ly, lz), 0.027, M["brushed"], mass=0.05)
    d.cyl((room_face + 0.010, ly, lz), (room_face + 0.036, ly, lz), 0.010, M["brushed"], mass=0.05)
    d.box(room_face + 0.036, room_face + 0.052, ly - 0.0085, ly + 0.0085, lz - 0.010, lz + 0.115,
          M["brushed"], mass=0.1)
    d.site("door_handle", room_face + 0.044, ly, lz + 0.055)
    # thumbturn, hallway lever, peephole, hinge knuckles (visual)
    d.cyl((room_face, ly - 0.078, lz), (room_face + 0.008, ly - 0.078, lz), 0.014, M["brushed"], "vis")
    d.box(room_face + 0.008, room_face + 0.016, ly - 0.093, ly - 0.063, lz - 0.005, lz + 0.005,
          M["brushed"], "vis")
    d.cyl((hall_face - 0.010, ly, lz), (hall_face, ly, lz), 0.027, M["brushed"], "vis")
    d.box(hall_face - 0.052, hall_face - 0.010, ly - 0.0085, ly + 0.0085, lz - 0.010, lz + 0.020,
          M["brushed"], "vis")
    d.box(hall_face - 0.052, hall_face - 0.036, ly - 0.0085, ly + 0.0085, lz - 0.010, lz + 0.115,
          M["brushed"], "vis")
    zc = (lz0 + lz1) / 2
    d.cyl((room_face, DOOR["peepY"], zc), (room_face + 0.005, DOOR["peepY"], zc), 0.009, M["brushed"], "vis")
    for y in (0.25, 1.015, 1.78):
        d.cyl((room_face - 0.004, y - 0.0475, lz1 + 0.006), (room_face - 0.004, y + 0.0475, lz1 + 0.006),
              0.008, M["brushed"], "vis")

    # dim corridor wall seen through the open doorway; kept inside the wall thickness so nothing
    # exists outside the room (and the plan view stays clean)
    w.box(-T, -T + 0.004, 0, h, z0, zh, M["hallway"], "vis", shadow=False)


# ---------------------------------------------------------------------------- window
def _window(w, M):
    xin, xout = L, L + T
    z0, z1 = WINDOW["z0"], WINDOW["z0"] + WINDOW["w"]
    y0, y1 = WINDOW["y0"], WINDOW["y0"] + WINDOW["h"]
    ft, fd = WINDOW["frameT"], WINDOW["frameD"]
    xf0 = xout - fd
    # dark anodized frame, 2 mullions, transom
    w.box(xf0, xout, y1 - ft, y1, z0, z1, M["alu"], "vis")
    w.box(xf0, xout, y0, y0 + ft, z0, z1, M["alu"], "vis")
    w.box(xf0, xout, y0 + ft, y1 - ft, z0, z0 + ft, M["alu"], "vis")
    w.box(xf0, xout, y0 + ft, y1 - ft, z1 - ft, z1, M["alu"], "vis")
    xm0, xm1 = xout - fd + 0.01, xout - 0.01
    mz = [z0 + m for m in WINDOW["mullions"]]
    for z in mz:
        w.box(xm0, xm1, y0 + ft, y1 - ft, z - 0.03, z + 0.03, M["alu"], "vis")
    ytr = y0 + WINDOW["transomY"]
    w.box(xm0, xm1, ytr - 0.035, ytr + 0.035, z0 + ft, z1 - ft, M["alu"], "vis")
    # lower row = horizontal sliders: a meeting stile per cell + slim tracks + a sweep latch
    cells = [(z0 + ft, mz[0] - 0.03), (mz[0] + 0.03, mz[1] - 0.03), (mz[1] + 0.03, z1 - ft)]
    for za, zb in cells:
        zc = (za + zb) / 2
        w.box(xin + 0.036, xin + 0.078, y0 + ft, ytr - 0.035, zc - 0.03, zc + 0.03, M["alu"], "vis")
    w.box(xin + 0.036, xin + 0.056, y0 + ft, y0 + ft + 0.013, z0 + ft, z1 - ft, M["alu"], "vis")
    zm = (cells[1][0] + cells[1][1]) / 2
    w.box(xin + 0.024, xin + 0.036, 1.27, 1.33, zm - 0.012, zm + 0.012, M["brushed"], "vis")
    # glass: visual, transparent, never shadows; the opening is closed by an invisible proxy
    w.box(xin + 0.060, xin + 0.064, y0 + ft, ytr - 0.035, z0 + ft, z1 - ft, M["glass"], "vis", shadow=False)
    w.box(xm0 + 0.03, xm0 + 0.034, ytr + 0.035, y1 - ft, z0 + ft, z1 - ft, M["glass"], "vis", shadow=False)
    w.box(xin + 0.058, xin + 0.078, y0, y1, z0, z1, M["glass"], "proxy", shadow=False, name="window_glazing")
    # white reveal liners, stool + apron, side casings
    w.box(xin, xin + 0.04, y0, y1, z0, z0 + 0.012, M["trim"], "vis")
    w.box(xin, xin + 0.04, y0, y1, z1 - 0.012, z1, M["trim"], "vis")
    w.box(xin, xin + 0.04, y1 - 0.012, y1, z0, z1, M["trim"], "vis")
    w.box(xin - 0.05, xin + 0.09, y0 - WINDOW["sillT"], y0, z0 - 0.095, z1 + 0.095, M["trim"], name="window_sill")
    w.box(xin - 0.018, xin, y0 - WINDOW["sillT"] - 0.095, y0 - WINDOW["sillT"], z0 - 0.045, z1 + 0.045,
          M["trim"], "vis")
    for za, zb in ((z0 - 0.075, z0), (z1, z1 + 0.075)):
        w.box(xin - 0.018, xin, y0, y1, za, zb, M["trim"], "vis")

    # tan drapes stacked back at both jambs: zig-zag folds hanging from inside the header beam
    nf, fdp, bw = CURTAIN["folds"], CURTAIN["foldD"], CURTAIN["bunchW"]
    xc, ytop = xin - 0.022, y1 + 0.03
    ybot = ytop - CURTAIN["drop"]
    for zs, sgn in ((CURTAIN["z0"], 1), (CURTAIN["z1"], -1)):
        step = bw / nf
        for i in range(nf):
            za, zb = zs + sgn * i * step, zs + sgn * (i + 1) * step
            xa, xb = (xc - fdp / 2, xc + fdp / 2) if i % 2 == 0 else (xc + fdp / 2, xc - fdp / 2)
            w.beam(((xa + xb) / 2, ybot, (za + zb) / 2), ((xa + xb) / 2, ytop, (za + zb) / 2),
                   np.hypot(xb - xa, zb - za), 0.006, (xb - xa, 0, zb - za), M["curtain"], "vis")

    # exterior view, kept inside the wall thickness behind the glass so nothing exists outside
    # the room: neighbouring precast tower, campus trees and the white seismic brace. The sky is
    # the skybox. All self-lit and shadowless so the sun still pours in.
    xb0 = xout - 0.03                       # layers stack from here outward
    zc = (z0 + z1) / 2
    w.beam((xb0 + 0.026, y0 - 0.1, 0.95), (xb0 + 0.026, 2.20, 1.05), 1.70, 0.004, (0, 0, 1),
           M["tower"], "vis", shadow=False)
    for zj in (0.45, 0.95, 1.45):
        w.beam((xb0 + 0.023, y0 - 0.1, zj), (xb0 + 0.023, 2.20, zj + 0.05), 0.02, 0.002, (0, 0, 1),
               M["towerJoint"], "vis", shadow=False)
    w.beam((xb0 + 0.023, 1.55, 0.10), (xb0 + 0.023, 1.62, 1.85), 0.02, 0.002, (0, 1, 0),
           M["towerJoint"], "vis", shadow=False)
    for (z, y, r, ry, m) in ((1.55, 0.95, 0.42, 0.30, "treeA"), (2.15, 1.05, 0.38, 0.32, "treeB"),
                             (2.75, 0.92, 0.45, 0.30, "treeA"), (3.35, 1.10, 0.42, 0.36, "treeC"),
                             (3.70, 0.88, 0.30, 0.25, "treeB"), (1.05, 0.86, 0.30, 0.18, "treeC")):
        w.ell((xb0 + 0.018, y, z), 0.002, ry, r, M[m], shadow=False)
    for (za, ya, zb, yb, wd, dx) in ((0.45, y0 - 0.25, 2.75, y1 + 0.25, 0.30, 0.010),
                                     (2.10, y1 + 0.25, 3.95, y0 - 0.25, 0.20, 0.008)):
        perp = (0, -(zb - za), yb - ya)
        w.beam((xb0 + dx + 0.004, ya, za), (xb0 + dx + 0.004, yb, zb), wd + 0.03, 0.003, perp,
               M["braceEdge"], "vis", shadow=False)
        w.beam((xb0 + dx, ya, za), (xb0 + dx, yb, zb), wd, 0.003, perp, M["brace"], "vis", shadow=False)
    gz, gy = 2.22, 1.86
    w.box(xb0 + 0.002, xb0 + 0.006, gy - 0.17, gy + 0.17, gz - 0.24, gz + 0.24, M["brace"], "vis", shadow=False)


# ---------------------------------------------------------------------------- radiator
def _radiator(w, M):
    r = w.child("radiator", (L, 0, ROOM_LAYOUT["radiator"]["cz"]))
    cz, hw, d, y0, h = ROOM_LAYOUT["radiator"]["cz"], RADIATOR["w"] / 2, RADIATOR["d"], RADIATOR["y0"], RADIATOR["h"]
    za, zb = cz - hw, cz + hw
    r.box(L - d, L, y0, y0 + h, za, zb, M["radiator"])
    xf = L - d - 0.002
    r.box(xf, L - d, y0 + 0.065, y0 + h - 0.065, za + 0.03, zb - 0.03, M["recess"], "vis")
    for i in range(4):
        y = y0 + 0.085 + i * 0.024
        r.box(xf - 0.004, xf, y - 0.005, y + 0.005, za + 0.03, zb - 0.03, M["radiator"], "vis")
    r.box(L - 0.075, L - 0.02, y0 + h, y0 + h + 0.002, za + 0.08, zb - 0.08, M["recess"], "vis")
    for ez in (za, zb):
        r.box(L - d - 0.004, L, y0 - 0.003, y0 + h + 0.003, ez - 0.012, ez + 0.012, M["radiator"], "vis")
    r.cyl((L - 0.06, 0, zb + 0.045), (L - 0.06, 0.17, zb + 0.045), 0.015, M["brushed"], "vis")


# ---------------------------------------------------------------------------- closet + dressers
def _dresser(fr, M):
    """University maple dresser in a _Frame: front face at b=0."""
    w2, dd, hh = DRESSER["w"] / 2, DRESSER["d"], DRESSER["h"]
    fr.box(-w2, w2, 0.022, dd, 0, hh - 0.022, M["wood"])
    fr.box(-w2 - 0.007, w2 + 0.007, -0.005, dd, hh - 0.022, hh, M["wood"])
    fr.box(-w2 + 0.035, w2 - 0.035, 0.018, 0.022, 0, 0.05, M["woodDark"], "vis")
    fw, gap, fy0, fy1 = 2 * w2 - 0.05, 0.008, 0.075, hh - 0.034
    lowH = (fy1 - fy0) * 0.40
    upH = (fy1 - fy0 - lowH - 2 * gap) / 2
    lowW = (fw - gap) / 2
    for s in (-1, 1):
        a0 = s * gap / 2
        a1 = s * (gap / 2 + lowW)
        fr.box(min(a0, a1), max(a0, a1), 0, 0.022, fy0, fy0 + lowH, M["wood"], "vis")
        ac = (a0 + a1) / 2
        fr.box(ac - 0.0425, ac + 0.0425, -0.006, 0, fy0 + lowH - 0.033, fy0 + lowH - 0.019, M["woodDark"], "vis")
    for k in range(2):
        ya = fy0 + lowH + gap + k * (upH + gap)
        fr.box(-fw / 2, fw / 2, 0, 0.022, ya, ya + upH, M["wood"], "vis")
        fr.box(-0.065, 0.065, -0.006, 0, ya + upH - 0.033, ya + upH - 0.019, M["woodDark"], "vis")


def _closet(w, M):
    c = w.child("closet", (0, 0, CLOSET["z0"]))
    bw, pt, D = CLOSET["bayW"], CLOSET["partT"], CLOSET["depth"]
    for i in range(CLOSET["bays"] + 1):
        zp = CLOSET["z0"] + i * (bw + pt)
        c.box(-0.015, D, 0, H, zp, zp + pt, M["partition"])
    # hanging clothes (dz along the rod, hem height, thickness, material)
    hangers = [[(-0.52, 0.95, 0.05, "clothA"), (-0.45, 1.10, 0.04, "clothB"), (-0.38, 0.92, 0.05, "denim"),
                (-0.31, 1.15, 0.035, "towel"), (-0.24, 1.00, 0.05, "clothC"), (0.02, 1.05, 0.045, "shirt"),
                (0.09, 0.90, 0.05, "clothA"), (0.16, 1.12, 0.04, "clothB")],
               [(-0.40, 0.98, 0.05, "clothC"), (-0.33, 1.12, 0.04, "towel"), (-0.26, 0.90, 0.05, "clothA"),
                (0.12, 1.08, 0.045, "denim"), (0.19, 0.95, 0.05, "clothB"), (0.26, 1.14, 0.04, "shirt"),
                (0.33, 0.93, 0.05, "clothA")]]
    for i in range(CLOSET["bays"]):
        za = CLOSET["z0"] + pt + i * (bw + pt)
        zb, zc = za + bw, za + bw / 2
        c.box(0, 0.012, 0, H, za, zb, M["partition"], "vis")
        c.cyl((0.30, CLOSET["rodY"], za), (0.30, CLOSET["rodY"], zb), 0.014, M["chrome"])
        c.box(0.012, 0.392, CLOSET["shelfY"] - 0.02, CLOSET["shelfY"], za, zb, M["partition"])
        c.box(0.012, 0.562, CLOSET["headerY"] - 0.025, CLOSET["headerY"], za, zb, M["partition"])
        c.box(0.562, 0.584, CLOSET["headerY"] - 0.02, CLOSET["headerY"] + 0.16, za, zb, M["partition"], "vis")
        # hanging clothes + a storage tub on the top shelf (lived-in)
        for dz, hem, th, m in hangers[i]:
            c.box(0.10, 0.50, hem, CLOSET["rodY"] - 0.03, zc + dz - th / 2, zc + dz + th / 2, M[m], "vis")
        c.box(0.08, 0.50, CLOSET["headerY"], CLOSET["headerY"] + 0.22, zc - 0.45 + 0.6 * i, zc - 0.05 + 0.6 * i,
              M["storage"], "vis")
        # a dresser centered in each bay, back on the liner, drawers facing +x
        dres = w.child(f"dresser_closet_{i + 1}", (0.012, 0, zc))
        _dresser(_Frame(dres, (0.012 + DRESSER["d"], zc), (1, 0)), M)
    # full-length mirror on the door-facing (-z) end panel; reflective face points at the door
    mr = CLOSET["mirror"]
    xm, ym = (D - 0.015) / 2, mr["y0"] + mr["h"] / 2
    zf = CLOSET["z0"]
    c.box(xm - mr["w"] / 2 - 0.032, xm + mr["w"] / 2 + 0.032, mr["y0"] - 0.032, mr["y0"] + mr["h"] + 0.032,
          zf - 0.008, zf, M["trim"], "vis")
    c._add("vis", M["mirror"], False, "closet_mirror", None, type=BOX, pos=c.p(xm, ym, zf - 0.010),
           quat=[cos(-pi / 4), sin(-pi / 4), 0, 0], size=[mr["w"] / 2, mr["h"] / 2, 0.002])


# ---------------------------------------------------------------------------- beds + ladders
def _ladder(b, M, xc, z_hook, out, hook_y, lean):
    """Hook ladder: back face touches the bed's side rail at (z_hook, hook_y); feet lean `lean`
    out (direction `out` = +1/-1 along room z)."""
    rw, rt, lw = LADDER["railW"], LADDER["railT"], LADDER["w"]

    def zc(y):
        return z_hook + out * (rt / 2 + lean * (1 - y / hook_y))

    y_top = hook_y + 0.09
    up = (0, 1, -out * lean / hook_y)
    for s in (-1, 1):
        x = xc + s * (lw / 2 - rw / 2)
        b.beam((x, 0, zc(0)), (x, y_top, zc(y_top)), rw, rt, (1, 0, 0), M["wood"])
        b.box(x - 0.025, x + 0.025, hook_y + 0.04, hook_y + 0.052, z_hook - out * 0.07, z_hook + out * 0.002,
              M["brushed"], "vis")
        zz = z_hook - out * 0.07
        b.box(x - 0.025, x + 0.025, hook_y - 0.03, hook_y + 0.052, min(zz, zz - out * 0.01),
              max(zz, zz - out * 0.01), M["brushed"], "vis")
        b.box(x - rw / 2 - 0.003, x + rw / 2 + 0.003, 0, 0.012, zc(0) - 0.022, zc(0) + 0.022, M["chairBase"], "vis")
    n = LADDER["rungN"]
    for i in range(1, n + 1):
        y = hook_y * i / (n + 1)
        b.beam((xc - lw / 2 + rw - 0.01, y, zc(y)), (xc + lw / 2 - rw + 0.01, y, zc(y)), 0.075,
               LADDER["rungT"], up, M["wood"])


def _bed(w, M, name, x0, zwall, zroom, decks, cfg, duvets, ladder, guard_x):
    PW, PD = BED["postW"], BED["postD"]
    x1 = x0 + BED["L"]
    za, zb = min(zwall, zroom), max(zwall, zroom)
    out = 1 if zroom > zwall else -1
    b = w.child(name, (x0, 0, (za + zb) / 2))
    post_h = cfg["postH"]
    # end frames: post pairs + flat rungs
    for xa in (x0, x1 - PW):
        for zp in (za, zb - PD):
            b.box(xa, xa + PW, 0, post_h, zp, zp + PD, M["wood"])
        n = BED["rungN"]
        step = (post_h - 0.25 - BED["rungY0"]) / (n - 1)
        xc = xa + PW / 2
        for i in range(n):
            y = BED["rungY0"] + i * step
            b.box(xc - 0.011, xc + 0.011, y - 0.0425, y + 0.0425, za + PD - 0.005, zb - PD + 0.005, M["wood"])
    ml = BED["L"] - 2 * PW - 0.01
    xm = (x0 + x1) / 2
    for d, duv in zip(decks, duvets):
        for zr in ((za + 0.02, za + 0.06), (zb - 0.06, zb - 0.02)):
            b.box(x0 + PW, x1 - PW, d - BED["railH"] + 0.04, d + 0.04, *zr, M["wood"])
        b.box(x0 + PW, x1 - PW, d - 0.02, d, za + 0.06, zb - 0.06, M["wood"])
        b.box(xm - ml / 2, xm + ml / 2, d, d + BED["mattH"], za + 0.065, zb - 0.065, M["mattress"])
        # bedding (visual): duvet from the foot, pillow at the head (window end, x1)
        top = d + BED["mattH"]
        b.box(x0 + PW + 0.01, x1 - PW - 0.46, top, top + 0.06, za + 0.055, zb - 0.055, M[duv], "vis")
        b.box(x0 + PW + 0.01, x1 - PW - 0.46, d + 0.06, top, (zroom - out * 0.062) - 0.006,
              (zroom - out * 0.062) + 0.006, M[duv], "vis")
        b.box(x1 - PW - 0.44, x1 - PW - 0.06, top, top + 0.11, (za + zb) / 2 - 0.29, (za + zb) / 2 + 0.29,
              M["pillow"], "vis")
    # guard rail on the room side of the top deck
    d = decks[-1]
    zg = zroom + out * 0.004
    gy = d + cfg["guardH"]
    b.box(guard_x[0], guard_x[1], gy - 0.09, gy, min(zg, zg + out * 0.03), max(zg, zg + out * 0.03), M["wood"])
    for ux in (guard_x[0] + 0.16, guard_x[1] - 0.16):
        b.box(ux - 0.035, ux + 0.035, d - 0.07, gy - 0.09, min(zroom - out * 0.02, zg), max(zroom - out * 0.02, zg),
              M["wood"], "vis")
    # ladder hooked over the top-deck rail
    _ladder(b, M, ladder["x"], zroom - out * 0.02, out, d + 0.04, ladder["lean"])


# ---------------------------------------------------------------------------- desks + chairs
def _desk(w, M, name, front_center, front, width, back_clear=0.0, props=()):
    """Maple pedestal desk; pedestal on the seated user's right. back_clear trims the
    lower parts (pedestal, leg, modesty panel) short of the back edge (desk 3 / radiator)."""
    dd, h, tt = DESK["d"], DESK["h"], DESK["topT"]
    fx, fz = front_center
    b = w.child(name, (fx - front[0] * dd / 2, 0, fz - front[1] * dd / 2))
    f = _Frame(b, front_center, front)
    w2, pw = width / 2, DESK["pedW"]
    ub = h - tt
    f.box(-w2, w2, 0, dd, ub, h, M["wood"])
    f.box(w2 - pw, w2, 0.035, dd - 0.015 - back_clear, 0.012, ub, M["wood"])
    f.box(-w2, -w2 + 0.035, 0.035, dd - 0.035 - back_clear, 0.012, ub, M["wood"])
    mb = dd - 0.03 - back_clear
    f.box(-w2 + 0.035, w2 - pw, mb - DESK["modestyT"] / 2, mb + DESK["modestyT"] / 2, DESK["kneeH"], ub, M["wood"])
    # drawer faces (2 deep + pencil) with routed dark pulls, toe plinth
    fy0, fy1, pencil, gap = 0.068, ub - 0.033, 0.115, 0.004
    deep = (fy1 - fy0 - pencil - 2 * gap) / 2
    for y0, hh in ((fy0, deep), (fy0 + deep + gap, deep), (fy0 + 2 * (deep + gap), pencil)):
        f.box(w2 - pw + 0.008, w2 - 0.008, 0.016, 0.035, y0, y0 + hh, M["wood"], "vis")
        f.box(w2 - pw + 0.038, w2 - 0.038, 0.013, 0.016, y0 + hh - 0.028, y0 + hh - 0.012, M["woodDark"], "vis")
    f.box(w2 - pw + 0.006, w2 - 0.006, 0.05, 0.06, 0, 0.065, M["woodDark"], "vis")
    for p in props:
        p(f, M)


def _laptop(a, b, yaw=0.2):
    def put(f, M):
        x, _, z = f.pt(a, 0, b)
        rr = np.array([cos(yaw), sin(yaw)])
        h = DESK["h"]
        f.body.beam((x - 0.15 * rr[0], h + 0.008, z - 0.15 * rr[1]), (x + 0.15 * rr[0], h + 0.008, z + 0.15 * rr[1]),
                    0.016, 0.21, (0, 1, 0), M["laptop"], "vis")
        f.body.beam((x - 0.15 * rr[0], h + 0.0175, z - 0.15 * rr[1]), (x + 0.15 * rr[0], h + 0.0175, z + 0.15 * rr[1]),
                    0.003, 0.20, (0, 1, 0), M["blackGloss"], "vis")
    return put


def _mug(a, b):
    def put(f, M):
        x, _, z = f.pt(a, 0, b)
        f.body.cyl((x, DESK["h"], z), (x, DESK["h"] + 0.095, z), 0.04, M["mug"], "vis")
    return put


def _chair(w, M, name, x, z, facing):
    """Black task chair as a free body (~8.8 kg). Collision: three low-friction caster spheres
    (priority 1, so their friction beats the floor's and the chair slides like it's on casters),
    a base disc held clear of the floor, the gas lift, the seat and the back."""
    b = w.child(name, (x, 0, z))
    b.b.add_freejoint(name=f"{name}_free")
    f = np.array(facing, float)
    rr = np.array([-f[1], f[0]])

    def P(u, y, v):
        return (x + u * rr[0] + v * f[0], y, z + u * rr[1] + v * f[1])

    rc, vc = 0.027, -0.072                       # caster triangle centered under the COM (equal loads)
    for k in range(3):                          # casters at 60 / 180 / 300 deg from the front
        a = pi / 3 + 2 * pi * k / 3
        b.ell(P(0.25 * sin(a), rc, vc + 0.25 * cos(a)), rc, rc, rc, M["blackGloss"], "proxy", mass=0.1,
              friction=[0.08, 0.005, 0.0001], priority=1)
    b.cyl(P(0, 0.045, 0), P(0, 0.09, 0), CHAIR["baseR"] - 0.04, M["chairBase"], "proxy", mass=1.5)
    for k in range(5):
        a = 2 * pi * k / 5 + 0.3
        ca, sa = cos(a), sin(a)
        radial = ca * rr + sa * f
        b.beam(P(0.03 * ca, 0.088, 0.03 * sa), P(0.25 * ca, 0.060, 0.25 * sa), 0.045, 0.03,
               (-radial[1], 0, radial[0]), M["chairBase"], "vis")
        b.ell(P(0.26 * ca, rc, 0.26 * sa), rc, rc, rc, M["blackGloss"], "vis")
    b.cyl(P(0, 0.09, 0), P(0, 0.40, 0), 0.025, M["chairBase"], mass=1.0)
    sw2, sd = CHAIR["seatW"] / 2, CHAIR["seatD"]
    b.beam(P(-sw2, (0.395 + CHAIR["seatH"]) / 2, -0.02), P(sw2, (0.395 + CHAIR["seatH"]) / 2, -0.02),
           sd, CHAIR["seatH"] - 0.395, (f[0], 0, f[1]), M["chairBlack"], mass=4.0)
    b.beam(P(-sw2 + 0.015, CHAIR["seatH"] - 0.031, sd / 2 - 0.02), P(sw2 - 0.015, CHAIR["seatH"] - 0.031, sd / 2 - 0.02),
           0.062, 0.03, (0, 1, 0), M["chairBlack"], "vis")
    # slatted back, tilted back 0.12 rad, on a central spine
    tilt = 0.12
    ub = np.array([-sin(tilt), cos(tilt)])          # (v, y) direction up the back
    v0, y0 = -0.235, 0.50

    def B(u, s, off=0.0):
        return P(u, y0 + s * ub[1], v0 + s * ub[0] + off)

    up_dir = (ub[0] * f[0], ub[1], ub[0] * f[1])
    b.beam(B(-0.22, 0.30), B(0.22, 0.30), 0.44, 0.03, up_dir, M["chairBlack"], "proxy", mass=2.0)
    for s, hh in ((0.11, 0.12), (0.22, 0.045), (0.29, 0.045), (0.36, 0.045), (0.46, 0.08)):
        b.beam(B(-0.22, s), B(0.22, s), hh, 0.022, up_dir, M["chairBlack"], "vis")
    b.beam(P(0, 0.41, -0.12), B(0, 0.12, -0.02), 0.045, 0.02, (rr[0], 0, rr[1]), M["chairBase"], "vis")


# ---------------------------------------------------------------------------- MicroChill
def _fridge(w, M):
    """The MicroChill + microwave: one free body `fridge` (freejoint `fridge_free`; the microwave is a geom
    of it) on furniture sliders, and its hinged door. Pushed back to 5 mm off the loft wall, so the wall
    backs it when the door is pushed shut."""
    fx, fz = ROOM_LAYOUT["fridge"]["x"], ROOM_LAYOUT["fridge"]["z"] - 0.025
    fw, fd, fh = FRIDGE["w"], FRIDGE["d"], FRIDGE["h"]
    x0, x1 = fx, fx + fw
    zback, zbody, zface = fz + 0.01, fz + fd - 0.03, fz + fd     # 0.005 .. 0.465 | door to 0.495
    b = w.child("fridge", (x0 + fw / 2, 0, fz + fd / 2))
    b.b.add_freejoint(name="fridge_free")
    # ~20 kg fridge (cabinet + compressor ballast low at the back) + 11 kg microwave; the cabinet carries
    # the floor contact, priority 1 so its slider friction (0.25) beats the carpet's
    b.box(x0, x1, 0, fh, zback, zbody, M["fridge"], mass=13.5, friction=[FRIDGE_FRICTION, 0.005, 0.0001],
          priority=1)
    b.box(x0 + 0.08, x1 - 0.08, 0.01, 0.17, zback + 0.02, zback + 0.17, M["fridge"], "vis", mass=6.0)
    # freezer door (fixed) on top, louvered vent at the base
    dy0, dy1 = 0.08, fh - 0.006
    split = dy0 + (dy1 - dy0) * 0.70 - 0.002
    b.box(x0 + 0.003, x1 - 0.003, split + 0.004, dy1, zbody, zface, M["fridge"], mass=0.5)
    b.box(x1 - 0.045, x1 - 0.027, split + 0.04, dy1 - 0.035, zface + 0.012, zface + 0.026, M["blackGloss"], "vis")
    b.box(x0 + 0.02, x1 - 0.02, 0.013, 0.073, zbody, zbody + 0.002, M["slot"], "vis")
    for i in range(4):
        y = 0.022 + i * 0.014
        b.box(x0 + 0.03, x1 - 0.03, y - 0.003, y + 0.003, zbody + 0.002, zbody + 0.005, M["fridge"], "vis")
    # microwave on top, front 12 mm proud of the fridge doors
    mw_front = zface + 0.012
    my0 = fh + 0.004
    my1 = my0 + MICROWAVE["h"]
    myc = (my0 + my1) / 2
    b.box(x0, x1, my0, my1, mw_front - MICROWAVE["d"], mw_front, M["fridge"], name="microwave", mass=11.0)
    pcx = x0 + 0.167
    b.box(pcx - 0.155, pcx + 0.155, myc - 0.1225, myc + 0.1225, mw_front, mw_front + 0.008, M["fridge"], "vis")
    b.box(pcx - 0.138, pcx + 0.138, myc - 0.053, myc + 0.109, mw_front + 0.008, mw_front + 0.011,
          M["blackGloss"], "vis")
    b.box(x0 + 0.026, x0 + 0.311, myc - 0.1005, myc - 0.0835, mw_front + 0.012, mw_front + 0.029, M["blackGloss"], "vis")
    cpx = x0 + 0.398
    b.box(cpx - 0.052, cpx + 0.052, myc + 0.074, myc + 0.110, mw_front, mw_front + 0.006, M["lcd"], "vis")
    b.box(cpx - 0.052, cpx + 0.052, myc - 0.075, myc + 0.055, mw_front, mw_front + 0.005, M["buttons"], "vis")
    # power cord plug at the loft-wall outlet behind (visual nicety skipped: hidden)

    # main fridge door, hinged on its -x front corner (the loft's foot post sits 2 cm off the +x
    # side, inside the swing radius of a right-hinged door), opens toward +z into the entry area
    door = b.child("fridge_door", (x0, 0, zface))
    door.b.add_joint(name="fridge_door_hinge", type=HINGE, axis=[0, 0, -1], range=[0, radians(110)],
                     damping=0.5, frictionloss=0.2)
    door.box(x0 + 0.003, x1 - 0.003, dy0, split, zbody + 0.002, zface, M["fridge"], mass=2.0, name="fridge_door_slab")
    hy0, hy1 = dy0 + 0.045, split - 0.045
    door.box(x1 - 0.045, x1 - 0.027, hy0, hy1, zface + 0.028, zface + 0.044, M["blackGloss"], mass=0.1)
    for y in (hy0 + 0.02, hy1 - 0.02):
        door.box(x1 - 0.043, x1 - 0.029, y - 0.01, y + 0.01, zface, zface + 0.028, M["blackGloss"], mass=0.02)
    door.site("fridge_handle", x1 - 0.036, (hy0 + hy1) / 2, zface + 0.036, 0.015)
    door.box(x0 + 0.10, x0 + 0.16, split - 0.05, split - 0.035, zface, zface + 0.002, M["chrome"], "vis")

    # task sites: the front face's center, handholds near the top of the cabinet, 2.5 cm off the face where
    # a resting hand's center is (front face 6 cm in from each side: fl, fr; each side near its front and
    # back edges: lf, lb, rf, rb; l / r as seen facing the front, here l is -x), and the home pose on the floor
    b.site("fridge_front", x0 + fw / 2, fh / 2, zface)
    g = 0.025
    for name, x, z in (("fl", x0 + 0.06, zface + g), ("fr", x1 - 0.06, zface + g), ("lf", x0 - g, zbody - 0.085),
                       ("lb", x0 - g, zback + 0.06), ("rf", x1 + g, zbody - 0.085), ("rb", x1 + g, zback + 0.06)):
        b.site(f"fridge_grip_{name}", x, fh - 0.03, z)
    hx, hy, hyaw = LAYOUT["fridge_home"]
    w.b.add_site(name="fridge_home", pos=[hx, hy, 0.0], quat=[cos(hyaw / 2), 0, 0, sin(hyaw / 2)],
                 size=[0.03, 0, 0], group=4)


# ---------------------------------------------------------------------------- wall fixtures
def _fixtures(w, spec, M):
    # light switch on the loft wall: plate (visual) + the contract rocker (same dynamics as before)
    sw = ROOM_LAYOUT["switch"]
    w.box(sw["x"] - 0.0375, sw["x"] + 0.0375, sw["y"] - 0.0605, sw["y"] + 0.0605, 0, 0.006, M["plastic"], "vis")
    s = w.child("light_switch_body", (sw["x"], sw["y"], 0.01))
    s.b.add_joint(name="light_switch", type=HINGE, axis=[1, 0, 0], range=[-0.3, 0.3], frictionloss=0.05,
                  damping=0.01)
    s.b.add_geom(type=BOX, size=[0.012, 0.008, 0.03], material=M["plastic"], mass=0.01, name="light_switch_rocker")
    s.b.add_site(name="light_switch_paddle", pos=[0, -0.01, 0], size=[0.01, 0, 0], group=4)
    # the rocker may tilt into the plate/wall: never collide it with the static world
    spec.add_exclude(bodyname1="world", bodyname2="light_switch_body")

    # duplex outlets (plate + 2 sockets), faces into the room
    for o in ROOM_LAYOUT["outlets"]:
        if o["wall"] == "loft":
            x, y = o["x"], o["y"]
            w.box(x - 0.035, x + 0.035, y - 0.0575, y + 0.0575, 0, 0.008, M["plastic"], "vis")
            for dy in (-0.0235, 0.0235):
                w.box(x - 0.017, x + 0.017, y + dy - 0.0185, y + dy + 0.0185, 0.008, 0.012, M["whiteSteel"], "vis")
        else:
            z, y = o["z"], o["y"]
            w.box(L - 0.008, L, y - 0.0575, y + 0.0575, z - 0.035, z + 0.035, M["plastic"], "vis")
            for dy in (-0.0235, 0.0235):
                w.box(L - 0.012, L - 0.008, y + dy - 0.0185, y + dy + 0.0185, z - 0.017, z + 0.017,
                      M["whiteSteel"], "vis")

    # cork pinboard on the loft wall under the deck, maple frame, a few pinned papers
    cb = ROOM_LAYOUT["corkboard"]
    x0, x1, y0, y1 = cb["x0"], cb["x1"], cb["y0"], cb["y1"]
    w.box(x0 + 0.02, x1 - 0.02, y0 + 0.02, y1 - 0.02, 0, 0.022, M["cork"], "vis")
    for (a0, a1, b0, b1) in ((x0, x1, y1 - 0.026, y1), (x0, x1, y0, y0 + 0.026),
                             (x0, x0 + 0.026, y0, y1), (x1 - 0.026, x1, y0, y1)):
        w.box(a0, a1, b0, b1, 0, 0.032, M["wood"], "vis")
    for (px, py, pw, ph, m) in ((x0 + 0.25, 1.22, 0.21, 0.28, "paper"), (x0 + 0.62, 1.25, 0.15, 0.15, "paperY"),
                                (x0 + 1.30, 1.18, 0.28, 0.20, "paperB"), (x0 + 1.62, 1.27, 0.14, 0.14, "paperY")):
        w.box(px - pw / 2, px + pw / 2, py - ph / 2, py + ph / 2, 0.022, 0.024, M[m], "vis")


# ---------------------------------------------------------------------------- props
def _container(w, M, name, x, z, r, h, mat, rim):
    """Open-top square container centered at ROOM (x, z) (static body, origin on the floor)."""
    c = w.child(name, (x, 0, z))
    t = 0.015
    c.box(x - r, x + r, 0, t, z - r, z + r, M[mat])
    c.box(x - r, x - r + t, 0, h, z - r, z + r, M[mat])
    c.box(x + r - t, x + r, 0, h, z - r, z + r, M[mat])
    c.box(x - r + t, x + r - t, 0, h, z - r, z - r + t, M[mat])
    c.box(x - r + t, x + r - t, 0, h, z + r - t, z + r, M[mat])
    for (a0, a1, b0, b1) in ((x - r - 0.004, x + r + 0.004, z - r - 0.004, z - r + t + 0.002),
                             (x - r - 0.004, x + r + 0.004, z + r - t - 0.002, z + r + 0.004),
                             (x - r - 0.004, x - r + t + 0.002, z - r - 0.004, z + r + 0.004),
                             (x + r - t - 0.002, x + r + 0.004, z - r - 0.004, z + r + 0.004)):
        c.box(a0, a1, h - 0.04, h + 0.004, b0, b1, M[rim], "vis")
    c.site(f"{name}_opening", x, h, z)
    return c


def _props(w, M):
    hp, tb = ROOM_LAYOUT["hamper"], ROOM_LAYOUT["trash_bin"]
    _container(w, M, "hamper", hp["x"], hp["z"], hp["r"], hp["h"], "hamper", "hamperRim")
    _container(w, M, "trash_bin", tb["x"], tb["z"], tb["r"], tb["h"], "bin", "bag")

    # laundry: flat rigid "cloth" (same collision box/mass/friction as before) + visual detail
    # kept inside each footprint. Placed in floor_clear, well away from robot_spawn.
    spots = [(1.10, 2.62, 0.3), (2.35, 2.68, -0.5), (2.62, 1.78, 1.1)]
    looks = [("shirt", "shirtDark"), ("denim", "denimDark"), ("towel", "towelStripe")]
    for i, ((x, z, yaw), (m0, m1)) in enumerate(zip(spots, looks)):
        lb = w.child(f"laundry_{i}", (x, 0.016, z), quat=[cos(yaw / 2), 0, 0, sin(yaw / 2)])
        lb.b.add_freejoint(name=f"laundry_{i}_free")
        lb.b.add_geom(type=BOX, size=[0.14, 0.10, 0.015], material=M[m0], mass=0.3, friction=[1.2, 0.01, 0.001])
        detail = {0: [((0.06, 0.0, 0.0), (0.03, 0.06, 0.002))],                     # collar band
                  1: [((0.0, 0.0, 0.0), (0.13, 0.004, 0.002)), ((0.12, 0.0, 0.0), (0.012, 0.095, 0.002))],
                  2: [((0.10, 0.0, 0.0), (0.012, 0.095, 0.002)), ((-0.10, 0.0, 0.0), (0.012, 0.095, 0.002))]}[i]
        for (px, py, _), (sx, sy, sz) in detail:
            lb.b.add_geom(type=BOX, pos=[px, py, 0.015 + sz], size=[sx, sy, sz], material=M[m1], **_ROLE["vis"],
                          density=0.0)
    tbag = w.child("trash_bag", (2.95, 0.10, 2.35))
    tbag.b.add_freejoint(name="trash_bag_free")
    tbag.b.add_geom(type=ELLIPSOID, size=[0.14, 0.12, 0.10], material=M["bag"], mass=0.5)
    tbag.b.add_geom(type=ELLIPSOID, pos=[0, 0, 0.10], size=[0.03, 0.03, 0.035], material=M["bag"], **_ROLE["vis"],
                    density=0.0)


# ---------------------------------------------------------------------------- lights + cameras
def _lights(spec, w, M):
    """Daylight is localized: a shadow-casting sun through the window, plus an attenuated skylight
    spot and a floor-bounce spot just inside the glass, so the window side is bright and the closet
    side falls off. The ceiling fixture is the main interior source (it also lifts the ambient)."""
    wb = spec.worldbody
    spot = mujoco.mjtLightType.mjLIGHT_SPOT
    center = to_mj(L / 2, 1.0, W / 2)
    sun_dir = np.array([-0.80, -0.22, -0.56])
    sun_dir /= np.linalg.norm(sun_dir)
    wb.add_light(name="sun", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=center - 6 * sun_dir,
                 dir=sun_dir, diffuse=[0.80, 0.71, 0.56], specular=[0.3, 0.28, 0.25],
                 ambient=[0.07, 0.07, 0.075], castshadow=True)
    wb.add_light(name="window_sky", type=spot, pos=to_mj(L - 0.12, 1.75, W / 2), dir=[-1, 0, -0.30],
                 diffuse=[0.55, 0.58, 0.64], specular=[0.05, 0.05, 0.06], attenuation=[1, 0, 0.08],
                 cutoff=85, exponent=1, castshadow=True)
    wb.add_light(name="window_bounce", type=spot, pos=to_mj(L - 0.9, 0.05, W / 2), dir=[-0.45, 0, 1],
                 diffuse=[0.30, 0.29, 0.27], specular=[0, 0, 0], attenuation=[1, 0, 0.12],
                 cutoff=85, exponent=1, castshadow=False)
    lb = ROOM_LAYOUT["lightbox"]
    wb.add_light(name="ceiling_light", type=spot,
                 pos=to_mj(lb["x"], H - LIGHTBOX["h"] - 0.012, lb["z"]), dir=[0, 0, -1],
                 diffuse=[0.76, 0.72, 0.63], specular=[0.15, 0.15, 0.13], ambient=[0.28, 0.27, 0.25],
                 attenuation=[1, 0, 0.02], cutoff=89, exponent=1, castshadow=True)
    # the fixture's light bounced off the floor: lights the ceiling / undersides; toggled with it
    wb.add_light(name="ceiling_bounce", type=spot, pos=to_mj(lb["x"], 0.3, lb["z"]), dir=[0, 0, 1],
                 diffuse=[0.36, 0.35, 0.32], specular=[0, 0, 0], attenuation=[1, 0, 0.05],
                 cutoff=89, exponent=1, castshadow=False)
    spec.visual.headlight.ambient = [0.08, 0.08, 0.08]
    spec.visual.headlight.diffuse = [0.10, 0.10, 0.10]
    spec.visual.headlight.specular = [0.02, 0.02, 0.02]
    # tight, room-scale directional shadow frustum + camera clip planes
    spec.stat.extent = 4.5
    spec.stat.center = to_mj(L / 2, 1.1, W / 2)
    spec.visual.map.shadowclip = 0.9
    spec.visual.map.znear = 0.005


def _cameras(w):
    wb = w.b
    for name, eye, tgt, fovy in [
        # cam_door hangs above the leaf (top 2.01) so the opening door never swallows it
        ("cam_door", to_mj(0.80, 2.25, 0.50), to_mj(2.90, 0.50, 3.10), 74),
        ("cam_window", to_mj(3.95, 1.95, 2.30), to_mj(0.40, 0.75, 1.85), 72),
        ("cam_corner", to_mj(0.80, 2.30, 3.25), to_mj(3.30, 0.70, 1.00), 72),
    ]:
        wb.add_camera(name=name, pos=eye, quat=look_at_quat(eye, tgt), fovy=fovy)
    # straight down, image right = window wall (+x), image up = loft wall: matches the official plan
    wb.add_camera(name="cam_plan", pos=to_mj(L / 2, 9.6, W / 2), quat=[1, 0, 0, 0], fovy=38)


# ---------------------------------------------------------------------------- entry points
def build_room(spec: mujoco.MjSpec) -> None:
    M = _materials(spec)
    w = _Body(spec.worldbody)
    _shell(w, M)
    _ceiling(w, M)
    _door(w, M)
    _window(w, M)
    _radiator(w, M)
    _closet(w, M)

    # beds: both heads at the window end; loft on the loft wall, bunk on the bunk wall
    lo, bu = ROOM_LAYOUT["loft"], ROOM_LAYOUT["bunk"]
    _bed(w, M, "bed_loft", lo["x"], lo["z"], lo["z"] + BED["W"], [BED["loft"]["deck"]], BED["loft"],
         ["duvet"], ROOM_LAYOUT["loftLadder"], (lo["x"] + 0.10, lo["x"] + 0.10 + 1.42))
    _bed(w, M, "bed_bunk", bu["x"], bu["z"], bu["z"] - BED["W"], [BED["bunk"]["deckLo"], BED["bunk"]["deckHi"]],
         BED["bunk"], ["sage", "blanket"], ROOM_LAYOUT["bunkLadder"],
         (bu["x"] + BED["L"] - 0.10 - 1.42, bu["x"] + BED["L"] - 0.10))
    db = ROOM_LAYOUT["dresserBunk"]
    dres = w.child("dresser_bunk", (db["x"] + DRESSER["w"] / 2, 0, db["z"] - DRESSER["d"] / 2))
    _dresser(_Frame(dres, (db["x"] + DRESSER["w"] / 2, db["z"] - DRESSER["d"]), (0, -1)), M)

    # desks: two under the loft (fronts +z), desk 3 backed to the window (front -x)
    dfz = 0.02 + DESK["d"]
    _desk(w, M, "desk_a", (ROOM_LAYOUT["deskA"]["cx"], dfz), (0, 1), LOFT_DESK_W, props=[_mug(-0.30, 0.20)])
    _desk(w, M, "desk_b", (ROOM_LAYOUT["deskB"]["cx"], dfz), (0, 1), LOFT_DESK_W)
    d3x = L - 0.02 - DESK["d"]
    _desk(w, M, "desk_3", (d3x, ROOM_LAYOUT["desk3"]["cz"]), (-1, 0), DESK["w"],
          back_clear=(L - 0.02) - (L - RADIATOR["d"] - 0.01), props=[_laptop(-0.10, 0.30)])
    for name, key, facing in (("chair_a", "chairA", (0, -1)), ("chair_b", "chairB", (0, -1)),
                              ("chair_3", "chair3", (1, 0))):
        _chair(w, M, name, ROOM_LAYOUT[key]["x"], ROOM_LAYOUT[key]["z"], facing)

    _fridge(w, M)
    _fixtures(w, spec, M)
    _props(w, M)

    rs = ROOM_LAYOUT["robot_spawn"]
    w.site("robot_spawn", rs["x"], 0, rs["z"], 0.03)
    _lights(spec, w, M)
    _cameras(w)


def sync_lights(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Ceiling light + lens glow follow the wall switch."""
    on = data.joint("light_switch").qpos[0] > 0
    model.light("ceiling_light").active = on
    model.light("ceiling_bounce").active = on
    model.material("lightbox_lens").emission = 1.0 if on else 0.0
