"""Measured entry in MuJoCo coordinates. Enter facing +y, with the bunk on the right (+x)."""
from math import cos, pi, sin

from ..spec import look_at_quat
from .hd_books import build_books
from .hd_toiletries import build_toiletries
from .yash_room import _ell, _quad
from .yash_room_common import ALCOVE, BOX, CEIL_Z, DOOR, HINGE, LIGHT, ROLE, SOFFIT_Z, SWITCH_ON, Y0, Body

# Keep the measured leaf width. Recenter the jambs and leave space for the
# room-side knob between the open leaf and the right closet partition.
ENTRY_LEFT, ENTRY_RIGHT = -0.46, 0.54
LIGHTS_SPAWN = (-0.075, 0.085, -1.72, -1.53)
SHELF_MID = (Y0 + ALCOVE["y"]) / 2
BOARDS = (0.35, 0.71, 1.07, 1.43, 1.79, 2.15)  # top surfaces, estimated from walkthrough
PLATE_Z = (BOARDS[2] + BOARDS[3] - 0.020) / 2


def _door(spec, w):
    half = (DOOR["x1"] - DOOR["x0"]) / 2
    y, h, t = DOOR["y"], DOOR["h"], DOOR["t"]
    frame = Body(w, "door_frame", origin=(0, y, 0))
    for left, right in ((ENTRY_LEFT, -half - 0.005), (half + 0.005, ENTRY_RIGHT)):
        frame.box(left, right, Y0 - 0.15, y + 0.009, 0, h + 0.005, "yr_trim", "col")
    frame.box(ENTRY_LEFT, ENTRY_RIGHT, Y0 - 0.15, y + 0.009, h + 0.005, SOFFIT_Z, "yr_trim", "col")
    for x in (-half, half):
        frame.box(x - 0.012, x + 0.012, y - t - 0.018, y - t - 0.003, 0, h, "yr_trim", "col")
    frame.box(-half, half, Y0 - 0.15, y + 0.01, 0, 0.005, "yr_brushed", "col", name="door_threshold")
    for z in (0.28, 1.17, 2.06):
        frame.cyl((half, y, z - 0.054), (half, y, z + 0.054), 0.008, "yr_brass", "vis")

    # The hinge pin is on the room face. Positive q rotates -x into +y.
    d = Body(w, "door", origin=(half, y, 0))
    d.b.add_joint(name="door_hinge", type=HINGE, axis=[0, 0, -1], range=[0, pi / 2],
                  damping=2.0, frictionloss=0.5)
    d.box(-half, half, y - t, y, 0.012, h, "yr_door", "col", name="door_leaf", mass=15)
    for z in (0.28, 1.17, 2.06):
        d.box(half - 0.036, half, y, y + 0.002, z - 0.05, z + 0.05, "yr_brass", "vis")

    # Both knobs and their roses turn with the leaf. The grasp site follows
    # the center of the room-side knob, matching the original close_door task.
    x, z = -half + 0.064, DOOR["knob_z"]
    for face, side in ((y, 1), (y - t, -1)):
        d.cyl((x, face, z), (x, face + side * 0.009, z), 0.034, "yr_brushed", "col", mass=0.05)
        d.cyl((x, face + side * 0.009, z), (x, face + side * 0.044, z), 0.013, "yr_brass", "col", mass=0.05)
        _ell(d, (x, face + side * 0.058, z), 0.028, "yr_brushed", "col", mass=0.1)
        d.cyl((x, face + side * 0.084, z), (x, face + side * 0.087, z), 0.009, "yr_brass", "vis")
        d.cyl((0, face, 1.52), (0, face + side * 0.006, 1.52), 0.009, "yr_brass", "vis")
        d.cyl((0, face + side * 0.006, 1.52), (0, face + side * 0.007, 1.52), 0.005, "yr_shadow", "vis")
    d.site("door_handle", (x, y + 0.058, z))
    d.box(x - 0.002, x + 0.002, y + 0.087, y + 0.088, z - 0.006, z + 0.006, "yr_shadow", "vis")

    d.box(-0.070, 0.25, y, y + 0.052, h - 0.102, h - 0.018, "yr_closer", "col", name="door_closer", mass=0.8)
    d.cyl((0.21, y + 0.025, h - 0.018), (0.21, y + 0.025, h - 0.003), 0.011, "yr_brushed", "vis")
    # Only the warning label uses the walkthrough crop, so the hardware and
    # paint keep their real depth and cast shadows as the light changes.
    if spec.material("yr_door_front") is not None:
        _quad(spec, d, "entry_label", (0.178, y + 0.0525, h - 0.086), (-0.22, 0, 0), (0, 0, 0.021),
              "yr_door_front", uv=((0.29, 0.026), (0.545, 0.026), (0.545, 0.016), (0.29, 0.016)))


def _plate(shelf):
    """Duplex outlet and working rocker on the center post facing the open door."""
    x, y, z = ENTRY_LEFT, SHELF_MID, PLATE_Z
    plate = Body(shelf, "shelf_outlet", (x, y, z))
    plate.box(x, x + 0.007, y - 0.059, y + 0.059, z - 0.058, z + 0.058,
              "yr_plastic", "col", name="shelf_faceplate")
    socket, rocker = y - 0.024, y + 0.024
    for i, h in enumerate((z - 0.019, z + 0.019)):
        plate.cyl((x + 0.007, socket, h), (x + 0.010, socket, h), 0.016, "yr_trim", "col",
                  name=f"outlet_{i}")
        for dy in (-0.0064, 0.0064):
            plate.box(x + 0.010, x + 0.0106, socket + dy - 0.001, socket + dy + 0.001,
                      h - 0.001, h + 0.007, "yr_black_matte", "vis")
        plate.cyl((x + 0.010, socket, h - 0.009), (x + 0.0106, socket, h - 0.009),
                  0.0026, "yr_black_matte", "vis")
    for sy, sz in ((socket, z), (rocker, z - 0.048), (rocker, z + 0.048)):
        plate.cyl((x + 0.007, sy, sz), (x + 0.008, sy, sz), 0.0026, "yr_brushed", "vis")
        plate.box(x + 0.008, x + 0.0083, sy - 0.002, sy + 0.002, sz - 0.0004, sz + 0.0004, "yr_shadow", "vis")
    plate.box(x + 0.007, x + 0.011, rocker - 0.017, rocker + 0.017, z - 0.036, z + 0.036, "yr_trim", "vis")
    plate.box(x + 0.011, x + 0.012, rocker - 0.014, rocker + 0.014, z - 0.032, z + 0.032, "yr_shadow", "vis")

    # The pivot clears the faceplate at both limits. Positive q depresses
    # the upper end. The task site is the lower half a finger pushes to turn off.
    sw = Body(plate, "light_switch_body", (x + 0.024, rocker, z),
              quat=[cos(SWITCH_ON / 2), 0, -sin(SWITCH_ON / 2), 0])
    sw.b.add_joint(name="light_switch", type=HINGE, axis=[0, -1, 0], range=[-0.3, 0.3], ref=SWITCH_ON,
                   frictionloss=0.035, damping=0.006, armature=0.000025, solref_limit=[0.005, 1])
    sw.b.add_geom(name="light_switch_rocker", type=BOX, size=[0.007, 0.012, 0.030],
                  material="yr_plastic", mass=0.01, **ROLE["col"])
    sw.b.add_site(name="light_switch_paddle", pos=[0.007, 0, -0.021], size=[0.007, 0, 0], group=4)


def _bottle(parent, name, x, y, z, radius, height, color, cap):
    obj = Body(parent, name, (x, y, z))
    obj.cyl((x, y, z), (x, y, z + height), radius, "yr_" + color, "col", mass=0.22)
    _ell(obj, (x, y, z + height), (radius, radius, 0.018), "yr_" + color)
    obj.cyl((x, y, z + height), (x, y, z + height + 0.028), radius * 0.71, "yr_" + cap, "col", mass=0.015)
    for start, finish, mat in ((0.22, 0.72, "yr_label"), (0.58, 0.68, "yr_" + cap)):
        obj.cyl((x, y, z + start * height), (x, y, z + finish * height), radius + start * 0.002, mat, "vis")
    return obj


def _shelf(spec, w):
    x0, x1, end = ALCOVE["left"], ENTRY_LEFT, ALCOVE["y"]
    m = SHELF_MID
    s = Body(w, "entry_shelf", (x1, m, 0))
    # Five open bays above a recessed dark plinth, from the first three
    # seconds of IMG_2639.mov. Heights and outlet mounting are estimates.
    a, b = Y0 + 0.022, end - 0.022
    s.box(x0, x0 + 0.020, Y0, end, 0, BOARDS[-1], "yr_white", "col", name="shelf_back")
    for edge in (Y0, b):
        s.box(x0 + 0.020, x1, edge, edge + 0.022, BOARDS[0] - 0.020, BOARDS[-1], "yr_white", "col")
    s.box(x0 + 0.02, x1 - 0.06, a, b, 0, BOARDS[0] - 0.020, "yr_cove", "col")
    for i, height in enumerate(BOARDS):
        s.box(x0 + 0.020, x1, a, b, height - 0.020, height, "yr_white", "col", name=f"shelf_board_{i}")
    # A narrow center post keeps the faceplate flush with the leading edge
    # and accessible between the two toiletry bins.
    s.box(x0 + 0.020, x1, m - 0.075, m + 0.075, BOARDS[2], BOARDS[3] - 0.020, "yr_white", "col", name="shelf_center")
    _plate(s)

    build_books(spec, s, BOARDS[1])
    build_toiletries(spec, w, s, BOARDS[2:5])


def build_entry(spec, w):
    _door(spec, w)
    _shelf(spec, w)
    x, y = LIGHT["x"], LIGHT["y"]
    fixture = Body(w, "ceiling_fixture", (x, y, CEIL_Z))
    for z0, z1, radius, mat in ((0.028, 0, 0.20, "yr_trim"), (0.041, 0.028, 0.195, "yr_brushed"),
                                (0.055, 0.041, 0.175, "lightbox_lens")):
        fixture.cyl((x, y, CEIL_Z - z0), (x, y, CEIL_Z - z1), radius, mat, "ceil",
                    name=mat if mat == "lightbox_lens" else None, shadow=False)
    eye = (0.06, -0.985, 1.84)
    w.b.add_camera(name="cam_shelf", pos=eye, quat=look_at_quat(eye, (-0.20, -1.68, PLATE_Z)), fovy=50)
