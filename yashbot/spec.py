"""Units 1-3 triple (UC Berkeley) -- room dimensions, in meters.

Ported from ~/coding/blackwell-dorm/src/unit-triple/spec.js (v7), which was
built from the official Berkeley Housing room sheet + render + our photos.

Two coordinate frames:

  ROOM frame (same as the Three.js spec, y-up):
    origin = upper-left interior corner at the floor
    +x = entry/closet wall (x=0) -> window wall (x=L)
    +z = loft wall (z=0) -> bunk wall (z=W)
    +y = up

  MUJOCO world frame (z-up, right-handed), origin = room floor center:
    mj_x = x - L/2          (+x toward the window)
    mj_y = W/2 - z          (+y toward the loft wall)
    mj_z = y                (up)

Always write room geometry in ROOM coords and convert with to_mj().
"""
from math import pi

import numpy as np

ROOM = dict(L=4.19, W=4.01, H=2.72, wallT=0.15, baseH=0.10)

DOOR = dict(z0=0.12, w=0.91, h=2.03, leafT=0.045, hingeZ=1.03, maxOpenDeg=96, leverY=1.00,
            casingW=0.075, casingT=0.018, peepY=1.50,
            # sim-only: the hinge pin sits this far proud of the closed leaf's room face (room +x).
            # With the pin exactly at the jamb, any swing past 90 deg drives the leaf into closet
            # partition 0 (which starts at hingeZ); 7.5 cm of offset clears it over the full 96 deg.
            pivotX=0.075)

WINDOW = dict(z0=0.20, w=3.61, y0=0.78, h=1.64, frameT=0.05, frameD=0.11,
              mullions=[1.20, 2.41], transomY=1.20, sillD=0.14, sillT=0.03)

CEIL = dict(ribW=0.14, ribD=0.20, ribZ=[0.48, 1.24, 2.00, 2.76, 3.52], beamD=0.30, beamW=0.28)

ENTRY = dict(x1=1.16, z1=1.08)  # lino patch at the door corner

CURTAIN = dict(drop=1.65, z0=WINDOW["z0"], z1=WINDOW["z0"] + WINDOW["w"],
               bunchW=0.26, folds=6, foldD=0.036)  # panels stacked back at both jambs

BED = dict(L=2.13, W=1.01, mattL=2.03, mattW=0.91, mattH=0.18, postW=0.078, postD=0.078,
           railH=0.14, rungN=4, rungY0=0.36,
           bunk=dict(deckLo=0.40, deckHi=1.50, postH=2.02, guardH=0.30),
           loft=dict(deck=1.58, postH=2.02, guardH=0.30))

LADDER = dict(w=0.40, railW=0.075, railT=0.035, rungT=0.032, rungN=4)

CLOSET = dict(z0=1.03, bayW=1.37, partT=0.08, bays=2, depth=0.62, headerY=2.06,
              shelfY=1.88, rodY=1.66, mirror=dict(w=0.34, h=1.42, y0=0.42))

DRESSER = dict(w=0.62, d=0.52, h=0.72, drawers=4)
DESK = dict(w=1.07, d=0.61, topT=0.035, h=0.75, pedW=0.40, kneeH=0.62, modestyT=0.018)
# Two full 1.07 m desks (2.14 m) don't fit between the loft's end-frame posts (1.974 m clear),
# so the two under-loft desks are trimmed to share that span.
LOFT_DESK_W = round((BED["L"] - 2 * BED["postW"]) / 2 - 0.004, 3)
CHAIR = dict(seatH=0.46, seatW=0.47, seatD=0.45, backH=0.52, baseR=0.30)
FRIDGE = dict(w=0.48, d=0.50, h=0.87)      # black MicroChill
MICROWAVE = dict(w=0.48, d=0.38, h=0.28)   # sits on the fridge
RADIATOR = dict(w=2.55, d=0.12, h=0.24, y0=0.10)
LIGHTBOX = dict(w=1.22, d=0.30, h=0.09)

BED_X = ROOM["L"] - BED["L"] - 0.12  # beds stop 12 cm from the window

LAYOUT = dict(
    loft=dict(x=BED_X, z=0.03),
    bunk=dict(x=BED_X, z=ROOM["W"] - 0.02),
    dresserBunk=dict(x=BED_X - DRESSER["w"] - 0.02, z=ROOM["W"] - 0.02),
    fridge=dict(x=BED_X - FRIDGE["w"] - 0.02, z=0.02),
    deskA=dict(cx=BED_X + BED["postW"] + 0.002 + LOFT_DESK_W / 2, z=0.02 + DESK["d"] / 2),
    deskB=dict(cx=BED_X + BED["postW"] + 0.006 + LOFT_DESK_W * 1.5, z=0.02 + DESK["d"] / 2),
    # chairs sit in front of each desk's knee space; B also stays clear of the loft ladder
    chairA=dict(x=2.33, z=1.18, rotY=pi),
    chairB=dict(x=3.25, z=1.18, rotY=pi),
    desk3=dict(cz=2.08),
    # pulled back from 3.51: the chairs are free bodies now and a seat must not start inside desk 3
    chair3=dict(x=3.36, z=2.08, rotY=pi / 2),
    radiator=dict(cz=2.005),
    lightbox=dict(x=2.10, z=2.38),
    switch=dict(x=0.18, y=1.15),  # on the LOFT wall (z=0), faces +z
    corkboard=dict(x0=BED_X + 0.08, x1=BED_X + BED["L"] - 0.08, y0=0.98, y1=1.42),
    outlets=[dict(wall="loft", x=1.75, y=0.35), dict(wall="loft", x=4.02, y=0.35),
             dict(wall="loft", x=0.34, y=1.04), dict(wall="window", z=0.42, y=0.35),
             dict(wall="window", z=3.60, y=0.35)],
    sprinklers=[dict(x=1.45, z=2.42), dict(x=3.08, z=1.05)],
    smoke=dict(x=0.75, z=0.85),
    # ladders (x = ladder centerline). Loft: angled, at the window end (ref 9.32.55).
    # Bunk: near-vertical at the foot end (ref 9.30.59) so its feet stay out of floor_clear.
    loftLadder=dict(x=BED_X + BED["L"] - BED["postW"] - 0.002 - LADDER["w"] / 2, lean=0.30),
    bunkLadder=dict(x=BED_X + 0.30, lean=0.05),
    # --- sim-only props (not in the Three.js spec) ---
    hamper=dict(x=0.85, z=3.62, r=0.20, h=0.55),     # between closet front and bunk dresser
    trash_bin=dict(x=1.20, z=0.26, r=0.17, h=0.45),  # entry corner, outside the door swing
    robot_spawn=dict(x=1.60, z=2.00),                # open floor, room center-left
    floor_clear=dict(x0=0.90, x1=3.00, z0=1.55, z1=2.90),  # open carpet for spawning props
)

COLORS = dict(  # 0xRRGGBB, from the Three.js spec
    wall=0xefe9dd, trim=0xf6f4ee, ceiling=0xf1ede4, carpet=0x6e7a70, lino=0xcdc6b4,
    cove=0x4c4f52, wood=0xc0925a, woodDark=0x9e7443, doorLeaf=0x8a5f38, metalDark=0x3a3a3d,
    chrome=0xd9dbde, alu=0x35312c, glass=0xcfe0ea, mattress=0x2b4570, duvet=0xf0ede6,
    blanket=0x9aa1aa, pillow=0xfaf8f2, chairBlack=0x232527, fridge=0x18181a,
    curtain=0xc7b08c, partition=0xf4f2ec, cork=0xc09a63, radiator=0xe9e6de,
    lightLens=0xf5f2e8,
    brushed=0xb7babd, sheet=0xe9e6df, chairBase=0x1b1c1e, brace=0xd7d9da, neighbor=0xcfc8bb,
)


def rgba(name_or_hex, a=1.0):
    h = COLORS[name_or_hex] if isinstance(name_or_hex, str) else name_or_hex
    return [((h >> 16) & 255) / 255, ((h >> 8) & 255) / 255, (h & 255) / 255, a]


def to_mj(x, y, z):
    """ROOM (x, y-up, z) -> MuJoCo world (x, y, z-up)."""
    return np.array([x - ROOM["L"] / 2, ROOM["W"] / 2 - z, y])


def size_mj(dx, dy, dz):
    """Full extents along ROOM x, y(up), z -> MuJoCo box half-sizes."""
    return np.array([dx / 2, dz / 2, dy / 2])


def yaw_quat(theta):
    """Quaternion (w,x,y,z) for a rotation of theta about MuJoCo +z.

    A ROOM-frame rotY of a maps to a MuJoCo yaw of a (rotation about the up
    axis keeps its sign under this frame change).
    """
    return np.array([np.cos(theta / 2), 0.0, 0.0, np.sin(theta / 2)])


def look_at_quat(eye, target, up=(0.0, 0.0, 1.0)):
    """MuJoCo camera quat (w,x,y,z) for a camera at `eye` looking at `target` (MuJoCo coords)."""
    import mujoco
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    zc = -f                                   # MuJoCo cameras look down their -z
    xc = np.cross(np.asarray(up, float), zc)
    xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([xc, yc, zc]).flatten())
    return q
