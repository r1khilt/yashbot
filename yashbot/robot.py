"""Unitree G1 (with Dex3-1 hands) from MuJoCo Menagerie, fetched on first use."""
import os
import subprocess
from pathlib import Path

MENAGERIE_URL = "https://github.com/google-deepmind/mujoco_menagerie.git"
MENAGERIE_COMMIT = "526cc497b73413ecd990200b926be9357c6e6b26"  # pinned
CACHE = Path(os.environ.get("YASHBOT_CACHE", Path.home() / ".cache" / "yashbot"))
MENAGERIE_DIR = CACHE / "mujoco_menagerie"
G1_XML = MENAGERIE_DIR / "unitree_g1" / "g1_with_hands.xml"

# Actuator groups (actuator names == joint names in the menagerie model).
LEGS = [f"{s}_{j}_joint" for s in ("left", "right")
        for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
              "wrist_roll", "wrist_pitch", "wrist_yaw")
HAND_JOINTS = ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")


def arm(side):
    return [f"{side}_{j}_joint" for j in ARM_JOINTS]


def hand(side):
    return [f"{side}_hand_{j}_joint" for j in HAND_JOINTS]


def ensure_g1() -> Path:
    """Sparse-clone just unitree_g1/ from Menagerie (~38 MB) at a pinned commit."""
    if G1_XML.exists():
        return G1_XML
    CACHE.mkdir(parents=True, exist_ok=True)
    run = lambda *a, **k: subprocess.run(a, check=True, **k)
    if not (MENAGERIE_DIR / ".git").exists():
        run("git", "clone", "--filter=blob:none", "--no-checkout", "--sparse",
            MENAGERIE_URL, str(MENAGERIE_DIR))
    run("git", "-C", str(MENAGERIE_DIR), "sparse-checkout", "set", "unitree_g1")
    run("git", "-C", str(MENAGERIE_DIR), "checkout", "-q", MENAGERIE_COMMIT)
    return G1_XML
