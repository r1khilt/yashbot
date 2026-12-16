"""Build only the public files for the loopback viewer. Optional --watch follows room edits."""
import argparse
import json
import shutil
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/dorm"
SITE = OUT / "site"
FRAME = SITE / "frame"
UI = ROOT / "tools/dorm"
STILLS = OUT / "stills"
PREVIEWS = ROOT / "media/dorm_hd"
THREE = OUT / "node_modules/three"
if not THREE.exists():
    THREE = ROOT.parent / "berkeleytime/node_modules/three"


def geometry():
    """Expand the MuJoCo face/normal/UV indices into interleaved Three.js vertex streams."""
    path = FRAME / "scene.json"
    meta = json.loads(path.read_text())
    meta["meshes"] = {}
    with np.load(FRAME / "meshes.npz") as archive:
        a = dict(archive)
    with (FRAME / "geometry.bin").open("wb") as f:
        for i in sorted({g["mesh"] for g in meta["parts"] if g["kind"] == "MESH"}):
            start = a["faceadr"][i]
            faces = slice(start, start+a["facenum"][i])
            xyz = a["vert"][a["vertadr"][i]+a["face"][faces].ravel()]
            normal = a["normal"][a["normaladr"][i]+a["facenormal"][faces].ravel()]
            uv = np.zeros((len(xyz), 2), dtype="f")
            if a["texcoordadr"][i] >= 0:
                uv[:] = a["texcoord"][a["texcoordadr"][i]+a["facetexcoord"][faces].ravel()]
                uv[:, 1] = 1-uv[:, 1]
            meta["meshes"][str(i)] = dict(offset=f.tell()//4, count=len(xyz))
            np.hstack((xyz, normal, uv)).astype("<f4").tofile(f)
    path.write_text(json.dumps(meta, separators=(",", ":")))


def build(three, rebuild, photos):
    FRAME.mkdir(exist_ok=True, parents=True)
    (SITE / "photos").mkdir(exist_ok=True)
    shutil.copy(UI / "index.html", SITE)
    shutil.copy(UI / "contact-light.js", SITE)
    for addon in ("postprocessing/Pass.js", "objects/Reflector.js"):
        code = (three / "examples/jsm" / addon).read_text()
        (SITE / Path(addon).name).write_text(code.replace("from 'three'", "from '/three.js'"))
    shutil.copy(three / "build/three.module.min.js", SITE / "three.js")
    shutil.copy(three / "LICENSE", SITE / "three-LICENSE.txt")
    if rebuild:
        subprocess.run([sys.executable, ROOT / "scripts/export_dorm.py", "--output", FRAME], check=True)
        geometry()
    if photos:
        # A fresh checkout can open the gallery before Blender is installed.
        for path in PREVIEWS.glob("*.jpg"):
            dest = SITE / "photos" / path.name
            if not dest.with_suffix(".png").exists():
                shutil.copy2(path, dest)
        for path in STILLS.glob("cam_*.png"):
            dest = SITE / "photos" / path.stem[4:]
            if dest.with_suffix(".png").exists() and dest.with_suffix(".png").stat().st_mtime >= path.stat().st_mtime:
                continue
            # Blender can still be writing when a watcher notices the new mtime.
            with path.open("rb") as image_file:
                if path.stat().st_size < 12:
                    raise OSError(f"Waiting for {path}")
                image_file.seek(-12, 2)
                if image_file.read(8) != b"\0\0\0\0IEND":
                    raise OSError(f"Waiting for {path}")
            with Image.open(path) as im:
                im.thumbnail((2800, 1575))
                im.convert("RGB").save(dest.with_suffix(".tmp"), format="JPEG", quality=95, subsampling=0)
            dest.with_suffix(".tmp").replace(dest.with_suffix(".jpg"))
            shutil.copy2(path, dest.with_suffix(".tmp"))
            dest.with_suffix(".tmp").replace(dest.with_suffix(".png"))
    manifest = {p.stem: p.stat().st_mtime for p in (SITE / "photos").glob("*.jpg")}
    manifest.update({p.stem+"_full": True for p in (SITE / "photos").glob("*.png")})
    cameras = json.loads((FRAME / "scene.json").read_text())["cameras"]
    manifest["liveViews"] = [name.removeprefix("cam_") for name in cameras]
    shutil.copy(UI / "live.js", SITE)
    manifest["live"] = max(p.stat().st_mtime for p in (*UI.glob("*.js"), FRAME / "geometry.bin"))
    temp = SITE / "manifest.tmp"
    temp.write_text(json.dumps(manifest))
    temp.replace(SITE / "manifest.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--three", type=Path, default=THREE)
    p.add_argument("--watch", action="store_true")
    args = p.parse_args()
    package = args.three / "package.json"
    if not package.is_file() or json.loads(package.read_text()).get("version") != "0.170.0":
        p.error("Install the viewer dependency with npm install --prefix out/dorm three@0.170.0")
    old = [None] * 3
    while True:
        scene = [*ROOT.glob("yashbot/rooms/*.py"), *ROOT.glob("yashbot/skins/**/*.py"),
                 *ROOT.glob("assets/dorm_hd/**/*"), ROOT / "scripts/export_dorm.py"]
        current = [max((p.stat().st_mtime for p in files), default=0)
                   for files in (scene, UI.glob("*"), STILLS.glob("cam_*.png"))]
        if current != old:
            try:
                build(args.three, current[0] != old[0], current[2] != old[2])
            except (OSError, SyntaxError, subprocess.CalledProcessError) as error:
                if not args.watch:
                    raise
                print(error, file=sys.stderr)
                time.sleep(3)
                continue
            old = current
        if not args.watch:
            break
        time.sleep(2)
