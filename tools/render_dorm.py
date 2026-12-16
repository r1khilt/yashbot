"""Blender background script for path-traced stills and a packed, editable .blend.

Run after scripts/export_dorm.py. Geometry is always taken from a single MuJoCo frame.
"""
import argparse
import json
from math import radians, tan
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector
import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "dorm_hd"


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frame", type=Path, default=Path("out/dorm/frame"))
    p.add_argument("--output", type=Path, default=Path("out/dorm"))
    p.add_argument("--camera", nargs="+", default=["cam_interior"])
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--save", action="store_true", help="save a packed .blend alongside the still")
    return p.parse_args(sys.argv[sys.argv.index("--") + 1:])


def setup(args):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    cycles = bpy.context.preferences.addons['cycles'].preferences
    for backend in ('METAL', 'OPTIX', 'CUDA', 'HIP'):
        if cycles.get_devices_for_type(backend):
            cycles.compute_device_type = backend
            for d in cycles.devices:
                d.use = d.type == backend
            s.cycles.device = 'GPU'
            break
    s.cycles.samples = args.samples
    s.cycles.max_bounces = 7
    s.cycles.diffuse_bounces = 4
    s.cycles.glossy_bounces = 3
    s.cycles.use_denoising = True
    s.cycles.sample_clamp_indirect = 8
    s.cycles.adaptive_threshold = 0.028
    s.cycles.use_adaptive_sampling = True
    s.render.resolution_x, s.render.resolution_y = args.width, round(args.width * 9/16)
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = 'PNG'
    s.render.image_settings.color_mode = 'RGB'
    s.render.image_settings.color_depth = '16'
    s.render.image_settings.compression = 15
    s.view_settings.view_transform = 'AgX'
    s.view_settings.look = 'AgX - Medium High Contrast'
    s.view_settings.exposure = -.22
    s.render.film_transparent = False
    s.world = bpy.data.worlds.new("Blue sky")
    s.world.color = (0.18, 0.31, 0.47)
    return s


def surface(name, desc, folder, on):
    mat = bpy.data.materials.new(name)
    if not mat.use_nodes:
        mat.use_nodes = True
    tree = mat.node_tree
    bsdf = tree.nodes.get("Principled BSDF")
    inputs = bsdf.inputs
    link = tree.links.new

    def node(kind, x, y):
        n = tree.nodes.new("ShaderNode" + kind)
        n.location = (x, y)
        return n

    def texture(path, y):
        tex = node("TexImage", -750, y)
        tex.image = bpy.data.images.load(str(path.absolute()), check_existing=True)
        return tex.outputs["Color"]

    def noise(scale, y):
        n = node("TexNoise", -740, y)
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = 3
        link(node("TexCoord", -990, y).outputs["Object"], n.inputs["Vector"])
        return n.outputs["Fac"]

    def bump(source, height, strength):
        b = node("Bump", -390, -220)
        b.inputs["Distance"].default_value = height
        b.inputs["Strength"].default_value = strength
        link(source, b.inputs["Height"])
        link(b.outputs["Normal"], inputs["Normal"])

    rgb = np.array(desc["color"][:3])
    base = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    mat.diffuse_color = (*base, 1.)
    inputs["Base Color"].default_value = (*base, 1.)
    inputs["Roughness"].default_value = .47
    color = None
    if "texture" in desc:
        f = folder / desc["texture"]
        if name == "hd_floor":
            f = ASSETS / "carpet.jpg"
        elif name == "hd_view":
            f = ASSETS / "berkeley.webp"
        color = texture(f, 340)
        if rgb.min() < .999:
            tint = node("MixRGB", -410, 310)
            tint.blend_type = "MULTIPLY"
            tint.inputs[0].default_value = 1.
            tint.inputs[2].default_value = (*base, 1.)
            link(color, tint.inputs[1])
            color = tint.outputs[0]
        link(color, inputs["Base Color"])

    # Keep the physical scale of the grain, pore map, loop pile and wall stipple.
    if name in ("yr_wood", "hd_bed_wood", "yr_maple_dark"):
        bump(texture(ASSETS / "oak-pore.webp", -250), .00055, .58)
        inputs["Coat Weight"].default_value = .18
        inputs["Coat Roughness"].default_value = .32
        inputs["Roughness"].default_value = .39
    elif name in ("yr_wall", "yr_white", "yr_ceiling", "yr_door", "yr_trim", "hd_hall"):
        bump(noise(410, -250), .00055, .45)
        inputs["Roughness"].default_value = .71 if name in ("yr_wall", "yr_ceiling") else .36
    elif name == "hd_floor":
        bump(color, .003, .9)
        inputs["Sheen Weight"].default_value = .18
        inputs["Roughness"].default_value = .98
    elif name == "yash_slide_foam":
        bump(noise(1500, -250), .00023, .48)
        inputs["Roughness"].default_value = .78
    elif name in ("hd_ganesha_brass", "hd_study_metal", "yr_mirror", "yr_brass", "yr_brushed", "yr_chrome", "yr_alu", "metal", "yr_laptop", "yr_closer"):
        inputs["Metallic"].default_value = .94
        inputs["Roughness"].default_value = {"yr_mirror": .014, "yr_chrome": .18}.get(name, .3)
        if name == "yr_mirror":
            inputs["Base Color"].default_value = (.91, .94, .93, 1)
    elif name in ("hd_glass_display", "hd_device_control", "hd_smoked", "hd_purifier_controls", "yr_black", "yr_mw_glass", "yr_screen_off", "yr_microwave_front", "yr_fridge_front"):
        inputs["Roughness"].default_value = .19
        inputs["Coat Weight"].default_value = .4
    elif name.startswith("hd_pack_") or name in ("hd_abs", "yr_fan"):
        inputs["Roughness"].default_value = .32
    elif any(k in name for k in ("cloth", "bedding", "sheet", "curtain", "pillow", "seat", "blanket", "shirt",
                                  "denim", "towel", "tackboard", "navy", "charcoal", "teal", "royal", "cream",
                                  "khaki", "rust", "olive", "jersey", "hoodie", "garment")):
        bump(noise(680, -260), .00066, .66)
        finish = {"hd_cloth_cotton": (.84, .14), "hd_cloth_fleece": (.93, .26),
                  "hd_cloth_puffer_shell": (.34, .045), "hd_cloth_twill": (.69, .08)}
        inputs["Roughness"].default_value, inputs["Sheen Weight"].default_value = finish.get(name, (.85, .18))
    if name == "hd_desk_strip" and on:
        inputs["Emission Color"].default_value = (1, .89, .73, 1)
        inputs["Emission Strength"].default_value = 2.4
    if name == "hd_device_led":
        inputs["Emission Color"].default_value = (1, .033, .017, 1)
        inputs["Emission Strength"].default_value = 2.1
    if name in ("hd_glazing", "yr_clear_bin"):
        inputs["Alpha"].default_value = .038 if name == "hd_glazing" else .28
        inputs["Roughness"].default_value = .08 if name == "hd_glazing" else .25
    if name in ("hd_view", "lightbox_lens", "yr_lamp_globe", "yr_desk_laptop", "yr_screen_on", "hd_hall_light"):
        if color:
            link(color, inputs["Emission Color"])
        else:
            inputs["Emission Color"].default_value = (1, .69, .38, 1)
        emission = {"hd_view": 5.0, "lightbox_lens": 6 if on else 0, "yr_lamp_globe": 8 if on else 0,
                    "hd_hall_light": 6}
        inputs["Emission Strength"].default_value = emission.get(name, .9)
    return mat


def mesh_data(name, i, arrays, repeat):
    start, num = int(arrays["faceadr"][i]), int(arrays["facenum"][i])
    v, n = int(arrays["vertadr"][i]), int(arrays["vertnum"][i])
    faces = slice(start, start + num)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(arrays["vert"][v:v+n].tolist(), [], arrays["face"][faces].tolist())
    j = arrays["texcoordadr"][i]
    if j >= 0:
        uv = arrays["texcoord"][j + arrays["facetexcoord"][faces].ravel()].copy()
        uv[:, 1] = 1 - uv[:, 1]
        uv *= repeat
        mesh.uv_layers.new().data.foreach_set("uv", uv.ravel())
    j = arrays["normaladr"][i]
    if j >= 0:
        normals = arrays["normal"][j + arrays["facenormal"][faces].ravel()]
        mesh.polygons.foreach_set("use_smooth", np.ones(num, dtype=bool))
        mesh.normals_split_custom_set(normals.tolist())
    return mesh


def primitive(g, desc):
    mesh = bpy.data.meshes.new(g["name"])
    bm = bmesh.new()
    size, kind = g["size"], g["kind"]
    if kind in ("BOX", "PLANE"):
        if kind == "PLANE":
            bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=1)
        else:
            bmesh.ops.create_cube(bm, size=2)
        bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    elif kind == "CYLINDER":
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=40,
                              radius1=size[0], radius2=size[0], depth=2*size[1])
    elif kind in ("SPHERE", "ELLIPSOID", "CAPSULE"):
        bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=20, radius=1)
        bmesh.ops.scale(bm, vec=Vector(size if kind == "ELLIPSOID" else [size[0]] * 3), verts=bm.verts)
        if kind == "CAPSULE":
            for v in bm.verts:
                v.co.z += size[1] if v.co.z >= 0 else -size[1]
    else:
        raise ValueError(kind)
    bm.normal_update()
    if "texture" in desc:
        uv = bm.loops.layers.uv.new()
        ru, rv = desc["repeat"]
        for face in bm.faces:
            a = max(range(3), key=lambda i: abs(face.normal[i]))
            u, v = (a+1) % 3, (a+2) % 3
            if size[u] < size[v]:
                u, v = v, u
            for loop in face.loops:
                p = loop.vert.co
                loop[uv].uv = ((p[u]+g["id"]*.7263)*ru, (p[v]+g["id"]*1.1375)*rv)
    if kind not in ("BOX", "PLANE"):
        for f in bm.faces:
            f.smooth = kind != "CYLINDER" or len(f.verts) == 4
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def place(name, data, pos, quat=None, parent=None):
    o = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(o)
    o.parent = parent
    o.location = pos
    if quat is not None:
        o.rotation_mode = 'QUATERNION'
        o.rotation_quaternion = quat
    return o


def assemble(meta, folder):
    mats = {k: surface(k, v, folder, meta["lights_on"]) for k, v in meta["materials"].items()}
    with np.load(folder / "meshes.npz") as archive:
        arrays = dict(archive)
    bodies, world = [], []
    for i, b in enumerate(meta["bodies"]):
        parent = b["parent"]
        xf = Matrix.LocRotScale(Vector(b["pos"]), Quaternion(b["quat"]), None)
        world.append(xf)
        obj = place(b["name"], None, (0, 0, 0), parent=bodies[parent] if i else None)
        obj.matrix_basis = world[parent].inverted() @ xf if i else xf
        obj.empty_display_size = .025
        bodies.append(obj)
    for g in meta["parts"]:
        mat, body = g["material"], bodies[g["body"]]
        desc = meta["materials"][mat]
        name = g["name"] or f"{body.name}.{mat}.{g['id']}"
        if g["kind"] == "MESH":
            mesh = mesh_data(name, g["mesh"], arrays, desc.get("repeat", (1, 1)))
        else:
            mesh = primitive(g, desc)
        obj = place(name, mesh, g["pos"], g["quat"], body)
        obj["mujoco_geom_id"] = g["id"]
        mesh.materials.append(mats[mat])
        if g["kind"] in ("BOX", "CYLINDER"):
            size = min(g["size"][:2] if g["kind"] == "CYLINDER" else g["size"])
            if size > .0009:
                bevel = obj.modifiers.new("Edge finish", "BEVEL")
                bevel.width = min(.0028, .24*size)
                bevel.segments = 3
                bevel.harden_normals = True
        if mat == "hd_view":
            obj.visible_shadow = obj.visible_diffuse = obj.visible_transmission = False
        if g["group"] == 1:
            obj["ceiling"] = True

    focus = {"cam_switch": .797, "cam_desk": 1.39, "cam_plants": .52, "cam_cart": 1.46, "cam_lamp": 1.48, "cam_threshold": 1.26, "cam_entry": 2.1,
             "cam_interior": 2.1, "cam_wardrobe": 1.01, "cam_purifier": .845, "cam_fan": .64,
             "cam_clamp": 1.16, "cam_bunk": 1.95, "cam_slides": .62}
    for name, c in meta["cameras"].items():
        cam = bpy.data.cameras.new(name)
        cam.clip_start = .014
        if c["ortho"]:
            cam.type = 'ORTHO'
            cam.ortho_scale = c["fovy"]*16/9
        else:
            cam.lens = cam.sensor_width / (2*16/9*tan(radians(c["fovy"])/2))
        if name in focus:
            cam.dof.use_dof = True
            cam.dof.focus_distance = focus[name]
            cam.dof.aperture_fstop = 3.8 if focus[name] < 1.3 else 2.2
            cam.dof.aperture_blades = 9
        place(name, cam, c["pos"], Matrix(c["rot"]).to_quaternion())


def lighting(on):
    def light(name, pos, target, energy, color, width, height=None, sun=False):
        lamp = bpy.data.lights.new(name, "SUN" if sun else "AREA")
        lamp.energy = energy
        lamp.color = color
        if sun:
            lamp.angle = radians(width)
        else:
            lamp.shape = 'RECTANGLE' if height else 'DISK'
            lamp.size = width
            if height:
                lamp.size_y = height
        light_obj = place(name, lamp, pos)
        light_obj.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat('-Z', 'Y').to_euler()

    light("Window sky", (0, 2.32, 1.64), (0, -1, .8), 102, (.54, .746, 1), 2.4, 1.48)
    light("Low sun", (-1.9, 4, 2.6), (.3, -.5, .55), 10.5, (1, .615, .308), 1.65, sun=True)
    light("Corridor", (0, -2.97, 2.45), (0, -2, 0), 42, (1, .72, .48), 1.4, .32)
    if on:
        light("Monitor bar", (-1.646, .05, 1.34), (-1.92, .08, .816), 1.9, (1, .93, .80), .49, .037)
        light("Return wall bounce", (-1.19, -.65, 1.09), (-2.07, -.98, .86), 2.6, (1, .87, .73), 1.05, .73)
        light("Wardrobe bounce", (1.48, -.54, 1.65), (1.45, -1.83, 1.41), 3.2, (1, .88, .74), 1.16, .85)
        light("Ceiling bounce", (0, .1, 2.47), (0, -1.75, 1.40), 10, (1, .82, .68), 2.6, 1.74)
        light("Flush mount", (0, -.15, 2.79), (0, -.15, 0), 25, (1, .73, .47), .36)


def main():
    args = arguments()
    scene = setup(args)
    meta = json.loads((args.frame / "scene.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    assemble(meta, args.frame)
    lighting(meta["lights_on"])
    for i, name in enumerate(args.camera):
        scene.camera = bpy.data.objects[name]
        for obj in scene.objects:
            if obj.get("ceiling"):
                obj.hide_render = name == "cam_plan"
        scene.render.filepath = str((args.output / f"{name}.png").absolute())
        if i == 0 and args.save:
            bpy.ops.file.pack_all()
            bpy.ops.wm.save_as_mainfile(filepath=str((args.output / "Yashbot.blend").absolute()), compress=True)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
