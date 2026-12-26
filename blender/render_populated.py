"""Photoreal Cycles render of a LEARNED delivery run inside the NVIDIA hospital (private scene), with real G1 meshes posed from the MuJoCo simulation,
SimReady (CC-BY-4.0) props and NVIDIA medical characters.  Usage: blender -b ~/nvidia_assets_private/hospital_nv.blend --python blender/render_learned.py -- playback.npz OUTDIR [first last]"""
import bpy, sys, os, json, math
import numpy as np
from mathutils import Vector, Quaternion, Matrix
argv = sys.argv[sys.argv.index("--") + 1:]; PB = np.load(argv[0]); OUT = argv[1]; ROOT = "/Users/utsav/RoboCare"; PRIV = "/Users/utsav/nvidia_assets_private"; SIM = "/Users/utsav/simready_assets"
sc = bpy.context.scene; names = list(PB["names"]); POS, QUAT, BOX = PB["pos"], PB["quat"], PB["box"]; s1, s2 = PB["s1"], PB["s2"]; TZ = float(PB["tz"]); nT = len(POS)
# ---- frame selection: dense when the robot is nearly still (lift/place), sparse while walking
sp = np.r_[0, np.linalg.norm(np.diff(POS[:, names.index("pelvis"), :2], axis=0), axis=1)] * 50
sel = [0]; acc = 0.0
for t in range(1, nT):
    acc += 1.0 if sp[t] < 0.12 else 0.3
    if acc >= 3.0: sel.append(t); acc = 0.0
sel.append(nT - 1); first, last = (int(argv[2]), int(argv[3])) if len(argv) > 3 else (1, len(sel))
# ---- hospital: lights at light fixtures, hide roof
for o in list(bpy.data.objects):
    if o.type == 'MESH' and o.data.materials and o.data.materials[0] and "light" in o.data.materials[0].name.lower():
        l = bpy.data.objects.new("al", bpy.data.lights.new("al", 'AREA')); l.data.energy = 70; l.data.size = 0.8; l.data.size_y = 0.8; l.data.color = (1.0, 0.96, 0.9)
        l.location = o.matrix_world.translation + Vector((0, 0, -0.1)); sc.collection.objects.link(l)
    if o.type == 'MESH' and o.matrix_world.translation.z > 3.0 and o.dimensions.z < 1.0 and o.dimensions.x > 3: o.hide_render = True
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (0.85, 0.9, 1.0, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 0.35
sc.render.engine = 'CYCLES'; sc.cycles.samples = int(os.environ.get('SPP','32')); sc.cycles.use_denoising = True; sc.cycles.device = 'CPU'; sc.view_settings.exposure = -1.0; sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast' if False else 'None'
sc.render.resolution_x, sc.render.resolution_y = 1024, 576; sc.render.image_settings.file_format = 'PNG'
sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN')); sun.data.energy = 0.9; sun.rotation_euler = (0.6, 0.3, 0.8); sc.collection.objects.link(sun)

# ---- look-dev: glossy tiled vinyl floor (world-space tiles) + warmer plaster
for m_ in bpy.data.materials:
    if m_.name in ("MI_Hospital_Floor", "M_Floor_Basse"):
        m_.use_nodes = True; nt = m_.node_tree; nt.nodes.clear(); out = nt.nodes.new("ShaderNodeOutputMaterial"); bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
        g = nt.nodes.new("ShaderNodeNewGeometry"); mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1 / 0.6, 1 / 0.6, 1); br = nt.nodes.new("ShaderNodeTexChecker"); br.inputs["Scale"].default_value = 1.0
        br.inputs["Color1"].default_value = (0.70, 0.74, 0.78, 1); br.inputs["Color2"].default_value = (0.62, 0.67, 0.72, 1)
        nt.links.new(g.outputs["Position"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], br.inputs["Vector"]); nt.links.new(br.outputs["Color"], bs.inputs["Base Color"])
        bs.inputs["Roughness"].default_value = 0.14; bs.inputs["Coat Weight"].default_value = 0.3; nt.links.new(bs.outputs["BSDF"], out.inputs["Surface"])
    elif m_.name.startswith("M_Wall_Plaster") and m_.node_tree:
        b_ = m_.node_tree.nodes.get("Principled BSDF")
        if b_ and not b_.inputs["Base Color"].is_linked: b_.inputs["Base Color"].default_value = (0.9, 0.9, 0.87, 1) if "Blue" not in m_.name else (0.55, 0.72, 0.85, 1)
for o in bpy.data.objects:
    if o.type == 'MESH' and o.data.materials and any(m and m.name.startswith(("M_CeilingTile", "M_Light")) for m in o.data.materials): o.hide_render = True
    elif o.type == 'MESH' and min((o.matrix_world @ Vector(c)).z for c in o.bound_box) > 2.4: o.hide_render = True
# ---- G1 meshes
meta = json.load(open(f"{ROOT}/blender/g1_geoms.json")); Z = np.load(f"{ROOT}/blender/g1_geoms.npz"); G = []
for i, g in enumerate(meta):
    me = bpy.data.meshes.new(f"g1_{i}"); me.from_pydata(Z[f"v{i}"].tolist(), [], Z[f"f{i}"].tolist()); me.update()
    ob = bpy.data.objects.new(f"G1_{g['body']}_{i}", me); sc.collection.objects.link(ob)
    mat = bpy.data.materials.new(f"g1m{i}"); mat.use_nodes = True; b = mat.node_tree.nodes["Principled BSDF"]; r = g["rgba"]
    b.inputs["Base Color"].default_value = (r[0] * 0.6, r[1] * 0.6, r[2] * 0.6, 1); b.inputs["Roughness"].default_value = 0.45; b.inputs["Metallic"].default_value = 0.25; me.materials.append(mat)
    G.append((ob, names.index(g["body"]), Matrix.Translation(g["pos"]) @ Quaternion(g["quat"]).to_matrix().to_4x4()))
# ---- tables + box
def rotm(yaw): return Matrix.Rotation(yaw, 4, 'Z')
def mk_box(name, size, loc, yaw, col, rough=0.5):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc); o = bpy.context.object; o.name = name; o.scale = size; o.rotation_euler = (0, 0, yaw)
    mat = bpy.data.materials.new(name); mat.use_nodes = True; b = mat.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Roughness"].default_value = rough; o.data.materials.append(mat); return o
for k, s in enumerate((s1, s2)):
    c = np.array(s[:2]) + np.array([math.cos(s[2]), math.sin(s[2])]) * 0.62
    mk_box(f"table{k}", (0.6, 1.2, 0.04), (c[0], c[1], TZ - 0.02), s[2], (0.85, 0.87, 0.9), 0.3)
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        off = Matrix.Rotation(s[2], 2) @ Vector((0.26 * sx, 0.56 * sy)); mk_box(f"leg{k}{sx}{sy}", (0.04, 0.04, TZ - 0.04), (c[0] + off.x, c[1] + off.y, (TZ - 0.04) / 2), 0, (0.6, 0.62, 0.65), 0.3)
def import_usd(path):
    before = set(bpy.data.objects); bpy.ops.wm.usd_import(filepath=path); return [o for o in bpy.data.objects if o not in before]
box = None
try:
    new = import_usd(f"{SIM}/box_cardboard_a01/simready_usd/sm_box_cardboard_a01_01.usd"); roots = [o for o in new if o.parent is None]; meshes = [o for o in new if o.type == 'MESH']
    bpy.context.view_layer.update(); mn = Vector((1e9,) * 3); mx = Vector((-1e9,) * 3)
    for o in meshes:
        for c in o.bound_box:
            v = o.matrix_world @ Vector(c); mn = Vector(map(min, mn, v)); mx = Vector(map(max, mx, v))
    d0 = mx - mn; par = bpy.data.objects.new("box_pivot", None); sc.collection.objects.link(par)
    for r_ in roots: r_.parent = par
    ctr = (mn + mx) / 2; par.scale = (0.28 / max(d0.x, 1e-6), 0.22 / max(d0.y, 1e-6), 0.18 / max(d0.z, 1e-6))
    for r_ in roots: r_.location = r_.location - ctr
    bpy.context.view_layer.update(); mn2 = Vector((1e9,) * 3); mx2 = Vector((-1e9,) * 3)
    for o in meshes:
        for c in o.bound_box:
            v = o.matrix_world @ Vector(c); mn2 = Vector(map(min, mn2, v)); mx2 = Vector(map(max, mx2, v))
    d1 = mx2 - mn2; par.scale = (par.scale[0] * 0.28 / max(d1.x, 1e-6), par.scale[1] * 0.22 / max(d1.y, 1e-6), par.scale[2] * 0.18 / max(d1.z, 1e-6)); print("box world dims before/after fix", tuple(round(x, 3) for x in d1))
    cm = bpy.data.materials.new("cardboard"); cm.use_nodes = True; nt = cm.node_tree; bs = nt.nodes["Principled BSDF"]; bs.inputs["Roughness"].default_value = 0.85
    nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 60; ramp = nt.nodes.new("ShaderNodeValToRGB"); ramp.color_ramp.elements[0].color = (0.50, 0.34, 0.18, 1); ramp.color_ramp.elements[1].color = (0.74, 0.56, 0.34, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"]); nt.links.new(ramp.outputs["Color"], bs.inputs["Base Color"])
    for o in meshes: o.data.materials.clear(); o.data.materials.append(cm)
    for o in new:
        for c in list(o.users_collection):
            if c is not sc.collection: c.objects.unlink(o)
        if o.name not in sc.collection.objects: sc.collection.objects.link(o)
    for o in meshes: print("BOXMESH", o.name, "polys", len(o.data.polygons), "vis", o.visible_get(), [c.name for c in o.users_collection], "hide_render", o.hide_render, "parent", o.parent.name if o.parent else None)
    box = par; print("SimReady box imported", tuple(round(x, 3) for x in d0))
except Exception as e:
    print("SimReady box import failed, cube fallback:", e); box = mk_box("box", (0.28, 0.22, 0.18), (0, 0, 0), 0, (0.72, 0.55, 0.33), 0.8)
# ---- medical staff (NVIDIA Isaac People characters) near the two tables
occ = np.load(f"{PRIV}/derived/occ_005.npy"); dj = json.load(open(f"{PRIV}/derived/nv_collision.json")); o0 = dj["origin"]
def free(x, y): i, j = int((x - o0[0]) / 0.05), int((y - o0[1]) / 0.05); return 0 <= i < occ.shape[0] and 0 <= j < occ.shape[1] and occ[i, j] == 0
for k, (s, who) in enumerate(((s1, "male_adult_medical_01"), (s2, "female_adult_medical_01"))):
    for u, v in ((-0.1, 1.15), (-0.1, -1.15), (0.5, 1.2), (0.5, -1.2)):
        x = s[0] + math.cos(s[2]) * u - math.sin(s[2]) * v; y = s[1] + math.sin(s[2]) * u + math.cos(s[2]) * v
        if free(x, y) and free(x + 0.2, y) and free(x - 0.2, y) and free(x, y + 0.2) and free(x, y - 0.2):
            try:
                new = import_usd(f"{PRIV}/people/original_{who}/{who}.usd")
                mat = bpy.data.materials.new("skin_" + who); mat.use_nodes = True; nt = mat.node_tree; bs = nt.nodes["Principled BSDF"]
                for nm, sock, cs in (("BaseColor", "Base Color", "sRGB"),):
                    tp = f"{PRIV}/people/original_{who}/textures/{who}_{nm}.png"
                    if os.path.exists(tp): tn = nt.nodes.new("ShaderNodeTexImage"); tn.image = bpy.data.images.load(tp); tn.image.colorspace_settings.name = cs; nt.links.new(tn.outputs["Color"], bs.inputs[sock])
                bs.inputs["Roughness"].default_value = 0.6
                for o in new:
                    if o.type == 'MESH': o.data.materials.clear(); o.data.materials.append(mat)
                roots = [o for o in new if o.parent is None]
                for r_ in roots: r_.location = (x, y, 0); r_.rotation_euler = (0, 0, s[2] + math.pi / 2 * (1 if v > 0 else -1) * 0 + math.atan2(-v, 0.6) * 0 + (math.pi if True else 0))
                print("character", who, "placed at", round(x, 1), round(y, 1)); break
            except Exception as e: print("character import failed", who, e)

# ---- SimReady (CC-BY-4.0) hospital assets distributed over the rooms (visual dressing only; kept >=1.6 m from every recorded robot path)
EXC = [np.load(p) for p in os.environ.get("EXCL", "").split(",") if p]
pts = [np.array(e["pos"][::25, list(e["names"]).index("pelvis"), :2]) for e in EXC] + [np.array(PB["pos"][::25, names.index("pelvis"), :2])] + [np.array([s[:2]]) for s in (s1, s2)]
pts = np.concatenate(pts); edt = np.load(f"{PRIV}/derived/edt_m.npy")
KINDS = [("bed_hospital_standard_a02", "sm_bed_hospital_standard_a02_01.usd"), ("chair_hospital_a01", "sm_chair_hospital_a01_01.usd"), ("cart_computer_a01", "sm_cart_computer_a01_01.usd"),
         ("fixture_cabinet_a01", "sm_fixture_cabinet_a01_01.usd"), ("construction_firstAidPoint_trolley_a01", "sm_construction_firstAidPoint_trolley_a01_01.usd"), ("bin_waste_a01", "sm_bin_waste_a01_01.usd"),
         ("crate_blue_a01", "sm_crate_blue_a01_01.usd"), ("box_blue_a01", "sm_box_blue_a01_01.usd"), ("Xray_machine_buckyTable_a01", "sm_Xray_machine_buckyTable_a01_01.usd")]
def bbox(objs):
    mn = Vector((1e9,) * 3); mx = Vector((-1e9,) * 3)
    for o in objs:
        if o.type != 'MESH': continue
        for c in o.bound_box: v = o.matrix_world @ Vector(c); mn = Vector(map(min, mn, v)); mx = Vector(map(max, mx, v))
    return mn, mx
def load_kind(d, f):
    new = import_usd(f"{SIM}/{d}/simready_usd/{f}")
    for o in new:
        for c in list(o.users_collection):
            if c is not sc.collection: c.objects.unlink(o)
        if o.name not in sc.collection.objects: sc.collection.objects.link(o)
    bpy.context.view_layer.update(); mn, mx = bbox(new); return new, mn, mx
def place_copy(new, mn, mx, x, y, yaw):
    ctr = Vector(((mn.x + mx.x) / 2, (mn.y + mx.y) / 2, mn.z)); M = Matrix.Translation((x, y, 0)) @ Matrix.Rotation(yaw, 4, 'Z') @ Matrix.Translation(-ctr); out = []
    for o in new:
        if o.type != 'MESH': continue
        c = o.copy(); sc.collection.objects.link(c); c.parent = None; c.matrix_world = M @ o.matrix_world; c.hide_render = False; c.hide_viewport = False; out.append(c)
    return out
rng = np.random.default_rng(7); placed = []; cells = {}
res = 0.05; o0 = dj["origin"]
ii, jj = np.where((edt > 0.5) & (edt < 1.6))
for a in rng.permutation(len(ii)):
    i, j = ii[a], jj[a]; x = o0[0] + (i + .5) * res; y = o0[1] + (j + .5) * res
    cell = (int(x // 7), int(y // 7))
    if cells.get(cell, 0) >= 2 or len(placed) >= 40: continue
    if np.min(np.linalg.norm(pts - np.array([x, y]), axis=1)) < 1.6: continue
    if any((x - px) ** 2 + (y - py) ** 2 < 4.0 for px, py in placed): continue
    placed.append((x, y)); cells[cell] = cells.get(cell, 0) + 1
loaded = {}
for k, (x, y) in enumerate(placed):
    d, f = KINDS[k % len(KINDS)]
    try:
        if d not in loaded: loaded[d] = load_kind(d, f); [setattr(o, "hide_render", True) for o in loaded[d][0]]
        new, mn, mx = loaded[d]; dim = mx - mn
        gi, gj = int((x - o0[0]) / res), int((y - o0[1]) / res); gx = edt[min(gi + 1, edt.shape[0] - 1), gj] - edt[max(gi - 1, 0), gj]; gy = edt[gi, min(gj + 1, edt.shape[1] - 1)] - edt[gi, max(gj - 1, 0)]
        yaw = math.atan2(gy, gx) if abs(gx) + abs(gy) > 1e-6 else 0.0
        pv = place_copy(new, mn, mx, x, y, yaw)
        print("placed", d, round(x, 1), round(y, 1))
    except Exception as e: print("asset failed", d, e)
bpy.context.view_layer.update()
# ---- camera: chase camera behind-above the robot
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam; cam.data.lens = 30; cam.data.clip_end = 300
pi = names.index("pelvis"); os.makedirs(OUT, exist_ok=True); prev = None
key = bpy.data.objects.new("key", bpy.data.lights.new("key", 'AREA')); key.data.energy = 250; key.data.size = 5; key.data.size_y = 5; key.data.color = (1.0, 0.97, 0.92); sc.collection.objects.link(key)
fill = bpy.data.objects.new("fill", bpy.data.lights.new("fill", 'AREA')); fill.data.energy = 60; fill.data.size = 3; fill.data.color = (0.85, 0.92, 1.0); sc.collection.objects.link(fill)

if os.environ.get("FOCUS"):
    fx, fy = map(float, os.environ["FOCUS"].split(",")); cam.location = (fx - 3.5, fy - 3.5, 3.2); cam.rotation_euler = (math.radians(65), 0, math.radians(-45)); sc.render.resolution_x, sc.render.resolution_y = 1024, 576
    sc.render.filepath = f"{OUT}/focus.png"; bpy.ops.render.render(write_still=True); sys.exit(0)
if os.environ.get("OVERVIEW"):
    cam.data.type = 'ORTHO'; cam.data.ortho_scale = 120; cam.location = (-8, 18, 90); cam.rotation_euler = (0, 0, 0); sc.render.resolution_x, sc.render.resolution_y = 2400, 1000
    sc.render.filepath = f"{OUT}/overview.png"; bpy.ops.render.render(write_still=True); sys.exit(0)
for fi in range(first, last + 1):
    t = sel[fi - 1]
    for ob, bi, loc in G:
        ob.matrix_world = Matrix.Translation(POS[t, bi].tolist()) @ Quaternion(QUAT[t, bi].tolist()).to_matrix().to_4x4() @ loc
    box.location = BOX[t, :3].tolist(); box.rotation_mode = 'QUATERNION'; box.rotation_quaternion = Quaternion(BOX[t, 3:].tolist())
    p = Vector(POS[t, pi].tolist()); q = Quaternion(QUAT[t, pi].tolist()); fwd = q @ Vector((1, 0, 0)); fwd.z = 0; fwd.normalize()
    left = Vector((-fwd.y, fwd.x, 0)); tgt = p + fwd * 0.6 + Vector((0, 0, 0.7)); loc_c = (p + fwd * 2.4 + left * 0.6 + Vector((0, 0, 1.3))) if os.environ.get("CAMFRONT") else (p - fwd * 2.4 + left * 0.8 + Vector((0, 0, 5.0)))      # side view: box and arms visible
    if prev is not None: loc_c = prev * 0.9 + loc_c * 0.1
    key.location = p + Vector((0, 0, 2.7)); fill.location = loc_c + Vector((0, 0, 0.8)); fill.rotation_euler = (tgt - loc_c).to_track_quat('-Z', 'Y').to_euler()
    prev = loc_c.copy(); cam.location = loc_c; cam.rotation_euler = (tgt - loc_c).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = f"{OUT}/f{fi:05d}.png"; bpy.ops.render.render(write_still=True)
print("rendered", last - first + 1, "frames of", len(sel))
