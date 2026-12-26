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
sc.render.engine = 'CYCLES'; sc.cycles.samples = int(os.environ.get('SPP','32')); sc.cycles.use_denoising = True; sc.cycles.device = 'GPU' if os.environ.get('GPU') else 'CPU'
_cp = bpy.context.preferences.addons['cycles'].preferences; 
if os.environ.get('GPU'):
    _cp.compute_device_type = 'METAL'; _cp.refresh_devices()
    for _d in _cp.devices: _d.use = (_d.type == 'METAL'); sc.view_settings.exposure = -0.5; sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast' if False else 'None'
sc.render.resolution_x, sc.render.resolution_y = int(os.environ.get('RESX','1280')), int(os.environ.get('RESY','720')); sc.render.image_settings.file_format = 'PNG'
sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN')); sun.data.energy = 0.9; sun.rotation_euler = (0.6, 0.3, 0.8); sc.collection.objects.link(sun)

# ---- look-dev: coloured glossy tile floor, painted walls, hidden door leaves
WALLC = {"M_Wall_Plaster": (0.86, 0.78, 0.64), "M_Wall_PlasterBlue": (0.28, 0.56, 0.72), "M_Wall_PlasterGray": (0.58, 0.70, 0.64), "M_Wall_Plastic": (0.70, 0.85, 0.80), "M_Wall_PlastiC_Tand": (0.90, 0.70, 0.55), "M_Wall_PlastiC_Gray": (0.52, 0.60, 0.68), "M_Wall_Cream": (0.93, 0.84, 0.66)}
for m_ in bpy.data.materials:
    if m_.name in ("MI_Hospital_Floor", "M_Floor_Basse"):
        m_.use_nodes = True; nt = m_.node_tree; nt.nodes.clear(); out = nt.nodes.new("ShaderNodeOutputMaterial"); bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
        g = nt.nodes.new("ShaderNodeNewGeometry"); mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1 / 0.6, 1 / 0.6, 1); br = nt.nodes.new("ShaderNodeTexChecker"); br.inputs["Scale"].default_value = 1.0
        br.inputs["Color1"].default_value = (0.42, 0.62, 0.68, 1); br.inputs["Color2"].default_value = (0.35, 0.54, 0.60, 1)
        nt.links.new(g.outputs["Position"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], br.inputs["Vector"]); nt.links.new(br.outputs["Color"], bs.inputs["Base Color"])
        bs.inputs["Roughness"].default_value = 0.16; bs.inputs["Coat Weight"].default_value = 0.3; nt.links.new(bs.outputs["BSDF"], out.inputs["Surface"])
    elif m_.name in WALLC and m_.node_tree:
        b_ = m_.node_tree.nodes.get("Principled BSDF")
        if b_:
            for lk in list(b_.inputs["Base Color"].links): m_.node_tree.links.remove(lk)
            b_.inputs["Base Color"].default_value = (*WALLC[m_.name], 1); b_.inputs["Roughness"].default_value = 0.7
for o in bpy.data.objects:
    if o.type == 'MESH' and o.data.materials and any(m_ and m_.name.startswith(("MI_Door", "M_Door")) for m_ in o.data.materials): o.hide_render = True      # open doorways: the robot walks through the doorway, not a closed leaf
for o in bpy.data.objects:
    if o.type == 'MESH' and o.data.materials and any(m_ and m_.name.startswith(("M_CeilingTile", "M_Light")) for m_ in o.data.materials): o.hide_render = True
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
    mk_box(f"table{k}", (0.6, 1.2, 0.04), (c[0], c[1], TZ - 0.02), s[2], (0.62, 0.45, 0.30), 0.35)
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
occ = np.load(f"{PRIV}/derived/occ_005.npy"); dj = json.load(open(f"{PRIV}/derived/nv_collision.json")); o0 = dj["origin"]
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
BUSY = float(os.environ.get('BUSY', '1')); rng = np.random.default_rng(7); placed = []; cells = {}
res = 0.05; o0 = dj["origin"]
ii, jj = np.where((edt > 0.5) & (edt < 1.6))
for a in rng.permutation(len(ii)):
    i, j = ii[a], jj[a]; x = o0[0] + (i + .5) * res; y = o0[1] + (j + .5) * res
    cell = (int(x // 7), int(y // 7))
    if cells.get(cell, 0) >= (2 if BUSY <= 1 else 4) or len(placed) >= int(40 * BUSY): continue
    if np.min(np.linalg.norm(pts - np.array([x, y]), axis=1)) < 1.6: continue
    if any((x - px) ** 2 + (y - py) ** 2 < 4.0 for px, py in placed): continue
    placed.append((x, y)); cells[cell] = cells.get(cell, 0) + 1
loaded = {}; PL_INFO = []
for k, (x, y) in enumerate(placed):
    d, f = KINDS[k % len(KINDS)]
    try:
        if d not in loaded: loaded[d] = load_kind(d, f); [setattr(o, "hide_render", True) for o in loaded[d][0]]
        new, mn, mx = loaded[d]; dim = mx - mn
        gi, gj = int((x - o0[0]) / res), int((y - o0[1]) / res); gx = edt[min(gi + 1, edt.shape[0] - 1), gj] - edt[max(gi - 1, 0), gj]; gy = edt[gi, min(gj + 1, edt.shape[1] - 1)] - edt[gi, max(gj - 1, 0)]
        yaw = math.atan2(gy, gx) if abs(gx) + abs(gy) > 1e-6 else 0.0
        pv = place_copy(new, mn, mx, x, y, yaw); PL_INFO.append(dict(kind=d, x=float(x), y=float(y), yaw=float(yaw)))
        print("placed", d, round(x, 1), round(y, 1))
    except Exception as e: print("asset failed", d, e)
bpy.context.view_layer.update()

# ---- people: rigged NVIDIA medical characters (posed by bone rotation): an active hospital -- bedside examinations, ward rounds, nurses pushing trolleys, walking crowd, waiting areas, patients in beds / wheelchairs
sys.path.insert(0, f"{ROOT}/blender"); import people as PPL
prng = np.random.default_rng(11); DOC = [(0.1, 0.5, 0.55), (0.1, 0.22, 0.45), (0.15, 0.5, 0.35), (0.5, 0.12, 0.2)]; CASUAL = [(0.85, 0.65, 0.15), (0.75, 0.2, 0.2), (0.2, 0.4, 0.75), (0.9, 0.5, 0.15), (0.5, 0.25, 0.6), (0.2, 0.6, 0.45), (0.8, 0.8, 0.8)]; PANTS = [(0.15, 0.22, 0.35), (0.1, 0.1, 0.12), (0.5, 0.42, 0.3), (0.3, 0.3, 0.33)]; GOWN = [(0.62, 0.78, 0.9), (0.7, 0.85, 0.85), (0.88, 0.8, 0.9)]; SKIN = [(1.9, 1.6, 1.45), (1.45, 1.2, 1.05), (1.0, 0.85, 0.75), (0.75, 0.6, 0.5), (0.55, 0.42, 0.34)]
WHO = ("male_adult_medical_01", "female_adult_medical_01")
def mkp(role, shirt=None, pants=None): return PPL.Person(sc, import_usd, WHO[int(prng.integers(2))], role, prng, shirt=shirt, pants=pants, skin_tint=SKIN[int(prng.integers(len(SKIN)))])
def docp(role="doctor"): return mkp(role, DOC[int(prng.integers(4))], DOC[int(prng.integers(4))])
def vis(): return mkp("visitor", CASUAL[int(prng.integers(len(CASUAL)))], PANTS[int(prng.integers(4))])
def pdist(x, y): return float(np.min(np.linalg.norm(pts - np.array([x, y]), axis=1)))
_FR = json.load(open(f"{PRIV}/derived/floor_rects.json"))
def infloor(x, y, m=0.6): return any(r[0] + m <= x <= r[2] - m and r[1] + m <= y <= r[3] - m for r in _FR)
def efree(x, y, r):
    if not infloor(x, y): return False
    i, j = int((x - o0[0]) / res), int((y - o0[1]) / res); return 0 <= i < edt.shape[0] and 0 <= j < edt.shape[1] and edt[i, j] > r
def egrad(x, y):
    i, j = int((x - o0[0]) / res), int((y - o0[1]) / res); i = min(max(i, 2), edt.shape[0] - 3); j = min(max(j, 2), edt.shape[1] - 3)
    return Vector((edt[i + 2, j] - edt[i - 2, j], edt[i, j + 2] - edt[i, j - 2]))
STAT = []; WALK = []; bpy.context.view_layer.update()
FUR = {"bed": [], "wc": [], "chair": []}; WCOBJ = []
for o in bpy.data.objects:
    if o.type == 'MESH' and o.data.materials and o.data.materials[0]:
        k = {"MI_Bed_01a": "bed", "MI_WheelChair_01a": "wc", "MI_Chair_02a": "chair"}.get(o.data.materials[0].name)
        if k:
            bb = [o.matrix_world @ Vector(c) for c in o.bound_box]; lo = [min(v[i] for v in bb) for i in range(3)]; hi = [max(v[i] for v in bb) for i in range(3)]
            if pdist((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2) < 14:
                FUR[k].append((lo, hi))
                if k == "wc":
                    hv = [o.matrix_world @ v.co for v in o.data.vertices]; top = [v for v in hv if v.z > 0.85]; ctr = Vector(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0))
                    bk = (sum((v for v in top), Vector((0, 0, 0))) / max(len(top), 1) - ctr) if top else Vector((0, 0, 0)); WCOBJ.append(bk)
print("furniture near paths", {k: len(v) for k, v in FUR.items()})
for lo, hi in FUR["bed"]:       # patients lying in beds + a doctor/nurse examining at the bedside
    c = Vector(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)); u = Vector((1, 0)) if hi[0] - lo[0] > hi[1] - lo[1] else Vector((0, 1)); u = u if prng.random() < 0.5 else -u
    if prng.random() < 0.9:
        p = mkp("patient", GOWN[int(prng.integers(3))]); p.lie(); beta = math.atan2(u.y, u.x); o_ = c - u * 0.81
        p.place(Vector((o_.x, o_.y, hi[2] + 0.12)), beta - math.pi, lying=True); STAT.append(p)
        side = Vector((-u.y, u.x)); sg = 1 if egrad(*(c + side * 1.0)).dot(side) >= egrad(*(c - side * 1.0)).dot(side) else -1; sp_ = c + side * sg * 0.95 + u * prng.uniform(-0.3, 0.3)
        if efree(sp_.x, sp_.y, 0.3):
            d_ = docp("doctor" if prng.random() < 0.6 else "nurse"); d_.kind = 'bedside'; d_.examine("R" if prng.random() < 0.5 else "L"); d_.place(Vector((sp_.x, sp_.y, 0)), math.atan2(-side.y * sg, -side.x * sg)); STAT.append(d_)
for q, (lo, hi) in enumerate(FUR["wc"]):        # patients in wheelchairs, facing away from the backrest
    c = Vector(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)); bk = WCOBJ[q]; fa = math.atan2(-bk.y, -bk.x) if bk.length > 0.05 else 0.0
    p = mkp("patient", GOWN[int(prng.integers(3))]); p.kind = 'wc'; p.sit(); p.place(Vector((c.x + math.cos(fa) * 0.0, c.y + math.sin(fa) * 0.0, 0.5 + 0.12 - 0.93)), fa); STAT.append(p)
    if prng.random() < 0.7:
        fv = Vector((math.cos(fa), math.sin(fa))); sp_ = c - fv * 0.95
        if efree(sp_.x, sp_.y, 0.3): d_ = docp("nurse"); d_.kind = 'wcnurse'; d_.stand(); d_.place(Vector((sp_.x, sp_.y, 0)), fa); STAT.append(d_)
for lo, hi in FUR["chair"]:     # waiting areas (back-to-back rows)
    n = 3; row_y = (lo[1] + hi[1]) / 2
    for q in range(n):
        if prng.random() < 0.95:
            cx = lo[0] + (hi[0] - lo[0]) * (q + 0.5) / n; g = egrad(cx, row_y); fa = math.pi / 2 if g.y > 0 else -math.pi / 2
            p = vis(); p.kind = 'chair'; p.sit(); p.place(Vector((cx, row_y - math.sin(fa) * 0.1, 0.45 - 0.43)), fa); STAT.append(p)
cand = [(o0[0] + (i + .5) * res, o0[1] + (j + .5) * res) for i, j in zip(*np.where(edt > 0.8))]; cand = [c_ for c_ in cand if infloor(*c_)]; prng.shuffle(cand)
taken = []
def spot(minsep=2.5, dmin=1.7, dmax=14):
    for x, y in cand:
        if dmin < pdist(x, y) < dmax and all((x - a) ** 2 + (y - b) ** 2 > minsep ** 2 for a, b in taken): taken.append((x, y)); return x, y
    return None
for k in range(int(6 * BUSY)):              # doctor / nurse / visitor conversations
    sp = spot(3.0)
    if sp:
        a = prng.uniform(0, 6.28); dv = Vector((math.cos(a), math.sin(a)))
        for off, role in ((-0.45, "doctor"), (0.45, ("nurse", "visitor")[k % 2])):
            p = docp(role) if role != "visitor" else vis(); p.kind = 'pair'; p.stand(); pos = Vector(sp) + dv * off; p.place(Vector((pos.x, pos.y, 0)), a + (0 if off < 0 else math.pi)); STAT.append(p)
for s_ in (s1, s2):             # staff beside each table, off the robot's approach path
    c_ = np.array(s_[:2]) + np.array([math.cos(s_[2]), math.sin(s_[2])]) * 0.62
    for uu, vv in ((-0.3, 1.6), (-0.3, -1.6), (0.4, 1.7), (0.4, -1.7), (1.4, 0.0)):
        x = s_[0] + math.cos(s_[2]) * uu - math.sin(s_[2]) * vv; y = s_[1] + math.sin(s_[2]) * uu + math.cos(s_[2]) * vv
        if efree(x, y, 0.45) and pdist(x, y) > 1.5:
            p = docp("nurse"); p.stand(); p.place(Vector((x, y, 0)), math.atan2(c_[1] - y, c_[0] - x)); STAT.append(p); break
def route(minlen=4.0):
    for x, y in cand:
        if not (1.8 < pdist(x, y) < 14) or any((x - a) ** 2 + (y - b) ** 2 < 6.25 for a, b in taken): continue
        for ang in prng.permutation(np.arange(0, 6.28, 0.785)):
            d = np.array([math.cos(ang), math.sin(ang)]); L = 0.0
            while L < 10 and efree(x + d[0] * (L + 0.25), y + d[1] * (L + 0.25), 0.55) and pdist(x + d[0] * (L + 0.25), y + d[1] * (L + 0.25)) > 1.6: L += 0.25
            if L >= minlen: taken.append((x, y)); return x, y, d, L
    return None
TROLLEYS = []
def add_walker(p, r, v, off, lat=0.0, trolley=False):
    x, y, d, L = r; nd = np.array([-d[1], d[0]]); WALK.append(dict(p=p, x=x + nd[0] * lat, y=y + nd[1] * lat, d=d, L=L, v=v, off=off, push=trolley))
for k in range(int(5 * BUSY)):              # ward-round groups: 2-3 staff walking together
    r = route(5.0)
    if not r: break
    v = prng.uniform(0.9, 1.1); off = prng.uniform(0, 8)
    for m_ in range(int(prng.integers(2, 4))): add_walker(docp("doctor" if m_ == 0 else "nurse"), r, v, off - m_ * 0.5, lat=(m_ % 2) * 0.55 - 0.25)
for k in range(int(4 * BUSY)):              # nurses pushing supply trolleys
    r = route(5.0)
    if not r: break
    add_walker(docp("nurse"), r, prng.uniform(0.7, 0.95), prng.uniform(0, 8), trolley=True)
for k in range(int(14 * BUSY)):             # walking visitors / patients / staff
    r = route(4.0)
    if not r: break
    role = ("visitor", "visitor", "patient", "doctor", "nurse")[k % 5]; p = vis() if role == "visitor" else mkp("patient", GOWN[int(prng.integers(3))]) if role == "patient" else docp(role)
    add_walker(p, r, prng.uniform(0.8, 1.35), prng.uniform(0, 12))
print("people: static", len(STAT), "walkers", len(WALK))
CROWD = np.load(os.environ["CROWD"]) if os.environ.get("CROWD") else None
if os.environ.get("DUMPSCENE"):
    _pi = names.index("pelvis"); F_ = len(sel); cam_p = None; CAMS = []
    for fi_ in range(F_):
        t_ = sel[fi_]; p_ = Vector(POS[t_, _pi].tolist()); q_ = Quaternion(QUAT[t_, _pi].tolist()); fw = q_ @ Vector((1, 0, 0)); fw.z = 0; fw.normalize(); lf = Vector((-fw.y, fw.x, 0))
        want = p_ - fw * 2.4 + lf * 0.8 + Vector((0, 0, 5.0)); cam_p = want if cam_p is None else cam_p * 0.9 + want * 0.1; tg = p_ + fw * 0.6 + Vector((0, 0, 0.7)); CAMS.append(list(cam_p) + list(tg))
    def pd(p): return dict(who=p.who, role=p.role, shirt=list(p.shirt) if p.shirt else None, pants=list(p.pants) if p.pants else None, skin=list(p.skin_tint) if p.skin_tint else None, pose=p.pose, loc=list(p.loc), yaw=p.yaw, lying=p.lying)
    out = dict(frames=F_, names=list(names), pos=np.round(POS[sel], 4).tolist(), quat=np.round(QUAT[sel], 4).tolist(), box=np.round(BOX[sel], 4).tolist(), tz=TZ, s1=list(map(float, s1)), s2=list(map(float, s2)), cam=np.round(np.array(CAMS), 3).tolist(),
               props=PL_INFO, static=[pd(p) for p in STAT], walkers=[dict(pd(w["p"]), push=bool(w["push"])) for w in WALK],
               crowd=dict(pos=np.round(CROWD["pos"], 3).tolist(), yaw=np.round(CROWD["yaw"], 3).tolist(), moving=CROWD["moving"].astype(int).tolist()) if CROWD is not None else None)
    json.dump(out, open(os.environ["DUMPSCENE"], "w")); print("SCENE DUMPED", F_, len(STAT), len(WALK)); sys.exit(0)
if os.environ.get("DUMPAGENTS"):
    _pi = names.index("pelvis"); json.dump(dict(agents=[dict(x=float(w["x"]), y=float(w["y"]), d=[float(w["d"][0]), float(w["d"][1])], L=float(w["L"]), v=float(w["v"]), off=float(w["off"]), push=bool(w["push"])) for w in WALK], robot=POS[sel, _pi, :2].tolist()), open(os.environ["DUMPAGENTS"], "w")); sys.exit(0)
try:
    TR_BASE = loaded["construction_firstAidPoint_trolley_a01"] if "construction_firstAidPoint_trolley_a01" in loaded else load_kind("construction_firstAidPoint_trolley_a01", "sm_construction_firstAidPoint_trolley_a01_01.usd")
    for o in TR_BASE[0]: o.hide_render = True
    for w in WALK:
        if w["push"]:
            pv = bpy.data.objects.new("trolley_pv", None); sc.collection.objects.link(pv); cs = place_copy(TR_BASE[0], TR_BASE[1], TR_BASE[2], 0, 0, 0)
            for c in cs: M0 = c.matrix_world.copy(); c.parent = pv; c.matrix_world = M0
            w["tr"] = pv
except Exception as e: print("trolley setup failed", e)
def update_people(t):
    if CROWD is not None:        # trajectories solved by the Newton (NVIDIA Warp) physics crowd simulation
        f = min(max(int(round(t * 15)) - 1, 0), len(CROWD["pos"]) - 1)
        for i, w in enumerate(WALK):
            pos = Vector((float(CROWD["pos"][f, i, 0]), float(CROWD["pos"][f, i, 1]), 0)); ang = float(CROWD["yaw"][f, i])
            if CROWD["moving"][f, i]: (w["p"].push if w["push"] else w["p"].walk)(float(CROWD["phase"][f, i]))
            else: w["p"].stand()
            w["p"].place(pos, ang)
            if "tr" in w: w["tr"].location = (pos.x + math.cos(ang) * 0.95, pos.y + math.sin(ang) * 0.95, 0); w["tr"].rotation_euler = (0, 0, ang)
        return
    for w in WALK:
        tm = w["L"] / w["v"]; pause = 1.6; cyc = 2 * (tm + pause); u = (t + w["off"] / w["v"]) % cyc; dd0 = w["d"]
        if u < tm: s_, ph, ang = u * w["v"], True, math.atan2(dd0[1], dd0[0])
        elif u < tm + pause: s_, ph, f_ = w["L"], False, (u - tm) / pause; ang = math.atan2(dd0[1], dd0[0]) + math.pi * min(1.0, f_ * 1.6)
        elif u < 2 * tm + pause: s_, ph, ang = w["L"] - (u - tm - pause) * w["v"], True, math.atan2(dd0[1], dd0[0]) + math.pi
        else: s_, ph, f_ = 0.0, False, (u - 2 * tm - pause) / pause; ang = math.atan2(dd0[1], dd0[0]) + math.pi + math.pi * min(1.0, f_ * 1.6)
        dist = t * w["v"]; pos = Vector((w["x"] + w["d"][0] * s_, w["y"] + w["d"][1] * s_, 0))
        if ph: (w["p"].push if w["push"] else w["p"].walk)(2 * math.pi * dist / 1.3)
        else: w["p"].stand()
        w["p"].place(pos, ang)
        if "tr" in w: w["tr"].location = (pos.x + math.cos(ang) * 0.95, pos.y + math.sin(ang) * 0.95, 0); w["tr"].rotation_euler = (0, 0, ang)
update_people(0.0)
# ---- camera: chase camera behind-above the robot
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam; cam.data.lens = 30; cam.data.clip_end = 300
pi = names.index("pelvis"); os.makedirs(OUT, exist_ok=True); prev = None
key = bpy.data.objects.new("key", bpy.data.lights.new("key", 'AREA')); key.data.energy = 250; key.data.size = 5; key.data.size_y = 5; key.data.color = (1.0, 0.97, 0.92); sc.collection.objects.link(key)
fill = bpy.data.objects.new("fill", bpy.data.lights.new("fill", 'AREA')); fill.data.energy = 60; fill.data.size = 3; fill.data.color = (0.85, 0.92, 1.0); sc.collection.objects.link(fill)

if os.environ.get("PGALLERY"):
    seen = {}
    for pp in STAT:
        k_ = getattr(pp, "kind", "x")
        if k_ not in seen: seen[k_] = pp
    seen["walk"] = WALK[0]["p"]
    for k_, pp in seen.items():
        c_ = pp.roots[0].matrix_world.translation; cam.location = c_ + Vector((2.2, -2.2, 2.4)); cam.rotation_euler = ((Vector((c_.x, c_.y, c_.z + 0.5)) - cam.location)).to_track_quat('-Z', 'Y').to_euler(); sc.render.resolution_x, sc.render.resolution_y = 800, 600
        sc.render.filepath = f"{OUT}/gal_{k_}.png"; bpy.ops.render.render(write_still=True)
    sys.exit(0)
if os.environ.get("FOCUS"):
    fx, fy = map(float, os.environ["FOCUS"].split(",")); cam.location = (fx - 3.5, fy - 3.5, 3.2); cam.rotation_euler = (math.radians(65), 0, math.radians(-45)); sc.render.resolution_x, sc.render.resolution_y = int(os.environ.get('RESX','1280')), int(os.environ.get('RESY','720'))
    sc.render.filepath = f"{OUT}/focus.png"; bpy.ops.render.render(write_still=True); sys.exit(0)
if os.environ.get("OVERVIEW"):
    cam.data.type = 'ORTHO'; cam.data.ortho_scale = 120; cam.location = (-8, 18, 90); cam.rotation_euler = (0, 0, 0); sc.render.resolution_x, sc.render.resolution_y = 2400, 1000
    sc.render.filepath = f"{OUT}/overview.png"; bpy.ops.render.render(write_still=True); sys.exit(0)
for fi in range(first, last + 1):
    t = sel[fi - 1]; update_people(fi / 15.0)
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
