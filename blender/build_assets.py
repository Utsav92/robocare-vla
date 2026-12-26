"""Blender (headless) asset generator for the RoboCare hospital.
 blender -b --python blender/build_assets.py
Outputs: assets/props/*.fbx|glb (origin at floor, metres, Z up), assets/shell/hospital_shell.fbx|glb, assets/instances.json (UE cm, left-handed),
assets/hospital.blend.  Geometry is procedural (bmesh): low poly, flat PBR materials, box-projected UVs."""
import bpy, bmesh, json, math, os
from mathutils import Vector, Matrix
ROOT = os.path.abspath(os.path.join(os.path.dirname(bpy.data.filepath or __file__), "..")) if False else "/Users/utsav/RoboCare"
L = json.load(open(f"{ROOT}/blender/layout.json"))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.unit_settings.system = 'METRIC'; sc.unit_settings.scale_length = 1.0

MATS = {}
def mat(name, rgb, rough=0.6, metal=0.0, emit=None):
    if name in MATS: return MATS[name]
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1); b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
    if emit:
        b.inputs["Emission Color"].default_value = (*emit, 1); b.inputs["Emission Strength"].default_value = 3.0
    MATS[name] = m; return m
WHITE = (0.82, 0.84, 0.86); STEEL = (0.62, 0.64, 0.67)
M = dict(wall=mat("M_Wall", (0.88, 0.89, 0.9), 0.85), ceiling=mat("M_Ceiling", (0.93, 0.93, 0.93), 0.9), floor=mat("M_FloorTile", (0.72, 0.75, 0.78), 0.35),
         steel=mat("M_Steel", STEEL, 0.3, 1.0), white=mat("M_WhitePlastic", WHITE, 0.4), mattress=mat("M_Mattress", (0.88, 0.92, 0.95), 0.8),
         fabric_blue=mat("M_FabricBlue", (0.12, 0.28, 0.5), 0.9), wood=mat("M_WoodLight", (0.62, 0.48, 0.34), 0.55), rubber=mat("M_Rubber", (0.04, 0.04, 0.045), 0.8),
         cab=mat("M_CabinetGrey", (0.7, 0.72, 0.75), 0.5), shelfm=mat("M_ShelfMetal", (0.55, 0.58, 0.62), 0.4, 0.8), glass=mat("M_GlassPanel", (0.6, 0.8, 0.9), 0.05),
         desk=mat("M_DeskWood", (0.55, 0.4, 0.27), 0.5), elevm=mat("M_ElevatorSteel", (0.7, 0.7, 0.72), 0.25, 1.0))
KIND_FLOOR = {"reception": (0.55, 0.7, 0.85), "pharmacy": (0.85, 0.7, 0.4), "supply": (0.45, 0.75, 0.5), "laboratory": (0.65, 0.55, 0.85), "storage": (0.6, 0.62, 0.65),
              "housekeeping": (0.6, 0.62, 0.65), "nursing": (0.85, 0.5, 0.7), "rehab": (0.4, 0.75, 0.8), "or_supply": (0.9, 0.5, 0.5), "patient": (0.7, 0.8, 0.9)}
PKG = {"gloves": (0.2, 0.5, 0.9), "syringes_sealed": (0.9, 0.3, 0.3), "gauze": (0.95, 0.8, 0.15), "masks": (0.3, 0.8, 0.5)}

class B:
    """bmesh builder: material-slot-aware boxes and cylinders"""
    def __init__(self, name):
        self.name, self.bm, self.mats = name, bmesh.new(), []
    def _slot(self, m):
        if m not in self.mats: self.mats.append(m)
        return self.mats.index(m)
    def box(self, c, s, m, rot_z=0.0):
        r = bmesh.ops.create_cube(self.bm, size=1.0)
        verts = r["verts"]
        bmesh.ops.scale(self.bm, vec=Vector(s), verts=verts)
        bmesh.ops.rotate(self.bm, cent=(0, 0, 0), matrix=Matrix.Rotation(rot_z, 3, 'Z'), verts=verts)
        bmesh.ops.translate(self.bm, vec=Vector(c), verts=verts)
        slot = self._slot(m)
        for f in {f for v in verts for f in v.link_faces}: f.material_index = slot
    def cyl(self, c, radius, depth, m, axis='Z', seg=20):
        rot = {'Z': Matrix.Identity(3), 'X': Matrix.Rotation(math.pi / 2, 3, 'Y'), 'Y': Matrix.Rotation(math.pi / 2, 3, 'X')}[axis]
        r = bmesh.ops.create_cone(self.bm, cap_ends=True, segments=seg, radius1=radius, radius2=radius, depth=depth, matrix=Matrix.Translation(Vector(c)) @ rot.to_4x4())
        slot = self._slot(m)
        for f in {f for v in r["verts"] for f in v.link_faces}: f.material_index = slot
    def torus(self, c, major, minor, m, axis='Y'):
        # wheel rim from a ring of small cylinders (cheap, low poly)
        n = 18
        for i in range(n):
            a = 2 * math.pi * i / n
            if axis == 'Y': p = (c[0] + major * math.cos(a), c[1], c[2] + major * math.sin(a))
            else: p = (c[0], c[1] + major * math.cos(a), c[2] + major * math.sin(a))
            self.box(p, (minor * 2, minor * 2, minor * 2), m, rot_z=0)
    def build(self, coll=None):
        me = bpy.data.meshes.new(self.name); bm = self.bm
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me); bm.free()
        for m in self.mats: me.materials.append(m)
        ob = bpy.data.objects.new(self.name, me)
        (coll or sc.collection).objects.link(ob)
        bpy.context.view_layer.objects.active = ob
        for o in bpy.context.selected_objects: o.select_set(False)
        ob.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.cube_project(cube_size=1.0); bpy.ops.object.mode_set(mode='OBJECT')
        me.shade_flat() if hasattr(me, "shade_flat") else None
        return ob

# ------------------------------------------------------------------ props (origin = centre of footprint on the floor, +X forward)
def bed():
    b = B("SM_HospitalBed")
    b.box((0, 0, 0.30), (2.0, 0.9, 0.06), M["steel"]); b.box((0, 0, 0.43), (1.9, 0.82, 0.2), M["mattress"])
    b.box((-1.0, 0, 0.65), (0.06, 0.9, 0.6), M["white"]); b.box((1.0, 0, 0.5), (0.06, 0.9, 0.35), M["white"])
    for sy in (-0.45, 0.45): b.box((0.2, sy, 0.62), (1.2, 0.03, 0.25), M["steel"])           # side rails
    for sx in (-0.85, 0.85):
        for sy in (-0.35, 0.35):
            b.cyl((sx, sy, 0.1), 0.05, 0.2, M["rubber"]); b.cyl((sx, sy, 0.22), 0.015, 0.1, M["steel"], seg=8)
    return b
def bedside():
    b = B("SM_BedsideTable"); b.box((0, 0, 0.3), (0.5, 0.5, 0.6), M["wood"]); b.box((0.255, 0, 0.42), (0.01, 0.4, 0.2), M["white"]); b.box((0.26, 0, 0.45), (0.02, 0.12, 0.02), M["steel"]); return b
def patient_chair():
    b = B("SM_PatientChair"); b.box((0, 0, 0.25), (0.5, 0.5, 0.06), M["fabric_blue"]); b.box((-0.22, 0, 0.55), (0.06, 0.5, 0.55), M["fabric_blue"])
    for sx in (-0.2, 0.2):
        for sy in (-0.2, 0.2): b.box((sx, sy, 0.11), (0.04, 0.04, 0.22), M["steel"])
    return b
def waiting_chair():
    b = B("SM_WaitingChair"); b.box((0, 0, 0.25), (0.55, 0.55, 0.06), M["fabric_blue"]); b.box((-0.25, 0, 0.55), (0.06, 0.55, 0.5), M["fabric_blue"])
    for sx in (-0.22, 0.22):
        for sy in (-0.22, 0.22): b.box((sx, sy, 0.11), (0.04, 0.04, 0.22), M["steel"])
    return b
def handover_table():
    b = B("SM_HandoverTable"); b.box((0, 0, 0.78), (0.8, 0.6, 0.04), M["white"]); b.cyl((0, 0, 0.38), 0.03, 0.76, M["steel"], seg=10); b.box((0, 0, 0.02), (0.6, 0.45, 0.04), M["steel"]); return b
def shelf():
    b = B("SM_SupplyShelf"); W, D, H = 1.4, 0.6, 1.0
    for sx in (-W / 2 + 0.02, W / 2 - 0.02):
        for sy in (-D / 2 + 0.02, D / 2 - 0.02): b.box((sx, sy, H / 2), (0.04, 0.04, H), M["shelfm"])
    for z in (0.05, 0.4, 0.75, H - 0.02): b.box((0, 0, z), (W, D, 0.03), M["shelfm"])
    return b
def cabinet():
    b = B("SM_StorageCabinet"); W, D, H = 1.4, 0.6, 1.8
    b.box((0, 0, H / 2), (W, D, H), M["cab"])
    for i, sx in enumerate((-0.35, 0.35)): b.box((sx, D / 2 + 0.005, H / 2), (0.66, 0.012, H - 0.1), M["white"]); b.box((sx + (0.28 if i == 0 else -0.28), D / 2 + 0.02, 0.95), (0.03, 0.02, 0.18), M["steel"])
    return b
def reception_desk():
    b = B("SM_ReceptionDesk"); b.box((0, 0, 0.5), (4.0, 1.0, 1.0), M["desk"]); b.box((0, -0.05, 1.04), (4.1, 1.1, 0.06), M["white"]); b.box((0, 0.35, 1.2), (3.6, 0.04, 0.3), M["glass"]); return b
def trolley():
    b = B("SM_MedicalTrolley")
    b.box((0, 0, 0.66), (0.9, 0.6, 0.04), M["steel"]); b.box((0, 0, 0.29), (0.9, 0.6, 0.04), M["steel"])
    for sx in (-0.42, 0.42):
        for sy in (-0.27, 0.27): b.cyl((sx, sy, 0.38), 0.015, 0.6, M["steel"], seg=8); b.cyl((sx, sy, 0.07), 0.07, 0.04, M["rubber"], axis='Y')
    for sy in (-0.27, 0.27): b.box((-0.45, sy, 0.95), (0.03, 0.03, 0.62), M["steel"])
    b.cyl((-0.45, 0, 1.26), 0.015, 0.6, M["steel"], axis='Y', seg=8)                                       # push handle (-X end, as in the sim)
    for dy in (0.15, 0.4): b.box((0.2, 0, 0.67 + dy / 4), (0.3, 0.4, 0.04), M["white"])
    return b
def wheelchair():
    b = B("SM_Wheelchair")
    b.box((0, 0, 0.48), (0.46, 0.46, 0.05), M["fabric_blue"]); b.box((-0.23, 0, 0.78), (0.05, 0.46, 0.55), M["fabric_blue"])
    for sy in (-0.28, 0.28):
        b.cyl((-0.08, sy, 0.3), 0.3, 0.03, M["rubber"], axis='Y', seg=24); b.cyl((-0.08, sy, 0.3), 0.26, 0.035, M["steel"], axis='Y', seg=24)
        b.cyl((0.34, sy * 0.85, 0.08), 0.08, 0.03, M["rubber"], axis='Y'); b.box((-0.08, sy * 0.88, 0.62), (0.5, 0.03, 0.03), M["steel"])
        b.box((0.3, sy * 0.8, 0.3), (0.03, 0.03, 0.4), M["steel"])
    b.box((0.38, 0, 0.18), (0.25, 0.3, 0.03), M["steel"])
    for sy in (-0.2, 0.2): b.box((-0.4, sy, 0.95), (0.18, 0.03, 0.03), M["rubber"])
    return b
def package(kind):
    b = B(f"SM_Pkg_{kind}"); mm = mat(f"M_Pkg_{kind}", PKG[kind], 0.55); b.box((0, 0, 0.07), (0.24, 0.16, 0.14), mm); b.box((0, 0, 0.145), (0.1, 0.12, 0.006), M["white"]); return b
def elevator_car():
    b = B("SM_ElevatorCar"); h = 1.4
    b.box((0, 0, -0.05), (2 * h, 2 * h, 0.1), M["elevm"])
    b.box((h + 0.03, 0, 1.2), (0.06, 2 * h, 2.4), M["elevm"])
    for sy in (-h - 0.03, h + 0.03): b.box((0.2, sy, 1.2), (2 * h - 0.4, 0.06, 2.4), M["elevm"])
    b.box((0, 0, 2.43), (2 * h, 2 * h, 0.06), M["elevm"]); b.box((h - 0.02, 1.2, 1.1), (0.04, 0.2, 0.4), M["white"])
    return b
PROPS = {"bed": bed, "bedside": bedside, "patient_chair": patient_chair, "waiting_chair": waiting_chair, "handover_table": handover_table, "shelf": shelf,
         "cabinet": cabinet, "reception_desk": reception_desk, "trolley": trolley, "wheelchair": wheelchair, "elevator_car": elevator_car}
for k in PKG: PROPS[f"pkg_{k}"] = (lambda k=k: package(k))

lib = bpy.data.collections.new("PropLibrary"); sc.collection.children.link(lib)
OBJ = {k: fn().build(lib) for k, fn in PROPS.items()}

# ------------------------------------------------------------------ shell from the exact simulation boxes
SHELL_KEYS = ("_cw_", "_sw_", "shell", "lobby", "fill_", "lintel", "slab1")
shell = {"wall": B("SM_Shell_Walls"), "slab": B("SM_Shell_Slabs")}
instances = []
def inst(asset, center, yaw, zfloor):
    instances.append(dict(asset=asset, pos=[center[0], center[1], zfloor], yaw=yaw))
def floor_of(z): return 1 if z > 3.9 else 0
for bx in L["boxes"]:
    n, p, s = bx["name"], bx["pos"], bx["size"]
    zf = 4.0 if p[2] > 3.5 and not n.startswith("slab") else 0.0
    zf = 4.0 if (p[2] - s[2] / 2) >= 3.9 else 0.0
    if n.startswith("slab1"):
        shell["slab"].box(p, s, M["floor"]); continue
    if n.startswith("bed_"): inst("bed", p, 0.0, zf); continue
    if n.startswith("bedside_"): inst("bedside", p, 0.0, zf); continue
    if n.startswith("chair_"): inst("patient_chair", p, math.pi, zf); continue
    if n.startswith("waitchair_"): inst("waiting_chair", p, math.pi / 2, zf); continue
    if n.startswith("handover_tbl_"): inst("handover_table", p, 0.0, zf); continue
    if n.startswith("shelf_"): inst("shelf", p, 0.0, zf); continue
    if n.startswith("cab_"): inst("cabinet", p, 0.0, zf); continue
    if n == "reception_desk": inst("reception_desk", p, 0.0, zf); continue
    if n.startswith("elev_floor"): continue
    if any(k in n for k in SHELL_KEYS) or n.startswith("walls_") or True:
        if bx["body"] in ("furniture",) or n.startswith(("trolley", "pkg_", "person_")): continue
        shell["wall"].box(p, s, M["wall"])
# room floor tiles + ceilings
fl = B("SM_Shell_FloorTiles")
for r in L["rooms"]:
    x0, y0, x1, y1 = r["rect"]; z = 0.0 if r["floor"] == 0 else 4.0
    c = KIND_FLOOR.get(r["kind"], (0.7, 0.72, 0.75)); fl.box(((x0 + x1) / 2, (y0 + y1) / 2, z + 0.005), (x1 - x0, y1 - y0, 0.01), mat(f"M_Floor_{r['kind']}", c, 0.3))
for f in (0, 1):
    z = 4.0 * f; fl.box((0, 0, z + 0.0), (40.0, 3.0, 0.01), M["floor"])                                  # corridor
    fl.box((21.5, 0, z + 0.0), (3.0, 3.0, 0.01), M["elevm"] if False else M["floor"])
    shell["slab"].box((-1.5, 0, z + 3.05), (41.0, 16.4, 0.1), M["ceiling"])                                # ceiling (west of the elevator shaft)
shell["slab"].box((0, 0, -0.1), (46.0, 20.0, 0.2), M["floor"])                                             # ground slab
shc = bpy.data.collections.new("Shell"); sc.collection.children.link(shc)
shell_objs = [shell["wall"].build(shc), shell["slab"].build(shc), fl.build(shc)]
instances.append(dict(asset="elevator_car", pos=[L["elevator"][0], L["elevator"][1], 0.0], yaw=0.0))
for t in L["trolleys"]:
    instances.append(dict(asset="trolley", pos=[t["pos"][0], t["pos"][1], 0.0 if t["pos"][2] < 3 else 4.0], yaw=t["yaw"]))
for pk in L["packages"]:
    instances.append(dict(asset=f"pkg_{pk['kind']}", pos=[pk["pos"][0], pk["pos"][1], pk["pos"][2] - 0.075], yaw=0.0))
for i, (x, y) in enumerate([(-19.0, -7.2), (-18.2, -7.4), (-3.0, 3.0)]):                                  # visual-only wheelchairs (no sim collision)
    instances.append(dict(asset="wheelchair", pos=[x, y, 0.0], yaw=0.4 * i, visual_only=True))
# instance every prop into the scene for review / combined renders
inst_coll = bpy.data.collections.new("Instances"); sc.collection.children.link(inst_coll)
for i, it in enumerate(instances):
    o = bpy.data.objects.new(f"{it['asset']}_{i}", OBJ[it["asset"]].data); o.location = it["pos"]; o.rotation_euler = (0, 0, it["yaw"]); inst_coll.objects.link(o)
# hide library off to the side
for i, (k, o) in enumerate(OBJ.items()): o.location = (40 + (i % 6) * 5, -30 + (i // 6) * 5, 0)

# ------------------------------------------------------------------ exports
def select(objs):
    for o in bpy.context.selected_objects: o.select_set(False)
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
os.makedirs(f"{ROOT}/assets/props", exist_ok=True); os.makedirs(f"{ROOT}/assets/shell", exist_ok=True)
report = {}
for k, o in OBJ.items():
    loc = o.location.copy(); o.location = (0, 0, 0); select([o])
    bb = [o.matrix_world @ Vector(c) for c in o.bound_box]; dims = [max(v[i] for v in bb) - min(v[i] for v in bb) for i in range(3)]
    zmin = min(v[2] for v in bb)
    report[k] = dict(dims_m=[round(d, 3) for d in dims], z_min=round(zmin, 3), tris=sum(len(p.vertices) - 2 for p in o.data.polygons), materials=[m.name for m in o.data.materials], uv=bool(o.data.uv_layers))
    bpy.ops.export_scene.fbx(filepath=f"{ROOT}/assets/props/SM_{k}.fbx", use_selection=True, apply_scale_options='FBX_SCALE_ALL', mesh_smooth_type='FACE', add_leaf_bones=False)
    bpy.ops.export_scene.gltf(filepath=f"{ROOT}/assets/props/SM_{k}.glb", use_selection=True, export_format='GLB')
    o.location = loc
select(shell_objs)
bpy.ops.export_scene.fbx(filepath=f"{ROOT}/assets/shell/hospital_shell.fbx", use_selection=True, apply_scale_options='FBX_SCALE_ALL', add_leaf_bones=False)
bpy.ops.export_scene.gltf(filepath=f"{ROOT}/assets/shell/hospital_shell.glb", use_selection=True, export_format='GLB')
report["_shell"] = {o.name: dict(tris=sum(len(p.vertices) - 2 for p in o.data.polygons)) for o in shell_objs}
# UE instance table: cm, left-handed (y flipped), yaw in degrees (UE yaw is clockwise-positive when looking down => negate)
ue = [dict(asset=f"SM_{i['asset']}", location_cm=[round(i["pos"][0] * 100, 1), round(-i["pos"][1] * 100, 1), round(i["pos"][2] * 100, 1)], yaw_deg=round(-math.degrees(i["yaw"]), 2), visual_only=i.get("visual_only", False)) for i in instances]
json.dump(dict(instances=ue, note="MuJoCo/Blender m, right-handed -> UE cm, left-handed; origin of every prop is on the floor"), open(f"{ROOT}/assets/instances_ue.json", "w"), indent=1)
json.dump(report, open(f"{ROOT}/assets/asset_report.json", "w"), indent=1)
bpy.ops.wm.save_as_mainfile(filepath=f"{ROOT}/assets/hospital.blend")
print("DONE", len(instances), "instances")
