"""Blender playback of the recorded MuJoCo run (results/demo_run_frames.json.gz) inside the Blender hospital.
Robot = real G1 visual meshes from MuJoCo Menagerie, posed from the recorded link transforms (no hand animation).
Usage: blender -b assets/hospital.blend --python blender/render_demo.py -- OUTDIR [first last]"""
import bpy, sys, os, json, gzip, math, bisect
import numpy as np
from mathutils import Vector, Quaternion, Matrix
argv = sys.argv[sys.argv.index("--") + 1:]; OUT = argv[0]; ROOT = "/Users/utsav/RoboCare"
FPS, SPEED = 15, 2.0
D = json.load(gzip.open(f"{ROOT}/results/demo_run_frames.json.gz")); F = D["frames"]; T = [f["t"] for f in F]
NF = int((T[-1] - T[0]) / SPEED * FPS) + 1
first, last = (int(argv[1]), int(argv[2])) if len(argv) > 2 else (1, NF)
sc = bpy.context.scene
# --- hide library props, slabs (cutaway); keep floor tiles
for o in bpy.data.objects:
    if o.name.startswith("SM_Shell_Slabs") or (o.name.startswith("SM_") and o.name != "SM_Shell_FloorTiles" and not o.name.startswith("SM_Shell")): o.hide_render = True
# --- split shell by loose parts so the floor above the robot can be hidden (cutaway)
for nm in ("SM_Shell_Walls", "SM_Shell_FloorTiles"):
    o = bpy.data.objects[nm]; bpy.context.view_layer.objects.active = o
    for x in bpy.context.selected_objects: x.select_set(False)
    o.select_set(True); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.separate(type='LOOSE'); bpy.ops.object.mode_set(mode='OBJECT')
UPPER = []
for o in bpy.data.objects:
    if o.type != 'MESH' or o.hide_render: continue
    if o.name.startswith("SM_Shell"): zmin = min((o.matrix_world @ Vector(c)).z for c in o.bound_box)
    elif o.name.startswith(("elevator_car", "pkg_", "trolley")): continue
    else: zmin = o.location.z
    if zmin > 3.5: UPPER.append(o)
SHAFT = []
for o in bpy.data.objects:
    if o.type == 'MESH' and o.name.startswith("SM_Shell") and not o.hide_render:
        bb = [o.matrix_world @ Vector(c) for c in o.bound_box]; cx = [v.x for v in bb]; cy = [v.y for v in bb]
        if min(v.z for v in bb) < 3.5 < max(v.z for v in bb) or min(v.z for v in bb) >= 3.5:
            if min(cx) - 2.5 < 21.5 < max(cx) + 2.5 and min(cy) - 2.5 < 0.0 < max(cy) + 2.5 and (max(cx) - min(cx) < 12 and max(cy) - min(cy) < 12): SHAFT.append(o)
print("SHAFT parts:", len(SHAFT))
print("UPPER objects:", len(UPPER), "of", len(bpy.data.objects))
# --- G1 meshes
meta = json.load(open(f"{ROOT}/blender/g1_geoms.json")); Z = np.load(f"{ROOT}/blender/g1_geoms.npz"); G = []
for i, g in enumerate(meta):
    me = bpy.data.meshes.new(f"g1_{i}"); me.from_pydata(Z[f"v{i}"].tolist(), [], Z[f"f{i}"].tolist()); me.update(); me.shade_smooth() if hasattr(me, "shade_smooth") else None
    ob = bpy.data.objects.new(f"G1_{g['body']}_{i}", me); sc.collection.objects.link(ob)
    mat = bpy.data.materials.new(f"g1m{i}"); mat.use_nodes = True; b = mat.node_tree.nodes["Principled BSDF"]
    r = g["rgba"]; b.inputs["Base Color"].default_value = (r[0], r[1], r[2], 1); b.inputs["Roughness"].default_value = 0.45; b.inputs["Metallic"].default_value = 0.2
    me.materials.append(mat)
    G.append((ob, g["body"], Matrix.Translation(g["pos"]) @ Quaternion(g["quat"]).to_matrix().to_4x4()))
# --- people (proxy figures, synthetic)
P = []
for k, col in enumerate([(0.2, 0.4, 0.8), (0.8, 0.35, 0.2), (0.3, 0.65, 0.35)]):
    mat = bpy.data.materials.new(f"pp{k}"); mat.use_nodes = True; mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*col, 1)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.22, depth=1.35, location=(100, 0, 0)); body = bpy.context.object; body.data.materials.append(mat)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.12, location=(100, 0, 0)); head = bpy.context.object; head.data.materials.append(mat)
    P.append((body, head))
obj = {o.name: o for o in bpy.data.objects}
pk = {n: o for n in D["frames"][0]["pkgs"] for o in bpy.data.objects if o.name.startswith(n + "_")}
car = next(o for o in bpy.data.objects if o.name.startswith("elevator_car_")); car0 = car.location.z
# --- light / world / render
w = sc.world or bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.75, 0.82, 0.9, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 0.25
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", 'SUN')); sun.data.energy = 2.2; sun.rotation_euler = (0.8, 0.2, 0.6); sc.collection.objects.link(sun)
sc.render.engine = 'BLENDER_EEVEE'; sc.view_settings.view_transform = 'Standard'; sc.view_settings.look = 'None'; sc.view_settings.exposure = 0.0
sc.render.resolution_x, sc.render.resolution_y = 1280, 720; sc.render.image_settings.file_format = 'PNG'
try: sc.eevee.taa_render_samples = 16
except Exception: pass
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); cam.data.lens = 28; cam.data.clip_start = 0.1; cam.data.clip_end = 200; sc.collection.objects.link(cam); sc.camera = cam
def to_mj(p): return Vector((p[0] / 100, -p[1] / 100, p[2] / 100))
def to_q(q): return Quaternion((q[3], -q[0], q[1], -q[2]))          # inverse of bridge.quat_ue
def lerp(a, b, u): return a + (b - a) * u
cam_pos = None
def pose_at(frame_no):
    global cam_pos
    t = T[0] + (frame_no - 1) / FPS * SPEED; j = min(max(bisect.bisect_right(T, t) - 1, 0), len(F) - 2); a, b = F[j], F[j + 1]; u = min(max((t - a["t"]) / (b["t"] - a["t"]), 0), 1)
    M = {}
    for name, ba in a["bones_ue"].items():
        bb = b["bones_ue"][name]; p = to_mj(ba["pos_cm"]).lerp(to_mj(bb["pos_cm"]), u); q = to_q(ba["quat"]).slerp(to_q(bb["quat"]), u)
        M[name] = Matrix.Translation(p) @ q.to_matrix().to_4x4()
    for ob, body, loc in G: ob.matrix_world = M[body] @ loc
    rp = to_mj(a["root_ue"]["pos_cm"]).lerp(to_mj(b["root_ue"]["pos_cm"]), u)
    yaw = lerp(a["pose"][2], b["pose"][2], u)
    for n, o in pk.items():
        pa, pb = a["pkgs"][n], b["pkgs"][n]; o.location = (lerp(pa[0], pb[0], u), lerp(pa[1], pb[1], u), lerp(pa[2], pb[2], u) - 0.075)
        o.rotation_euler = (0, 0, yaw if a["carrying"] == n else 0)
    car.location.z = car0 + lerp(a["elev_z"], b["elev_z"], u)
    for k, (body, head) in enumerate(P):
        if k < len(a["people"]):
            pa, pb = a["people"][k], b["people"][k]; same = pa["floor"] == pb["floor"]
            x, y = (lerp(pa["xy"][0], pb["xy"][0], u), lerp(pa["xy"][1], pb["xy"][1], u)) if same else pa["xy"]; z0 = 4.0 * pa["floor"]
            body.location = (x, y, z0 + 0.68); head.location = (x, y, z0 + 1.5)
    in_car = (rp.xy - Vector((car.location.x, car.location.y))).length < 1.6
    for o in SHAFT: o.hide_render = in_car or (o in UPPER and rp.z <= 3.0)
    car.hide_render = (rp.xy - Vector((car.location.x, car.location.y))).length < 1.6      # cutaway while the robot rides inside
    show_up = rp.z > 3.0
    for o in UPPER:
        if o not in SHAFT or not in_car: o.hide_render = not show_up
    for k, (body, head) in enumerate(P):
        if k < len(a["people"]) and (a["people"][k]["floor"] == 1) != show_up: body.location = (100, 0, 0); head.location = (100, 0, 0)
    # chase camera: behind & above robot, smoothed
    fwd = Vector((math.cos(yaw), math.sin(yaw), 0)); want = rp - fwd * 2.6 + Vector((0, 0, 6.2)); tgt = rp + fwd * 1.2 + Vector((0, 0, 0.6))
    cam_pos = want if cam_pos is None else cam_pos.lerp(want, 0.15)
    cam.location = cam_pos; cam.rotation_euler = (tgt - cam_pos).to_track_quat('-Z', 'Y').to_euler()
os.makedirs(OUT, exist_ok=True)
for fr in range(1, first):  pose_at(fr)           # warm up camera smoothing
for fr in range(first, last + 1):
    pose_at(fr); sc.render.filepath = f"{OUT}/f{fr:05d}.png"; bpy.ops.render.render(write_still=True)
print("RENDERED", first, last, "of", NF)
