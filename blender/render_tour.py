"""Blender playback of a LEARNED-policy MuJoCo run (scripts/export_tour.py output) inside the two-floor Blender hospital (same hospital as the first demo).
Robot = real G1 visual meshes posed from the recorded link transforms of the learned walker (no hand animation).
Usage: blender -b assets/hospital.blend --python blender/render_tour.py -- playback.npz OUTDIR [speed [first last]]"""
import bpy, sys, os, json, gzip, math, bisect
import numpy as np
from mathutils import Vector, Quaternion, Matrix
argv = sys.argv[sys.argv.index("--") + 1:]; PB = argv[0]; OUT = argv[1]; ROOT = "/Users/utsav/RoboCare"
FPS = 15; SPEED = float(argv[2]) if len(argv) > 2 else 4.0
Z = np.load(PB); NAMES = list(Z["names"]); POS, QUAT, CAR, BOX = Z["pos"], Z["quat"], Z["car"], Z["box"]; NSIM = len(POS); SIM_HZ = 50.0
NF = int(NSIM / SIM_HZ / SPEED * FPS) + 1
first, last = (int(argv[3]), int(argv[4])) if len(argv) > 4 else (1, NF)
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
meta = json.load(open(f"{ROOT}/blender/g1_geoms.json")); Z = np.load(f"{ROOT}/blender/g1_geoms.npz"); G = []   # (G1 mesh data)
for i, g in enumerate(meta):
    me = bpy.data.meshes.new(f"g1_{i}"); me.from_pydata(Z[f"v{i}"].tolist(), [], Z[f"f{i}"].tolist()); me.update(); me.shade_smooth() if hasattr(me, "shade_smooth") else None
    ob = bpy.data.objects.new(f"G1_{g['body']}_{i}", me); sc.collection.objects.link(ob)
    mat = bpy.data.materials.new(f"g1m{i}"); mat.use_nodes = True; b = mat.node_tree.nodes["Principled BSDF"]
    r = g["rgba"]; b.inputs["Base Color"].default_value = (r[0], r[1], r[2], 1); b.inputs["Roughness"].default_value = 0.45; b.inputs["Metallic"].default_value = 0.2
    me.materials.append(mat)
    G.append((ob, g["body"], Matrix.Translation(g["pos"]) @ Quaternion(g["quat"]).to_matrix().to_4x4()))
obj = {o.name: o for o in bpy.data.objects}
car = next(o for o in bpy.data.objects if o.name.startswith("elevator_car_")); car0 = car.location.z
pi = NAMES.index("pelvis"); BODY = {n: i for i, n in enumerate(NAMES)}
# SimReady cardboard box is not used here (no box carried in the tour); any carried box is drawn as a plain box
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, -50)); boxo = bpy.context.object; boxo.scale = (0.28, 0.22, 0.18); bm = bpy.data.materials.new("cb"); bm.use_nodes = True; bm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.72, 0.55, 0.33, 1); boxo.data.materials.append(bm)
w = sc.world or bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.75, 0.82, 0.9, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 0.25
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", 'SUN')); sun.data.energy = 2.2; sun.rotation_euler = (0.8, 0.2, 0.6); sc.collection.objects.link(sun)
sc.render.engine = 'BLENDER_EEVEE'; sc.view_settings.view_transform = 'Standard'; sc.view_settings.look = 'None'; sc.view_settings.exposure = 0.0
sc.render.resolution_x, sc.render.resolution_y = 1280, 720; sc.render.image_settings.file_format = 'PNG'
try: sc.eevee.taa_render_samples = 16
except Exception: pass
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); cam.data.lens = 28; cam.data.clip_start = 0.1; cam.data.clip_end = 200; sc.collection.objects.link(cam); sc.camera = cam
cam_pos = None
def pose_at(frame_no):
    global cam_pos
    t = min(int((frame_no - 1) / FPS * SPEED * SIM_HZ), NSIM - 1)
    M = {n: Matrix.Translation(POS[t, i].tolist()) @ Quaternion(QUAT[t, i].tolist()).to_matrix().to_4x4() for n, i in BODY.items()}
    for ob, body, loc in G: ob.matrix_world = M[body] @ loc
    rp = Vector(POS[t, pi].tolist()); R = Quaternion(QUAT[t, pi].tolist()).to_matrix(); fwd = Vector((R[0][0], R[1][0], 0)).normalized(); yaw = math.atan2(fwd.y, fwd.x)
    car.location.z = car0 + float(CAR[t])
    if BOX[t, 2] > -10 and BOX[t, 2] < 20 and np.linalg.norm(BOX[t, :2]) < 500: boxo.location = BOX[t, :3].tolist(); boxo.rotation_mode = 'QUATERNION'; boxo.rotation_quaternion = Quaternion(BOX[t, 3:].tolist())
    in_car = (rp.xy - Vector((car.location.x, car.location.y))).length < 1.6
    for o in SHAFT: o.hide_render = in_car or (o in UPPER and rp.z <= 3.0)
    car.hide_render = in_car
    show_up = rp.z > 3.0 + 0.0 or (in_car and rp.z > 2.0)
    for o in UPPER:
        if o not in SHAFT or not in_car: o.hide_render = not show_up
    want = rp - fwd * 2.6 + Vector((0, 0, 6.2)); tgt = rp + fwd * 1.2 + Vector((0, 0, 0.6))
    cam_pos = want if cam_pos is None else cam_pos.lerp(want, 0.12)
    cam.location = cam_pos; cam.rotation_euler = (tgt - cam_pos).to_track_quat('-Z', 'Y').to_euler()
os.makedirs(OUT, exist_ok=True)
for fr in range(max(1, first - 30), first): pose_at(fr)
for fr in range(first, last + 1):
    pose_at(fr); sc.render.filepath = f"{OUT}/f{fr:05d}.png"; bpy.ops.render.render(write_still=True)
print("RENDERED", first, last, "of", NF)
