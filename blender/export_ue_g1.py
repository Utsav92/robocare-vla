"""Export the Unitree G1 visual meshes as one rigid mesh per body (vertices in the body frame) for Unreal; poses are applied by Sequencer from the recorded MuJoCo run."""
import bpy, json, sys, numpy as np
from mathutils import Matrix, Quaternion
ROOT = "/Users/utsav/RoboCare"; OUT = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
meta = json.load(open(f"{ROOT}/blender/g1_geoms.json")); Z = np.load(f"{ROOT}/blender/g1_geoms.npz"); per = {}
for i, g in enumerate(meta):
    M = Matrix.Translation(g["pos"]) @ Quaternion(g["quat"]).to_matrix().to_4x4()
    me = bpy.data.meshes.new(f"g{i}"); me.from_pydata([tuple(M @ __import__("mathutils").Vector(v)) for v in Z[f"v{i}"].tolist()], [], Z[f"f{i}"].tolist()); me.update()
    m = bpy.data.materials.new(f"G1_{i}"); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]; r = g["rgba"]; b.inputs["Base Color"].default_value = (r[0] * 0.6, r[1] * 0.6, r[2] * 0.6, 1); b.inputs["Roughness"].default_value = 0.45; b.inputs["Metallic"].default_value = 0.25; me.materials.append(m)
    ob = bpy.data.objects.new(f"tmp{i}", me); sc.collection.objects.link(ob); per.setdefault(g["body"], []).append(ob)
objs = []
for body, obs in per.items():
    bpy.ops.object.select_all(action='DESELECT')
    for o in obs: o.select_set(True)
    bpy.context.view_layer.objects.active = obs[0]
    if len(obs) > 1: bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active; o.name = "G1_" + body; o.data.name = "G1_" + body; objs.append(o)
bpy.ops.object.select_all(action='DESELECT')
for o in objs: o.select_set(True)
bpy.ops.export_scene.fbx(filepath=OUT, use_selection=True, apply_unit_scale=True, apply_scale_options='FBX_SCALE_UNITS', axis_forward='-Y', axis_up='Z', path_mode='COPY', mesh_smooth_type='FACE')
print("EXPORTED", len(objs), "bodies")
