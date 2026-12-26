"""Export the two rigged NVIDIA characters with baked pose/gait clips as FBX (shared skeleton) for Unreal."""
import bpy, sys, math, os
sys.path.insert(0, "/Users/utsav/RoboCare/blender"); import people as PPL, numpy as np
OUT = sys.argv[sys.argv.index("--") + 1]; os.makedirs(OUT, exist_ok=True); sc = bpy.context.scene
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.render.fps = 30
def import_usd(path):
    before = set(bpy.data.objects); bpy.ops.wm.usd_import(filepath=path); return [o for o in bpy.data.objects if o not in before]
rng = np.random.default_rng(0)
def key(arm, f):
    for pb in arm.pose.bones: pb.keyframe_insert("rotation_quaternion", frame=f)
for who in ("male_adult_medical_01", "female_adult_medical_01"):
    P = PPL.Person(sc, import_usd, who, "doctor", rng); arm = P.arm; tag = who.split("_")[0]
    for o in P.new:
        if o.type == 'MESH':
            for m in o.data.materials:
                if m: m.name = f"{tag}_{o.name.split('__')[-1].replace('.001','')}"
    print("ARM", arm.name, [tuple(round(x, 2) for x in r.matrix_world.translation) for r in P.roots], arm.matrix_world.to_euler(), arm.matrix_world.to_scale())
    if tag == "male":
        arm.animation_data_create()
        def clip(name, fn, frames):
            act = bpy.data.actions.new(name); arm.animation_data.action = act
            for f in frames: fn(f); key(arm, f)
        clip("stand", lambda f: P.stand(), (0, 1)); clip("sit", lambda f: P.sit(), (0, 1)); clip("lie", lambda f: P.lie(), (0, 1))
        clip("examine_R", lambda f: P.examine("R"), (0, 1)); clip("examine_L", lambda f: P.examine("L"), (0, 1))
        NC = 14; CY = 33
        clip("walk", lambda f: P.walk(2 * math.pi * f / CY), range(0, NC * CY + 1)); clip("push", lambda f: P.push(2 * math.pi * f / CY), range(0, NC * CY + 1))
        P.clear()
    for o in bpy.data.objects: o.select_set(False)
    for o in P.new:
        if o.type in ('MESH', 'ARMATURE'): o.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.export_scene.fbx(filepath=f"{OUT}/char_{tag}.fbx", use_selection=True, apply_unit_scale=True, apply_scale_options='FBX_SCALE_UNITS', axis_forward='-Y', axis_up='Z', path_mode='COPY', embed_textures=False, add_leaf_bones=False,
                             bake_anim=(tag == "male"), bake_anim_use_all_actions=True, bake_anim_use_nla_strips=False, bake_anim_force_startend_keying=True, bake_anim_step=1.0, bake_anim_simplify_factor=0.0)
    print("EXPORTED", tag)
    for o in list(P.new): bpy.data.objects.remove(o, do_unlink=True)
