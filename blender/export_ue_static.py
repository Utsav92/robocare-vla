"""Export the static hospital (visible geometry only: no ceilings, no door leaves) to FBX for Unreal."""
import bpy, sys
from mathutils import Vector
OUT = sys.argv[sys.argv.index("--") + 1]
hide = []
for o in bpy.data.objects:
    if o.type != 'MESH': continue
    mats = [m.name for m in o.data.materials if m]
    if any(n.startswith(("M_CeilingTile", "M_Light", "MI_Door", "M_Door")) for n in mats): hide.append(o); continue
    if min((o.matrix_world @ Vector(c)).z for c in o.bound_box) > 2.4: hide.append(o)
for o in hide: o.hide_set(True)
bpy.ops.object.select_all(action='DESELECT')
n = 0
for o in bpy.data.objects:
    if o.type == 'MESH' and not o.hide_get(): o.select_set(True); n += 1
print("EXPORTING", n, "of", len(bpy.data.objects))
bpy.ops.export_scene.fbx(filepath=OUT, use_selection=True, global_scale=1.0, apply_unit_scale=True, apply_scale_options='FBX_SCALE_UNITS', axis_forward='-Y', axis_up='Z', path_mode='COPY', embed_textures=False, mesh_smooth_type='FACE')
