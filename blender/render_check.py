import bpy, math, sys
from mathutils import Vector
sc = bpy.context.scene
for o in bpy.data.objects:
    if o.type == 'MESH': o.hide_render = False
# sun + world
w = bpy.data.worlds.new("w") if not sc.world else sc.world; sc.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.75, 0.82, 0.9, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 0.35
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", 'SUN')); sun.data.energy = 4.5; sun.rotation_euler = (0.9, 0.2, 0.6); sc.collection.objects.link(sun)
sc.render.engine = 'BLENDER_EEVEE'; sc.view_settings.view_transform = 'Standard'; sc.view_settings.look = 'None'; sc.render.resolution_x, sc.render.resolution_y = 1600, 900
def shot(path, loc, target, lens=35, hide=()):
    cam = bpy.data.objects.get("cam") or bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    if cam.name not in sc.collection.objects: sc.collection.objects.link(cam)
    cam.data.lens = lens; cam.data.clip_start = 0.05; cam.data.clip_end = 500; cam.location = loc
    cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); sc.camera = cam
    for o in bpy.data.objects:
        if o.type == 'MESH' and o.name.startswith("SM_Shell_Slabs"): o.hide_render = bool(hide)
    sc.render.filepath = path; bpy.ops.render.render(write_still=True)
R = "/Users/utsav/RoboCare/results/"
shot(R + "blender_library.png", (62, -42, 9), (55, -26, 0.4), 40)
shot(R + "blender_overview.png", (0, -5, 55), (0, -4.99, 0), 40, hide=("slab",))
shot(R + "blender_room204.png", (3.4, -2.2, 5.9), (1.0, -5.0, 4.5), 24, hide=("slab",))
