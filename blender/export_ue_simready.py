import bpy, sys, os
from mathutils import Vector, Matrix
OUT = sys.argv[sys.argv.index("--") + 1]; os.makedirs(OUT, exist_ok=True); SIM = "/Users/utsav/simready_assets"
KINDS = [("bed_hospital_standard_a02", "sm_bed_hospital_standard_a02_01.usd"), ("chair_hospital_a01", "sm_chair_hospital_a01_01.usd"), ("cart_computer_a01", "sm_cart_computer_a01_01.usd"), ("fixture_cabinet_a01", "sm_fixture_cabinet_a01_01.usd"),
         ("construction_firstAidPoint_trolley_a01", "sm_construction_firstAidPoint_trolley_a01_01.usd"), ("bin_waste_a01", "sm_bin_waste_a01_01.usd"), ("crate_blue_a01", "sm_crate_blue_a01_01.usd"), ("box_blue_a01", "sm_box_blue_a01_01.usd"), ("Xray_machine_buckyTable_a01", "sm_Xray_machine_buckyTable_a01_01.usd"), ("box_cardboard_a01", "sm_box_cardboard_a01_01.usd")]
for d, f in KINDS:
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; before = set(bpy.data.objects); bpy.ops.wm.usd_import(filepath=f"{SIM}/{d}/simready_usd/{f}")
    new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        for c in list(o.users_collection):
            if c is not sc.collection: c.objects.unlink(o)
        if o.name not in sc.collection.objects: sc.collection.objects.link(o)
    bpy.context.view_layer.update(); meshes = [o for o in new if o.type == 'MESH']; mn = Vector((1e9,) * 3); mx = Vector((-1e9,) * 3)
    for o in meshes:
        for c in o.bound_box: v = o.matrix_world @ Vector(c); mn = Vector(map(min, mn, v)); mx = Vector(map(max, mx, v))
    ctr = Vector(((mn.x + mx.x) / 2, (mn.y + mx.y) / 2, mn.z))
    for o in meshes: o.parent = None; o.matrix_world = Matrix.Translation(-ctr) @ o.matrix_world
    for o in new:
        if o.type != 'MESH': bpy.data.objects.remove(o, do_unlink=True)
    imgs = sum(1 for m in bpy.data.materials if m.node_tree and any(n.type == 'TEX_IMAGE' for n in m.node_tree.nodes))
    for o in meshes: o.name = f"SR_{d}_{o.name}"[:60]; o.select_set(True)
    bpy.ops.export_scene.fbx(filepath=f"{OUT}/{d}.fbx", use_selection=True, apply_unit_scale=True, apply_scale_options='FBX_SCALE_UNITS', axis_forward='-Y', axis_up='Z', path_mode='COPY', mesh_smooth_type='FACE')
    print("SR", d, "meshes", len(meshes), "dims", tuple(round(x, 2) for x in (mx - mn)), "tex_materials", imgs, "of", len(bpy.data.materials))
