"""Rigged NVIDIA medical characters (Character-Creator armatures) posed by bone rotation: standing, walking (animated gait), sitting, lying (patients).
Poses are procedural bone rotations on the imported rigs; they are scene dressing, not learned behaviour. Characters face -Y in armature space."""
import bpy, math, os
from mathutils import Vector, Matrix, Euler

PRIV = "/Users/utsav/nvidia_assets_private"
X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))


def rot(axis, deg): return Matrix.Rotation(math.radians(deg), 3, axis)


def mat(name, col, rough=0.6, metal=0.0, tex=None, tint=None):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; b = nt.nodes["Principled BSDF"]; b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
    if tex and os.path.exists(tex["base"]):
        t = nt.nodes.new("ShaderNodeTexImage"); t.image = bpy.data.images.load(tex["base"], check_existing=True); out = t.outputs["Color"]
        if tint is not None:
            mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = 'RGBA'; mx.blend_type = 'MULTIPLY'; mx.inputs["Factor"].default_value = 1.0; mx.inputs["B"].default_value = (*tint, 1)
            nt.links.new(out, mx.inputs["A"]); out = mx.outputs["Result"]
        nt.links.new(out, b.inputs["Base Color"])
        if os.path.exists(tex.get("normal", "")):
            n = nt.nodes.new("ShaderNodeTexImage"); n.image = bpy.data.images.load(tex["normal"], check_existing=True); n.image.colorspace_settings.name = "Non-Color"
            nm = nt.nodes.new("ShaderNodeNormalMap"); nt.links.new(n.outputs["Color"], nm.inputs["Color"]); nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
        b.inputs["Roughness"].default_value = 0.55
    else: b.inputs["Base Color"].default_value = (*col, 1)
    return m


class Person:
    def __init__(s, sc, import_usd, who, role, rng, shirt=None, pants=None, skin_tint=None):
        d = f"{PRIV}/people/original_{who}"; new = import_usd(f"{d}/{who}.usd")
        for o in new:
            for c in list(o.users_collection):
                if c is not sc.collection: c.objects.unlink(o)
            if o.name not in sc.collection.objects: sc.collection.objects.link(o)
        s.who, s.role, s.shirt, s.pants, s.skin_tint, s.pose, s.loc, s.yaw, s.lying = who, role, shirt, pants, skin_tint, 'stand', (0, 0, 0), 0.0, False
        s.new = new; s.roots = [o for o in new if o.parent is None]; s.arm = next(o for o in new if o.type == 'ARMATURE')
        tex = dict(base=f"{d}/textures/{who}_BaseColor.png", normal=f"{d}/textures/{who}_Normal.png")
        for o in new:
            if o.type != 'MESH': continue
            n = o.name.lower(); o.data.materials.clear()
            if "skin" in n: o.data.materials.append(mat("skin", (0.8, 0.6, 0.5), tex=tex, tint=skin_tint))
            elif "labcoat" in n:
                if role == "doctor": o.data.materials.append(mat("coat", (0.93, 0.94, 0.96), 0.8))
                else: o.hide_render = True
            elif "scrubsshirt" in n: o.data.materials.append(mat("shirt", shirt or (0.1, 0.5, 0.55), 0.75))
            elif "scrubspants" in n: o.data.materials.append(mat("pants", pants or (0.1, 0.45, 0.5), 0.75))
            elif "sneakers" in n: o.data.materials.append(mat("shoes", (0.9, 0.9, 0.9) if role in ("doctor", "nurse") else (0.12, 0.12, 0.14), 0.5))
            elif "stethoscope" in n:
                if role == "doctor": o.data.materials.append(mat("steth", (0.05, 0.05, 0.06), 0.3, 0.8))
                else: o.hide_render = True
            elif "idbadge" in n:
                if role in ("doctor", "nurse"): o.data.materials.append(mat("badge", (0.9, 0.9, 0.2), 0.4))
                else: o.hide_render = True
            else: o.data.materials.append(mat("misc", (0.5, 0.5, 0.5)))
        s.pb = s.arm.pose.bones
        for b in s.pb: b.rotation_mode = 'QUATERNION'
        s.rest = {b.name: b.bone.matrix_local.to_3x3() for b in s.pb}

    def clear(s):
        for b in s.pb: b.rotation_quaternion = (1, 0, 0, 0)

    def bone(s, name, R):   # R = rotation (armature axes) relative to parent
        if name not in s.pb: return
        Rr = s.rest[name]; s.pb[name].rotation_quaternion = (Rr.inverted() @ R @ Rr).to_quaternion()

    def arms_down(s, swing=0.0, bend=18):
        for side, sg in (("L", 1), ("R", -1)):
            sw = swing if side == "L" else -swing
            s.bone(f"{side}_Upperarm", rot('X', sw) @ rot('Y', 78 * sg)); s.bone(f"{side}_Forearm", rot('X', -bend - max(0, -sw) * 0.5))

    def stand(s):
        s.pose = 'stand'; s.clear(); s.arms_down()

    def walk(s, phase):
        s.clear(); a = math.sin(phase); a2 = math.sin(phase + math.pi)
        s.arms_down(swing=22 * a2)
        for side, aa, ph in (("L", a, phase), ("R", a2, phase + math.pi)):
            s.bone(f"{side}_Thigh", rot('X', -30 * aa)); s.bone(f"{side}_Calf", rot('X', 8 + 38 * max(0.0, math.cos(ph))))
        s.bone("Spine01", rot('X', -3))

    def push(s, phase):
        s.clear(); a = math.sin(phase)
        for side, sg in (("L", 1), ("R", -1)): s.bone(f"{side}_Upperarm", rot('X', -52) @ rot('Y', 78 * sg)); s.bone(f"{side}_Forearm", rot('X', -38))
        for side, aa, ph in (("L", a, phase), ("R", -a, phase + math.pi)):
            s.bone(f"{side}_Thigh", rot('X', -26 * aa)); s.bone(f"{side}_Calf", rot('X', 8 + 34 * max(0.0, math.cos(ph))))

    def examine(s, side="R"):
        s.pose = 'examine_' + side; s.clear(); s.arms_down(bend=15); sg = -1 if side == "R" else 1
        s.bone(f"{side}_Upperarm", rot('X', -38) @ rot('Y', 62 * sg)); s.bone(f"{side}_Forearm", rot('X', -78)); s.bone("Spine01", rot('X', 8)); s.bone("Head", rot('X', 18))

    def sit(s):
        s.pose = 'sit'; s.clear(); s.arms_down(bend=35)
        for side in "LR": s.bone(f"{side}_Thigh", rot('X', -88)); s.bone(f"{side}_Calf", rot('X', 88))

    def lie(s):
        s.pose = 'lie'; s.clear(); s.arms_down(bend=8)
        for side, sg in (("L", 1), ("R", -1)): s.bone(f"{side}_Thigh", rot('Y', 3 * sg))

    def place(s, loc, yaw, lying=False):
        s.loc, s.yaw, s.lying = (float(loc[0]), float(loc[1]), float(loc[2])), float(yaw), lying
        M = Matrix.Translation(loc) @ Matrix.Rotation(yaw + math.pi / 2, 4, 'Z') @ (Matrix.Rotation(math.radians(-90), 4, 'X') if lying else Matrix.Identity(4))
        for r in s.roots: r.matrix_world = M
