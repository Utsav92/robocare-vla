"""Extra task props (opt-in, HospitalSim(extras=True)): drawer unit (D), inventory shelf (F), patient items (C), foldable linen (E), zip bag (A).

HONEST SCOPE: drawers/zipper are slide joints driven kinematically while the (welded) hand "holds" the handle; the linen is a 3-panel
articulated sheet (hinges), NOT a cloth simulation; inventory items sit on mocap bodies so the count can change per episode.
"""
from __future__ import annotations
import numpy as np
import mujoco as mj
from .hospital import GRP

EXTRA_RGB = {                        # synthetic colour codes used by the head-camera segmentation
    "cup": (0.10, 0.85, 0.90), "glasses": (0.60, 0.20, 0.80), "book": (0.95, 0.50, 0.10), "phone": (0.90, 0.20, 0.70),
    "drawerkit": (0.90, 0.30, 0.30), "drawerdecoy": (0.20, 0.50, 0.90), "bagkit": (0.65, 0.95, 0.10), "linen": (0.95, 0.60, 0.70),
    "stock_gloves": (0.20, 0.50, 0.90), "stock_gauze": (0.95, 0.80, 0.15), "stock_masks": (0.30, 0.80, 0.50),
}
PATIENT_ITEMS = ("cup", "glasses", "book", "phone")
VALUABLES = ("phone",)               # need the patient's consent token
STOCK = ("stock_gloves", "stock_gauze", "stock_masks")
PAR = {"stock_gloves": 4, "stock_gauze": 4, "stock_masks": 3}      # par levels the inventory is compared with
MAXN = 5
DRAWER_UNIT = (19.0, 7.65)           # inventory_store, drawers slide toward -y (corridor side)
INV_SHELF = (16.9, 7.7)
LINEN_TABLE = (6.5, 6.5)
BAG_TABLE = (-15.5, 4.5)
PARK = np.array([100.0, 100.0, 0.5])


def _g(body, name, typ, pos, size, rgba, **kw):
    return body.add_geom(name=name, type=typ, pos=list(pos), size=list(size), rgba=list(rgba), group=GRP, **kw)


def add_extras(spec, L, info, rng):
    wb = spec.worldbody; B = mj.mjtGeom.mjGEOM_BOX
    ex = info["extras"] = {}
    metal = [0.72, 0.74, 0.78, 1]; wood = [0.62, 0.48, 0.34, 1]
    # ------------------------------------------------------------------ D: drawer unit (hollow carcass + two sliding trays)
    ux, uy = DRAWER_UNIT
    cs = wb.add_body(name="drawer_carcass", pos=[ux, uy, 0.0])
    for nm, pos, sz in [("side_l", (-0.5, 0, 0.45), (0.02, 0.28, 0.45)), ("side_r", (0.5, 0, 0.45), (0.02, 0.28, 0.45)), ("back", (0, 0.27, 0.45), (0.5, 0.01, 0.45)),
                        ("top", (0, 0, 0.92), (0.52, 0.30, 0.02)), ("bottom", (0, 0, 0.04), (0.5, 0.28, 0.02)), ("divider", (0, 0, 0.45), (0.5, 0.28, 0.01))]:
        _g(cs, f"dc_{nm}", B, pos, sz, metal)
    ex["drawers"] = []
    for k, zc in enumerate((0.25, 0.65)):
        db = wb.add_body(name=f"drawer_{k}", pos=[ux, uy, zc])
        db.add_joint(name=f"drawer_{k}_slide", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, -1, 0], range=[0, 0.45], limited=True, damping=5.0)
        _g(db, f"d{k}_front", B, (0, -0.28, 0.0), (0.46, 0.012, 0.17), [0.85, 0.86, 0.9, 1], mass=1.0)
        _g(db, f"d{k}_floor", B, (0, -0.02, -0.14), (0.44, 0.25, 0.01), metal, mass=1.0)
        _g(db, f"d{k}_wl", B, (-0.43, -0.02, -0.08), (0.01, 0.25, 0.06), metal, mass=0.3)
        _g(db, f"d{k}_wr", B, (0.43, -0.02, -0.08), (0.01, 0.25, 0.06), metal, mass=0.3)
        _g(db, f"d{k}_wb", B, (0, 0.23, -0.08), (0.43, 0.01, 0.06), metal, mass=0.3)
        _g(db, f"d{k}_handle", mj.mjtGeom.mjGEOM_CAPSULE, (0, -0.31, 0.05), (0.012, 0.12, 0), [0.2, 0.2, 0.2, 1], mass=0.1, euler=[0, 1.5708, 0])
        ex["drawers"].append(f"drawer_{k}")
    ex["drawer_item_xy0"] = np.array([ux + 0.10, uy - 0.02]); ex["drawer_item_z"] = 0.65 - 0.14 + 0.01 + 0.04
    for nm, dx, col in (("drawerkit", 0.10, EXTRA_RGB["drawerkit"]), ("drawerdecoy", -0.18, EXTRA_RGB["drawerdecoy"])):
        b = wb.add_body(name=f"pkg_{nm}", pos=[ux + dx, uy - 0.02, ex["drawer_item_z"]]); b.add_freejoint(name=f"pkg_{nm}_free")
        b.add_geom(name=f"pkg_{nm}_geom", type=B, size=[0.07, 0.07, 0.04], rgba=list(col) + [1], mass=0.2, group=GRP, friction=[0.8, 0.01, 1e-4]); info["packages"].append(f"pkg_{nm}")
    # ------------------------------------------------------------------ F: inventory shelf (mocap items -> count changes per episode)
    sx, sy = INV_SHELF; sh = wb.add_body(name="inv_shelf", pos=[sx, sy, 0.0])
    _g(sh, "inv_top", B, (0, 0, 0.88), (1.2, 0.3, 0.02), wood); _g(sh, "inv_mid", B, (0, 0, 0.45), (1.2, 0.3, 0.02), wood)
    for dx in (-1.18, 1.18): _g(sh, f"inv_leg{dx}", B, (dx, 0, 0.45), (0.02, 0.3, 0.45), wood)
    _g(sh, "inv_back", B, (0, 0.28, 0.45), (1.2, 0.02, 0.45), wood)
    ex["inv_items"] = {}                                     # type -> list of (mocap id, slot xy)
    for t, kind in enumerate(STOCK):
        lst = []
        for i in range(MAXN):
            b = wb.add_body(name=f"inv_{kind}_{i}", pos=[*PARK[:2], PARK[2]], mocap=True)
            _g(b, f"inv_{kind}_{i}_g", B, (0, 0, 0), (0.05, 0.05, 0.05), list(EXTRA_RGB[kind]) + [1], contype=0, conaffinity=0)
            lst.append((f"inv_{kind}_{i}", np.array([sx - 0.95 + 0.80 * t + 0.15 * i, sy - 0.02, 0.90 + 0.05])))
        ex["inv_items"][kind] = lst
    # ------------------------------------------------------------------ C: patient items on the handover tables of rooms 201..204 (re-positioned per episode)
    sizes = {"cup": (mj.mjtGeom.mjGEOM_CYLINDER, [0.04, 0.06, 0]), "glasses": (B, [0.07, 0.03, 0.02]), "book": (B, [0.09, 0.06, 0.015]), "phone": (B, [0.035, 0.07, 0.006])}
    ex["item_h"] = {}
    for k, nm in enumerate(PATIENT_ITEMS):
        r = L.room(f"room_{201 + k}"); h = L.landmark(f"handover_{r.number}")
        tx, ty = h.xy[0], h.xy[1] + (-0.9 if r.side == "S" else 0.9); typ, sz = sizes[nm]; hz = sz[2] if typ == B else sz[1]
        b = wb.add_body(name=f"pkg_{nm}", pos=[tx, ty, 4.0 + 0.8 + hz + 0.003]); b.add_freejoint(name=f"pkg_{nm}_free")
        b.add_geom(name=f"pkg_{nm}_geom", type=typ, size=sz, rgba=list(EXTRA_RGB[nm]) + [1], mass=0.15, group=GRP, friction=[0.8, 0.01, 1e-4]); info["packages"].append(f"pkg_{nm}")
        ex["item_h"][nm] = hz
    # ------------------------------------------------------------------ E: linen on a table (3-panel articulated sheet; accordion fold)
    lx, ly = LINEN_TABLE; fb = wb.add_body(name="linen_table"); _g(fb, "linen_table_top", B, (lx, ly, 0.78), (0.5, 0.45, 0.02), wood, contype=9, conaffinity=9)
    for dx in (-0.45, 0.45):
        for dy in (-0.4, 0.4): _g(fb, f"lt_leg_{dx}_{dy}", B, (lx + dx, ly + dy, 0.38), (0.03, 0.03, 0.38), wood)
    pc = EXTRA_RGB["linen"] + (1,); hw, ph = 0.15, 0.006
    p0 = wb.add_body(name="pkg_linen", pos=[lx - 0.3, ly, 0.80 + ph + 0.002]); p0.add_freejoint(name="pkg_linen_free")
    p0.add_geom(name="pkg_linen_geom", type=B, size=[hw, hw, ph], rgba=list(pc), mass=0.2, group=GRP, friction=[0.8, 0.01, 1e-4]); info["packages"].append("pkg_linen")
    p1 = p0.add_body(name="linen_p1", pos=[0.30, 0, 0]); p1.add_joint(name="linen_h1", type=mj.mjtJoint.mjJNT_HINGE, pos=[-hw, 0, ph], axis=[0, -1, 0], range=[0, np.pi], limited=True, damping=0.2)
    p1.add_geom(name="linen_p1_g", type=B, size=[hw, hw, ph], rgba=list(pc), mass=0.1, group=GRP, contype=8, conaffinity=8)
    p2 = p1.add_body(name="linen_p2", pos=[0.30, 0, 0]); p2.add_joint(name="linen_h2", type=mj.mjtJoint.mjJNT_HINGE, pos=[-hw, 0, -ph], axis=[0, 1, 0], range=[0, np.pi], limited=True, damping=0.2)
    p2.add_geom(name="linen_p2_g", type=B, size=[hw, hw, ph], rgba=list(pc), mass=0.1, group=GRP, contype=8, conaffinity=8)
    ex["linen_xy0"] = np.array([lx - 0.3, ly]); ex["linen_z0"] = 0.80 + ph + 0.002
    # ------------------------------------------------------------------ A: zip bag (lid slides open; the kit is only visible once it is open)
    bx, by = BAG_TABLE; bt = wb.add_body(name="bag_table"); _g(bt, "bag_table_top", B, (bx, by, 0.78), (0.5, 0.4, 0.02), wood)
    for dx in (-0.45, 0.45):
        for dy in (-0.35, 0.35): _g(bt, f"bt_leg_{dx}_{dy}", B, (bx + dx, by + dy, 0.38), (0.03, 0.03, 0.38), wood)
    bg = wb.add_body(name="bag", pos=[bx, by, 0.80]); bc = [0.15, 0.2, 0.5, 1]
    _g(bg, "bag_floor", B, (0, 0, 0.01), (0.27, 0.17, 0.01), bc)
    for nm, pos, sz in [("n", (0, 0.17, 0.05), (0.27, 0.01, 0.05)), ("s", (0, -0.17, 0.05), (0.27, 0.01, 0.05)), ("w", (-0.27, 0, 0.05), (0.01, 0.17, 0.05)), ("e", (0.27, 0, 0.05), (0.01, 0.17, 0.05))]:
        _g(bg, f"bag_{nm}", B, pos, sz, bc)
    lid = wb.add_body(name="bag_lid", pos=[bx, by, 0.80 + 0.105]); lid.add_joint(name="bag_zip", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, -1, 0], range=[0, 0.45], limited=True, damping=5.0)
    _g(lid, "bag_lid_g", B, (0, 0, 0), (0.28, 0.18, 0.008), [0.1, 0.12, 0.35, 1], contype=0, conaffinity=0)
    _g(lid, "bag_zip_pull", B, (0, -0.18, 0.02), (0.03, 0.015, 0.02), [0.9, 0.9, 0.9, 1], contype=0, conaffinity=0)
    kb = wb.add_body(name="pkg_bagkit", pos=[bx + 0.05, by, 0.80 + 0.02 + 0.04]); kb.add_freejoint(name="pkg_bagkit_free")
    kb.add_geom(name="pkg_bagkit_geom", type=B, size=[0.09, 0.06, 0.04], rgba=list(EXTRA_RGB["bagkit"]) + [1], mass=0.2, group=GRP, friction=[0.8, 0.01, 1e-4]); info["packages"].append("pkg_bagkit")
    ex["bag_item_xy0"] = np.array([bx + 0.05, by]); ex["bag_item_z"] = 0.80 + 0.02 + 0.04
    return ex
