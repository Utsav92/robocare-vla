"""Procedural two-floor hospital: semantic layout + collision-equivalent MuJoCo geometry.

The layout dataclasses are the single source of truth: the MJCF, the semantic map, the authorised-zone
table and the (future) Unreal import all derive from them.  All hospital geometry lives in geom group 3 so
that simulated LiDAR (which only sees group 3) never hits the robot's own body.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import mujoco as mj

FLOOR_H = 4.0          # z of floor 1 top surface
WALL_T = 0.15
WALL_H = 3.0
GRP = 3                # hospital collision/vision group
X0, X1, Y0, Y1 = -22.0, 24.0, -10.0, 10.0   # world extent (m) used for grids
RESTRICTED = {"pharmacy", "or_supply", "laboratory"}   # need staff authorisation to enter


@dataclass
class Room:
    name: str            # e.g. "supply_room", "room_204"
    kind: str            # reception, pharmacy, supply, lab, storage, housekeeping, nursing, rehab, or_supply, patient
    floor: int
    rect: tuple          # x0,y0,x1,y1
    side: str            # 'N' or 'S' of the corridor
    door_w: float = 1.4
    number: str | None = None

    @property
    def centre(self):
        x0, y0, x1, y1 = self.rect
        return ((x0 + x1) / 2, (y0 + y1) / 2)

    @property
    def door_xy(self):
        x0, y0, x1, y1 = self.rect
        return ((x0 + x1) / 2, y1 if self.side == "S" else y0)

    @property
    def restricted(self):
        return self.kind in RESTRICTED


@dataclass
class Landmark:
    name: str
    kind: str            # shelf, handover, bedside, trolley_park, elevator, cabinet, linen, bag
    floor: int
    xy: tuple
    room: str | None = None


@dataclass
class Layout:
    rooms: list = field(default_factory=list)
    landmarks: list = field(default_factory=list)
    corridor_y: tuple = (-1.5, 1.5)
    corridor_x: tuple = (-20.0, 20.0)
    elevator_xy: tuple = (21.5, 0.0)
    elevator_half: float = 1.4

    def room(self, name):
        return next(r for r in self.rooms if r.name == name)

    def room_at(self, floor, xy):
        for r in self.rooms:
            x0, y0, x1, y1 = r.rect
            if r.floor == floor and x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1:
                return r
        cy0, cy1 = self.corridor_y
        if cy0 <= xy[1] <= cy1:
            return Room("corridor", "corridor", floor, (*self.corridor_x[:1], cy0, self.corridor_x[1], cy1), "N")
        return None

    def landmark(self, name):
        return next(l for l in self.landmarks if l.name == name)


def build_layout() -> Layout:
    L = Layout()
    R = L.rooms
    # ---- floor 0 (ground): south side y in [-8,-1.5], north side y in [1.5, 8]
    for kind, name, x0, x1 in [("reception", "reception", -20, -8), ("pharmacy", "pharmacy", -8, -2),
                               ("supply", "supply_room", -2, 4), ("laboratory", "laboratory", 4, 11),
                               ("storage", "storage_g", 11, 16), ("housekeeping", "housekeeping_g", 16, 20)]:
        R.append(Room(name, kind, 0, (x0, -8, x1, -1.5), "S", door_w=4.0 if kind == "reception" else 1.4))
    for kind, name, x0, x1 in [("nursing", "nursing_station_g", -20, -12), ("rehab", "rehab", -12, -4),
                               ("or_supply", "or_supply", -4, 4), ("housekeeping", "linen_room", 4, 10),
                               ("storage", "inventory_store", 10, 20)]:
        R.append(Room(name, kind, 0, (x0, 1.5, x1, 8), "N"))
    # ---- floor 1: patient rooms 201-208 + nursing + supply closet
    for i, (x0, x1) in enumerate([(-20, -14), (-14, -8), (-8, -2), (-2, 4), (4, 10), (10, 15)]):
        R.append(Room(f"room_{201 + i}", "patient", 1, (x0, -8, x1, -1.5), "S", number=str(201 + i)))
    R.append(Room("med_closet_1", "supply", 1, (15, -8, 20, -1.5), "S"))
    for i, (x0, x1) in enumerate([(-20, -14), (-14, -8), (-8, -2)]):
        R.append(Room(f"room_{207 + i}", "patient", 1, (x0, 1.5, x1, 8), "N", number=str(207 + i)))
    R.append(Room("nursing_station_1", "nursing", 1, (-2, 1.5, 6, 8), "N"))
    R.append(Room("rehab_1", "rehab", 1, (6, 1.5, 14, 8), "N"))
    R.append(Room("linen_room_1", "housekeeping", 1, (14, 1.5, 20, 8), "N"))
    # ---- landmarks
    LM = L.landmarks
    LM.append(Landmark("elevator_0", "elevator", 0, (L.elevator_xy[0] - 1.5, 0.0)))
    LM.append(Landmark("elevator_1", "elevator", 1, (L.elevator_xy[0] - 1.5, 0.0)))
    LM.append(Landmark("supply_shelf", "shelf", 0, (0.3, -6.2), "supply_room"))
    LM.append(Landmark("trolley_park_g", "trolley_park", 0, (-17.5, -0.9), "corridor"))
    LM.append(Landmark("reception_dock", "trolley_dock", 0, (-9.5, -3.0), "reception"))
    LM.append(Landmark("corridor_dock", "trolley_dock", 0, (-2.0, -0.2), "corridor"))
    LM.append(Landmark("trolley_park_1", "trolley_park", 1, (2.0, 6.5), "nursing_station_1"))
    for r in R:
        if r.kind == "patient":
            cx, cy = r.centre
            ys = -1 if r.side == "S" else 1
            LM.append(Landmark(f"handover_{r.number}", "handover", r.floor, (cx - 1.2, r.door_xy[1] + (-1.1 if r.side == "S" else 1.1)), r.name))
            LM.append(Landmark(f"bedside_{r.number}", "bedside", r.floor, (cx + 1.0, cy), r.name))
    return L


def _box(body, name, pos, size, rgba, group=GRP, **kw):
    return body.add_geom(name=name, type=mj.mjtGeom.mjGEOM_BOX, pos=list(pos), size=list(size), rgba=list(rgba), group=group, **kw)


def _wall_segments(a0, a1, gap_c, gap_w):
    """split [a0,a1] around a door gap centred at gap_c; returns list of (start,end)"""
    if gap_w <= 0:
        return [(a0, a1)]
    g0, g1 = gap_c - gap_w / 2, gap_c + gap_w / 2
    return [(a0, g0), (g1, a1)]


def add_hospital(spec: mj.MjSpec, L: Layout, rng: np.random.Generator | None = None, props: bool = True, gap: float = 0.1, extras: bool = False):
    """Adds slabs, walls (with door gaps), furniture, packages, trolleys, elevator to a spec. Returns dict of names."""
    rng = rng or np.random.default_rng(0)
    wb = spec.worldbody
    info = {"packages": [], "trolleys": [], "people": [], "elevator": None}
    wall = [0.86, 0.88, 0.90, 1]
    floor_rgba = [0.78, 0.80, 0.82, 1]
    # floor-1 slab (also ceiling of floor 0); sits at z in [FLOOR_H-0.2, FLOOR_H] with an elevator hole
    ex, ey = L.elevator_xy
    eh = L.elevator_half + gap
    sl = wb.add_body(name="slab1")
    _slab = lambda *a, **k: _box(*a, group=4, **k)
    # four slab pieces leaving the elevator shaft open
    _slab(sl, "slab1_main", ((X0 + (ex - eh)) / 2, 0, FLOOR_H - 0.1), (((ex - eh) - X0) / 2, 10.0, 0.1), floor_rgba)
    _slab(sl, "slab1_n", (ex, (eh + 10) / 2, FLOOR_H - 0.1), (eh, (10 - eh) / 2, 0.1), floor_rgba)
    _slab(sl, "slab1_s", (ex, -(eh + 10) / 2, FLOOR_H - 0.1), (eh, (10 - eh) / 2, 0.1), floor_rgba)
    _slab(sl, "slab1_e", ((ex + eh + X1) / 2, 0, FLOOR_H - 0.1), ((X1 - ex - eh) / 2, 10.0, 0.1), floor_rgba)
    # outer walls (both floors)
    for fl in (0, 1):
        z0 = fl * FLOOR_H
        zc = z0 + WALL_H / 2
        b = wb.add_body(name=f"shell_{fl}")
        _box(b, f"shell{fl}_n", (0, 8.0 + WALL_T / 2, zc), (20.0 + WALL_T, WALL_T / 2, WALL_H / 2), wall)
        _box(b, f"shell{fl}_s", (0, -8.0 - WALL_T / 2, zc), (20.0 + WALL_T, WALL_T / 2, WALL_H / 2), wall)
        _box(b, f"shell{fl}_w", (-20.0 - WALL_T / 2, 0, zc), (WALL_T / 2, 8.0, WALL_H / 2), wall)
        # east end: corridor opens into the elevator lobby; close above/below the corridor opening
        for sgn in (-1, 1):
            _box(b, f"shell{fl}_e{sgn}", (20.0 + WALL_T / 2, sgn * (1.5 + 3.25), zc), (WALL_T / 2, 3.25, WALL_H / 2), wall)
        # elevator lobby/shaft walls (shaft is 20..23 in x, |y|<1.6)
        _box(b, f"lobby{fl}_n", (21.5, 1.6 + WALL_T / 2, zc), (1.5 + WALL_T, WALL_T / 2, WALL_H / 2), wall)
        _box(b, f"lobby{fl}_s", (21.5, -1.6 - WALL_T / 2, zc), (1.5 + WALL_T, WALL_T / 2, WALL_H / 2), wall)
        _box(b, f"lobby{fl}_e", (23.0 + WALL_T / 2, 0, zc), (WALL_T / 2, 1.6 + WALL_T, WALL_H / 2), wall)
        # corridor walls are the rooms' own corridor-side walls (with door gaps)
        # fill the corridor wall where there is no room (none: rooms tile the full length on floor 0; floor 1 north has a gap x in [-2..]) handled below
    covered = {(r.floor, r.side): [] for r in L.rooms}
    for r in L.rooms:
        covered[(r.floor, r.side)].append((r.rect[0], r.rect[2]))
    for r in L.rooms:
        x0, y0, x1, y1 = r.rect
        z0 = r.floor * FLOOR_H
        zc = z0 + WALL_H / 2
        b = wb.add_body(name=f"walls_{r.name}")
        cw_y = y1 if r.side == "S" else y0                    # corridor-side wall y
        gx = (x0 + x1) / 2
        for (a, c) in _wall_segments(x0, x1, gx, r.door_w):
            if c - a > 1e-3:
                _box(b, f"{r.name}_cw_{a:.1f}", ((a + c) / 2, cw_y, zc),
                     ((c - a) / 2, WALL_T / 2, WALL_H / 2), wall)
        # side walls between rooms: drawn at x0 and x1 ends (duplicates are harmless)
        for xs in (x0, x1):
            _box(b, f"{r.name}_sw_{xs:.1f}", (xs, (y0 + y1) / 2, zc), (WALL_T / 2, (y1 - y0) / 2, WALL_H / 2), wall)
        # lintel above the door so the opening is clearly a door
        _box(b, f"{r.name}_lintel", (gx, cw_y, z0 + 2.4 + (WALL_H - 2.4) / 2), (r.door_w / 2, WALL_T / 2, (WALL_H - 2.4) / 2), wall)
    # floor-1 corridor-wall fillers where no room faces the corridor (north side x<-2? covered; gap handled by rooms list)
    for fl in (0, 1):
        for side in ("N", "S"):
            segs = sorted(covered.get((fl, side), []))
            cur = -20.0
            for a, c in segs + [(20.0, 20.0)]:
                if a > cur + 1e-3:
                    ycw = 1.5 if side == "N" else -1.5
                    _box(wb.add_body(name=f"fill_{fl}{side}_{cur:.0f}"), f"fill_{fl}{side}_{cur:.0f}_g", ((cur + a) / 2, ycw, fl * FLOOR_H + WALL_H / 2),
                         ((a - cur) / 2, WALL_T / 2, WALL_H / 2), wall)
                cur = max(cur, c)
    # ---- furniture
    furn = wb.add_body(name="furniture")
    for r in L.rooms:
        x0, y0, x1, y1 = r.rect
        z0 = r.floor * FLOOR_H
        cx, cy = r.centre
        ys = 1.0 if r.side == "N" else -1.0               # direction away from corridor = +ys
        far_y = y1 if r.side == "N" else y0
        if r.kind == "patient":
            bx = x1 - 1.1
            _box(furn, f"bed_{r.name}", (cx + 0.9, cy + ys * 0.8, z0 + 0.35), (1.0, 0.45, 0.3), [0.92, 0.92, 0.95, 1], mass=60)
            _box(furn, f"bedside_{r.name}", (cx + 0.9, cy + ys * 2.4, z0 + 0.3), (0.25, 0.25, 0.3), [0.7, 0.55, 0.4, 1])
            _box(furn, f"chair_{r.name}", (x0 + 0.6, cy + ys * 2.2, z0 + 0.25), (0.25, 0.25, 0.25), [0.3, 0.4, 0.6, 1])
            _box(furn, f"handover_tbl_{r.name}", (cx - 1.2, r.door_xy[1] + (-2.0 if r.side == "S" else 2.0), z0 + 0.4), (0.4, 0.3, 0.4), [0.8, 0.8, 0.5, 1])
        elif r.kind == "supply":
            for k in range(3):
                _box(furn, f"shelf_{r.name}_{k}", (x0 + 0.6 + 1.7 * k, (y0 + 0.4 if r.side == "S" else y1 - 0.4), z0 + 0.5), (0.7, 0.3, 0.5), [0.55, 0.58, 0.62, 1])
        elif r.kind == "reception":
            _box(furn, "reception_desk", (cx, cy, z0 + 0.55), (2.0, 0.5, 0.55), [0.6, 0.45, 0.3, 1])
            for k in range(4):
                _box(furn, f"waitchair_{k}", (x0 + 1.0 + 1.2 * k, y0 + 0.7, z0 + 0.25), (0.3, 0.3, 0.25), [0.3, 0.5, 0.7, 1])
        elif r.kind in ("storage", "pharmacy", "or_supply", "laboratory", "housekeeping", "nursing", "rehab"):
            n = 3 if r.kind != "rehab" else 2
            for k in range(n):
                _box(furn, f"cab_{r.name}_{k}", (x0 + 1.0 + 1.9 * k, (y0 + 0.4 if r.side == "S" else y1 - 0.4), z0 + 0.9), (0.7, 0.3, 0.9), [0.7, 0.72, 0.75, 1])
    if not props:
        el = wb.add_body(name="elevator", pos=[ex, ey, 0.0])      # kinematically driven slide joint (qpos AND qvel are set by the caller each substep) so contacts see the car's velocity
        el.add_joint(name="elev_z", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
        _box(el, "elev_floor", (0, 0, -0.05), (L.elevator_half, L.elevator_half, 0.05), [0.5, 0.5, 0.55, 1], mass=500, friction=[1.0, 0.005, 1e-4]); info["elevator"] = "elevator"
        return info
    # ---- packages on the supply-room shelf (target + distractors), plain boxes with a freejoint
    shelf_xy = L.landmark("supply_shelf").xy
    kinds = ["gloves", "syringes_sealed", "gauze", "masks"]
    cols = {"gloves": [0.2, 0.5, 0.9, 1], "syringes_sealed": [0.9, 0.3, 0.3, 1], "gauze": [0.95, 0.8, 0.15, 1], "masks": [0.3, 0.8, 0.5, 1]}
    for k, kind in enumerate(kinds):
        b = wb.add_body(name=f"pkg_{kind}", pos=[[-1.0, 0.0, 0.7, 2.0][k], -7.6, 1.0 + 0.07 + 0.005])
        b.add_freejoint(name=f"pkg_{kind}_free")
        b.add_geom(name=f"pkg_{kind}_geom", type=mj.mjtGeom.mjGEOM_BOX, size=[0.12, 0.08, 0.07], rgba=cols[kind], mass=0.5, group=GRP, friction=[0.8, 0.01, 1e-4])
        b.add_site(name=f"pkg_{kind}_site", size=[0.01])
        info["packages"].append(f"pkg_{kind}")
    # ---- wheeled trolley (4 spinning caster wheels on hinges, freejoint chassis) at the ground-floor park
    for fl, lm in ((0, "trolley_park_g"), (1, "trolley_park_1")):
        px, py = L.landmark(lm).xy
        tb = wb.add_body(name=f"trolley_{fl}", pos=[px + (0.0 if fl == 0 else 1.5), py + (0.0 if fl == 0 else -1.0), fl * FLOOR_H + 0.55])
        tb.add_freejoint(name=f"trolley_{fl}_free")
        tb.add_geom(name=f"trolley_{fl}_top", type=mj.mjtGeom.mjGEOM_BOX, size=[0.45, 0.30, 0.02], pos=[0, 0, 0.12], rgba=[0.75, 0.78, 0.8, 1], mass=6, group=GRP)
        tb.add_geom(name=f"trolley_{fl}_shelf", type=mj.mjtGeom.mjGEOM_BOX, size=[0.45, 0.30, 0.02], pos=[0, 0, -0.25], rgba=[0.75, 0.78, 0.8, 1], mass=3, group=GRP)
        tb.add_geom(name=f"trolley_{fl}_handle", type=mj.mjtGeom.mjGEOM_CAPSULE, fromto=[-0.45, -0.28, 0.12, -0.45, 0.28, 0.12], size=[0.015], pos=[0, 0, 0], rgba=[0.3, 0.3, 0.3, 1], mass=0.5, group=GRP)
        for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
            wh = tb.add_body(name=f"trolley_{fl}_w{i}", pos=[0.38 * sx, 0.25 * sy, -0.47])
            wh.add_joint(name=f"trolley_{fl}_w{i}_spin", type=mj.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], damping=0.05)
            wh.add_geom(type=mj.mjtGeom.mjGEOM_CYLINDER, size=[0.07, 0.02], euler=[1.5708, 0, 0], rgba=[0.1, 0.1, 0.1, 1], mass=0.2, friction=[0.9, 0.005, 1e-4], group=GRP)
        info["trolleys"].append(f"trolley_{fl}")
    # ---- elevator: mocap platform + inner walls travelling with it
    el = wb.add_body(name="elevator", pos=[ex, ey, 0.0], mocap=True)
    _box(el, "elev_floor", (0, 0, -0.05), (L.elevator_half, L.elevator_half, 0.05), [0.5, 0.5, 0.55, 1])
    info["elevator"] = "elevator"
    if extras:
        from .extras_scene import add_extras
        add_extras(spec, L, info, rng)
    return info


def add_people(spec: mj.MjSpec, n: int, rng):
    """Simulated staff / visitors: mocap capsule avatars (driven by Sim along waypoint loops)."""
    wb = spec.worldbody
    names = []
    for i in range(n):
        b = wb.add_body(name=f"person_{i}", pos=[100 + 3 * i, 100, 0.9], mocap=True)
        col = [[0.2, 0.6, 0.9, 1], [0.9, 0.6, 0.2, 1], [0.3, 0.8, 0.4, 1], [0.8, 0.3, 0.6, 1]][i % 4]
        b.add_geom(name=f"person_{i}_body", type=mj.mjtGeom.mjGEOM_CAPSULE, size=[0.22, 0.6], rgba=col, group=GRP, contype=1, conaffinity=1)
        b.add_geom(name=f"person_{i}_head", type=mj.mjtGeom.mjGEOM_SPHERE, size=[0.11], pos=[0, 0, 0.78], rgba=[0.9, 0.75, 0.6, 1], group=GRP, contype=0, conaffinity=0)
        names.append(f"person_{i}")
    return names
