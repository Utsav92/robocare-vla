"""MuJoCo world built from the (private, derived) NVIDIA Isaac hospital collision map: static box colliders + landmarks.
The derived files live in ~/nvidia_assets_private/derived (NOT in this repo: NVIDIA Isaac Asset License)."""
import json, os, numpy as np, mujoco
DER = os.path.expanduser("~/nvidia_assets_private/derived")


def load_map():
    d = json.load(open(f"{DER}/nv_collision.json")); occ = np.load(f"{DER}/occ_005.npy"); return d, occ


def add_world(spec, d=None, height=1.6):
    """Adds merged obstacle boxes to a MjSpec (worldbody)."""
    d = d or load_map()[0]; res = d["res"]; x0, y0 = d["origin"]; wb = spec.worldbody
    for k, (i, j, i2, j2) in enumerate(d["boxes"]):
        cx = x0 + (i + i2 + 1) * res / 2; cy = y0 + (j + j2 + 1) * res / 2; hx = (i2 - i + 1) * res / 2; hy = (j2 - j + 1) * res / 2
        g = wb.add_geom(); g.type = mujoco.mjtGeom.mjGEOM_BOX; g.size = [hx, hy, height / 2]; g.pos = [cx, cy, height / 2]; g.rgba = [0.7, 0.72, 0.75, 1]; g.group = 3
    return spec
