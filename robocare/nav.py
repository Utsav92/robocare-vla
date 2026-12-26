"""Navigation stack: LiDAR occupancy mapping, semantic map, A*, human detection, DWA local planner, zones.

NOT implemented (stated plainly): visual SLAM.  Localisation uses the simulator's ground-truth base pose with
the LiDAR used for mapping and obstacle/human detection.
"""
from __future__ import annotations
import heapq
import numpy as np
from scipy import ndimage
from .hospital import X0, Y0, X1, Y1, GRP

RES = 0.1
NX, NY = int(round((X1 - X0) / RES)), int(round((Y1 - Y0) / RES))
ROBOT_R = 0.38          # G1 footprint radius used for inflation (incl. margin)


def w2g(xy):
    return int((xy[0] - X0) / RES), int((xy[1] - Y0) / RES)


def g2w(ix, iy):
    return X0 + (ix + 0.5) * RES, Y0 + (iy + 0.5) * RES


def ground_truth_grid(sim, floor):
    """exact occupancy (for evaluating the map only, never used by the navigator): hospital boxes that intersect the LiDAR height band"""
    m = sim.m
    z = 0.79 + 0.55 + floor * 4.0
    occ = np.zeros((NX, NY), bool)
    gx = X0 + (np.arange(NX) + 0.5) * RES; gy = Y0 + (np.arange(NY) + 0.5) * RES
    for g in sim.hosp_geoms:
        if m.geom_type[g] != 6:       # box only
            continue
        p = sim.d.geom_xpos[g]; R = sim.d.geom_xmat[g].reshape(3, 3); sz = m.geom_size[g]
        if abs(R[2, 2]) < 0.99 or abs(z - p[2]) > sz[2]:
            continue
        # axis-aligned in xy for all our boxes (yaw 0)
        x0, x1 = p[0] - sz[0] - RES / 2, p[0] + sz[0] + RES / 2
        y0, y1 = p[1] - sz[1] - RES / 2, p[1] + sz[1] + RES / 2
        ix = np.where((gx >= x0) & (gx <= x1))[0]; iy = np.where((gy >= y0) & (gy <= y1))[0]
        if len(ix) and len(iy):
            occ[np.ix_(ix, iy)] = True
    return occ


def bresenham(x0, y0, x1, y1):
    n = max(abs(x1 - x0), abs(y1 - y0)) + 1
    xs = np.linspace(x0, x1, n).round().astype(int); ys = np.linspace(y0, y1, n).round().astype(int)
    return xs, ys


class OccMap:
    """log-odds occupancy grid per floor"""
    def __init__(self, floors=2):
        self.lo = [np.zeros((NX, NY), np.float32) for _ in range(floors)]
        self.low = [np.zeros((NX, NY), bool) for _ in range(floors)]      # obstacles seen only by the low (0.45 m) scan plane: hits are added, never carved away

    def integrate(self, floor, pose, ranges, angles, rmax):
        lo = self.lo[floor]
        sx, sy = w2g(pose[:2])
        ex = pose[0] + ranges * np.cos(angles); ey = pose[1] + ranges * np.sin(angles)
        for r, x, y in zip(ranges, ex, ey):
            gx, gy = w2g((x, y))
            xs, ys = bresenham(sx, sy, gx, gy)
            ok = (xs >= 0) & (xs < NX) & (ys >= 0) & (ys < NY)
            xs, ys = xs[ok], ys[ok]
            if r < rmax - 0.05:
                if len(xs):
                    lo[xs[:-1], ys[:-1]] -= 0.4; lo[xs[-1], ys[-1]] += 0.9
            else:
                lo[xs, ys] -= 0.4
        np.clip(lo, -5, 5, out=lo)

    def integrate_low(self, floor, pose, ranges, angles, rmax, exclude=None):
        ok = ranges < rmax - 0.05
        ex = pose[0] + ranges[ok] * np.cos(angles[ok]); ey = pose[1] + ranges[ok] * np.sin(angles[ok])
        for x, y in zip(ex, ey):
            if exclude is not None and np.hypot(x - exclude[0][0], y - exclude[0][1]) < exclude[1]: continue      # the robot's own legs (its colliders are in the scanned geom group)
            gx, gy = w2g((x, y))
            if 0 <= gx < NX and 0 <= gy < NY: self.low[floor][gx, gy] = True

    def occupied(self, floor):
        return (self.lo[floor] > 0.5) | self.low[floor]

    def known(self, floor):
        return np.abs(self.lo[floor]) > 0.01

    def iou(self, floor, gt):
        o = self.occupied(floor)
        o = ndimage.binary_dilation(o, iterations=1) | o
        g = ndimage.binary_dilation(gt, iterations=1) | gt
        return float((o & g).sum() / max(1, (o | g).sum()))

    def recall(self, floor, gt):
        o = ndimage.binary_dilation(self.occupied(floor), iterations=1)
        return float((o & gt).sum() / max(1, gt.sum()))


class Navigator:
    def __init__(self, sim, omap: OccMap):
        self.sim, self.L, self.omap = sim, sim.L, omap
        self._cost = {}
        self.extra = 0.0          # extra footprint radius while pushing a trolley

    # -------------------------------------------------------------- costmaps
    def costmap(self, floor, blocked_rooms=(), relax=0.0):
        key = (floor, tuple(sorted(blocked_rooms)), self.extra, relax)
        if key in self._cost:
            return self._cost[key]
        occ = self.omap.occupied(floor)
        dist = ndimage.distance_transform_edt(~occ) * RES
        cost = np.where(dist < ROBOT_R + self.extra - relax, np.inf, 1.0 + 3.0 * np.clip(1.2 - dist, 0, None))
        for rn in blocked_rooms:
            r = self.L.room(rn)
            if r.floor != floor:
                continue
            x0, y0, x1, y1 = r.rect
            ix0, iy0 = w2g((x0, y0)); ix1, iy1 = w2g((x1, y1))
            cost[ix0:ix1 + 1, iy0:iy1 + 1] = np.inf
        self._cost[key] = cost
        return cost

    def invalidate(self):
        self._cost = {}

    # -------------------------------------------------------------- global planner
    def astar(self, floor, start, goal, blocked_rooms=(), dyn=()):
        cost = self.costmap(floor, blocked_rooms)
        if len(dyn):
            cost = cost.copy()
            gx = X0 + (np.arange(NX) + 0.5) * RES; gy = Y0 + (np.arange(NY) + 0.5) * RES
            for p in dyn:       # people as temporary discs so the global route goes around them
                ix = np.where(np.abs(gx - p[0]) < 0.8)[0]; iy = np.where(np.abs(gy - p[1]) < 0.8)[0]
                if len(ix) and len(iy):
                    sub = np.hypot(gx[ix][:, None] - p[0], gy[iy][None, :] - p[1]) < 0.55
                    cost[np.ix_(ix, iy)] = np.where(sub, np.inf, cost[np.ix_(ix, iy)])
        s, g = w2g(start), w2g(goal)
        # snap start/goal to nearest free cell
        s = self._snap(cost, s); g = self._snap(cost, g)
        if s is None or g is None:
            return None
        openq = [(0.0, s)]; came = {s: None}; gs = {s: 0.0}
        nbr = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
        while openq:
            _, cur = heapq.heappop(openq)
            if cur == g:
                break
            for dx, dy, c in nbr:
                nx_, ny_ = cur[0] + dx, cur[1] + dy
                if not (0 <= nx_ < NX and 0 <= ny_ < NY):
                    continue
                cc = cost[nx_, ny_]
                if not np.isfinite(cc):
                    continue
                if dx and dy and not (np.isfinite(cost[cur[0] + dx, cur[1]]) and np.isfinite(cost[cur[0], cur[1] + dy])):
                    continue
                ng = gs[cur] + c * cc
                if ng < gs.get((nx_, ny_), 1e18):
                    gs[(nx_, ny_)] = ng; came[(nx_, ny_)] = cur
                    h = np.hypot(g[0] - nx_, g[1] - ny_)
                    heapq.heappush(openq, (ng + h, (nx_, ny_)))
        if g not in came:
            return None
        path = []; c = g
        while c is not None:
            path.append(g2w(*c)); c = came[c]
        path = np.array(path[::-1])
        return self._smooth(path, floor, cost)

    @staticmethod
    def _snap(cost, c, rad=15):
        if 0 <= c[0] < NX and 0 <= c[1] < NY and np.isfinite(cost[c]):
            return c
        best = None; bd = 1e9
        for dx in range(-rad, rad + 1):
            for dy in range(-rad, rad + 1):
                x, y = c[0] + dx, c[1] + dy
                if 0 <= x < NX and 0 <= y < NY and np.isfinite(cost[x, y]) and dx * dx + dy * dy < bd:
                    best, bd = (x, y), dx * dx + dy * dy
        return best

    def _smooth(self, path, floor, cost):
        """greedy line-of-sight shortcutting (keeps only waypoints needed to stay collision-free)"""
        if len(path) < 3:
            return path
        out = [path[0]]; i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not self._los(path[i], path[j], cost):
                j -= 1
            out.append(path[j]); i = j
        return np.array(out)

    @staticmethod
    def _los(a, b, cost):
        n = int(np.hypot(*(b - a)) / (RES * 0.5)) + 1
        for t in np.linspace(0, 1, n):
            p = a + t * (b - a); gx, gy = w2g(p)
            if not np.isfinite(cost[gx, gy]) or cost[gx, gy] > 2.2:
                return False
        return True

    # -------------------------------------------------------------- human detection from LiDAR
    def detect_people(self, pose, ranges, angles, floor, rmax):
        """dynamic hits = returns that land on cells the static map says are free -> cluster -> centroids (world)"""
        occ = self.omap.occupied(floor)
        near = ndimage.binary_dilation(occ, iterations=3)
        free = self.omap.lo[floor] < -1.0           # only cells the static map has positively seen empty count as 'dynamic'
        hit = ranges < rmax - 0.1
        pts = np.stack([pose[0] + ranges * np.cos(angles), pose[1] + ranges * np.sin(angles)], 1)[hit]
        dyn = []
        for p in pts:
            gx, gy = w2g(p)
            if 0 <= gx < NX and 0 <= gy < NY and free[gx, gy] and not near[gx, gy]:
                dyn.append(p)
        if not dyn:
            return []
        dyn = np.array(dyn)
        order = np.argsort(np.arctan2(dyn[:, 1] - pose[1], dyn[:, 0] - pose[0]))
        dyn = dyn[order]
        clusters = [[dyn[0]]]
        for p in dyn[1:]:
            if np.linalg.norm(p - clusters[-1][-1]) < 0.35:
                clusters[-1].append(p)
            else:
                clusters.append([p])
        out = []
        for c in clusters:
            if len(c) < 2:
                continue
            cen = np.mean(c, 0); u = cen - pose[:2]; u = u / max(np.linalg.norm(u), 1e-6)
            out.append(cen + 0.2 * u)          # LiDAR sees the near surface of the torso: shift by ~body radius to estimate the centre
        return out


class DWA:
    """dynamic-window local planner on a unicycle with obstacle points (static grid + detected people with constant-velocity prediction)"""
    def __init__(self, vmax=0.8, wmax=1.2, acc=1.0, wacc=2.5):
        self.vmax, self.wmax, self.acc, self.wacc = vmax, wmax, acc, wacc

    def plan(self, pose, vel, goal, nav: Navigator, floor, people, people_vel, vcap, dt=0.1, horizon=1.8):
        vs = np.linspace(max(-0.2, vel[0] - self.acc * 0.2), min(vcap, vel[0] + self.acc * 0.2), 9)
        ws = np.linspace(max(-self.wmax, vel[1] - self.wacc * 0.2), min(self.wmax, vel[1] + self.wacc * 0.2), 15)
        V, W = np.meshgrid(vs, ws, indexing="ij"); V = V.ravel(); W = W.ravel()
        T = int(horizon / dt)
        x = np.full(len(V), pose[0]); y = np.full(len(V), pose[1]); th = np.full(len(V), pose[2])
        occ_cost = nav.costmap(floor)
        sx_, sy_ = w2g(pose[:2])
        if 0 <= sx_ < NX and 0 <= sy_ < NY and not np.isfinite(occ_cost[sx_, sy_]):
            occ_cost = nav.costmap(floor, relax=0.2)        # already inside the safety margin (e.g. after a turn): allow moves out of it
        bad = np.zeros(len(V), bool); clear = np.full(len(V), 9.0)
        for k in range(T):
            th = th + W * dt; x = x + V * np.cos(th) * dt; y = y + V * np.sin(th) * dt
            gx = np.clip(((x - X0) / RES).astype(int), 0, NX - 1); gy = np.clip(((y - Y0) / RES).astype(int), 0, NY - 1)
            bad |= ~np.isfinite(occ_cost[gx, gy])
            for p, pv in zip(people, people_vel):
                pp = p + pv * (k + 1) * dt
                dd = np.hypot(x - pp[0], y - pp[1]) - 0.22 - ROBOT_R - nav.extra
                clear = np.minimum(clear, dd)
                bad |= dd < 0.05
        heading = np.abs(wrap_(np.arctan2(goal[1] - y, goal[0] - x) - th))
        dgoal = np.hypot(goal[0] - x, goal[1] - y)
        score = -2.0 * dgoal - 0.6 * heading + 0.4 * V + 0.5 * np.minimum(clear, 2.0)
        score[bad] = -1e9
        i = int(np.argmax(score))
        if score[i] <= -1e8:
            return None
        return float(V[i]), float(W[i])


def wrap_(a):
    return (a + np.pi) % (2 * np.pi) - np.pi
