"""Navigation on the (private, derived) NVIDIA hospital occupancy map: A* on an inflated costmap + pure-pursuit that outputs the (vx, wz) command
for the LEARNED walker.  Also samples 'stations' (robot pose + room for a table in front of it) so delivery tasks can be generated."""
from __future__ import annotations
import heapq, numpy as np
from scipy import ndimage
from robocare.learn.nvworld import load_map


class NVMap:
    def __init__(self, robot_radius=0.38, step=2):
        self.d, self.occ = load_map(); self.res = self.d["res"]; self.x0, self.y0 = self.d["origin"]
        occ = self.occ > 0
        self.free_fine = ~ndimage.binary_dilation(occ, iterations=int(0.12 / self.res))          # table/footprint clearance
        rr = int(robot_radius / self.res); yy, xx = np.ogrid[-rr:rr + 1, -rr:rr + 1]
        self.inf = ndimage.binary_dilation(occ, structure=(xx * xx + yy * yy <= rr * rr))
        self.dist = ndimage.distance_transform_edt(~self.inf) * self.res                           # metres to the inflated obstacles (for centre-line bias)
        self.step = step

    def to_cell(self, x, y): return int(round((x - self.x0) / self.res)), int(round((y - self.y0) / self.res))
    def to_xy(self, i, j): return self.x0 + i * self.res, self.y0 + j * self.res
    def free(self, x, y):
        i, j = self.to_cell(x, y); return 0 <= i < self.inf.shape[0] and 0 <= j < self.inf.shape[1] and not self.inf[i, j]

    def plan(self, a, b):
        """A* (8-connected, step cells) from world xy a to b; returns list of world xy or None."""
        s = self.step; sa = self.to_cell(*a); sb = self.to_cell(*b); W, H = self.inf.shape
        sa = (sa[0] // s * s, sa[1] // s * s); sb = (sb[0] // s * s, sb[1] // s * s)
        if self.inf[sa] or self.inf[sb]: return None
        nb = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        g = {sa: 0.0}; came = {}; pq = [(0.0, sa)]; closed = set()
        while pq:
            _, u = heapq.heappop(pq)
            if u in closed: continue
            closed.add(u)
            if u == sb: break
            for dx, dy in nb:
                v = (u[0] + dx * s, u[1] + dy * s)
                if not (0 <= v[0] < W and 0 <= v[1] < H) or self.inf[v]: continue
                if dx and dy and (self.inf[u[0] + dx * s, u[1]] or self.inf[u[0], u[1] + dy * s]): continue
                c = g[u] + np.hypot(dx, dy) * s + 3.0 * max(0.0, 0.8 - self.dist[v]) / self.res * 0.2        # prefer the middle of corridors
                if c < g.get(v, 1e18): g[v] = c; came[v] = u; heapq.heappush(pq, (c + np.hypot(v[0] - sb[0], v[1] - sb[1]), v))
        if sb not in came and sa != sb: return None
        p = [sb]
        while p[-1] != sa: p.append(came[p[-1]])
        p = [self.to_xy(*c) for c in p[::-1]]
        # string-pull: drop waypoints while the straight segment stays free
        out = [p[0]]; k = 0
        while k < len(p) - 1:
            j = len(p) - 1
            while j > k + 1 and not self._los(p[k], p[j]): j -= 1
            out.append(p[j]); k = j
        return out

    def _los(self, a, b):
        n = int(np.hypot(b[0] - a[0], b[1] - a[1]) / (self.res * 2)) + 1
        return all(self.free(a[0] + (b[0] - a[0]) * t / n, a[1] + (b[1] - a[1]) * t / n) for t in range(n + 1))

    def station_ok(self, x, y, yaw, depth=1.3, half_w=0.75):
        """Robot at (x,y) facing yaw with a table of depth `depth` in front: all of that footprint must be free in the fine map."""
        c, s = np.cos(yaw), np.sin(yaw)
        for u in np.arange(-1.3, 0.0, 0.1):                                          # clear straight lane BEHIND the station (robot radius): the final approach is a forward walk
            i, j = self.to_cell(x + c * u, y + s * u)
            if not (0 <= i < self.occ.shape[0] and 0 <= j < self.occ.shape[1]) or self.inf[i, j]: return False
        for u in np.arange(-0.3, depth, 0.1):
            for v in np.arange(-half_w, half_w + 1e-6, 0.1):
                px, py = x + c * u - s * v, y + s * u + c * v; i, j = self.to_cell(px, py)
                if not (0 <= i < self.occ.shape[0] and 0 <= j < self.occ.shape[1]) or not self.free_fine[i, j]: return False
        return True

    def sample_stations(self, n, rng, min_dist=8.0, max_dist=24.0):
        """n (start, goal) station pairs, each (x, y, yaw), connected by a free path; yaw chosen so the table fits."""
        W, H = self.occ.shape; comp, _ = ndimage.label(~self.inf); out = []; tries = 0
        def one():
            while True:
                i, j = int(rng.integers(0, W)), int(rng.integers(0, H))
                if self.inf[i, j] or comp[i, j] == 0: continue
                x, y = self.to_xy(i, j)
                for yaw in rng.permutation(np.arange(0, 2 * np.pi, np.pi / 2)):
                    if self.station_ok(x, y, yaw): return (x, y, float(yaw)), comp[i, j]
        while len(out) < n and tries < 400:
            tries += 1; a, ca = one(); b, cb = one()
            if ca != cb or not (min_dist <= np.hypot(a[0] - b[0], a[1] - b[1]) <= max_dist): continue
            out.append((a, b))
        return out


def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi


class PurePursuit:
    """Follows a polyline with the walker: outputs (vx, vy=0, wz).  Slows for large heading errors; stops at the last point."""
    def __init__(self, path, look=0.7, vmax=0.5, wmax=0.6): self.path = np.array(path); self.k = 0; self.look = look; self.vmax = vmax; self.wmax = wmax

    def cmd(self, x, y, yaw):
        P = self.path
        while self.k < len(P) - 1 and np.hypot(*(P[self.k + 1] - [x, y])) < self.look: self.k += 1
        tgt = P[min(self.k + 1, len(P) - 1)]
        # walk along the segment: pick the point `look` ahead on it
        dist = np.hypot(*(tgt - [x, y]))
        e = wrap(np.arctan2(tgt[1] - y, tgt[0] - x) - yaw)
        v = self.vmax * max(0.0, np.cos(e)) ** 2 if abs(e) < 1.2 else 0.0
        if self.k >= len(P) - 2: v = min(v, 0.15 + 0.4 * dist)
        return np.array([v, 0.0, float(np.clip(1.6 * e, -self.wmax, self.wmax))]), dist
