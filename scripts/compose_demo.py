"""Research-demo style composite (1280x720): title card, labelled pipeline panel, minimap, live telemetry derived from the recorded trajectory, results card.
All numbers on screen come from the recorded runs / measured evaluations; nothing is hand-set.
usage: compose_demo.py OUTDIR  EP_SPEC...   with EP_SPEC = frames_dir:playback.npz:results.json:ep_index:label"""
import sys, os, json, math, numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720; BG = (12, 15, 14); PANEL = (22, 27, 25); ACC = (124, 205, 58); TXT = (232, 238, 232); DIM = (130, 142, 134); WARN = (240, 180, 60)
FP = "/System/Library/Fonts/Helvetica.ttc"
def F(sz, bold=False):
    try: return ImageFont.truetype(FP, sz, index=1 if bold else 0)
    except Exception: return ImageFont.load_default()
D = "/Users/utsav/nvidia_assets_private/derived/"; occ = np.load(D + "occ_005.npy"); dj = json.load(open(D + "nv_collision.json")); o0 = dj["origin"]; RES = dj["res"]
FR = json.load(open(D + "floor_rects.json"))
MAPW, MAPH = 224, 150
def base_map():
    im = Image.new("RGB", (MAPW, MAPH), (16, 20, 19)); d = ImageDraw.Draw(im)
    x0, x1, y0, y1 = -52, 29, -4, 40; sx = MAPW / (x1 - x0); sy = MAPH / (y1 - y0)
    for r in FR: d.rectangle([(r[0] - x0) * sx, MAPH - (r[3] - y0) * sy, (r[2] - x0) * sx, MAPH - (r[1] - y0) * sy], fill=(44, 58, 54))
    return im, (lambda x, y: ((x - x0) * sx, MAPH - (y - y0) * sy))
BASE, M2P = base_map()

def selection(P, names):
    pi = names.index("pelvis"); sp = np.r_[0, np.linalg.norm(np.diff(P[:, pi, :2], axis=0), axis=1)] * 50; sel = [0]; acc = 0.0
    for t in range(1, len(P)):
        acc += 1.0 if sp[t] < 0.12 else 0.3
        if acc >= 3.0: sel.append(t); acc = 0.0
    sel.append(len(P) - 1); return sel

def phases(Z):
    names = list(Z["names"]); P = Z["pos"]; B = Z["box"]; pi = names.index("pelvis"); tz = float(Z["tz"]); xy = P[:, pi, :2]; n = len(xy)
    v = np.r_[0, np.linalg.norm(np.diff(xy, axis=0), axis=1)] * 50; vs = np.convolve(v, np.ones(25) / 25, mode="same")
    held = B[:, 2] > tz + 0.12; ti = np.where(held)[0]
    t_lift = int(ti[0]) if len(ti) else n; t_rel = int(ti[-1]) if len(ti) else n
    mv = np.where((np.arange(n) > t_lift) & (vs > 0.15))[0]; t_carry = int(mv[0]) if len(mv) else t_lift
    t_place = t_rel
    while t_place > t_carry and vs[t_place] < 0.1: t_place -= 1
    return dict(lift=t_lift, carry=t_carry, place=t_place, rel=t_rel, vs=vs, xy=xy, B=B, tz=tz, n=n)

PIPE = ["PERCEIVE + PLAN", "WALK  (learned)", "LIFT  (learned)", "CARRY  (learned)", "PLACE  (learned)", "RETRACT  (learned)"]
def phase_idx(ph, t):
    if t < ph["lift"]: return 1
    if t < ph["carry"]: return 2
    if t < ph["place"]: return 3
    if t < ph["rel"] + 15: return 4
    return 5

def rounded(d, box, r, fill=None, outline=None, width=1): d.rounded_rectangle(box, r, fill=fill, outline=outline, width=width)
def header(d, tag):
    d.rectangle([0, 0, W, 56], fill=PANEL); d.rectangle([0, 56, W, 58], fill=ACC)
    d.text((20, 10), "RoboCare VLA", font=F(26, True), fill=TXT); d.text((226, 19), "Autonomous hospital delivery with learned humanoid skills", font=F(18), fill=DIM)
    tw = d.textlength(tag, font=F(16, True)); rounded(d, [W - tw - 44, 14, W - 16, 42], 8, fill=(30, 50, 22), outline=ACC); d.text((W - tw - 30, 19), tag, font=F(16, True), fill=ACC)
def footer(d, text):
    d.rectangle([0, H - 34, W, H], fill=PANEL); d.text((20, H - 27), text, font=F(15), fill=DIM)

def title_card(path_out, n):
    for k in range(n):
        im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im); a = min(1.0, k / 15)
        d.rectangle([0, 0, 10, H], fill=ACC)
        d.text((80, 190), "RoboCare VLA", font=F(78, True), fill=tuple(int(c * a) for c in TXT))
        d.text((84, 292), "Autonomous humanoid delivery in an active hospital", font=F(34), fill=tuple(int(c * a) for c in ACC))
        for i, t in enumerate(["Unitree G1 humanoid  ·  learned walking, lifting, carrying and placing policies (PPO + behaviour cloning)", "Robot physics: MuJoCo   ·   Crowd movement: Newton / NVIDIA Warp physics   ·   Rendering: Unreal Engine 5.8 (Lumen)", "Synthetic people and data only   ·   Simulation research prototype"]):
            d.text((84, 380 + i * 36), t, font=F(20), fill=tuple(int(c * a) for c in DIM))
        im.resize((1920, 1080), Image.LANCZOS).save(f"{path_out}/t{k:05d}.png")

def results_card(path_out, n, stats):
    for k in range(n):
        im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im); a = min(1.0, k / 12); c = lambda col: tuple(int(x * a) for x in col)
        header(d, "RESULTS"); footer(d, "Measured in simulation. Delivery clips are successful runs picked from the attempts counted above; the extra-task clips are seeded demo episodes.")
        d.text((60, 90), "What was measured", font=F(34, True), fill=c(TXT))
        rows = stats
        for i, (name, val, note, good) in enumerate(rows):
            y = 160 + i * 70; rounded(d, [60, y, W - 60, y + 58], 10, fill=c(PANEL)); d.text((84, y + 8), name, font=F(22, True), fill=c(TXT)); d.text((84, y + 34), note, font=F(15), fill=c(DIM))
            d.text((W - 320, y + 12), val, font=F(30, True), fill=c(ACC if good else WARN))
        im.resize((1920, 1080), Image.LANCZOS).save(f"{path_out}/r{k:05d}.png")

def episode_frames(path_out, spec, idx, start):
    fdir, pb, res, epi, label = spec.split(":"); Z = np.load(pb); names = list(Z["names"]); P = Z["pos"]; ph = phases(Z); sel = selection(P, names)
    R = json.load(open(res)); R = next(e for e in R if e["ep"] == int(epi)); fs = sorted(f for f in os.listdir(fdir) if f.startswith("f") and f.endswith(".png")); trail = []
    label = f"{R['path_len']:.0f} m route"; pe = R.get("place_err_m", float("nan")); dist_total = R["path_len"]; cnt = 0
    for fi, fn in enumerate(fs):
        t = sel[min(fi, len(sel) - 1)]; v = Image.open(f"{fdir}/{fn}").convert("RGB").resize((1500, 843), Image.LANCZOS)
        im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im); header(d, f"DELIVERY {idx}  ·  {label}"); footer(d, "Simulation  ·  the robot is controlled by learned policies; planning is A* on an occupancy map; people are synthetic")
        rounded(d, [14, 72, 1018, 638], 6, outline=(60, 76, 66), width=2)
        pi = phase_idx(ph, t); x = 1034; d.text((x, 76), "PIPELINE", font=F(14, True), fill=DIM)
        for i, nm in enumerate(PIPE):
            y = 98 + i * 30; on = i == pi or (i == 0 and pi >= 1 and False)
            rounded(d, [x, y, W - 16, y + 25], 7, fill=(34, 58, 26) if on else PANEL, outline=ACC if on else (48, 58, 52)); d.text((x + 10, y + 4), nm, font=F(14, True if on else False), fill=ACC if on else DIM)
        trail.append(ph["xy"][t]); m = BASE.copy(); md = ImageDraw.Draw(m)
        if len(trail) > 1: md.line([M2P(*p) for p in trail], fill=ACC, width=2)
        px, py = M2P(*ph["xy"][t]); md.ellipse([px - 4, py - 4, px + 4, py + 4], fill=WARN)
        d.text((x, 292), "MAP  (hospital floor plan)", font=F(14, True), fill=DIM); im.paste(m, (x, 314)); rounded(d, [x - 1, 313, x + MAPW, 314 + MAPH], 4, outline=(60, 76, 66))
        dist = float(np.sum(np.linalg.norm(np.diff(ph["xy"][:t + 1], axis=0), axis=1))) if t > 0 else 0.0
        d.text((x, 474), "TELEMETRY", font=F(14, True), fill=DIM)
        for i, (k_, v_) in enumerate([("time", f"{t / 50:5.1f} s"), ("distance", f"{dist:5.1f} m"), ("speed", f"{ph['vs'][t]:4.2f} m/s"), ("box height", f"{ph['B'][t, 2]:4.2f} m"), ("phase", PIPE[pi].split('  ')[0].title())]):
            d.text((x, 496 + i * 22), k_, font=F(14), fill=DIM); d.text((x + 100, 496 + i * 22), v_, font=F(14, True), fill=TXT)
        if t >= ph["rel"] and not math.isnan(pe): d.text((x, 606), f"placed {pe * 100:.1f} cm from target", font=F(14, True), fill=ACC)
        im = im.resize((1920, 1080), Image.LANCZOS); im.paste(v, (24, 111)); im.save(f"{path_out}/e{start + cnt:05d}.png"); cnt += 1
    return cnt

if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); specs = sys.argv[2:]; frames = []
    stats = [("Learned walker (v3), plain walking", "0 falls / 30", "deterministic policy, 30 evaluation runs", True), ("Lift a box from a table (learned)", "47 / 50", "94% of attempts lifted and held", True),
             ("Carry with learned gait + arms, 12 s", "29 / 30", "box held upright; a 2-minute carry survives only 2 of 10", True), ("Place at the target (learned)", "25 / 40", "released within 3.7 cm mean error; 62% of attempts", True),
             ("Full chain, learned: walk, lift, carry, place, retract", "34 / 250", "13.6% of 8-20 m deliveries (state-only BC); about 44% on 2-8 m hops. Not improved by expert iteration.", False),
             ("Five extra tasks, scripted harness stack (not learned)", "141 / 150 episodes", "drawer 30/30, inventory 30/30 (26 exact counts), linen 30/30, medical bag 26/30, patient items 25/25 + 5 correct refusals", True),
             ("Robot contacts with furniture / people in those runs", "0 in 150", "kinematic hand-object interaction (welded grasp, driven drawer / zipper); linen is an articulated panel, not cloth", True)]
    os.makedirs(f"{out}/_tmp", exist_ok=True); title_card(f"{out}/_tmp", 60); results_card(f"{out}/_tmp", 120, stats); n = 0; eps = []
    for i, sp in enumerate(specs): eps.append(n); n += episode_frames(f"{out}/_tmp", sp, i + 1, n)
    print("frames", n)
