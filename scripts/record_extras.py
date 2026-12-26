"""Record one episode of each extra task (A,C,D,E,F) from the MuJoCo harness stack as MP4 clips with a tracking camera and an overlay.
usage: record_extras.py OUTDIR [tasks...]"""
import sys, os, subprocess, json; sys.path.insert(0, ".")
import numpy as np, mujoco as mj
from PIL import Image, ImageDraw, ImageFont
from robocare.robot import RoboCareAgent
from robocare.hospital import FLOOR_H
out = sys.argv[1]; tasks = sys.argv[2:] or ["inventory", "drawer", "patient", "linen", "bag"]; os.makedirs(out, exist_ok=True)
W, H, FPS = 1280, 720, 15
FONT = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 26); SMALL = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
TITLES = {"inventory": "Task F  Inventory counting", "drawer": "Task D  Open drawer, take the sterile kit, close it", "patient": "Task C  Bring a patient's item to the bedside",
          "linen": "Task E  Fold linen and deliver", "bag": "Task A  Open the medical bag (zipper), deliver the kit"}
def make(task):
    a = RoboCareAgent(seed=5, n_people=3, extras=True); a.survey(); s = a.sim; m, d = s.m, s.d
    for g in range(m.ngeom):                                           # see-through walls so the camera can follow the robot into rooms
        bn = m.body(m.geom_bodyid[g]).name
        if bn.startswith(("shell_", "walls_", "fill_", "lobby")): m.geom_rgba[g, 3] = 0.12
    rend = mj.Renderer(m, H, W); opt = mj.MjvOption(); opt.geomgroup[3] = 1; opt.geomgroup[4] = 0
    cam = mj.MjvCamera(); cam.type = mj.mjtCamera.mjCAMERA_FREE; cam.distance = 3.0; cam.elevation = -28
    rng = np.random.default_rng(3); a.reset_episode((-12.0, -2.9, 0.0), True)
    if task == "inventory": a.setup_inventory({"stock_gloves": 3, "stock_gauze": 4, "stock_masks": 1}); txt = "Count the supplies on the inventory shelf"
    elif task == "drawer": a.setup_drawer(1); txt = "Take the sterile kit from the top drawer of the storage unit"
    elif task == "patient": a.setup_patient_item("glasses", "room_204"); txt = "Bring the glasses to the patient in room 204"
    elif task == "linen": a.setup_linen(0.06, 0.02); txt = "Fold the linen and bring it to room 205"
    else: txt = "Open the medical bag and bring the sterile kit to room 205"
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", f"{out}/{task}.mp4"], stdin=subprocess.PIPE)
    st = dict(next=0.0, az=90.0, n=0, look=None, status="running")
    def frame(agent):
        if d.time < st["next"]: return
        st["next"] = d.time + 1.0 / FPS; pel = d.body("pelvis").xpos
        tgt = np.array([pel[0], pel[1], pel[2] - 0.2]); st["look"] = tgt if st["look"] is None else st["look"] * 0.85 + tgt * 0.15
        cam.lookat[:] = st["look"]; az_t = np.degrees(s.pose[2]) - 90 + 25; st["az"] += ((az_t - st["az"] + 180) % 360 - 180) * 0.06; cam.azimuth = st["az"]
        rend.update_scene(d, camera=cam, scene_option=opt); img = Image.fromarray(rend.render().copy()); dr = ImageDraw.Draw(img, "RGBA")
        dr.rectangle([0, 0, W, 64], fill=(8, 14, 12, 215)); dr.text((24, 14), TITLES[task], fill=(255, 255, 255), font=FONT); dr.text((W - 250, 20), f"sim t = {d.time - st['t0']:5.1f} s", fill=(150, 230, 120), font=SMALL)
        dr.rectangle([0, H - 44, W, H], fill=(8, 14, 12, 215)); dr.text((24, H - 36), f'"{txt}"   |   autonomous, simulation (kinematic hand contact)', fill=(210, 220, 215), font=SMALL)
        p.stdin.write(img.tobytes()); st["n"] += 1
    st["t0"] = d.time; a.frame_cb = frame
    r = a.run_instruction(txt, consent=None)
    for _ in range(45): a._tick(0, 0, 0.05)
    p.stdin.close(); p.wait()
    info = dict(task=task, status=r["status"], reason=r.get("reason"), collisions=r["metrics"]["collisions"], time_s=r["metrics"]["time_s"], frames=st["n"], steps=r["steps_done"])
    print(info, flush=True); return info
res = [make(t) for t in tasks]; json.dump(res, open(f"{out}/record.json", "w"), indent=1, default=str)
