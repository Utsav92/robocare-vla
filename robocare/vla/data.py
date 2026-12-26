import numpy as np, mujoco

class Ego:
    """Head-mounted camera (free camera at the torso, looking forward/down) -> 64x64 RGB."""
    def __init__(self, env, size=64):
        self.env = env; self.r = mujoco.Renderer(env.m, size, size); self.cam = mujoco.MjvCamera(); self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE; self.tid = env.m.body("torso_link").id
    def __call__(self):
        d = self.env.d; R = d.xmat[self.tid].reshape(3, 3); p = d.xpos[self.tid]; fwd = R @ [1, 0, -0.45]
        self.cam.lookat[:] = p + np.array([0, 0, 0.45]) + fwd * 0.8; self.cam.distance = 0.8; self.cam.azimuth = np.degrees(np.arctan2(fwd[1], fwd[0])); self.cam.elevation = -25
        self.r.update_scene(d, self.cam); return self.r.render().copy()
