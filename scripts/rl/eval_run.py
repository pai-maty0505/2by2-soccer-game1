#!/usr/bin/env python3
"""段階 7.2：学習した走る方策を、本番の場面（目・首のついた体、楕円型の摩擦、CPU）で動かして測る。

速さの指令を区切りごとに変えて（既定：止まって足踏み → 0.5 → 1.0 m/s）、区切りごとに次を測る：
  ・実際の前への速さ（胴、区切りの後半の平均）
  ・本当に両足が床から離れていた時間の割合と、1 回の最長（足と床の接触から。倒れかけている間は数えない）
  ・倒れたか

    .venv/bin/python scripts/rl/eval_run.py --name run1 --video
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cycle_policy as cp  # noqa: E402
import kick_cycle_env as ke  # noqa: E402
import run_env as re_  # noqa: E402
import scene  # noqa: E402

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
def foot_load(m, d, feet):
    """それぞれの足が床から受ける縦の力（N）。scripts/mpc.py と同じ（そちらは OSQP を読み込むので、写して使う）。"""
    out = np.zeros(len(feet))
    f6 = np.zeros(6)
    for k in range(d.ncon):
        c = d.contact[k]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        for i, f in enumerate(feet):
            if (b1 == f and b2 == 0) or (b2 == f and b1 == 0):
                mujoco.mj_contactForce(m, d, k, f6)
                out[i] += abs((c.frame.reshape(3, 3).T @ f6[:3])[2])
    return out


SEGMENTS = [(2.0, 0.0), (4.0, 0.5), (4.0, 1.0)]       # （長さ（秒）、前への速さの指令（m/s））


class RunController:
    """学習の環境（run_env.Run）と同じ観測を numpy で作り、方策で 21 関節の目標を出す。"""

    def __init__(self, m, policy, freq=1.8, dt=0.02, prefix=""):
        self.m, self.policy, self.freq, self.dt, self.prefix = m, policy, freq, dt, prefix
        tm = ke.build_model()
        names = [mujoco.mj_id2name(tm, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(2, 2 + re_.N_ACT)]
        self.act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + n) for n in names])
        tj = [m.actuator_trnid[a][0] for a in self.act]
        self.qadr = np.array([m.jnt_qposadr[j] for j in tj])
        self.dadr = np.array([m.jnt_dofadr[j] for j in tj])
        home = ke.home_qpos()
        self.ctrl0 = np.array([home[tm.jnt_qposadr[tm.actuator_trnid[i][0]]] for i in range(2, 2 + re_.N_ACT)])
        self.trunk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + "Trunk")
        self.feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + n) for n in ("left_foot_link", "right_foot_link")]
        self.base_v = m.jnt_dofadr[m.body_jntadr[self.trunk]]
        self.last_act = np.zeros(re_.N_ACT)
        self.phase = 0.0
        self.cmd = np.zeros(3)

    def engage(self):
        gk = ke.gains()
        m = self.m
        for a in range(m.nu):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
            if self.prefix and n.startswith(self.prefix):
                n = n[len(self.prefix):]
            if n in gk:
                kp, kv = gk[n]
                m.actuator_gainprm[a, 0], m.actuator_biasprm[a, 1], m.actuator_biasprm[a, 2] = kp, -kp, -kv

    def duty(self):
        return float(np.clip(re_.DUTY_STAND - (re_.DUTY_STAND - re_.DUTY_RUN) * abs(self.cmd[0]) / re_.V_RUN, re_.DUTY_RUN, re_.DUTY_STAND))

    def obs(self, d):
        R = d.xmat[self.trunk].reshape(3, 3)
        grav = R.T @ np.array([0.0, 0.0, -1.0])
        return np.hstack([grav, d.qvel[self.base_v + 3:self.base_v + 6], d.qpos[self.qadr] - self.ctrl0, d.qvel[self.dadr] * 0.1, self.last_act, self.cmd,
                          np.cos(2 * np.pi * self.phase), np.sin(2 * np.pi * self.phase), self.duty(), self.freq]).astype(np.float32)

    def act_step(self, d, scale=0.5):
        a = self.policy(self.obs(d))
        self.last_act = a
        d.ctrl[self.act] = self.ctrl0 + a * scale
        self.phase = (self.phase + self.freq * self.dt) % 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--segments", type=str, default=None, help='区切り（JSON）：[[長さ, 速さ], ...]')
    ap.add_argument("--freq", type=float, default=1.8)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    segs = json.loads(args.segments) if args.segments else SEGMENTS
    out = Path(args.out or scene.ROOT / "out" / f"run_{args.name}")
    out.mkdir(parents=True, exist_ok=True)

    spec, m = scene.build(ball_pos=(30.0, 4.5), pen=(-3.0, 32.0, -5.0, 5.0))
    d = mujoco.MjData(m)
    q, c = scene.stand_state(m)
    d.qpos[:] = q
    d.ctrl[:] = c
    mujoco.mj_forward(m, d)
    ctl = RunController(m, cp.load_policy(args.name, obs=(76, 105)), freq=args.freq)
    ctl.engage()
    n_sub = int(round(0.02 / m.opt.timestep))
    ff = view = None
    if args.video:
        view = mujoco.Renderer(m, 720, 1280)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance, cam.azimuth, cam.elevation = 3.2, 115.0, -10.0
        fb, fs = ImageFont.truetype(FONT, 30, index=0), ImageFont.truetype(FONT, 22, index=0)
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x860",
                               "-r", "50", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                               "-movflags", "+faststart", str(out / "video.mp4")], stdin=subprocess.PIPE)
    results, fell, t = [], False, 0.0
    for si, (T, vx) in enumerate(segs):
        ctl.cmd = np.array([vx, 0.0, 0.0])
        rec = dict(vx_cmd=vx, v=[], air=0.0, air_max=0.0, steps=0)
        p_seg0 = d.qpos[:2].copy()
        cur, t_seg = 0.0, 0.0
        while t_seg < T - 1e-9:
            ctl.act_step(d)
            for _ in range(n_sub):
                mujoco.mj_step(m, d)
            t_seg += 0.02
            t += 0.02
            if d.qpos[2] < 0.45:
                fell = True
                break
            if t_seg > T / 2:
                R = d.xmat[ctl.trunk].reshape(3, 3)
                yaw = np.arctan2(R[1, 0], R[0, 0])
                rec["v"].append(np.cos(yaw) * d.qvel[0] + np.sin(yaw) * d.qvel[1])
            load = foot_load(m, d, ctl.feet)
            if not any(load > 1.0) and d.qpos[2] > 0.6:
                cur += 0.02
                rec["air"] += 0.02
                rec["air_max"] = max(rec["air_max"], cur)
            else:
                cur = 0.0
            if ff is not None:
                cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.5]
                view.update_scene(d, camera=cam)
                frame = Image.new("RGB", (1280, 860), (0, 0, 0))
                frame.paste(Image.fromarray(view.render()), (0, 0))
                dr = ImageDraw.Draw(frame)
                v_now = rec["v"][-1] if rec["v"] else 0.0
                air_now = "両足が空中" if (not any(load > 1.0) and d.qpos[2] > 0.6) else ""
                dr.text((20, 728), f"{t:5.1f} 秒　前へ {vx:.1f} m/s の指令", fill=(255, 255, 255), font=fb)
                dr.text((20, 772), f"段階 7.2：学習した走る方策（{args.name}）　足の時間割：床に着いている割合 {ctl.duty() * 100:.0f} %",
                        fill=(140, 220, 255), font=fs)
                dr.text((20, 808), f"胴の速さ {np.hypot(d.qvel[0], d.qvel[1]):.2f} m/s　足の縦の力 左 {load[0]:4.0f} 右 {load[1]:4.0f} N",
                        fill=(255, 255, 255), font=fs)
                if air_now:
                    dr.text((900, 728), air_now, fill=(255, 220, 80), font=fb)
                ff.stdin.write(np.asarray(frame).tobytes())
        R_ = d.xmat[ctl.trunk].reshape(3, 3)
        yaw_end = float(np.degrees(np.arctan2(R_[1, 0], R_[0, 0])))
        r = dict(segment=si + 1, vx_cmd=vx, seconds=round(t_seg, 2), fell=fell,
                 yaw_end_deg=round(yaw_end, 1), y_drift_m=round(float(d.qpos[1] - p_seg0[1]), 2),
                 v_mean=round(float(np.mean(rec["v"])), 2) if rec["v"] else None,
                 air_ratio=round(rec["air"] / max(t_seg, 1e-6), 3), air_max_s=round(rec["air_max"], 3))
        results.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        if fell:
            break
    if ff is not None:
        ff.stdin.close()
        ff.wait()
    json.dump(results, open(out / "result.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(dict(name=args.name, fell=fell, moved_m=round(float(np.hypot(*(d.qpos[:2] - q[:2]))), 2)), ensure_ascii=False))


if __name__ == "__main__":
    main()
