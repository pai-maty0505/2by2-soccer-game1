#!/usr/bin/env python3
"""段階 10：走る勢いのまま、止まらずにボールを蹴る（--moving：段階 11、走りながら転がってくるボールを止まらずに蹴る）。

  ・目（ステレオ）でボールの位置を測り続ける
  ・段階 10 で学習した方策（走る方策 run3 から、走りながら蹴る練習を続けたもの）で走る。蹴る足の線がボールを通るように、
    回る速さ（と少しの横の速さ）の指令で向きを直す
  ・蹴る足が振られる 1 歩のうち、ボールの所でちょうど振られる 1 歩を探し、その 1 歩に間に合う前へ走る速さを決める。
    その 1 歩が始まる 1.6 秒前に「蹴る予定」を方策に伝え（学習の時と同じく、そこからは速さの指令を変えない）、
    0.75 秒前からは目で測ったボールの位置も伝える
  ・蹴った後も 1.5 秒走り続けてから止まる

    .venv/bin/python scripts/run_kick.py --video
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
sys.path.insert(0, str(Path(__file__).resolve().parent / "rl"))
import cycle_policy as cp  # noqa: E402
import eval_run  # noqa: E402
import kick_cycle_env as ke  # noqa: E402
import run_env as re_  # noqa: E402
import run_kick_env as rk  # noqa: E402
import scene  # noqa: E402
from kick_ball import RollPredictor, aim_for  # noqa: E402
from track_ball import (FONT, FPS, LATENCY, NECK_SPEED, VIDEO_H, VIDEO_W, BallFilter, Eyes, gaze_error,  # noqa: E402
                        neck_ik, overlay_eye)

ROOT = scene.ROOT
PEN = (-2.0, 20.0, -5.0, 5.0)
# 試験：(名前, ボールの位置)。段階 8 と同じ置き場所（止まったボール）
SCENES = [
    ("正面 6 m", (6.0, -0.1)),
    ("右前 5 m・横 0.8 m", (5.0, -0.8)),
    ("左前 6 m・横 1.0 m", (6.0, 1.0)),
    ("正面 8 m", (8.0, 0.2)),
    ("右前 7 m・横 1.5 m", (7.0, -1.5)),
    ("近く 3 m・横 0.4 m", (3.0, 0.4)),
]
# 段階 11 の試験：転がってくるボール。(名前, ボールの最初の位置, 転がす時刻, 狙う所, そこでの速さ)
ROLLS11 = [
    ("正面から", (12.0, -0.1), 1.0, (3.0, -0.1), 0.8),
    ("正面から速く", (12.0, 0.2), 1.0, (3.0, 0.2), 1.2),
    ("左前から斜めに", (10.0, 3.5), 1.0, (3.0, 0.0), 0.8),
    ("右前から斜めに", (10.0, -3.5), 1.0, (3.0, 0.0), 0.8),
    ("正面から遅く", (10.0, 0.5), 1.0, (4.0, 0.5), 0.4),
    ("左前から、右へずれて", (11.0, 2.0), 1.0, (3.5, -0.8), 1.0),
]
POLICY_NAME = ["runkick1"]                # 動画に出す方策の名前
ROLL_WINDOW = 0.8                         # 転がる道筋の当てはめに使う時間（段階 7 と同じ）
SHOW_MOVE = 1.1                           # 転がってくるボールは、蹴る 1 歩が始まるこれだけ前から位置と速さを伝える（学習では 1.0〜1.5 秒前に置いた）
POLICY = "runkick1"
FREQ = 1.8                                # 足の時間割の周波数（学習した範囲 1.6〜2.0 Hz の真ん中）
V_RANGE = (0.6, 1.2)                      # 蹴る時の前へ走る速さの指令（学習した範囲 0.6〜1.2 m/s）。転がってくるボールは、近づいてくる分だけ遅くてよい
V_PREF = 1.0
LEAD = 1.6                                # 蹴る 1 歩が始まるこれだけ前に、蹴る予定を伝える（学習と同じ）
SHOW = 0.75                               # 蹴る 1 歩が始まるこれだけ前から、ボールの位置を伝える（学習では 0.6〜0.9 秒前に置いた）
X_OFF = 0.20                              # 蹴る 1 歩の真ん中で、ボールの中心は胴の前この距離（学習で置いた所の真ん中）
K_HEAD = float(os.environ.get("K_HEAD", 2.0))   # 蹴る足の線へ寄る向きの強さ
DEBUG = bool(os.environ.get("RK_DEBUG"))  # 調べる時だけ、0.2 秒ごとの様子を出す
# 蹴る足の線と出会う所の横のずれがこれより小さくなるまで、蹴る予定を決めない。0.10 にすると、決める用の 48 場面で
# 成功の数が減った（左足 44 → 42、右足 46 → 43）
LAT_COMMIT = float(os.environ.get("LAT_COMMIT", 0.15))
AIM_COMP = bool(int(os.environ.get("AIM_COMP", "0")))   # 転がってくるボールの勢いの分を、方策に伝える狙う向きで補正する
VY_MAX = 0.3                              # 予定を決める前の、横の速さの指令の上限（学習した範囲 ±0.3 m/s）
V_WAIT = 0.5                              # 転がってくるボールの道筋がわかるまでの、走る速さ
# 出会う時刻を選ぶ時の、横に動ける速さの見込み（m/s）。前後と横を合わせた距離だけで選ぶと、横へ 1 m 以上動く場面
# （左前から来るボールを右足で蹴るなど）で間に合わない早すぎる時刻を選ぶことがある。ただし 0.35 にしても、決める用の 48 場面では
# 成功の数が増えなかった（左足 44 → 43、右足 46 → 45）ので、既定では使わない（99）
V_LAT_MEET = float(os.environ.get("V_LAT_MEET", 99.0))
V_MEET = 1.1                              # 出会う時刻を選ぶ時の、ロボットの走る速さの見込み（m/s）
AFTER_RUN = 1.5                           # 蹴った後に走り続ける時間
# 予定を伝えた後も、横と回る速さの指令（学習した範囲 ±0.1 の中）で蹴る足の線へ寄せ続ける。止めると、蹴るまでの約 1.6 秒で
# 右へ流れ、ボールが胴から見て予定より 10〜28 cm 左に来た（右足では左のすねに当たり、左足では足がボールの外側を蹴った）
STEER_AFTER = True
# ボールを寄せる線（胴から横）：左足は振る足が外へふくらみ（当たる時に足がボールより約 5 cm 外側）、ボールが右へそれたので外へずらす
LINE_Y = {0: float(os.environ.get("LINE_Y_LEFT", 0.15)), 1: float(os.environ.get("LINE_Y_RIGHT", rk.FOOT_Y))}
AIM_BIAS = {0: float(os.environ.get("AIM_BIAS_LEFT", 0.02)), 1: float(os.environ.get("AIM_BIAS_RIGHT", 0.0))}   # 方策に伝える狙う向きの補正（rad）
# 左右反転した方策で右足で蹴る時の、狙う向きの補正（rad）。方策ごとに合う値が違った
MIRROR_AIM_BIAS = float(os.environ.get("MIRROR_AIM_BIAS", 0.02))   # runkickL6_best で種 1・2・9・10 の 48 場面から決めた（runkickL5_best・L3b では −0.08、runkickL・L2 では −0.15）
XOFF = {0: float(os.environ.get("XOFF_LEFT", 0.40)), 1: float(os.environ.get("XOFF_RIGHT", X_OFF))}
STEER_STOP = 0.2                          # 蹴る 1 歩が始まるこれだけ前からは、指令を変えない


# 倒れる原因を調べるための切り替え（学習の場との違いを一つずつ学習の場と同じにする）
TRAIN_COLLISION = bool(int(os.environ.get("RK_TRAIN_COLLISION", "0")))   # 体の当たり判定（床と当たるのは足の裏だけ、ボールと当たるのは足・すね・太ももだけ）
TRUE_BALL = os.environ.get("RK_TRUE_BALL", "0")                         # ボールの位置を目で測らず、本当の位置を使う（1：いつも、before：当たる前だけ、after：当たった後だけ）
FREEZE_NECK = bool(int(os.environ.get("RK_FREEZE_NECK", "0")))           # 首を動かさない（学習の場と同じ、まっすぐ前）
TRUE_OBS = bool(int(os.environ.get("RK_TRUE_OBS", "0")))                 # 方策に渡すボールの位置と速さだけ、当たる前は本当の値から作る（本番側の決め方は目で測ったまま）


FLOOR = bool(int(os.environ.get("RK_FLOOR", "0")))                     # 転がるボールの位置を、目からの線と床（ボールの中心の高さ）の交点で測る


def floor_pos(eyes, d, seen):
    """それぞれの目からボールへの線と、高さ BALL_R の面の交点を求め、左右の目の平均を返す（片目だけならその目）。
    視差で距離を出すと、遠くほど誤差が大きくなる（距離の 2 乗に比例）ので、床の上を転がるボールはこちらの方が正確。
    画素の中心は（画素の数 − 1）／2 にする（画素の数／2 だと半画素ずれる）。"""
    pts = []
    for n in ("left_eye", "right_eye"):
        det = seen["det"][n]
        if det is None:
            continue
        c = eyes.cam[n]
        R = d.cam_xmat[c].reshape(3, 3)
        ray = R @ np.array([(det[0] - (scene.EYE_W - 1) / 2) / eyes.f, -(det[1] - (scene.EYE_H - 1) / 2) / eyes.f, -1.0])
        o = d.cam_xpos[c]
        if ray[2] > -1e-3:                                                 # 床へ向かっていない（遠すぎる・上を見ている）
            continue
        s_ = (scene.BALL_R - o[2]) / ray[2]
        pts.append(o + s_ * ray)
    return np.mean(pts, axis=0) if pts else None


def train_collision(m):
    """本番の場面の体の当たり判定を、学習の場（kick_cycle_env.build_model(leg_ball=True)）と同じにする。"""
    feet = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("left_foot_link", "right_foot_link")}
    legs = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ke.LEG_BODIES}
    ball = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        if b == 0 or b == ball:
            continue
        if b in feet and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            m.geom_contype[g], m.geom_conaffinity[g] = 1, 1
        elif b in legs and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            m.geom_contype[g], m.geom_conaffinity[g] = 2, 0
        else:
            m.geom_contype[g], m.geom_conaffinity[g] = 0, 0
    m.geom_conaffinity[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")] = 3


def yaw_of(d, b):
    return float(np.arctan2(d.xmat[b][3], d.xmat[b][0]))


def rot(yaw, v):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


class RunKickController(eval_run.RunController):
    """段階 10 の方策：走る観測に、蹴る予定の観測（8 個）を足す。"""

    def __init__(self, m, policy, freq=FREQ, prefix=""):
        super().__init__(m, policy, freq=freq, prefix=prefix)
        self.n_extra = rk.N_EXTRA + (2 if getattr(policy, "ball_vel_obs", False) else 0)
        self.kobs = np.zeros(self.n_extra, np.float32)

    def obs(self, d):
        return np.hstack([super().obs(d), self.kobs]).astype(np.float32)


# 左右反転：21 関節の並び（腕 8・腰 1・脚 12）で、左右を入れ替え、横に倒す・ひねる関節（ロール・ヨー・腰）は向きを逆にする
_PERM = np.r_[4:8, 0:4, 8, 15:21, 9:15]
_SIGN = np.array([1, -1, 1, -1] * 2 + [-1] + [1, -1, -1, 1, 1, -1] * 2, np.float32)


def mirror_joints(v):
    return _SIGN * np.asarray(v)[_PERM]


def mirror_obs(o, n_extra):
    """方策の観測を左右反転する。走る観測 76（重力 3・回る速さ 3・関節 21・関節の速さ 21・前の出力 21・指令 3・位相 2・割合・周波数）
    ＋蹴る予定（予定・蹴る足 2・始まるまで・最中・ボール 2・狙う向き・（ボールの速さ 2））。"""
    o = np.array(o, np.float32)
    o[1] *= -1                                                         # 重力の横
    o[3] *= -1
    o[5] *= -1                                                         # 回る速さ（前後の軸・縦の軸）
    for a in (6, 27, 48):
        o[a:a + 21] = mirror_joints(o[a:a + 21])
    o[70] *= -1
    o[71] *= -1                                                        # 指令の横・回る速さ
    o[72:74] *= -1                                                     # 位相を半周期ずらす（左右の足が入れ替わる）
    k = 76
    o[k + 1], o[k + 2] = o[k + 2], o[k + 1]                            # 蹴る足
    o[k + 6] *= -1                                                     # ボールの横
    o[k + 7] *= -1                                                     # 狙う向き
    if n_extra > rk.N_EXTRA:
        o[k + 9] *= -1                                                 # ボールの横の速さ
    return o


class MirrorRunKickController(RunKickController):
    """左足用の方策を左右反転して、右足で蹴る（観測を反転して方策に入れ、出てきた関節の目標を反転して戻す）。"""

    def obs(self, d):
        return mirror_obs(super().obs(d), self.n_extra)

    def act_step(self, d, scale=0.5):
        a = mirror_joints(self.policy(self.obs(d)))
        self.last_act = a                                              # 本当の左右での出力（obs で反転されて方策に戻る）
        d.ctrl[self.act] = self.ctrl0 + a * scale
        self.phase = (self.phase + self.freq * self.dt) % 1.0


def kick_plan(phase, side, D, f=FREQ, x_off=None, t_pref=None):
    """蹴る足の 1 歩のうち、ボールの所で振られるもの：(前へ走る速さ, その 1 歩の始まりまでの時間, 真ん中までの時間)。
    D：ボールまでの前の距離（数か、t 秒後の距離を返す関数。転がってくるボールは、その時刻に来る所までの距離）。
    蹴る 1 歩の真ん中で胴がボールの X_OFF 手前に来る速さを、何歩か先の 1 歩ごとに求め、V_PREF に一番近いもの（V_RANGE の中）を選ぶ。"""
    D_of = D if callable(D) else (lambda t: D)
    best = None
    for k in range(12):
        v = V_PREF
        for _ in range(4):                                             # 床に着いている割合が速さで変わるので、くり返して合わせる
            dty = float(re_.duty_of(v))
            ph = (phase + (0.0 if side == 0 else 0.5)) % 1.0
            t_start = (((dty - ph) % 1.0) + k) / f
            t_mid = t_start + (1 - dty) / (2 * f)
            v = (D_of(t_mid) - (X_OFF if x_off is None else x_off)) / max(t_mid, 1e-3)
        score = (lambda b: abs(b[2] - t_pref)) if t_pref is not None else (lambda b: abs(b[0] - V_PREF))
        if V_RANGE[0] <= v <= V_RANGE[1] and (best is None or score((v, t_start, t_mid)) < score(best)):
            best = (v, t_start, t_mid)
    return best


def run(scn, policy, aim_deg=0.0, kick="right", seconds=14.0, video=None):
    name, b0 = scn[:2]
    t_roll, aim_pt, v_end = scn[2:5] if len(scn) > 2 else (None, None, None)
    moving = t_roll is not None
    rolled = not moving
    spec, m = scene.build(ball_pos=b0, pen=PEN)
    if TRAIN_COLLISION:                                                 # 調べる時：体の当たり判定を学習の場と同じにする
        train_collision(m)
    J = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    A = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    B = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    bq, bv = m.jnt_qposadr[J("ball_free")], m.jnt_dofadr[J("ball_free")]
    bgeom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
    d = mujoco.MjData(m)
    q, c = scene.stand_state(m)
    d.qpos[:] = q
    d.ctrl[:] = c
    d.qpos[bq:bq + 3] = [b0[0], b0[1], scene.BALL_R]
    a_yaw, a_pitch = A(scene.NECK_YAW), A(scene.NECK_PITCH)
    neck = np.array([0.0, 0.2])
    d.ctrl[a_pitch] = neck[1]
    mujoco.mj_forward(m, d)
    feet = (B("left_foot_link"), B("right_foot_link"))
    trunk = B("Trunk")
    side = 1 if kick == "right" else 0                                  # 0：左足で蹴る、1：右足で蹴る（学習と同じ）
    if kick == "auto":                                                  # ボールのある側の足
        side = 0 if (aim_pt if moving else b0)[1] > 0.0 else 1
    if isinstance(policy, dict):                                        # 足ごとの方策（{0: 左足用, 1: 右足用}）
        policy = policy[side]
    POLICY_NAME[0] = getattr(policy, "name", POLICY_NAME[0])
    ctl = (MirrorRunKickController if getattr(policy, "mirror", False) else RunKickController)(m, policy)
    ctl.engage()
    eyes, kf, rp = Eyes(m), BallFilter(), RollPredictor(window=ROLL_WINDOW)
    n_extra = ctl.n_extra
    path, v_ball = None, np.zeros(2)

    def meet_time(p_now):
        """ボールの道筋の上で、蹴る足の線がボールを通る位置（胴がボールの X_OFF 手前・横へ line_y）に、
        V_MEET で一番早く着ける時刻。転がっていなければ None。"""
        if path is None:
            return None
        for i, (tau, pb, _) in enumerate(path):
            if tau < 0.6:
                continue
            goal = pb - x_off_s * u - lat_sign * line_y * n_
            dv = goal - p_now
            if np.linalg.norm(dv) <= V_MEET * tau and abs(dv @ n_) <= V_LAT_MEET * tau + 0.05:   # 横に動く量も間に合うか
                return tau
        return None

    def ball_at(t):
        """t 秒後のボールの位置（転がっていれば道筋の予測、止まっていれば今の位置）。"""
        if path is None:
            return kf.x[:2].copy()
        return path[min(int(round(max(t, 0.0) / 0.02)), len(path) - 1)][1]
    a = np.radians(aim_deg)
    u, n_ = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    lat_sign = 1.0 if side == 0 else -1.0                               # 蹴る足の線は胴の左（左足）か右（右足）
    mir = getattr(policy, "mirror", False)                              # 左足用の方策を左右反転して右足で使う時は、左足の補正を反転して使う
    line_y = LINE_Y[0] if mir else LINE_Y[side]
    x_off_s = XOFF[0] if mir else XOFF[side]
    aim_b = MIRROR_AIM_BIAS if mir else AIM_BIAS[side]

    view = face = ff = None
    if video:
        view, face = mujoco.Renderer(m, 720, 1280), mujoco.Renderer(m, 240, 320)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance, cam.azimuth, cam.elevation = 3.4, 125.0, -16.0
        f_big, f_small = ImageFont.truetype(FONT, 30, index=0), ImageFont.truetype(FONT, 20, index=0)
        Path(video).parent.mkdir(parents=True, exist_ok=True)
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                               f"{VIDEO_W}x{VIDEO_H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                               "-crf", "20", "-movflags", "+faststart", str(video)], stdin=subprocess.PIPE)

    mode = "look"                          # look → run → kick（予定を伝えた後）→ after（蹴った後も走る）→ stop
    pending, last_seen, t_next = [], -0.5, 0.0
    k_start = k_end = t_mid_plan = None
    cmd_fixed = None
    log = dict(name=name, side="左" if side == 0 else "右", trunk_z_min=1.0, contact_t=None, ball_speed_max=0.0,
               run_speed_max=0.0, run_flight_s=0.0)
    ball_at_contact, t_contact, speeds = None, None, []
    for k in range(int(seconds * FPS)):
        t_frame = k / FPS
        while d.time < t_frame - 1e-9:
            if not rolled and d.time >= t_roll:                        # ボールを外から転がす（狙う所でちょうど v_end の速さに）
                dv = np.array(aim_pt) - d.qpos[bq:bq + 2]
                dist = float(np.linalg.norm(dv))
                sp = np.sqrt(v_end ** 2 + 2 * scene.ROLL_DECEL * dist)
                vv = dv / dist * sp
                d.qvel[bv:bv + 3] = [vv[0], vv[1], 0.0]
                d.qvel[bv + 3:bv + 6] = [-vv[1] / scene.BALL_R, vv[0] / scene.BALL_R, 0.0]
                rolled = True
                log["roll_speed"] = round(float(sp), 2)
            if d.time >= t_next - 1e-9:
                t_next = d.time + 0.02
                ctl.act_step(d)
                speeds.append((d.time, float(np.hypot(*d.qvel[:2]))))
            v_prev = d.qvel[bv:bv + 2].copy()
            scene.step(m, d)
            log["run_speed_max"] = max(log["run_speed_max"], float(np.hypot(*d.qvel[:2])))
            if d.qpos[2] > 0.6 and not (eval_run.foot_load(m, d, feet) > 1.0).any():
                log["run_flight_s"] += m.opt.timestep
            log["trunk_z_min"] = min(log["trunk_z_min"], float(d.qpos[2]))
            log["ball_speed_max"] = max(log["ball_speed_max"], float(np.linalg.norm(d.qvel[bv:bv + 3])))
            if "first_touch" not in log:
                for cc in d.contact[:d.ncon]:
                    if bgeom in (cc.geom1, cc.geom2):
                        ob = m.geom_bodyid[cc.geom2 if cc.geom1 == bgeom else cc.geom1]
                        if ob != 0:
                            log["first_touch"] = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, ob)
                            log["first_touch_t"] = round(float(d.time), 3)
                            yw = yaw_of(d, trunk)
                            log["touch_ball_rel"] = np.round(rot(-yw, d.qpos[bq:bq + 2] - d.qpos[:2]), 3).tolist()
                            log["touch_feet_rel"] = [np.round(rot(-yw, d.xpos[f][:2] - d.qpos[:2]), 3).tolist() for f in feet]
                            log["touch_vs_start"] = round(float(d.time - k_start), 3) if k_start is not None else None
                            log["ball_est_err_cm"] = round(float(np.linalg.norm(kf.x[:2] - d.qpos[bq:bq + 2])) * 100, 1) if kf.x is not None else None
                            if ob == feet[side]:
                                ball_at_contact, t_contact = d.qpos[bq:bq + 2].copy(), float(d.time)
                                log["contact_t"] = round(t_contact, 3)
                                log["speed_at_contact"] = round(float(np.hypot(*d.qvel[:2])), 2)
                                log["ball_speed_before"] = round(float(np.linalg.norm(v_prev)), 2)
                                if k_start is not None:
                                    log["contact_in_swing"] = round((t_contact - k_start) / max(k_end - k_start, 1e-3), 2)
                            break

        # 目で見る（1 フレーム遅れて使う）
        seen = eyes.look(d)
        if FLOOR:                                                          # 撮った時の目の向きで、床との交点も求めておく
            seen["floor"] = floor_pos(eyes, d, seen)
            if seen["floor"] is not None and seen["pos"] is not None:
                log.setdefault("_eye_err", []).append([float(np.linalg.norm(seen["pos"][:2] - d.qpos[bq:bq + 2])),
                                                      float(np.linalg.norm(seen["floor"][:2] - d.qpos[bq:bq + 2])),
                                                      float(np.linalg.norm(seen["pos"][:2] - d.qpos[:2]))])
        pending.append((d.time, seen))
        t_use, use = pending.pop(0) if len(pending) > 1 else (None, None)
        if TRUE_BALL == "1" or (TRUE_BALL == "before" and t_contact is None) or (TRUE_BALL == "after" and t_contact is not None):   # 調べる時：本当の位置を使う
            use = dict(pos=d.qpos[bq:bq + 3].copy(), ray=True)
            t_use = d.time
        if FLOOR and use is not None and use.get("floor") is not None:      # 床との交点で測る（ボールが床の上にある時）
            # 目からの線が床とほぼ平行な時（遠い・浮いた）は大きく外れるので、視差で測った位置から離れすぎていたら使わない
            ok_ = use["pos"] is None
            if use["pos"] is not None:
                rng_ = float(np.linalg.norm(use["pos"][:2] - d.qpos[:2]))
                ok_ = use["pos"][2] < scene.BALL_R + 0.15 and np.linalg.norm(use["floor"][:2] - use["pos"][:2]) < max(0.5, 0.3 * rng_)
            if ok_:
                use = dict(use, pos=use["floor"])
        if use is not None and use["pos"] is not None:
            kf.update(t_use, use["pos"], float(np.linalg.norm(use["pos"] - d.cam_xpos[eyes.cam["left_eye"]])))
            rp.add(t_use, use["pos"])
        st = rp.fit(d.time) if (moving and rolled and d.time > t_roll + 0.4) else None
        if st is not None and st["speed"] > 0.15:                          # 転がっている：道筋を予測する
            path, v_ball = rp.path(st, horizon=4.0, dt=0.02), st["v"].copy()
        else:
            path, v_ball = None, np.zeros(2)
        if use is not None and use["ray"] is not None:
            last_seen = d.time

        yaw = yaw_of(d, trunk)
        if kf.x is not None and mode in ("look", "run", "kick"):
            t_meet = meet_time(d.qpos[:2].copy()) if mode == "run" else None
            if mode == "kick":
                t_aim = (k_start + k_end) / 2 - d.time
            else:
                t_aim = t_meet if t_meet is not None else (t_mid_plan if t_mid_plan is not None else 0.0)
            b = ball_at(t_aim)                                                 # 蹴る 1 歩の真ん中の時刻にボールが来る所
            D = float((b - d.qpos[:2]) @ u)
            e_lat = float((d.qpos[:2] - b) @ n_ + lat_sign * line_y)          # 蹴る足の線（胴から横へ line_y）とボールのずれ
            head = a - np.arctan(K_HEAD * e_lat / max(D - X_OFF, 0.8))
            wz = float(np.clip(2.0 * ((head - yaw + np.pi) % (2 * np.pi) - np.pi), -0.5, 0.5))
            vy = float(np.clip(-1.0 * e_lat, -VY_MAX, VY_MAX))
            if mode == "kick" and STEER_AFTER and d.time < k_start - STEER_STOP:   # 予定の後も、学習した範囲（±0.1）で向きと横を直し続ける
                ctl.cmd = np.array([cmd_fixed[0], float(np.clip(vy, -0.1, 0.1)), float(np.clip(wz, -0.1, 0.1))])
            if mode == "look" and d.time > 0.4:
                mode, log["run_start"] = "run", round(float(d.time), 3)
            if mode == "run":
                p_now = d.qpos[:2].copy()
                plan = kick_plan(ctl.phase, side, lambda t: float((ball_at(t) - p_now) @ u), x_off=x_off_s, t_pref=t_meet)
                t_mid_plan = plan[2] if plan is not None else t_mid_plan
                vx = plan[0] if plan is not None else V_PREF
                v_now = float(np.hypot(*d.qvel[:2]))
                vx = min(vx, v_now + 0.6)                                      # 立った所から急に速い指令を出さない
                ctl.cmd = np.array([vx, vy, wz])
                if moving and path is None:                                    # 転がっていると分かるまでは、狙う向きにゆっくり走って待つ
                    ctl.cmd = np.array([V_WAIT, 0.0, float(np.clip(2.0 * ((a - yaw + np.pi) % (2 * np.pi) - np.pi), -0.5, 0.5))])
                ready = not moving or (rolled and d.time > t_roll + 0.8)          # 転がってくるボールは、道筋の予測が落ち着いてから決める
                if DEBUG and k % 10 == 0:
                    print(f"[調べ] {d.time:5.2f} 秒 胴 {np.round(d.qpos[:2], 2)} 向き {np.degrees(yaw):5.1f}° 出会う所 {np.round(b, 2)} "
                          f"前 {D:5.2f} 横のずれ {e_lat:+.2f} 予定 {None if plan is None else np.round(plan, 2)} 速さ {v_now:.2f}", flush=True)
                if plan is not None and plan[1] <= LEAD and abs(plan[0] - v_now) < 0.35 and ready and abs(e_lat) < LAT_COMMIT:
                    mode = "kick"
                    k_start = d.time + plan[1]
                    k_end = k_start + (1 - float(re_.duty_of(plan[0]))) / FREQ
                    cmd_fixed = np.array([plan[0], float(np.clip(vy, -0.1, 0.1)), float(np.clip(wz, -0.1, 0.1))])
                    ctl.cmd = cmd_fixed.copy()
                    log.update(commit_t=round(float(d.time), 3), v_cmd=round(plan[0], 2), D_commit=round(D, 2),
                               e_lat_commit_cm=round(e_lat * 100, 1), yaw_commit_deg=round(float(np.degrees(yaw)), 1))
        if mode == "kick":
            t_to = k_start - d.time
            during = k_start <= d.time <= k_end
            t_mid_rem = (k_start + k_end) / 2 - d.time
            if d.time >= k_start and "_pred_mid" not in log and kf.x is not None:   # 蹴る 1 歩の始まりに、真ん中の時刻のボールの予測を覚える
                log["_pred_mid"] = ball_at(t_mid_rem).copy()
            if t_mid_rem <= 0 and "_pred_mid" in log and "pred_err_mid_cm" not in log:   # 真ん中の時刻に、本当の位置と比べる（胴の向きの座標で前・横）
                log["pred_err_mid_cm"] = np.round(rot(-yaw, d.qpos[bq:bq + 2] - log["_pred_mid"]) * 100, 1).tolist()
            rel = rot(-yaw, ball_at(t_mid_rem) - d.qpos[:2]) if kf.x is not None else np.zeros(2)
            v_obs = v_ball
            if TRUE_OBS and t_contact is None:                                 # 調べる時：方策に渡す分だけ、ボールの本当の位置と速さから作る
                bp_, bv_ = d.qpos[bq:bq + 2].copy(), d.qvel[bv:bv + 2].copy()
                sp_ = float(np.linalg.norm(bv_))
                tt_ = min(max(t_mid_rem, 0.0), sp_ / scene.ROLL_DECEL) if sp_ > 1e-6 else 0.0
                pm_ = bp_ + (bv_ / sp_ * (sp_ * tt_ - 0.5 * scene.ROLL_DECEL * tt_ ** 2) if sp_ > 1e-6 else 0.0)
                rel, v_obs = rot(-yaw, pm_ - d.qpos[:2]), bv_
            aim_rel = (a + aim_b - yaw + np.pi) % (2 * np.pi) - np.pi
            if AIM_COMP and moving:                                            # 来るボールの勢いでそれる分を見込んで、振る向きを補正する（段階 5 と同じ式）
                aim_rel = float(np.clip(aim_for(rot(-yaw, v_ball), aim_rel), -0.15, 0.15))
            show = t_to <= (SHOW_MOVE if moving else SHOW)
            ko = [1.0, side == 0, side == 1, np.clip(t_to, 0.0, 1.5), during, *(rel if show else (0.0, 0.0)), aim_rel]
            if show and t_contact is None and kf.x is not None:                # 方策に渡す値と本当の値の差を記録する（胴の向きの座標）
                bp_, bv_ = d.qpos[bq:bq + 2].copy(), d.qvel[bv:bv + 2].copy()
                sp_ = float(np.linalg.norm(bv_))
                tt_ = min(max(t_mid_rem, 0.0), sp_ / scene.ROLL_DECEL) if sp_ > 1e-6 else 0.0
                pm_ = bp_ + (bv_ / sp_ * (sp_ * tt_ - 0.5 * scene.ROLL_DECEL * tt_ ** 2) if sp_ > 1e-6 else 0.0)
                log.setdefault("_obs_err", []).append([*(rel - rot(-yaw, pm_ - d.qpos[:2])), *(rot(-yaw, v_obs - bv_))])
            if n_extra > rk.N_EXTRA:                                           # ボールの速さ（胴の向きの座標）
                ko += list(rot(-yaw, v_obs) if show else (0.0, 0.0))
            ctl.kobs = np.array(ko, np.float32)
            done_at = (t_contact + 0.3) if t_contact is not None else k_end + 0.6
            if d.time >= done_at:
                mode, t_after = "after", d.time
                ctl.kobs = np.zeros(n_extra, np.float32)
        if mode == "after" and d.time - t_after >= AFTER_RUN:
            mode = "stop"
            ctl.cmd = np.zeros(3)

        # 首：ボールを見る。見えなければ探す
        if d.time - last_seen > 0.8:
            st_ = d.time - last_seen - 0.8
            goal = np.array([1.45 * np.sin(3.0 * st_), 0.75 - 0.35 * np.cos(1.2 * st_)])
            neck = neck + np.clip(goal - neck, -NECK_SPEED / FPS, NECK_SPEED / FPS)
        elif kf.x is not None:
            need = np.array(neck_ik(d, m, kf.ahead(d.time + LATENCY + 0.05)))
            goal = np.array([np.clip(need[0], *scene.NECK_YAW_RANGE), np.clip(need[1], *scene.NECK_PITCH_RANGE)])
            neck = neck + np.clip(goal - neck, -NECK_SPEED / FPS, NECK_SPEED / FPS)
        d.ctrl[a_yaw], d.ctrl[a_pitch] = (0.0, 0.0) if FREEZE_NECK else neck   # 調べる時：首を学習の場と同じ向きで止める

        if ff is not None:
            c_ = ctl.cmd
            phase = {"look": "ボールを見て位置を測る",
                     "run": f"ボールへ走る（前 {c_[0]:+.2f}・横 {c_[1]:+.2f} m/s・回る {c_[2]:+.2f} rad/s）",
                     "kick": (f"{'左' if side == 0 else '右'}足で蹴る 1 歩まで {max(k_start - d.time, 0):.2f} 秒（前 {c_[0]:.2f} m/s のまま）"
                              if k_start is not None and d.time < k_start else f"走りながら{'左' if side == 0 else '右'}足で蹴る"),
                     "after": "蹴った後も走り続ける", "stop": "止まる"}[mode]
            cam.lookat[:] = [d.qpos[0] + 0.7, d.qpos[1], 0.45]
            view.update_scene(d, camera=cam)
            frame = Image.new("RGB", (VIDEO_W, VIDEO_H), (0, 0, 0))
            frame.paste(Image.fromarray(view.render()), (0, 0))
            face.update_scene(d, camera="face")
            le = overlay_eye(seen["imgs"]["left_eye"], seen["det"]["left_eye"], "左目", f_small).resize((320, 240))
            re = overlay_eye(seen["imgs"]["right_eye"], seen["det"]["right_eye"], "右目", f_small).resize((320, 240))
            fim = Image.fromarray(face.render())
            ImageDraw.Draw(fim).rectangle([0, 0, 320, 34], fill=(0, 0, 0))
            ImageDraw.Draw(fim).text((8, 2), "顔（首の動き）", fill=(255, 255, 255), font=f_small)
            frame.paste(le, (1280, 0))
            frame.paste(re, (1280, 240))
            frame.paste(fim, (1280, 480))
            dr = ImageDraw.Draw(frame)
            dr.line([(1280, 0), (1280, 720)], fill=(90, 90, 90), width=2)
            dr.line([(0, 720), (VIDEO_W, 720)], fill=(90, 90, 90), width=2)
            bp = d.qpos[bq:bq + 3]
            dr.text((20, 728), f"{d.time:5.1f} 秒　{phase}", fill=(255, 255, 255), font=f_big)
            dr.text((20, 774), (f"段階 11：走りながら、転がってくるボールを止まらずに蹴る（{name}）" if moving else
                                f"段階 10：走る勢いのまま、止まらずにボールを蹴る（{name}）"), fill=(140, 220, 255), font=f_small)
            if moving and t_roll <= d.time < t_roll + 1.5:
                dr.text((20, 870), "ボールを外から転がす", fill=(255, 220, 80), font=f_small)
            dr.text((20, 806), f"走る・蹴る：学習した 1 つの方策（{POLICY_NAME[0]}）", fill=(140, 220, 255), font=f_small)
            dr.text((20, 838), f"胴の速さ {np.hypot(*d.qvel[:2]):.2f} m/s", fill=(255, 255, 255), font=f_small)
            dr.text((820, 740), f"ボールの速さ {np.linalg.norm(d.qvel[bv:bv + 3]):4.2f} m/s（最高 {log['ball_speed_max']:.2f}）",
                    fill=(255, 255, 255), font=f_small)
            dr.text((820, 776), f"蹴ってから進んだ距離 {np.hypot(*(bp[:2] - ball_at_contact)):4.2f} m" if ball_at_contact is not None
                    else "蹴ってから進んだ距離 －", fill=(255, 255, 255), font=f_small)
            dr.text((820, 812), f"視線とボールのずれ {gaze_error(d, m, bp.copy()):4.1f}°", fill=(255, 255, 255), font=f_small)
            ff.stdin.write(np.asarray(frame).tobytes())

    if ff is not None:
        ff.stdin.close()
        ff.wait()
    bp = d.qpos[bq:bq + 2]
    log.pop("_pred_mid", None)
    if "_eye_err" in log:                                                # 目で測った位置の誤差：視差と、床との交点（距離 3 m 以上の所で）
        e_ = np.array(log.pop("_eye_err"))
        far = e_[:, 2] > 3.0
        if far.any():
            log["eye_err_far_cm"] = dict(disparity=round(float(np.median(e_[far, 0])) * 100, 1), floor=round(float(np.median(e_[far, 1])) * 100, 1))
    if "_obs_err" in log:                                                # 方策に渡したボールの値の誤差（位置 cm・速さ cm/s、前・横の最大）
        e_ = np.abs(np.array(log.pop("_obs_err")))
        log["obs_err_max"] = dict(pos_cm=np.round(e_[:, :2].max(0) * 100, 1).tolist(), vel_cms=np.round(e_[:, 2:].max(0) * 100, 1).tolist())
    log["fell"] = log["trunk_z_min"] < 0.5
    if ball_at_contact is not None:
        dxy = bp - ball_at_contact
        log.update(travel_m=round(float(np.hypot(*dxy)), 2), angle_deg=round(float(np.degrees(np.arctan2(dxy[1], dxy[0]))), 1))
        before = [s for t, s in speeds if t_contact - 1.0 <= t <= t_contact]
        log["speed_min_1s_before"] = round(min(before), 2) if before else None
    else:
        log.update(travel_m=0.0, angle_deg=None)
    log["dir_err_deg"] = round(log["angle_deg"] - aim_deg, 1) if log["angle_deg"] is not None else None
    # 成功：倒れない・蹴る足で当てた・3 m 以上・向きのずれ ±10° 以内・当たる前の 1 秒間ずっと胴が 0.5 m/s 以上で動いていた（止まらずに蹴った）
    log["success"] = bool(not log["fell"] and log["contact_t"] is not None and log["travel_m"] >= 3.0
                          and abs(log["dir_err_deg"]) <= 10.0 and (log.get("speed_min_1s_before") or 0.0) >= 0.5)
    for k_ in ("trunk_z_min", "run_speed_max", "run_flight_s", "ball_speed_max"):
        log[k_] = round(log[k_], 2)
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=POLICY)
    ap.add_argument("--policy_right", default=None, help="右足で蹴る時の方策（足ごとに分ける時）")
    ap.add_argument("--policy_left", default=None, help="左足で蹴る時の方策（足ごとに分ける時）")
    ap.add_argument("--mirror_left", action="store_true", help="右足で蹴る時は、左足用の方策を左右反転して使う")
    ap.add_argument("--kick", default="right", choices=["right", "left", "auto"])
    ap.add_argument("--mirror", action="store_true", help="置き場所を左右反転する")
    ap.add_argument("--aim", type=float, default=0.0)
    ap.add_argument("--only", type=int, default=None, help="この番号の場面だけ")
    ap.add_argument("--random", type=int, default=0, help="決めた 6 か所の代わりに、ランダムな置き場所（前 3〜8 m・横 ±1.5 m）をこの数だけ。"
                    "--moving と一緒なら、ランダムな転がるボール")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--moving", action="store_true", help="段階 11：転がってくるボール（ROLLS11）")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "out" / "run_kick10"))
    args = ap.parse_args()
    def load(name):
        conf = json.loads((ROOT / "models" / name / "config.json").read_text())
        vel = bool(conf["env"].get("ball_vel_obs", False))             # 段階 11 の方策：ボールの速さも渡す
        ne = rk.N_EXTRA + (2 if vel else 0)
        p_ = cp.load_policy(name, obs=(rk.N_STATE_RUN + ne, rk.N_PRIV_RUN + ne + rk.N_PRIV_EXTRA))
        p_.ball_vel_obs, p_.name = vel, name
        return p_

    if args.mirror_left:                                               # 右足は、左足用の方策を左右反転して使う
        pol_r = load(args.policy_left or args.policy)
        pol_r.mirror, pol_r.name = True, pol_r.name + "（左右反転）"
        pol = {1: pol_r, 0: load(args.policy_left or args.policy)}
    elif args.policy_right or args.policy_left:                       # 足ごとに方策を使い分ける
        pol = {1: load(args.policy_right or args.policy), 0: load(args.policy_left or args.policy)}
    else:
        pol = load(args.policy)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scenes = ROLLS11 if args.moving else SCENES
    if args.random and args.moving:                                    # ランダムな転がるボール：10〜13 m 先から、狙う所（前 2.5〜4.5 m・横 ±1 m）へ
        rng = np.random.default_rng(args.seed)
        scenes = []
        for i in range(args.random):
            b0 = (round(float(rng.uniform(10.0, 13.0)), 2), round(float(rng.uniform(-3.5, 3.5)), 2))
            pt = (round(float(rng.uniform(2.5, 4.5)), 2), round(float(rng.uniform(-1.0, 1.0)), 2))
            scenes.append((f"ランダム {i + 1}", b0, 1.0, pt, round(float(rng.uniform(0.4, 1.2)), 2)))
    elif args.random:
        rng = np.random.default_rng(args.seed)
        scenes = [(f"ランダム {i + 1}", (round(float(rng.uniform(3.0, 8.0)), 2), round(float(rng.uniform(-1.5, 1.5)), 2)))
                  for i in range(args.random)]
    mir = lambda p: (p[0], -p[1]) if args.mirror else p
    scns = [(sc[0], mir(sc[1]), *((sc[2], mir(sc[3]), sc[4]) if len(sc) > 2 else ())) for sc in scenes]
    res = []
    for i, scn in enumerate(scns):
        if args.only is not None and i != args.only:
            continue
        tag = "run_kick11" if args.moving else "run_kick10"
        r = run(scn, pol, args.aim, args.kick, video=out / f"{tag}_{i}.mp4" if args.video else None)
        res.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    json.dump(res, open(out / "results.json", "w"), ensure_ascii=False, indent=1)
    print("成功", sum(r["success"] for r in res), "/", len(res))


if __name__ == "__main__":
    main()
