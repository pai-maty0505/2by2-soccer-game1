"""段階 4・5：立ったまま、止まったボール（段階 4）・動いているボール（段階 5）を蹴る。

  0〜1.2 秒  立ったまま、目（ステレオ）でボールを見て位置を測る（段階 3 の追い方。首だけ）
  1.2 秒     測ったボールの位置から、全身の動きを計算する（kick.plan_kick）。ボールが右にあれば右足、左なら左足で蹴る
  その後     計算した動きを関節の目標にして蹴る。目はボールを追い続ける。蹴り終わったら両足で立ってボールを見送る
関節の目標には、次を足す（kick.py）：
  ・両足が床にある間：足が床から受ける力まで入れたつり合いの重力トルク（LegGravity）
  ・片足立ちの間：床からの力まで入れた逆動力学のトルク（計画した動きの加速度から）
  ・位置の制御のブレーキ（kv × 計画した速さ）
重心のずれは、立つ足の足首で直す。

段階 5（動いているボール）：
  ・目で測ったボールの位置の並びから、「一定の減速で転がる」式（RollPredictor）で、この先どこをいつ通るかを予測する
  ・予測した道筋が、右足か左足で蹴れる所（ZONE）に入る点を選び、そこへボールが来る時刻から、
    蹴り始めてからボールに当たるまでの時間（T_CONTACT）を逆算して、蹴り始める
  ・横から来るボールは、そのままでは横の勢いが残るので、ボールの速さの足し算で、狙った向きに出るように足を振る向きを変える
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
import booster_walk  # noqa: E402
import walk as walk_plan  # noqa: E402
import kick  # noqa: E402
import scene  # noqa: E402
from track_ball import (FONT, FPS, LATENCY, NECK_SPEED, VIDEO_H, VIDEO_W, BallFilter, Eyes, gaze_error,  # noqa: E402
                        neck_ik, overlay_eye)

ROOT = scene.ROOT
LOOK_TIME = 1.2                # 蹴る前にボールを見て位置を測る時間
AIM_BIAS = 0.03                # 右足で真っすぐ（+x）蹴ると約 5° 右へずれるので、その分だけ左を狙う（左足は逆）
BAL_KP, BAL_KD = 4.0, 0.8      # 重心のずれを立つ足の足首で直す強さ
# 段階 4 の試験のボールの置き場所（x, y）。立った時の足は (0.04, ±0.106)
TRIALS = [(0.35, -0.106), (0.33, -0.08), (0.37, -0.13), (0.35, 0.106), (0.33, 0.08), (0.38, -0.10)]
# 段階 5 の試験：(名前, ボールの最初の位置, 転がす時刻, 狙う所, そこでの速さ)。速さ 0 は「そこで止まる」
ROLLS = [
    ("前から右足へ", (2.6, -0.25), 0.8, (0.35, -0.106), 0.5),
    ("斜めから左足へ", (2.2, 1.2), 0.8, (0.35, 0.106), 0.5),
    ("前から右足へ速く", (2.6, -0.1), 0.8, (0.35, -0.106), 1.0),
    ("右から前を横切る", (0.37, -2.2), 2.0, (0.37, 0.3), 0.2),     # 横のボールは、首を振って見つけてから転がす
    ("左から前を横切る", (0.37, 2.2), 2.0, (0.37, -0.3), 0.2),
    ("遅くて足元で止まる", (2.0, -0.12), 0.8, (0.37, -0.11), 0.0),
]
ZONE_X = (0.30, 0.42)          # 蹴れる所：ボールの中心の前後（足の前）
ZONE_DY = 0.05                 # 蹴れる所：足の線から横へ
IDEAL_X = 0.35
T_CONTACT_EARLY = 0.03         # 当たる点をボールの中に置くので、足は計画の「当たる時刻」より少し早くボールに触れる
DV_KICK = 3.2                  # 止まったボールを蹴った時のボールの速さ（段階 4 の結果）。横から来るボールの向きの補正に使う
V_KICK = 3.2                   # ボールに当たる時の足の速さ（計画）。3.4 では立つ足が最大 6 cm 滑った
PRE_SHIFT_TIME = 0.9           # ボールが来ると分かった時に、先に重心を立つ足へ移す時間
PRE_T_SHIFT = 0.05             # 先に重心を移していた時の、蹴りの計画の「重心を移す」時間（残りを短い時間で移す）
PRE_DONE_MIN = 0.3             # 蹴り始めてよい、先に重心を移す動きの終わった割合の下限（ほぼ 0 で蹴り始めて倒れた）
T_BACK_MIN = 0.35              # 遅れを取り戻すために縮める、足を引く時間の下限


# 段階 6 の試験：ボールの置き場所（ロボットは原点で +x を向いて立つ）
WALKS = [(1.6, -0.3), (2.0, 0.4), (1.4, 0.0), (2.2, -0.6), (1.8, 0.7), (1.2, -0.15)]
APPROACH_TOL = 0.03            # 近づき終わり：ボールと「蹴る所」のずれ（前後・横）
APPROACH_YAW_TOL = 0.06        # 近づき終わり：向きのずれ（rad）
KICK_FOOT_WALK = "Right"       # 段階 6 で蹴る足（利き足）。None ならボールのある側の足
ADJUST_TOL = 0.02              # 立つ足が標準の置き方（蹴る足の横 21.2 cm）からこれ以上ずれていたら、1 歩で直す
# 歩いて止まると、Booster の方策の癖で右足のつま先が外へ約 9° 開いたままになる。左足で蹴る時はその右足で立つので、
# 胴が後ろへ傾き続けて倒れた（6 か所中 4 か所）。立つ足の向きが蹴る向きからこれ以上ずれていたら、直す 1 歩で向きもそろえる
ADJUST_YAW_TOL = np.radians(4.0)
SETTLE_TIME = 1.2              # 止まれの指令を出してから、落ち着くのを待つ時間
V_MIN = 0.1                    # 歩く速さの指令の下限（前・横、m/s）
V_MAX = (0.35, 0.2, 0.5)       # 歩く速さの指令の上限（前 m/s・横 m/s・回る rad/s）


# 転がるボールの減速（m/s²）と速さ（m/s）の関係。シミュレーターの芝の上で、ボールだけを転がして測った（ほぼ一定）
DECEL_TABLE = ((0.0, scene.ROLL_DECEL), (3.0, scene.ROLL_DECEL))


def decel(v):
    return float(np.interp(v, [a for a, _ in DECEL_TABLE], [b for _, b in DECEL_TABLE]))


class RollPredictor:
    """転がるボールの予測：進む向きはそのまま、速さは測った減速 decel(速さ) で落ちていくと見なす。
    今の位置と速さは、直近 0.4 秒の目の測った位置に p(t) = p0 + v t − ½ a v̂ t² を当てはめて求める。"""

    def __init__(self, window=0.4):
        self.window, self.hist = window, []

    def add(self, t, p):
        self.hist.append((t, np.array(p[:2])))
        while self.hist and self.hist[0][0] < t - self.window:
            self.hist.pop(0)

    def fit(self, t_now):
        if len(self.hist) < 6:
            return None
        ts = np.array([h[0] for h in self.hist]) - t_now
        ps = np.array([h[1] for h in self.hist])
        X = np.stack([np.ones_like(ts), ts], axis=1)
        sol = np.linalg.lstsq(X, ps, rcond=None)[0]          # まず等速で当てはめて向きと速さを出す
        v = sol[1]
        if np.linalg.norm(v) > 0.05:
            vh = v / np.linalg.norm(v)
            a = decel(np.linalg.norm(v))
            ps2 = ps + 0.5 * a * vh[None, :] * (ts ** 2)[:, None]
            sol = np.linalg.lstsq(X, ps2, rcond=None)[0]
        return dict(p=sol[0], v=sol[1], speed=float(np.linalg.norm(sol[1])))

    def path(self, st, horizon=4.0, dt=0.01):
        """今から dt 秒ごとの (時刻, 位置, 速さ) の列。速さは表の減速で少しずつ落とす。"""
        p, sp = st["p"].copy(), st["speed"]
        vh = st["v"] / sp if sp > 1e-6 else np.zeros(2)
        out = []
        for i in range(int(horizon / dt) + 1):
            out.append((i * dt, p.copy(), vh * sp))
            sp_new = max(sp - decel(sp) * dt, 0.0)
            p = p + vh * 0.5 * (sp + sp_new) * dt
            sp = sp_new
        return out


FOOT_Y = {"Right": -0.106, "Left": 0.106}


def in_zone(p):
    """ボールの中心 p が、どちらかの足で蹴れる所にあれば、その足（"Right"・"Left"）。"""
    if not (ZONE_X[0] <= p[0] <= ZONE_X[1]):
        return None
    for side, yf in (("Right", -0.106), ("Left", 0.106)):
        if abs(p[1] - yf) <= ZONE_DY:
            return side
    return None


def aim_for(v_in, target):
    """ボールの速さ v_in に足の押す分（大きさ DV_KICK）を足して、向き target（rad）に出るような、足を振る向き。"""
    x = np.array([np.cos(target), np.sin(target)])
    b = float(x @ v_in)
    s = b + np.sqrt(max(b * b - v_in @ v_in + DV_KICK ** 2, 0.0))
    u = s * x - v_in
    return float(np.arctan2(u[1], u[0]))


def zone_from_feet(m, d, p):
    """ボールの中心 p（部屋の座標）が、どちらかの足の前の蹴れる所にあれば、その足。足から見た位置で決める
    （立った時の足 (0.04, ±0.106) と同じ基準：足から前へ 0.26〜0.38 m、横 ±5 cm）。"""
    for side, body in (("Right", "right_foot_link"), ("Left", "left_foot_link")):
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
        yaw = np.arctan2(d.xmat[b][3], d.xmat[b][0])
        v = np.asarray(p[:2]) - d.xpos[b][:2]
        rel = np.array([np.cos(yaw) * v[0] + np.sin(yaw) * v[1], -np.sin(yaw) * v[0] + np.cos(yaw) * v[1]])
        if ZONE_X[0] - 0.04 <= rel[0] <= ZONE_X[1] - 0.04 and abs(rel[1]) <= ZONE_DY:
            return side
    return None


def to_robot(d, p):
    """部屋の座標の点 p を、胴の座標（胴の位置が原点、胴の前が +x）に直す。立った時の足は (0.04, ±0.106)。"""
    yaw = np.arctan2(d.xmat[1][3], d.xmat[1][0])
    c, s_ = np.cos(yaw), np.sin(yaw)
    v = np.asarray(p[:2]) - d.qpos[:2]
    return np.array([c * v[0] + s_ * v[1], -s_ * v[0] + c * v[1]]), yaw


def run(ball_xy, aim_deg=0.0, seconds=9.0, video=None, params=None, roll=None, walk=False, kick_foot=KICK_FOOT_WALK):
    """roll = (転がす時刻, 狙う所, そこでの速さ)。None なら止まったボール（段階 4）。
    walk = True：ボールまで歩いて近づいてから蹴る（段階 6）。歩くのは Booster の学習済みの方策（booster_walk）"""
    spec, m = scene.build(ball_pos=ball_xy, pen=(-1.0, 8.5, -3.0, 3.0) if walk else scene.PEN)
    spec_q, ctrl = scene.stand_state(m)
    d = mujoco.MjData(m)
    d.qpos[:] = spec_q
    J = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    A = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    bq, bv = m.jnt_qposadr[J("ball_free")], m.jnt_dofadr[J("ball_free")]
    d.qpos[bq:bq + 3] = [ball_xy[0], ball_xy[1], scene.BALL_R]
    d.ctrl[:] = ctrl
    a_yaw, a_pitch = A(scene.NECK_YAW), A(scene.NECK_PITCH)
    pitch0 = 0.4 if (roll is not None or walk) else 0.9
    d.ctrl[a_pitch] = pitch0
    mujoco.mj_forward(m, d)
    q_stand = d.qpos.copy()
    q_stand_ref = q_stand.copy()                      # 段階 4 の立つ姿勢（歩いた後、蹴る前にこの関節の角度へ戻す）

    lg = kick.LegGravity(m)
    legs = [(A(f"{s}_{j}"), m.jnt_qposadr[J(f"{s}_{j}")], m.jnt_dofadr[J(f"{s}_{j}")])
            for s in ("Left", "Right") for j in kick.LEG_JOINTS] + \
           [(A(scene.WAIST), m.jnt_qposadr[J(scene.WAIST)], m.jnt_dofadr[J(scene.WAIST)])]
    eyes = Eyes(m)
    kf = BallFilter()
    plan, t_kick = None, None

    view = face = ff = None
    if video:
        view, face = mujoco.Renderer(m, 720, 1280), mujoco.Renderer(m, 240, 320)
        f_big, f_small = ImageFont.truetype(FONT, 30, index=0), ImageFont.truetype(FONT, 20, index=0)
        Path(video).parent.mkdir(parents=True, exist_ok=True)
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                               f"{VIDEO_W}x{VIDEO_H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                               "-crf", "20", "-movflags", "+faststart", str(video)], stdin=subprocess.PIPE)

    cmd = np.array([0.0, pitch0])
    pending, est = [], []
    rp = RollPredictor()
    last_seen = -0.5                                  # 初めの 0.3 秒は、最初の向きのまま見る（足元のボールは最初の向きで見える）
    pre_side, com_home, kicked = None, None, False   # 先に重心を移した時の、蹴る足と、蹴り終わって戻す重心
    pre_end = 0.0                                    # 先に重心を移す動きの長さ
    adjusted = False                                 # 段階 6：足の置き方を直す 1 歩をした後か
    rolled = roll is None
    ball_at_contact = None
    log = dict(trunk_z_min=1.0, slip_max=0.0, ball_speed_max=0.0, contact_t=None, phase=[])
    mode = "look" if walk else "kick"                 # 段階 6：look → walk → settle → kick
    walker = booster_walk.BoosterWalker(m) if walk else None
    t_mode, kick_side_walk, approaches = 0.0, None, 0
    st_foot0 = None
    for k in range(int(seconds * FPS)):
        t_frame = k / FPS
        while d.time < t_frame - 1e-9:
            if not rolled and d.time >= roll[0]:              # ボールを外から転がす（狙う所でちょうど roll[2] の速さになるように）
                dv = np.array(roll[1]) - d.qpos[bq:bq + 2]
                dist = float(np.linalg.norm(dv))
                sp = np.sqrt(roll[2] ** 2 + 2 * scene.ROLL_DECEL * dist)
                vv = dv / dist * sp
                d.qvel[bv:bv + 3] = [vv[0], vv[1], 0.0]
                d.qvel[bv + 3:bv + 6] = [-vv[1] / scene.BALL_R, vv[0] / scene.BALL_R, 0.0]
                rolled = True
            if mode in ("walk", "settle"):                   # 歩く間は、脚を Booster の方策に任せる
                walker.step(d)
                scene.step(m, d)
                log["trunk_z_min"] = min(log["trunk_z_min"], float(d.qpos[2]))
                log["ball_speed_max"] = max(log["ball_speed_max"], float(np.linalg.norm(d.qvel[bv:bv + 3])))
                continue
            # 脚と腰の目標
            if plan is not None and d.time >= t_kick:
                i = min(int((d.time - t_kick) / 0.005), len(plan["t"]) - 1)
                qp, qv, tq, air, share, comp = (plan["q"][i], plan["qvel"][i], plan["tau"][i], plan["air"][i],
                                                plan["share"][i], plan["com"][i])
            else:
                i = 0
                qp, qv, tq, air, share = q_stand, np.zeros(m.nv), None, False, {"Left": 0.5, "Right": 0.5}
                comp = plan["com"][0] if plan is not None else d.subtree_com[lg.root][:2].copy()
            off = {} if air else lg.offsets(d, share)
            for a, qa, da in legs:
                kp, kv = m.actuator_gainprm[a][0], -m.actuator_biasprm[a][2]
                extra = (tq[da] + kv * qv[da]) / kp if air else off.get(a, 0.0) + kv * qv[da] / kp
                d.ctrl[a] = qp[qa] + extra
            # 重心のずれを、立つ足（両足の間は両方）の足首で直す
            mujoco.mj_subtreeVel(m, d)
            e = d.subtree_com[lg.root][:2] - comp
            v = d.subtree_linvel[lg.root][:2]
            for s in ("Left", "Right"):
                st_now = plan["stance_t"][i] if (plan is not None and "stance_t" in plan and air) else (plan["stance"] if plan else None)
                w = share[s] * 2 if not air else (1.0 if s == st_now else 0.0)
                d.ctrl[A(f"{s}_Ankle_Pitch")] += w * (BAL_KP * e[0] + BAL_KD * v[0])
                d.ctrl[A(f"{s}_Ankle_Roll")] -= w * (BAL_KP * e[1] + BAL_KD * v[1])
            scene.step(m, d)
            # 記録
            log["trunk_z_min"] = min(log["trunk_z_min"], float(d.qpos[2]))
            if plan is not None and mode == "kick":
                fs = lg.feet[plan["stance"]]
                if st_foot0 is None:
                    st_foot0 = d.xpos[fs].copy()
                log["slip_max"] = max(log["slip_max"], float(np.linalg.norm(d.xpos[fs][:2] - st_foot0[:2])))
                if log["contact_t"] is None:
                    fk = lg.feet[plan["kick"]]
                    for c in d.contact[:d.ncon]:
                        bodies = {m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]}
                        if m.geom_bodyid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")] in bodies and fk in bodies:
                            log["contact_t"] = float(d.time - t_kick)
                            log["foot_speed_at_contact"] = float(np.linalg.norm(d.cvel[fk][3:]))
                            ball_at_contact = d.qpos[bq:bq + 2].copy()
                            log["ball_at_contact"] = ball_at_contact.round(3).tolist()
                            log["ball_vel_before"] = d.qvel[bv:bv + 2].round(3).tolist()
            log["ball_speed_max"] = max(log["ball_speed_max"], float(np.linalg.norm(d.qvel[bv:bv + 3])))

        # 目で見る（1 フレーム遅れて使う）
        seen = eyes.look(d)
        pending.append((d.time, seen))
        t_use, use = pending.pop(0) if len(pending) > 1 else (None, None)
        if use is not None and use["pos"] is not None:
            kf.update(t_use, use["pos"], float(np.linalg.norm(use["pos"] - d.cam_xpos[eyes.cam["left_eye"]])))
            rp.add(t_use, use["pos"])
            if plan is None and t_use > 0.5 and mode in ("look", "kick") and t_use > t_mode + 0.2:
                est.append((t_use, use["pos"].copy()))
        # 段階 6：目で測ったボールへ歩いて近づく
        if walk and mode == "look" and d.time >= LOOK_TIME and kf.x is not None:
            mode, t_mode = "walk", d.time
            walker.reset()
            walker.engage()
            rel0, _ = to_robot(d, kf.x[:3])
            kick_side_walk = kick_foot or ("Right" if rel0[1] < 0 else "Left")
            approaches += 1
            log.setdefault("walk_start", round(float(d.time), 3))
        if mode == "walk":
            rel, yaw = to_robot(d, kf.x[:3])
            # 蹴る足から見たボールの位置（胴の向きの座標）を、足の真ん前（IDEAL_X − 0.04 m）に合わせる。止まった後の「蹴れる所」の判定も
            # 足から見て決めるので、それに合わせる（胴から見て合わせると、止まった時に足の線から 5.1 cm ずれて、近づき直しをくり返した）
            fkb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_foot_link" if kick_side_walk == "Right" else "left_foot_link")
            c_, s_ = np.cos(yaw), np.sin(yaw)
            v_ = kf.x[:2] - d.xpos[fkb][:2]
            rel_k = np.array([c_ * v_[0] + s_ * v_[1], -s_ * v_[0] + c_ * v_[1]])
            e = rel_k - np.array([IDEAL_X - 0.04, 0.0])
            far = np.linalg.norm(e) > 0.4
            # 方策は小さすぎる指令（秒速数 cm）では足を出さないので、ずれが残る間は V_MIN 以上で動かす
            vx = float(np.sign(e[0]) * np.clip(max(abs(e[0]), V_MIN), 0, V_MAX[0])) if abs(e[0]) > APPROACH_TOL else 0.0
            vy = float(np.sign(e[1]) * np.clip(max(abs(e[1]), V_MIN), 0, V_MAX[1])) if abs(e[1]) > APPROACH_TOL else 0.0
            wz = float(np.clip(-1.5 * (yaw - np.radians(aim_deg)), -V_MAX[2], V_MAX[2]))
            if far and abs(vx) < 0.15 and e[0] > 0:                          # 遠い間は、少なくともこの速さで進む
                vx = 0.15
            walker.set_command(vx, vy, wz)
            if abs(e[0]) < APPROACH_TOL and abs(e[1]) < APPROACH_TOL and abs(yaw - np.radians(aim_deg)) < APPROACH_YAW_TOL:
                walker.set_command(0.0, 0.0, 0.0)
                mode, t_mode = "settle", d.time
        elif mode == "crouch" and d.time - t_mode >= plan["keys"]["end"] + 0.3 and adjusted:
            q_stand = plan["q"][-1].copy()                                     # 1 歩の後にもう一度そろえた姿勢で蹴る
            plan, mode, t_mode = None, "kick", d.time
            est.clear()
        elif mode == "crouch" and d.time - t_mode >= plan["keys"]["end"] + 0.3:
            q_stand = plan["q"][-1].copy()                                     # 腰を落とした姿勢を、立つ姿勢にする
            side_k = zone_from_feet(m, d, kf.x[:3]) or kick_side_walk
            st_side = "Left" if side_k == "Right" else "Right"
            fk, fs = (d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)] for b in
                      (("right_foot_link", "left_foot_link") if side_k == "Right" else ("left_foot_link", "right_foot_link")))
            yaw_k = np.arctan2(d.xmat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_foot_link" if side_k == "Right" else "left_foot_link")][3],
                               d.xmat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_foot_link" if side_k == "Right" else "left_foot_link")][0])
            sgn = 1.0 if st_side == "Left" else -1.0
            tgt = fk[:2] + 0.212 * sgn * np.array([-np.sin(yaw_k), np.cos(yaw_k)])   # 蹴る足の横 21.2 cm
            fsb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_foot_link" if side_k == "Right" else "right_foot_link")
            yaw_s = np.arctan2(d.xmat[fsb][3], d.xmat[fsb][0])
            d_yaw = (np.radians(aim_deg) - yaw_s + np.pi) % (2 * np.pi) - np.pi
            turn = abs(d_yaw) > ADJUST_YAW_TOL
            if np.linalg.norm(tgt - fs[:2]) > ADJUST_TOL or turn:
                step = (st_side, tgt, np.radians(aim_deg)) if turn else (st_side, tgt)
                plan = walk_plan.plan_walk(m, d.qpos.copy(), [step], t_ss=0.8, t_ds=0.25, t_start=0.9,
                                           t_end=0.9, lift=0.03)
                t_kick, mode, t_mode = d.time, "adjust", d.time
                log["adjust_step"] = round(float(np.linalg.norm(tgt - fs[:2])), 3)
                log["adjust_yaw_deg"] = round(float(np.degrees(d_yaw)), 1)
            else:
                plan, mode, t_mode = None, "kick", d.time
                est.clear()
        elif mode == "adjust" and d.time - t_mode >= plan["keys"]["end"] + 0.3:
            q_stand = plan["q"][-1].copy()                                     # 1 歩の後、もう一度段階 4 の立つ姿勢へそろえる
            plan = kick.plan_crouch(m, d.qpos.copy(), q_stand_ref, T=0.8)
            t_kick, mode, t_mode, adjusted = d.time, "crouch", d.time, True
        elif mode == "settle" and d.time - t_mode >= SETTLE_TIME:
            rel, yaw = to_robot(d, kf.x[:3])
            if zone_from_feet(m, d, kf.x[:3]) is None and approaches < 4:     # 止まったらずれていた：もう一度近づく
                mode, t_mode = "walk", d.time
                approaches += 1
            else:                                                              # 蹴る：関節の強さを戻し、膝を曲げて腰を落としてから
                walker.release()
                crouch = kick.plan_crouch(m, d.qpos.copy(), q_stand_ref)
                plan, t_kick, mode, t_mode = crouch, d.time, "crouch", d.time
                log.update(walk_end=round(float(d.time), 3), approaches=approaches,
                           rel_at_stop=to_robot(d, d.qpos[bq:bq + 3])[0].round(3).tolist(),
                           yaw_at_stop_deg=round(float(np.degrees(to_robot(d, d.qpos[bq:bq + 3])[1])), 2))
        # いつ・どこで蹴るかを決める
        if mode == "kick" and (plan is None or pre_side) and d.time >= LOOK_TIME and est:
            st = rp.fit(d.time)
            P0 = kick.KickParams(**{**dict(v_kick=V_KICK), **(params or {})})
            done = 0.0
            if pre_side:                                                       # 先に重心を移している：残りは短い時間で移す
                done = kick.min_jerk((d.time - t_kick) / pre_end)              # 重心の移動が終わった割合
                P0 = kick.KickParams(**{**vars(P0), "t_shift": PRE_T_SHIFT})
            t_c = P0.t_shift + P0.t_back + P0.t_swing - T_CONTACT_EARLY       # 蹴り始めてからボールに当たるまで
            go, ball_hit, v_in = False, None, np.zeros(2)
            if st is not None and st["speed"] > 0.15 and rolled:            # 動いているボール（段階 5）
                path = rp.path(st)
                first = next((i for i, (tau, p, v) in enumerate(path) if in_zone(p)), None)
                if first is not None:                                          # 最初に入る蹴れる所の中で、足の真ん前に一番近い点
                    side0 = in_zone(path[first][1])
                    seg = [c for c in path[first:] if in_zone(c[1]) == side0]
                    ideal = np.array([IDEAL_X, FOOT_Y[side0]])
                    tau_i, p_i, v_i = min(seg, key=lambda c: np.linalg.norm(c[1] - ideal))
                    if pre_side is None and plan is None:                     # ボールが来ると分かったら、先に重心を立つ足へ移して待つ
                        stance = "Left" if side0 == "Right" else "Right"
                        pre = kick.plan_kick(m, d.qpos.copy(), np.array([*p_i, scene.BALL_R]), kick_side=side0,
                                             P=kick.KickParams(**{**vars(P0), "t_shift": PRE_SHIFT_TIME}))
                        n = int(np.searchsorted(pre["t"], pre["keys"]["shift_end"]))
                        plan = {k: (v[:n] if isinstance(v, (np.ndarray, list)) and len(v) == len(pre["t"]) else v)
                                for k, v in pre.items()}
                        plan["air"] = np.zeros(n, bool)
                        t_kick, pre_side, com_home = d.time, side0, pre["com"][0].copy()
                        pre_end = float(pre["keys"]["shift_end"])
                        log.update(pre_shift_t=round(float(d.time), 3), side=side0)
                    elif pre_side == side0:
                        late = t_c - tau_i
                        if late > P0.t_back - T_BACK_MIN + 0.5 / FPS:          # 足を引く時間を縮めても間に合わない：蹴らずに見送る
                            log.setdefault("too_late_at", round(float(d.time), 3))
                        elif late >= -0.5 / FPS and done < PRE_DONE_MIN:        # 重心がまだほとんど移っていない：蹴ると倒れるので見送る
                            log.setdefault("too_early_shift_at", round(float(d.time), 3))
                        elif late >= -0.5 / FPS:                               # 今蹴り始める（遅れた分は、足を引く時間を縮める）
                            P0 = kick.KickParams(**{**vars(P0), "t_back": max(P0.t_back - max(late, 0.0), T_BACK_MIN)})
                            go, ball_hit, v_in = True, np.array([p_i[0], p_i[1], scene.BALL_R]), v_i
                            log["predicted_arrival_s"] = round(float(tau_i), 3)
                            log["t_back_used"] = round(P0.t_back, 3)
                            log["t_shift_used"] = round(P0.t_shift, 3)
            elif (st is None or st["speed"] <= 0.08) and not (plan is not None and d.time - t_kick < 1.0):   # 止まっている（段階 4）
                recent = [p for t_, p in est if t_ > d.time - 0.5]
                if len(recent) >= 6:
                    ball_hit = np.mean(recent, axis=0)
                    go = zone_from_feet(m, d, ball_hit) is not None or (roll is None and not walk)
            if go:
                side = zone_from_feet(m, d, ball_hit) or ("Right" if to_robot(d, ball_hit)[0][1] < 0 else "Left")
                if pre_side and side != pre_side:                              # 先に移した重心と逆の足では蹴れない
                    side = pre_side
                if pre_side is None:
                    com_home = None
                aim = aim_for(v_in, np.radians(aim_deg)) + (AIM_BIAS if side == "Right" else -AIM_BIAS)
                plan = kick.plan_kick(m, d.qpos.copy(), ball_hit, kick_side=side,
                                      P=kick.KickParams(**{**vars(P0), "aim": aim}), com_end=com_home)
                t_kick, pre_side = d.time, None
                log.update(ball_est=ball_hit.round(4).tolist(), ball_true=d.qpos[bq:bq + 3].round(4).tolist(), side=side,
                           est_err_cm=round(float(np.linalg.norm(ball_hit[:2] - d.qpos[bq:bq + 2]) * 100), 2),
                           moving=bool(np.linalg.norm(v_in) > 0), v_in_pred=v_in.round(3).tolist(),
                           aim_used_deg=round(float(np.degrees(aim)), 2), t_start=round(float(d.time), 3),
                           zmp_in_foot=bool(np.all(np.isfinite(plan["zmp"][plan["air"]]))))
                kicked = True
        # 首：予測した位置を見る。0.8 秒以上見えなければ、首を振って探す
        if use is not None and use["ray"] is not None:
            last_seen = d.time
        if d.time - last_seen > 0.8:                     # 0.8 秒見えなければ、首を振って探す
            search_t = d.time - last_seen - 0.8
            goal = np.array([1.45 * np.sin(3.0 * search_t),             # 約 2 秒で左右を見渡す
                             0.75 - 0.35 * np.cos(1.2 * search_t)])     # 上下も：遠く（20°下）から足元（63°下）まで
            cmd = cmd + np.clip(goal - cmd, -NECK_SPEED / FPS, NECK_SPEED / FPS)
        elif kf.x is not None:
            need = np.array(neck_ik(d, m, kf.ahead(d.time + LATENCY + 0.05)))
            goal = np.array([np.clip(need[0], *scene.NECK_YAW_RANGE), np.clip(need[1], *scene.NECK_PITCH_RANGE)])
            cmd = cmd + np.clip(goal - cmd, -NECK_SPEED / FPS, NECK_SPEED / FPS)
        d.ctrl[a_yaw], d.ctrl[a_pitch] = cmd

        if ff is not None:
            phase = "ボールを見て位置を測る" if roll is None else "ボールを見て、来る所と時刻を予測する"
            if mode == "look":
                phase = "ボールを見て位置を測る"
            elif mode == "walk":
                c_ = walker.cmd
                phase = f"ボールへ歩いて近づく（前 {c_[0]:+.2f}・横 {c_[1]:+.2f} m/s・回る {c_[2]:+.2f} rad/s）"
            elif mode == "settle":
                phase = "止まって、落ち着くのを待つ"
            elif mode == "crouch":
                phase = "膝を曲げて腰を落とす（蹴る前の立つ姿勢へ）"
            elif mode == "adjust":
                phase = "立つ足を 1 歩動かして、足の置き方と向きを直す"
            elif pre_side:
                phase = "ボールが来るので、先に重心を立つ足へ移して待つ"
            elif plan is not None:
                tk, K = d.time - t_kick, plan["keys"]
                ext_ = plan.get("finish") == "extend"
                phase = ("重心を立つ足へ移す" if tk < K["shift_end"] else "足を上げて後ろへ引く" if tk < K["back_end"] else
                         "振ってボールに当てる" if tk < K["hit"] + 0.05 else "振り抜く" if tk < K["follow_end"] else
                         ("足を伸ばしたまま、片足で立つ" if ext_ else "足を戻して下ろす") if tk < K["return_end"] else
                         ("足を前に下ろす" if ext_ else "足を戻して下ろす") if tk < K["down_end"] else
                         "重心を両足の間へ戻す" if tk < K["end"] else "見送る")
            view.update_scene(d, camera="walk_view" if walk else "kick_view")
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
            dr.text((20, 774), "段階 6：歩いて、止まったボールを蹴る（歩くのは Booster の学習済みの方策）" if walk else
                    "段階 4：立ったまま、止まったボールを蹴る" if roll is None else
                    "段階 5：立ったまま、動いているボールを蹴る", fill=(140, 220, 255), font=f_small)
            if plan is not None and "ball_est" in log:
                lab = "当たる所の予測" if log.get("moving") else "目で測ったボール"
                dr.text((20, 806), f"{lab} ({log['ball_est'][0]:.3f}, {log['ball_est'][1]:.3f}) m　"
                                   f"蹴る足 {'右' if plan['kick'] == 'Right' else '左'}　足を振る向き {log['aim_used_deg']:+.1f}°",
                        fill=(255, 255, 255), font=f_small)
            dr.text((820, 740), f"ボールの速さ {np.linalg.norm(d.qvel[bv:bv + 3]):4.2f} m/s（最高 {log['ball_speed_max']:.2f}）",
                    fill=(255, 255, 255), font=f_small)
            ref = ball_at_contact if ball_at_contact is not None else (np.array(ball_xy) if roll is None else None)
            dr.text((820, 776), f"蹴ってから進んだ距離 {np.hypot(*(bp[:2] - ref)):4.2f} m" if ref is not None else "蹴ってから進んだ距離 －",
                    fill=(255, 255, 255), font=f_small)
            if roll is not None and d.time < roll[0] + 1.5 and d.time >= roll[0]:
                dr.text((20, 846), "ボールを外から転がす", fill=(255, 220, 80), font=f_small)
            dr.text((820, 812), f"視線とボールのずれ {gaze_error(d, m, bp.copy()):4.1f}°", fill=(255, 255, 255), font=f_small)
            ff.stdin.write(np.asarray(frame).tobytes())

    if ff is not None:
        ff.stdin.close()
        ff.wait()
    bp = d.qpos[bq:bq + 2]
    dxy = bp - (ball_at_contact if ball_at_contact is not None else np.array(ball_xy))
    if plan is None:
        log["no_kick"] = True
    log.update(ball_final=bp.round(3).tolist(), travel_m=round(float(np.hypot(*dxy)), 3),
               angle_deg=round(float(np.degrees(np.arctan2(dxy[1], dxy[0]))), 2), aim_deg=aim_deg,
               fell=log["trunk_z_min"] < 0.5)
    log["dir_err_deg"] = round(log["angle_deg"] - aim_deg, 2)
    log["success"] = bool(not log["fell"] and log["contact_t"] is not None and log["travel_m"] >= 3.0
                          and abs(log["dir_err_deg"]) <= 10.0)
    for k_ in ("trunk_z_min", "slip_max", "ball_speed_max"):
        log[k_] = round(log[k_], 3)
    log.pop("phase")
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ball", type=float, nargs=2, default=None, help="ボールの置き場所 x y（省くと TRIALS をすべて）")
    ap.add_argument("--aim", type=float, default=0.0, help="蹴りたい向き（度、+x から左が＋）")
    ap.add_argument("--stage", type=int, default=4, choices=[4, 5, 6],
                    help="4：止まったボール、5：動いているボール、6：歩いて近づいてから止まったボールを蹴る")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--kick", default="right", choices=["right", "left", "auto"], help="段階 6 で蹴る足（auto：ボールのある側の足）")
    ap.add_argument("--mirror", action="store_true", help="段階 6 の置き場所を左右反転する（左足を試す時）")
    ap.add_argument("--out", default=str(ROOT / "out" / "kick"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == 6:
        trials = [(None, tuple(args.ball), "walk")] if args.ball else [(None, (b[0], -b[1]) if args.mirror else b, "walk") for b in WALKS]
    elif args.stage == 4:
        trials = [(None, tuple(args.ball), None)] if args.ball else [(None, b, None) for b in TRIALS]
    else:
        trials = [(name, b0, (t, aim, v)) for name, b0, t, aim, v in ROLLS]
    res = []
    for i, (name, b, roll) in enumerate(trials):
        if roll == "walk":
            r = run(b, args.aim, seconds=22.0, video=out / f"kick_{i}.mp4" if args.video else None, walk=True,
                    kick_foot={"right": "Right", "left": "Left", "auto": None}[args.kick])
        else:
            r = run(b, args.aim, video=out / f"kick_{i}.mp4" if args.video else None, roll=roll)
        r["ball_start"] = list(b)
        if name:
            r["name"] = name
        res.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    json.dump(res, open(out / "results.json", "w"), ensure_ascii=False, indent=1)
    print("成功", sum(r["success"] for r in res), "/", len(res))


if __name__ == "__main__":
    main()
