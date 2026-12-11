"""段階 1〜3（易しい順）：立ったままの Booster T1 が、首（足りなければ腰）でボールを目（ステレオカメラ）で追う。

追い方は 3 つ（--method）：
  center        段階 1：画像の中でボールが真ん中から何画素ずれているかだけを見て、首を動かす（距離は使わない）。
                  画素のずれ → 視線を回す向き（回転）→ 首の 2 関節の角度の変化、をヤコビアンで解く
  center_waist  段階 2：段階 1 に加えて、首の左右が動ける範囲（±90°）の端に近づいたら、腰も回す
  stereo        段階 3：左右の目の視差でボールの位置（部屋の座標）を測り、カルマンフィルタで速さも推定して
                  遅れの分だけ先を予測し、その点を見る首の角度を式で解く（逆運動学）。首の左右の端に近づいたら腰も回す
どれも 30 Hz。目で見た結果は 1 フレーム遅れて使う。目の位置・向きは関節の角度から順運動学で求め、
シミュレーターの正解のボールの位置は、比べるための記録にだけ使う。
立っている間は、足首で踏ん張って重心を両足の真上に保つ（balance.py）。
ボールは、決まった時刻に外から蹴る（速度を与える。--scenario で場面を選ぶ）。そのあとは転がり・跳ね返りとも物理のまま。
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import balance  # noqa: E402
import posture  # noqa: E402
import scene  # noqa: E402

ROOT = scene.ROOT
FPS = 50                       # ZED の 2K の撮影枚数として 1 秒に 50 枚（2026-11-05 ユーザー）。毎枚カルマンフィルタの観測に使う
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
METHODS = {"center": "段階 1：画像の真ん中に合わせる",
           "center_waist": "段階 2：画像の真ん中に合わせる＋腰",
           "stereo": "段階 3：距離を測り先を予測する＋腰"}

# 外からボールを蹴る（--scenario）。(時刻, 狙う所 (x, y), 速さ, 動画に出す名前)
#   速さが None：狙う所でちょうど止まる速さ（転がりの減速 ROLL_DECEL から √(2 a d)）
#   速さが数：その速さで狙う所の向きへ蹴る（板で跳ね返る）
R_AROUND = 1.6
_ar = lambda deg: (R_AROUND * np.cos(np.radians(deg)), R_AROUND * np.sin(np.radians(deg)))
SCENARIOS = {
    "front": dict(ball=(2.6, 1.2), pen=scene.PEN, camera="overview", seconds=28.0, kicks=[
        (2.0, (2.6, -1.4), None, "横へ転がす（2.6 m 先）"),
        (6.0, (0.9, -0.3), None, "手前へ転がす（0.9 m 先で止まる）"),
        (10.5, (5.0, 1.0), 3.0, "速く奥へ（板で跳ね返る）"),
        (16.0, (1.0, -2.5), 3.0, "右へ速く（板で跳ね返る）"),
        (22.0, (0.7, 1.0), None, "左手前へ（1.2 m 先で止まる）"),
    ]),
    "near": dict(ball=(2.0, 0.6), pen=scene.PEN, camera="overview", seconds=28.0, kicks=[
        (2.0, (0.33, -0.05), None, "足元へ転がす"),
        (6.5, (0.45, 0.45), None, "左の足元へ"),
        (10.0, (1.6, 0.2), None, "少し前へ戻す"),
        (13.0, (1.2, -2.5), 3.2, "前を右へ速く横切る（板で跳ね返る）"),
        (18.0, (0.35, 0.1), None, "足元へ"),
        (22.0, (4.5, -1.0), 3.0, "奥へ速く（板で跳ね返る）"),
    ]),
    "around": dict(ball=_ar(0), pen=scene.PEN_AROUND, camera="overview_around", seconds=30.0, kicks=[
        (2.0, _ar(70), None, "左へ"),
        (5.0, _ar(130), None, "左後ろへ"),
        (8.0, _ar(155), None, "さらに後ろへ（首と腰で 155°）"),
        (11.5, _ar(80), None, "左へ戻す"),
        (14.5, _ar(0), None, "前へ戻す"),
        (17.5, _ar(-70), None, "右へ"),
        (20.5, _ar(-130), None, "右後ろへ"),
        (23.5, _ar(-155), None, "さらに後ろへ（首と腰で 155°）"),
        (27.0, _ar(-60), None, "右前へ戻す"),
    ]),
}
SIG0, SIG2 = 0.004, 0.0005      # 目で測った位置の誤差（obs_sigma）。14 m 先まで測った値（logs/match/eye_accuracy.py）
FULL_DISC = 0.75               # 橙色の塊の面積が、外接円のこの割合より小さければ、一部が隠れていると見なす
LATENCY = 1.0 / FPS            # 画像を撮ってから首へ指令が届くまで（1 フレーム）
NECK_SPEED = 6.0               # 首の指令の速さの上限（rad/s）
CENTER_GAIN = 1.0              # 段階 1・2：1 フレームで、ずれの何割を直すか（0.3〜1.5 を比べて決めた）
WAIST_SPEED = 0.8              # 腰の指令の速さの上限（rad/s）
NECK_SOFT_YAW = 1.25           # 首がこれより横を向く必要があれば、残りを腰のひねりで補う（首の端は ±1.57）
WAIST_MAX = 1.5                # 腰のひねりの上限（関節の端は ±1.57）
NECK_SOFT_PITCH = 1.0          # 段階 3：首がこれより下を向く必要があれば、残りを股関節での前かがみで補う（首の端は 1.22）
BEND_MAX = 0.8                 # 前かがみ（胴の前への傾き）の上限（rad）
BEND_SPEED = 0.6               # 前かがみの速さの上限（rad/s）
KF_HOLD = 0.3                  # 距離を測れない間も、この秒数までは予測で追う
WAIST_SIGN = -1.0              # T1 の腰の関節は脚の側を回す：指令 +w で胴（首の付け根）が −w 向く
VIDEO_W, VIDEO_H = 1600, 900    # 動画の大きさ
PITCH0 = 0.35                  # 首の上下の初めの角度（20° 下向き）


class Eyes:
    """ステレオカメラ：ボールを見つけて、画像の位置と、部屋の座標の位置を返す。"""
    pick = None                                                    # eye2：ロボットの候補（find_robots）から相手を選ぶ関数。None なら find_robot

    def __init__(self, m, prefix="", renderer=None, opp_hue=None):
        self.m = m
        self.opp_hue = opp_hue                                     # 相手のロボットの色相（OpenCV の 0〜179）。None なら探さない
        self.r = renderer or mujoco.Renderer(m, scene.EYE_H, scene.EYE_W)
        self.cam = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, prefix + n) for n in ("left_eye", "right_eye")}
        self.f = (scene.EYE_H / 2) / np.tan(np.radians(scene.EYE_FOVY) / 2)
        self.cx, self.cy = (scene.EYE_W - 1) / 2, (scene.EYE_H - 1) / 2   # 画素の番号で見た画像の真ん中

    def look(self, d):
        imgs = {}
        for n in ("left_eye", "right_eye"):
            self.r.update_scene(d, camera=self.cam[n])
            imgs[n] = self.r.render().copy()
        det = {n: self.find_ball(imgs[n]) for n in imgs}
        out = {"imgs": imgs, "det": det, "pos": None, "ray": None, "opp": None}
        if self.opp_hue is not None:                                # pick（eye2）：候補をすべて出して、頭脳が選ぶ
            out["opp"] = self.find_robot(d, imgs) if self.pick is None else self.pick(self.find_robots(d, imgs))
        dl, dr = det["left_eye"], det["right_eye"]
        if dl is None and dr is None:
            return out
        # 視線の向き（両目の真ん中から見たボールの向き）：両方に映っていれば画素の平均、片方だけならその目
        c = self.cam["left_eye"]
        R = d.cam_xmat[c].reshape(3, 3)
        if dl is not None and dr is not None:
            u = 0.5 * (dl[0] + dr[0])
            v = 0.5 * (dl[1] + dr[1])
        else:
            u, v = (dl or dr)[:2]
        ray = R @ np.array([(u - self.cx) / self.f, -(v - self.cy) / self.f, -1.0])
        out["ray"] = ray / np.linalg.norm(ray)
        out["pix"] = (u, v)
        if dl is None or dr is None or not (dl[3] and dr[3]):      # 一部が隠れた・画像の端で切れたボールは、中心がずれるので距離を測らない
            return out
        # ボールは跳ねず床の上を転がるので、それぞれの目からボールへの線と、ボールの中心の高さの面の交点で測る（遠くでも視差より正確）
        pts = []
        for n, det_ in (("left_eye", dl), ("right_eye", dr)):
            ci = self.cam[n]
            Ri = d.cam_xmat[ci].reshape(3, 3)
            ri = Ri @ np.array([(det_[0] - self.cx) / self.f, -(det_[1] - self.cy) / self.f, -1.0])
            if ri[2] < -1e-3:
                pts.append(d.cam_xpos[ci] + (scene.BALL_R - d.cam_xpos[ci][2]) / ri[2] * ri)
        if not pts:
            return out
        out["pos"] = np.mean(pts, axis=0)
        return out

    def find_robot(self, d, imgs):
        """相手のロボット（チームの色の一番大きい塊）の位置（部屋の座標）を、左右の目の視差で測る。"""
        cs = []
        for n in ("left_eye", "right_eye"):
            hsv = cv2.cvtColor(imgs[n], cv2.COLOR_RGB2HSV)
            mask = cv2.inRange(hsv, (self.opp_hue - 6, 90, 40), (self.opp_hue + 6, 255, 255))
            k, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not k:
                return None
            c = max(k, key=cv2.contourArea)
            if cv2.contourArea(c) < 60:
                return None
            x, y, w, h = cv2.boundingRect(c)
            cs.append((x + w / 2, y + h / 2))
        disp = cs[0][0] - cs[1][0]
        if disp < 1.0:
            return None
        c = self.cam["left_eye"]
        Z = self.f * scene.EYE_BASELINE / disp
        p_cam = np.array([(cs[0][0] - self.cx) * Z / self.f, -(0.5 * (cs[0][1] + cs[1][1]) - self.cy) * Z / self.f, -Z])
        return d.cam_xpos[c] + d.cam_xmat[c].reshape(3, 3) @ p_cam

    def find_robots(self, d, imgs, min_area=60):
        """eye2：相手の色の塊を左右の目で組にして、ロボットの候補をすべて返す（find_robot は、左右の目でそれぞれ一番大きい塊を使うので、
        相手のキーパーも同じ色の時に左右で別のロボットを選んだり、画像の端で切れた近いロボットの真ん中がずれたりした。issue #7）。
        組にするのは、上下の位置と大きさが近い塊。距離（視差）は、左右とも画像の端で切れていない縁で測る。
        返すもの：[(部屋の座標の位置, 塊の上の縁の高さ（切れていれば None）, 塊の大きさ)]。位置の高さは塊の真ん中の高さ。"""
        H, W = imgs["left_eye"].shape[:2]
        bl = {}
        for n in ("left_eye", "right_eye"):
            hsv = cv2.cvtColor(imgs[n], cv2.COLOR_RGB2HSV)
            mask = cv2.inRange(hsv, (self.opp_hue - 6, 90, 40), (self.opp_hue + 6, 255, 255))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))   # 腕・胴・腿の間のすき間をつなぐ
            k, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            bl[n] = [(*cv2.boundingRect(c), cv2.contourArea(c)) for c in k if cv2.contourArea(c) >= min_area]
        c = self.cam["left_eye"]
        R, o = d.cam_xmat[c].reshape(3, 3), d.cam_xpos[c]
        pairs = []
        for xl, yl, wl, hl, al in bl["left_eye"]:
            for xr, yr, wr, hr, ar in bl["right_eye"]:
                oy = min(yl + hl, yr + hr) - max(yl, yr)
                if oy < 0.7 * max(hl, hr) or min(al, ar) < 0.5 * max(al, ar):
                    continue
                cut_l = min(xl, xr) <= 1                                    # 左の縁が画像の端で切れている
                cut_r = max(xl + wl, xr + wr) >= W - 2
                if not cut_l and not cut_r:
                    disp, u = (xl + wl / 2) - (xr + wr / 2), xl + wl / 2
                elif not cut_l:
                    disp, u = xl - xr, xl + wl / 2
                elif not cut_r:
                    disp, u = (xl + wl) - (xr + wr), xl + wl / 2
                else:
                    continue
                if disp < 1.0:
                    continue
                Z = self.f * scene.EYE_BASELINE / disp
                v = 0.5 * (yl + hl / 2 + yr + hr / 2)
                p = o + R @ np.array([(u - self.cx) * Z / self.f, -(v - self.cy) * Z / self.f, -Z])
                top = None
                if min(yl, yr) > 1:                                         # 上の縁が切れていない
                    vt = 0.5 * (yl + yr)
                    top = float((o + R @ np.array([(u - self.cx) * Z / self.f, -(vt - self.cy) * Z / self.f, -Z]))[2])
                sc_ = (abs(hl - hr) + abs(yl - yr)) / max(hl, hr) + abs(al - ar) / max(al, ar)   # 似ていない度合い
                pairs.append(dict(il=(xl, yl), ir=(xr, yr), a=min(al, ar), s=sc_, p=p, top=top))
        best_l, best_r = {}, {}                                             # 左右どちらから見ても、いちばん似ている組だけ残す
        for q in pairs:
            if q["s"] < best_l.get(q["il"], (9e9,))[0]:
                best_l[q["il"]] = (q["s"], id(q))
            if q["s"] < best_r.get(q["ir"], (9e9,))[0]:
                best_r[q["ir"]] = (q["s"], id(q))
        keep = [q for q in pairs if best_l[q["il"]][1] == id(q) and best_r[q["ir"]][1] == id(q)]
        keep.sort(key=lambda q: -q["a"])
        return [(q["p"], q["top"], q["a"]) for q in keep]

    @staticmethod
    def find_ball(img):
        """橙色の画素の一番大きい塊を、ボールとする。光が強く当たって黄色く白飛びした所が塊の中の穴になるので、
        輪郭の内側を塗りつぶしてから中心を出す（穴があると中心が暗い側へずれる）。"""
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, (3, 110, 70), (32, 255, 255))
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            return None
        c = max(cs, key=cv2.contourArea)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, [c], -1, 255, thickness=cv2.FILLED)
        mo = cv2.moments(filled, binaryImage=True)
        if mo["m00"] < 12:
            return None
        (ex, ey), er = cv2.minEnclosingCircle(c)
        h, w = mask.shape
        whole = (mo["m00"] >= FULL_DISC * np.pi * er ** 2 and 2 < ex - er and ex + er < w - 3 and 2 < ey - er and ey + er < h - 3)
        return mo["m10"] / mo["m00"], mo["m01"] / mo["m00"], float(np.sqrt(mo["m00"] / np.pi)), whole


class BallFilter:
    """ボールのカルマンフィルタ（位置・速さ）。目の測った位置を、撮った 1 枚ごとに観測として入れる。

    床の上のボールは、進む向きと逆に一定の減速 scene.ROLL_DECEL で遅くなる（滑らず転がる）。
    足や板に当たると速さが急に変わる。予測と 2 枚続けて大きく外れたら当たったと見なし、速さをほぼ測り直す。ボールは跳ねない。"""
    Q = 0.5                                                  # 減速の式に入らない加速度のばらつき（m/s²）
    GATE = 25.0                                              # 予測との差（標準偏差で 5 倍）。これを超えた観測は当たった時の候補
    HOLD = 0.4                                               # 測れない間、減速の式で進めるのはこの秒数まで
    sliding = False

    def __init__(self):
        self.x = None
        self.P = np.eye(6)
        self.t = None
        self.outliers = 0
        self.hits = 0
        self.t_obs = None

    def decel(self):
        return scene.ROLL_DECEL

    @staticmethod
    def advance(p, v, dt, a):
        """床の上で dt 秒進める：減速 a で止まるまで。"""
        sp = float(np.linalg.norm(v[:2]))
        if sp < 1e-6:
            return p.copy(), np.zeros_like(v)
        tau = min(dt, sp / a)
        vh = v[:2] / sp
        p2, v2 = p.copy(), v.copy()
        p2[:2] = p[:2] + vh * (sp * tau - 0.5 * a * tau ** 2)
        v2[:2] = vh * (sp - a * tau)
        return p2, v2

    def predict(self, t):
        if self.x is None:
            return
        dt = t - self.t
        if dt <= 0:
            return
        if self.t_obs is not None and t - self.t_obs > self.HOLD:   # しばらく測れていない：見えない所で何かに当たったかもしれないので、それ以上進めない
            self.x[3:] = 0.0
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        G = np.vstack([np.eye(3) * dt ** 2 / 2, np.eye(3) * dt])
        p, v = self.x[:3], self.x[3:]
        p2, v2 = self.advance(p, v, dt, self.decel())
        p2[2], v2[2] = p[2], 0.0
        self.x = np.concatenate([p2, v2])
        self.P = F @ self.P @ F.T + G @ G.T * self.Q ** 2
        self.t = t

    def update(self, t, z, dist):
        if self.x is None:
            self.x = np.concatenate([z, np.zeros(3)])
            self.P = np.diag([0.05, 0.05, 0.05, 1, 1, 1]) ** 2
            self.t = self.t_obs = t
            return
        self.predict(t)
        self.t_obs = t
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        sig = obs_sigma(dist)
        S = H @ self.P @ H.T + np.eye(3) * sig ** 2
        e = z - H @ self.x
        if e @ np.linalg.solve(S, e) > self.GATE:            # 予測から大きく外れた観測
            self.outliers += 1
            if self.outliers < 2:                            # 1 枚だけなら見間違いかもしれないので使わない
                return
            self.P[3:, 3:] = np.eye(3) * 6.0 ** 2            # 当たった：速さを測り直す
            self.P[:3, :3] += np.eye(3) * max(sig, 0.03) ** 2
            self.hits += 1
            S = H @ self.P @ H.T + np.eye(3) * sig ** 2
        self.outliers = 0
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H @ self.x)
        self.P = (np.eye(6) - K @ H) @ self.P

    def ahead(self, t):
        """t の時刻のボールの位置（減速の式で進める）。"""
        p, v = self.x[:3].copy(), self.x[3:].copy()
        left = max(t - self.t, 0.0)
        return self.advance(p, v, left, scene.ROLL_DECEL)[0]

    def path(self, horizon=4.0, dt=0.02):
        """今から dt 秒ごとの (時刻, 位置, 速さ) の列（床の上の 2 次元）。"""
        p, v = self.x[:3].copy(), self.x[3:].copy()
        out = []
        for i in range(int(horizon / dt) + 1):
            out.append((i * dt, p[:2].copy(), v[:2].copy()))
            p, v = self.advance(p, v, dt, scene.ROLL_DECEL)
        return out

    def speed(self):
        return float(np.linalg.norm(self.x[3:5]))

    def rest(self):
        """このまま止まる所（床の上の 2 次元）。"""
        return self.ahead(self.t + 20.0)[:2]


def obs_sigma(dist):
    """目で測った位置の誤差（m）：遠いほど大きい（距離の 2 乗に比例）。logs/match/eye_accuracy.py で測った値。"""
    return SIG0 + SIG2 * dist ** 2


def neck_ik(d, m, p, prefix=""):
    """部屋の座標の点 p を、両目の真ん中の視線が通るような首の角度（左右 ψ・上下 θ）。限りでは切らない。
    T1 の首は、左右の軸の 6.185 cm 上に上下の軸がある。目は上下の軸から見て前へ・上へずれている。"""
    tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + scene.TORSO)
    q = d.xmat[tb].reshape(3, 3).T @ (p - d.xpos[tb]) - scene.NECK_YAW_POS   # 首の左右の軸から見た点（胴の座標）
    psi = np.arctan2(q[1], q[0])
    r = np.hypot(q[0], q[1])
    qz = q[2] - scene.NECK_PITCH_UP
    rho = np.hypot(r, qz)
    theta = np.arcsin(np.clip(scene.EYE_POS[2] / rho, -1, 1)) - np.arctan2(qz, r)
    return psi, theta


def center_step(d, m, ray, gain):
    """段階 1・2：視線（両目の真ん中の向き）を、ボールへの向き ray へ回すための首の 2 関節の角度の変化。
    回したい回転（ω）と、首の 2 関節の回転軸（ヤコビアンの列）から、最小二乗で解く。"""
    cl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "left_eye")
    fwd = -d.cam_xmat[cl].reshape(3, 3)[:, 2]
    axis = np.cross(fwd, ray)
    s = np.linalg.norm(axis)
    if s < 1e-9:
        return np.zeros(2)
    ang = np.arctan2(s, fwd @ ray)
    omega = gain * ang * axis / s                           # 視線を回したい回転（部屋の座標）
    J = np.stack([d.xaxis[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
                  for n in (scene.NECK_YAW, scene.NECK_PITCH)], axis=1)   # 首の 2 関節の回転軸
    return np.linalg.lstsq(J, omega, rcond=None)[0]


def assist(w, need, lo, hi, band):
    """首に要る角度 need が [lo, hi] を超えた分だけ、腰の指令 w を動かす。余裕が band 以上あれば腰を戻す（行ったり来たりを防ぐ）。"""
    if need > hi:
        return w + 0.5 * (need - hi)
    if need < lo:
        return w + 0.5 * (need - lo)
    if w > 0:
        return w + 0.5 * min(0.0, need - (hi - band))
    if w < 0:
        return w + 0.5 * max(0.0, need - (lo + band))
    return w


def trunk_twist(d, m):
    """足（両足の向きの平均）から見た、胴の向き（左が＋、rad）。"""
    yaw = lambda b: np.arctan2(d.xmat[b][3], d.xmat[b][0])
    fl, fr = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in scene.FEET)
    tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, scene.TORSO)
    feet = np.arctan2(np.sin(yaw(fl)) + np.sin(yaw(fr)), np.cos(yaw(fl)) + np.cos(yaw(fr)))
    return float(np.angle(np.exp(1j * (yaw(tb) - feet))))


def trunk_tilt(d, m):
    """胴の前への傾き（rad、前が＋）。胴の前向きの軸が水平からどれだけ下がったか。"""
    tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, scene.TORSO)
    fx = d.xmat[tb].reshape(3, 3)[:, 0]
    return float(np.arcsin(np.clip(-fx[2], -1, 1)))


def gaze_error(d, m, p_true):
    """両目の真ん中の視線と、ボールの本当の中心との角度（度）。"""
    cl, cr = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, n) for n in ("left_eye", "right_eye"))
    o = 0.5 * (d.cam_xpos[cl] + d.cam_xpos[cr])
    fwd = -d.cam_xmat[cl].reshape(3, 3)[:, 2]
    v = p_true - o
    return float(np.degrees(np.arccos(np.clip(fwd @ v / np.linalg.norm(v), -1, 1))))


def overlay_eye(img, det, label, font):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    w, h = im.size
    dr.line([(w / 2 - 14, h / 2), (w / 2 + 14, h / 2)], fill=(255, 255, 255), width=2)
    dr.line([(w / 2, h / 2 - 14), (w / 2, h / 2 + 14)], fill=(255, 255, 255), width=2)
    if det is not None:
        u, v, rr = det[:3]
        rr = max(rr, 6)
        dr.ellipse([u - rr - 4, v - rr - 4, u + rr + 4, v + rr + 4], outline=(0, 230, 255), width=3)
    dr.rectangle([0, 0, w, 34], fill=(0, 0, 0))
    dr.text((8, 2), label, fill=(255, 255, 255), font=font)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=list(METHODS), default="stereo")
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="front")
    ap.add_argument("--seconds", type=float, default=None, help="省くと場面ごとの長さ")
    ap.add_argument("--out", default=None, help="書き出すフォルダ（省くと out/track_<method>）")
    ap.add_argument("--gain", type=float, default=CENTER_GAIN, help="段階 1・2：1 フレームで、ずれの何割を直すか")
    ap.add_argument("--no-video", action="store_true", help="動画を作らない（数字だけ測る）")
    args = ap.parse_args()
    use_waist = args.method in ("center_waist", "stereo")

    sc = SCENARIOS[args.scenario]
    seconds = args.seconds or sc["seconds"]
    spec, m = scene.build(ball_pos=sc["ball"], pen=sc["pen"])
    d = mujoco.MjData(m)
    qpos, ctrl = scene.stand_state(m)
    d.qpos[:] = qpos
    bq = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")]
    bv = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")]
    d.qpos[bq:bq + 3] = [sc["ball"][0], sc["ball"][1], scene.BALL_R]
    d.ctrl[:] = ctrl
    act = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    a_yaw, a_pitch, a_waist = act(scene.NECK_YAW), act(scene.NECK_PITCH), act(scene.WAIST)
    d.ctrl[a_pitch] = PITCH0
    mujoco.mj_forward(m, d)
    bal = balance.AnkleBalance(m, d.ctrl.copy())
    use_bend = args.method == "stereo"
    if use_bend:                         # 段階 3：股関節での前かがみ（重心を足の真上に残す姿勢の表）と、立った脚の重力補償
        bend_table = posture.BendTable(m, qpos)
        grav = posture.StandGravity(m)
        leg_pitch = {j: [act(f"{s}_{j}") for s in ("Left", "Right")] for j in posture.PITCH_JOINTS}
        leg_roll = [act(f"{s}_{j}") for s in ("Left", "Right") for j in ("Hip_Roll", "Ankle_Roll")]

    def set_legs(phi):
        """前かがみ φ の脚の目標に、重さで関節がたわまない分を足して、足首の踏ん張りの基準にもする。"""
        base = {a: v for j, v in zip(posture.PITCH_JOINTS, bend_table.joints(phi)) for a in leg_pitch[j]}
        base.update({a: ctrl[a] for a in leg_roll})
        off = grav.offsets(d)
        for a, v in base.items():
            d.ctrl[a] = bal.ctrl0[a] = v + off.get(a, 0.0)

    eyes = Eyes(m)
    view = mujoco.Renderer(m, 720, 1280)
    face = mujoco.Renderer(m, 240, 320)
    kf = BallFilter()
    f_big = ImageFont.truetype(FONT, 30, index=0)
    f_small = ImageFont.truetype(FONT, 20, index=0)

    out = Path(args.out or ROOT / "out" / f"track_{args.method}_{args.scenario}")
    out.mkdir(parents=True, exist_ok=True)
    ff = None if args.no_video else subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VIDEO_W}x{VIDEO_H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                           str(out / "video.mp4")], stdin=subprocess.PIPE)

    cmd = np.array([0.0, PITCH0])    # 首の左右・上下の指令
    waist = 0.0                      # 胴のひねり（左が＋）。関節の指令は WAIST_SIGN を掛ける
    bend = 0.0                       # 股関節での前かがみ（胴の前への傾き、rad）
    pending = []                     # 目で見た結果は 1 フレーム遅れて使える
    last_seen, search_t0 = -1.0, None
    kicks = list(sc["kicks"])
    kick_label, kick_until = "", -1.0
    log = []
    for k in range(int(seconds * FPS)):
        t_frame = k / FPS
        while d.time < t_frame - 1e-9:
            if kicks and d.time >= kicks[0][0]:
                _, aim, speed, kick_label = kicks.pop(0)
                dv = np.array(aim) - d.qpos[bq:bq + 2]
                dist = float(np.linalg.norm(dv))
                speed = np.sqrt(2 * scene.ROLL_DECEL * dist) if speed is None else speed
                v = dv / max(dist, 1e-6) * speed
                d.qvel[bv:bv + 3] = [v[0], v[1], 0.0]
                d.qvel[bv + 3:bv + 6] = [-v[1] / scene.BALL_R, v[0] / scene.BALL_R, 0.0]   # 転がる回転もそろえる
                kick_until = d.time + 1.5
            if use_bend:
                set_legs(bend)
            bal(d)
            scene.step(m, d)

        # 1) 目で見る（結果は次のフレームで使う）
        seen = eyes.look(d)
        pending.append((d.time, seen))
        t_use, use = pending.pop(0) if len(pending) > 1 else (None, None)

        # 2) 見えたかどうか・推定
        if use is not None and use["ray"] is not None:
            last_seen, search_t0 = t_use, None
            if args.method == "stereo" and use["pos"] is not None:
                dist = float(np.linalg.norm(use["pos"] - d.cam_xpos[eyes.cam["left_eye"]]))
                kf.update(t_use, use["pos"], dist)

        # 3) 首（と腰）の指令
        mode = "追う"
        if last_seen >= 0 and d.time - last_seen < 0.8:
            if d.time - last_seen > 0.1:
                mode = "見失い：予測で追う" if args.method == "stereo" else "見失い：止まって待つ"
            have_pos = use is not None and use["pos"] is not None
            have_ray = use is not None and use["ray"] is not None
            if args.method == "stereo" and kf.x is not None and (have_pos or (not have_ray and d.time - kf.t < KF_HOLD)):
                need = np.array(neck_ik(d, m, kf.ahead(d.time + LATENCY + 0.05)))
            elif have_ray:             # 段階 1・2。段階 3 でも、片目にしか映らず距離を測れない時は画像のずれで追う
                need = cmd + center_step(d, m, use["ray"], args.gain)
                if args.method == "stereo":
                    mode = "距離なし：画像のずれで追う"
            else:
                need = cmd.copy()
            if use_waist:              # 首の左右の端を超える分を腰へ（胴が回れば、次のフレームの首の分が自然に減る）
                wgoal = np.clip(assist(waist, need[0], -NECK_SOFT_YAW, NECK_SOFT_YAW, 0.3), -WAIST_MAX, WAIST_MAX)
                waist = waist + np.clip(wgoal - waist, -WAIST_SPEED / FPS, WAIST_SPEED / FPS)
            if use_bend:               # 首の下向きの端を超える分を、股関節での前かがみへ
                bgoal = np.clip(assist(bend, need[1], -np.inf, NECK_SOFT_PITCH, 0.2), 0.0, BEND_MAX)
                bend = bend + np.clip(bgoal - bend, -BEND_SPEED / FPS, BEND_SPEED / FPS)
            goal = np.array([np.clip(need[0], *scene.NECK_YAW_RANGE), np.clip(need[1], *scene.NECK_PITCH_RANGE)])
        else:
            mode = "探す"
            search_t0 = d.time if search_t0 is None else search_t0
            s = d.time - search_t0
            goal = np.array([1.3 * np.sin(1.2 * s), PITCH0 + 0.2 * np.sin(0.5 * s)])
            bend = max(0.0, bend - BEND_SPEED / FPS)
        cmd = cmd + np.clip(goal - cmd, -NECK_SPEED / FPS, NECK_SPEED / FPS)
        d.ctrl[a_yaw], d.ctrl[a_pitch] = cmd
        d.ctrl[a_waist] = WAIST_SIGN * waist

        # 4) 記録
        p_true = d.qpos[bq:bq + 3].copy()
        err = gaze_error(d, m, p_true)
        pix_err = None
        if seen["det"]["left_eye"] is not None:          # 左目の画像で、見つけた中心と本当の中心を写した位置のずれ（記録用）
            cl = eyes.cam["left_eye"]
            pc = d.cam_xmat[cl].reshape(3, 3).T @ (p_true - d.cam_xpos[cl])
            if pc[2] < -1e-3:
                u_t = eyes.cx + eyes.f * pc[0] / -pc[2]
                v_t = eyes.cy - eyes.f * pc[1] / -pc[2]
                pix_err = float(np.hypot(seen["det"]["left_eye"][0] - u_t, seen["det"]["left_eye"][1] - v_t))
        need_true = neck_ik(d, m, p_true)                  # 首だけで見られる所にボールがあるか（記録用。正解の位置を使う）
        reach = bool(scene.NECK_YAW_RANGE[0] <= need_true[0] <= scene.NECK_YAW_RANGE[1]
                     and scene.NECK_PITCH_RANGE[0] <= need_true[1] <= scene.NECK_PITCH_RANGE[1])
        twist = trunk_twist(d, m)                          # 足から見た胴のひねり（左が＋）
        tilt = trunk_tilt(d, m)                            # 胴の前への傾き（前かがみ）
        reach_body = bool(abs(need_true[0] + twist) <= scene.NECK_YAW_RANGE[1] + WAIST_MAX
                          and scene.NECK_PITCH_RANGE[0] <= need_true[1] <= scene.NECK_PITCH_RANGE[1])
        # 体をまっすぐ正面に向けた時に要る首の角度で、どこで補う所にボールがあるかを分ける（記録用）
        yaw_up, pitch_up = need_true[0] + twist, need_true[1] + tilt
        if abs(yaw_up) <= scene.NECK_YAW_RANGE[1] and pitch_up <= scene.NECK_PITCH_RANGE[1]:
            zone = "neck"
        elif pitch_up > scene.NECK_PITCH_RANGE[1]:
            zone = "bend" if pitch_up <= scene.NECK_PITCH_RANGE[1] + BEND_MAX else "none"
        else:
            zone = "waist" if abs(yaw_up) <= scene.NECK_YAW_RANGE[1] + WAIST_MAX else "none"
        est_err = float(np.linalg.norm(seen["pos"] - p_true)) if seen["pos"] is not None else None
        dist_true = float(np.linalg.norm(p_true - d.cam_xpos[eyes.cam["left_eye"]]))
        log.append(dict(t=round(d.time, 3), gaze_err_deg=round(err, 2), est_err_m=None if est_err is None else round(est_err, 4),
                        dist_true=round(dist_true, 3), reach=reach, reach_body=reach_body, zone=zone, tilt=round(float(tilt), 3), twist=round(float(twist), 3), pix_err=None if pix_err is None else round(pix_err, 2), seen=seen["ray"] is not None, mode=mode,
                        neck=[round(float(x), 3) for x in cmd], waist=round(float(waist), 3), bend=round(float(bend), 3),
                        ball=[round(float(x), 3) for x in p_true], trunk_z=round(float(d.qpos[2]), 3)))

        # 5) 動画の 1 枚
        if ff is None:
            continue
        # 並べ方（1600 × 900）：全体の映像（1280 × 720）には何も重ねない。右の列に左目・右目・顔、下の帯に文字
        view.update_scene(d, camera=sc["camera"])
        frame = Image.new("RGB", (VIDEO_W, VIDEO_H), (0, 0, 0))
        frame.paste(Image.fromarray(view.render()), (0, 0))
        face.update_scene(d, camera="face")
        dist_txt = f"距離 {np.linalg.norm(seen['pos'] - d.cam_xpos[eyes.cam['left_eye']]):.2f} m（正解 {dist_true:.2f}）" \
            if seen["pos"] is not None else "距離 －"
        if args.method != "stereo":
            dist_txt = f"（距離は使わない）正解の距離 {dist_true:.2f} m"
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
        dr.text((20, 728), f"{d.time:5.1f} 秒　{mode}", fill=(255, 255, 255), font=f_big)
        dr.text((20, 774), METHODS[args.method], fill=(140, 220, 255), font=f_small)
        dr.text((20, 806), dist_txt, fill=(255, 255, 255), font=f_small)
        if d.time < kick_until:
            dr.text((20, 846), f"ボールを外から蹴る：{kick_label}", fill=(255, 220, 80), font=f_small)
        dr.text((820, 740), f"視線とボールのずれ {err:4.1f}°", fill=(255, 255, 255), font=f_small)
        dr.text((820, 776), f"首 左右 {np.degrees(cmd[0]):+5.0f}°　上下 {np.degrees(cmd[1]):+5.0f}°（下が＋）",
                fill=(255, 255, 255), font=f_small)
        dr.text((820, 812), f"腰 ひねり {np.degrees(waist):+5.0f}°（左が＋）　前かがみ {np.degrees(bend):3.0f}°",
                fill=(255, 255, 255), font=f_small)
        ff.stdin.write(np.asarray(frame).tobytes())

    if ff is not None:
        ff.stdin.close()
        ff.wait()
    errs = np.array([r["gaze_err_deg"] for r in log if r["t"] >= 1.0])   # 最初の 1 秒（見つけて首を向けるまで）は除く
    e_in = np.array([r["gaze_err_deg"] for r in log if r["t"] >= 1.0 and r["reach"]])
    e_out = np.array([r["gaze_err_deg"] for r in log if r["t"] >= 1.0 and not r["reach"]])
    e_body = np.array([r["gaze_err_deg"] for r in log if r["t"] >= 1.0 and not r["reach"] and r["reach_body"]])
    ests = np.array([r["est_err_m"] for r in log if r["est_err_m"] is not None])
    summary = dict(
        method=args.method, scenario=args.scenario, frames=len(log), seen_ratio=round(float(np.mean([r["seen"] for r in log])), 3),
        gaze_err_mean=round(float(errs.mean()), 2), gaze_err_p95=round(float(np.percentile(errs, 95)), 2),
        gaze_err_max=round(float(errs.max()), 2),
        reach_ratio=round(len(e_in) / len(errs), 3),
        pix_err_mean=round(float(np.mean([r["pix_err"] for r in log if r["pix_err"] is not None])), 2),
        pix_err_p95=round(float(np.percentile([r["pix_err"] for r in log if r["pix_err"] is not None], 95)), 2),
        in_reach_mean=round(float(e_in.mean()), 2), in_reach_p95=round(float(np.percentile(e_in, 95)), 2),
        in_reach_max=round(float(e_in.max()), 2),
        out_reach_frames=len(e_out), out_reach_mean=round(float(e_out.mean()), 2) if len(e_out) else None,
        needs_waist_frames=len(e_body), needs_waist_mean=round(float(e_body.mean()), 2) if len(e_body) else None,
        needs_waist_p95=round(float(np.percentile(e_body, 95)), 2) if len(e_body) else None,
        body_out_frames=sum(1 for r in log if r["t"] >= 1.0 and not r["reach_body"]),
        zones={z: dict(frames=len(v), mean=round(float(np.mean(v)), 2), p95=round(float(np.percentile(v, 95)), 2),
                       max=round(float(np.max(v)), 2))
               for z in ("neck", "waist", "bend", "none")
               for v in [[r["gaze_err_deg"] for r in log if r["t"] >= 1.0 and r["zone"] == z]] if v},
        gain=args.gain if args.method != "stereo" else None,
        est_err_mean_cm=round(float(ests.mean() * 100), 2) if len(ests) else None,
        waist_max_deg=round(float(np.degrees(max(abs(r["waist"]) for r in log))), 1),
        bend_max_deg=round(float(np.degrees(max(r["bend"] for r in log))), 1),
        no_dist_frames=sum(1 for r in log if r["mode"].startswith("距離なし")),
        trunk_z_min=min(r["trunk_z"] for r in log))
    json.dump(dict(summary=summary, log=log), open(out / "log.json", "w"), ensure_ascii=False, indent=0)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
