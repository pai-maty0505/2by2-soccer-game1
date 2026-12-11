"""キーパーの頭脳（K4）：位置取り（keeper1）→ セーブ（keeper2）→ 起き上がり（getup_k3）→ 蹴り出し（clear.py：keeper1 と pass12）をつなぐ。

- 位置取り：ボールと自分のゴールの真ん中を結ぶ線の上、ゴールの真ん中から DEPTH の点へ、ボールの方を向いて動く（keeper1）。
  K2 の学習の場の位置取りの点と同じ決め方（学習は 0.5〜1.2 m）
- セーブ：ボールが SAVE_V より速く、自分のゴールの枠（＋SAVE_Y）へ向かったら、save_lag 秒待ってから keeper2 に替える。目標はその時の位置取りの点のまま
- セーブの終わり：ボールが遅くなった・ゴールから離れていく・ゴールの線を越えた・SAVE_MAX 秒たった
- 倒れたら起き上がりの方策（getup_k3）で起き上がる（セーブの間は倒れてよいので起き上がらない。1.1）。立てた後も GETUP_HOLD 続け、keeper1 でその場に落ち着いて立ってから位置取りへ
- エリアの中でボールが遅ければ、蹴り出す（K3）
ボールの位置・速さは、キーパーの目とカルマンフィルタ（eye.kf）だけを使う。
"""
import os

import numpy as np

import match
import scene
from clear import Clearer, wrap
from keeper import SaveController

DEPTH = 1.0                     # 位置取りの点：ゴールの真ん中からボールの方へ（K2 の学習は 0.5〜1.2 m）。飛び込んで倒れて起き上がる間に、体が前後に 1 m ほど動く。
                                # 0.8 m では後ろのゴールの中へ出た（種 1〜48、getup_k3 で 5/48）。1.0 m で 3/48、1.1 m では前へ出て 6/48（out/eval/keeper_k3_d*）
MIN_X = 0.9                     # 位置取りの点は、ゴールの線からこれだけ前（横の遠くのボールで線の近くに立つと、倒れて起き上がる時にゴールの中へ出た）
SAVE_V = float(os.environ.get("KEEPER_SAVE_V", 1.0))   # ボールがこれより速く自分のゴールへ向かったらセーブ（keeper2）に替える（KEEPER_SAVE_V で替える。比べるため）。
                                # 1.0 では、ゆっくり転がるボールにも keeper2 で足を出して蹴り出したように当て、倒れた（v26 の試合で、セーブの 81 % の後に倒れた）
SAVE_POL = os.environ.get("KEEPER_SAVE_POL", "keeper2")   # セーブの方策（KEEPER_SAVE_POL で替える。keeper3* はシュートの後に倒れると罰を受けて学習したもの）
SAVE_Y = float(os.environ.get("KEEPER_SAVE_Y", 0.5))   # ゴールの線に着く所が、ポストの外のこれだけまでならセーブする
                                # （0.5 では、枠の外へ行くボールにもセーブして寝て倒れた。種 1〜11 のセーブ 87 回のうち 23 回が枠の外へ、うち 21 回倒れた）
SAVE_T = float(os.environ.get("KEEPER_SAVE_T", 0))     # 0 でなければ、ゴールの線に着くまでこれより長くかかるボールにはセーブせず、keeper1 で通り道へ歩いて止める
                                # （線に着くまで 1.5〜4.4 秒かかる 1〜3 m/s のボールにも keeper2 で寝て倒れた）
BLOCK_V = 0.5                   # SAVE_T の時：これより速く自分のゴールの枠へ転がってくるボールは、通り道（ゴールから DEPTH の所）を位置取りの点にする
SAVE_X = 7.0                    # ボールがゴールの線からこれだけ以内の時だけセーブする（keeper2 の学習は 3〜6 m から蹴ったボール。
                                # 蹴り出したボールが向こうの板で跳ね返り、12 m 先から 2 m/s で戻ってきた時にセーブに替えて前へ飛び出し、エリアの外で倒れた。種 18）
SAVE_MAX = 3.0                  # セーブはこれだけで終わる（K2 の学習は、シュートの後 4 秒まで）
SAVE_MIN = 0.4                  # セーブに替えてから、これだけは続ける
SAVE_LAG = 0.15                 # 反応の待ち：シュートを見てから、これだけ位置取りを続けてからセーブに替える（強さを決める数字）。
                                # 速いシュート（shoot_fast1、中央値 9.7 m/s）の時、種 1〜48 で枠へ向かったシュートを止めた割合が
                                # 0 秒 78 %・0.1 秒 66 %・0.15 秒 55 %・0.2 秒 44 %・0.3 秒 31 %（out/eval/keeper_fast_lag*）。1.3 の基準 40〜70 % の真ん中の 0.15 秒にした。
                                # 蹴ってからセーブに替えるまでは約 0.24 秒（人の反応 0.2〜0.3 秒ほど）。shoot1（6.9 m/s）の時は 0.4 秒で 56 % だった
CALM_V = 0.3                    # セーブの後、胴がこれより遅くなってから keeper1 に替える（体を投げ出した勢いのまま替えると、前へ倒れてエリアから出た）
SLOW = 0.3                      # ボールがこれより遅ければ「止まっている」（蹴り出す・セーブを終える）
GETUP_HOLD = 0.3                # 立てた（match.Player と同じ決め方）後も、これだけ起き上がりの方策を続ける（立てた瞬間に替えると、まだ勢いが残っていて倒れ直した。
                                # キーパーの倒れた姿勢 78 個から、3 秒の間に倒れ直したのが 41 → 15 個）
HAND_V = 0.3                    # さらに、胴の速さがこれより遅くなるまで起き上がりの方策を続ける（立てた後 0.3 秒で替えると、まだ 0.3〜0.9 m/s で前へ動いていて、
HAND_MAX = 1.5                  # keeper1 で止まれずに歩いて倒れ、エリアの外へ出た。種 5）。立てた後これだけたったら、遅くなくても替える
STAND = 0.5                     # その後、少なくともこれだけ keeper1 でその場（替えた時の所と向き）に立つ（shoot1 の指令 0 より倒れ直しが少なく、胴も動かない）
STAND_MAX = 3.0                 # 落ち着かなくても、これだけたったら位置取りに替える
STILL_T = 0.5                   # 落ち着いた：この間に胴が STILL_D・STILL_YAW より動かず、上向きが STILL_UP より大きい（足踏みでも 0.1 m ほどは動く）
STILL_D, STILL_YAW, STILL_UP = 0.12, 0.05, 0.97     # 立ち始めの揺れたまま keeper1 に替えると、すぐまた倒れた
POS_STEP, POS_YAW = 0.15, 0.2   # 位置取りの目標は、新しい点がこれだけ（m・rad）ずれた時だけ置き直す。ボールを追って 1 枚ごとに少しずつ動かすと、
                                # keeper1 は足踏みを始める近さ（GO_D 0.1 m）にならないまま体を傾けて前へずれ、倒れてエリアの外へ出た（種 31。学習の目標は飛び飛びに変わる）
RAMP = 1.0                      # keeper1 に替えてからこれだけは、目標を近く（RAMP_D 以内）にしてゆっくり動き出す
RAMP_D = 0.3
KICK_HAND = bool(int(os.environ.get("KEEPER_KICK_HAND", 0)))   # 1：蹴り出しの 1 歩の後に位置取りへ替える時、clear.py の「蹴った後」と同じく keeper1 を初めから
                                # 始め（前の出力は蹴りの方策のもの）、RAMP でゆっくり動き出す。0（v26）は足踏みの位相が蹴る前のまま、すぐゴールの前の点へ歩き出した
                                # （v26 の種 1〜48：蹴り出しの後 3 秒以内に自分だけで倒れた 14 回のうち 6 回は、位置取りに替えて 1〜2.5 秒後）
CLEAR_CALM = tuple(float(x) for x in os.environ.get("KEEPER_CLEAR_CALM", "").split(",") if x)   # 「最短,最長」秒：蹴り出しの 1 歩の後、胴が HAND_V より
                                # 遅くなるまで（最短はこれだけ必ず）その場に立ってから位置取りへ替える（空なら、ボールがエリアを出たらすぐ替える）


class KeeperBrain:
    def __init__(self, m, d, renderer, getup, prefix="", goal_x=-scene.FIELD_X, attack=+1):
        """goal_x：自分のゴールの線の x。attack：相手のゴールの向き（+1・−1）。"""
        shoot_pol = match.load_mean_policy("shoot1", obs=(85, 122))     # Player を作るのに要るだけ（目・首・起き上がりを使う）
        self.eye = match.Player(m, d, shoot_pol, prefix, attack, renderer, getup=getup, shoot=True)
        self.gx, self.ax = goal_x, attack
        self.G = np.array([goal_x, 0.0])
        self.cl = Clearer(m, self.eye, goal_x, attack, match.AREA_D, match.AREA_W, prefix)
        self.walk = self.cl.walk
        self.save = SaveController(m, SAVE_POL, prefix)
        self.save.goal = self.G.copy()
        self.trunk = self.walk.trunk
        self.mode, self.t_mode = "pos", 0.0
        self.P = None
        self.hist, self.t_walk, self.t_stood = [], -1.0, None
        self.save_lag, self.t_seen = SAVE_LAG, None
        self.pos_tgt = None
        self.log = dict(modes=[], saves=[], falls=0, getups=[], stands=[])
        self.keep_falls = False

    # ------------------------------------------------------------------ 決め方
    def pos_point(self, b):
        """位置取りの点と向き：ボールとゴールの真ん中を結ぶ線の上、ゴールの真ん中から DEPTH。"""
        v = b - self.G
        if v[0] * self.ax < 0.3:                                       # ボールがゴールの線の近く・後ろ：ゴールの前に立つ
            v = np.array([self.ax * 0.3, v[1]])
        phi = float(np.arctan2(v[1], v[0]))
        P = self.G + DEPTH * np.array([np.cos(phi), np.sin(phi)])
        if (P[0] - self.gx) * self.ax < MIN_X:
            P[0] = self.gx + self.ax * MIN_X
        return P, phi

    def shot_coming(self):
        kf = self.eye.kf
        if kf.x is None or kf.speed() < SAVE_V:
            return False
        b, v = kf.x[:2], kf.x[3:5]
        if v[0] * self.ax >= 0 or (b[0] - self.gx) * self.ax > SAVE_X:  # ゴールから離れていく・遠い
            return False
        t = (self.gx - b[0]) / v[0]
        if SAVE_T > 0 and t > SAVE_T:                                   # まだ遠い（遅い）：歩いて通り道へ行く（block_point）
            return False
        return t > 0 and abs(b[1] + v[1] * t) < scene.GOAL_Y + SAVE_Y

    def block_point(self):
        """SAVE_T の時：自分のゴールの枠へ転がってくるボールの通り道の、ゴールの線から DEPTH の所（とボールの向き）。なければ None。"""
        kf = self.eye.kf
        if SAVE_T <= 0 or kf.x is None or kf.speed() < BLOCK_V:
            return None
        b, v = kf.x[:2], kf.x[3:5]
        if v[0] * self.ax >= -0.1:
            return None
        t = (self.gx - b[0]) / v[0]
        sp = kf.speed()
        if abs(b[1] + v[1] * t) > scene.GOAL_Y + 0.2 or sp ** 2 / (2 * scene.ROLL_DECEL) < sp * t:   # 枠の外へ・線に着く前に止まる
            return None
        x = self.gx + self.ax * max(DEPTH, MIN_X)
        if (b[0] - x) * self.ax < 0.2:                                  # もう通り過ぎた
            return None
        y = b[1] + v[1] * (x - b[0]) / v[0]
        return np.array([x, float(np.clip(y, -scene.GOAL_Y, scene.GOAL_Y))]), float(np.arctan2(-v[1], -v[0]))

    def set_mode(self, d, mode):
        """動きを替える。足踏みの位相・前の出力は、次の方策へ渡す（keeper2 は keeper1 から学習したので観測の並びが同じ）。"""
        src = self.save if self.mode == "save" else self.walk
        dst = self.save if mode == "save" else self.walk
        if dst is not src:
            dst.last_act, dst.phase, dst.gait = src.last_act.copy(), src.phase, src.gait
        if mode == "clear":
            cl = self.cl
            cl.mode, cl.plan_b, cl.behind, cl.search, cl.t_done = "approach", None, False, None, None
        if mode in ("getup",):
            self.t_stood = None
            self.eye.t_getup, self.eye.get_act = float(d.time), np.zeros_like(self.eye.get_act)
            self.log["falls"] += 1
            if self.keep_falls:                                         # 起き上がりの学習の始めの姿勢に使う（胴の xy は 0 にする）
                q, v = d.qpos[self.eye.q0:self.eye.q0 + 30].copy(), d.qvel[self.eye.v0:self.eye.v0 + 29].copy()
                q[:2] = 0.0
                self.log.setdefault("fall_states", []).append(dict(qpos=np.round(q, 5).tolist(), qvel=np.round(v, 4).tolist(), after=self.mode))
        if KICK_HAND and self.mode == "clear" and mode == "pos" and self.cl.mode == "after":
            if self.cl.t_done is None:                                  # 蹴った直後（clear.py の「蹴った後」がまだ動いていない）
                self.walk.reset()
                self.walk.last_act = getattr(self.cl, "hand_from", self.cl.kick).last_act.copy()   # 寄って蹴る方策（CLEAR_APP）で蹴った時はその方策から
            self.walk.set_target(*self.cl.hand_target(d))
            self.t_walk = float(d.time)
        self.mode, self.t_mode = mode, float(d.time)
        self.pos_tgt = None
        x, y = self.walk.pose(d)[0]
        self.log["modes"].append((round(float(d.time), 2), mode, round(float((x - self.gx) * self.ax), 2), round(float(y), 2)))   # 時刻・動き・胴の所（ゴールの線から前・横）

    # ------------------------------------------------------------------ 1 枚ごと（1/50 秒）
    def think(self, d):
        """目で見て、動きを決める（1 枚ごと）。"""
        eye, kf, t = self.eye, self.eye.kf, float(d.time)
        eye.see(d)
        eye.look_around(d)
        down = eye.is_down(d)
        if self.mode == "getup":
            if self.t_stood is None and d.qpos[eye.q0 + 2] > 0.58 and float(d.xmat[self.trunk][8]) > 0.9 and np.linalg.norm(d.qvel[eye.v0:eye.v0 + 3]) < 1.2:
                self.t_stood = t
                self.log["getups"].append(round(t - self.t_mode, 2))
            slow = np.linalg.norm(d.qvel[eye.v0:eye.v0 + 2]) < HAND_V
            if self.t_stood is not None and t - self.t_stood >= GETUP_HOLD and (slow or t - self.t_stood >= HAND_MAX):
                self.walk.reset()
                p, yaw = self.walk.pose(d)
                self.walk.set_target(p[0], p[1], yaw)
                self.hist = []
                self.set_mode(d, "stand")
            return
        if self.mode == "stand":
            p, yaw = self.walk.pose(d)
            self.hist = [h for h in self.hist if h[0] >= t - STILL_T - 1e-6] + [(t, p.copy(), yaw, float(d.xmat[self.trunk][8]))]
            h0 = self.hist[0]
            still = (t - self.t_mode >= max(STAND, STILL_T) and np.linalg.norm(p - h0[1]) < STILL_D and abs(wrap(yaw - h0[2])) < STILL_YAW
                     and min(h[3] for h in self.hist) > STILL_UP)
            if down:
                self.set_mode(d, "getup")
            elif still or t - self.t_mode > STAND_MAX:
                self.log["stands"].append(round(t - self.t_mode, 2))
                self.t_walk = t
                self.set_mode(d, "pos")
            return
        if self.mode == "save":
            b = kf.x[:2] if kf.x is not None else None
            dt = t - self.t_mode
            over = (dt > SAVE_MAX or kf.x is None or kf.speed() < SLOW or kf.x[3] * self.ax > 0.2
                    or (b[0] - self.gx) * self.ax < -scene.BALL_R)
            calm = np.linalg.norm(d.qvel[eye.v0:eye.v0 + 2]) < CALM_V and float(d.xmat[self.trunk][8]) > 0.9
            if dt > SAVE_MIN and over and (down or calm or dt > SAVE_MAX):
                self.log["saves"][-1]["t_end"] = round(t, 2)
                self.set_mode(d, "getup" if down else "pos")
            return
        if down:
            self.set_mode(d, "getup")
            return
        if kf.x is None or kf.speed() < SAVE_V:                         # シュートが終わったら、待ちを数え直す
            self.t_seen = None
        if self.shot_coming():
            if self.t_seen is None:
                self.t_seen = t
                self.log.setdefault("seen", []).append(round(t, 2))
        if self.shot_coming() and t - self.t_seen >= self.save_lag - 1e-6:
            self.t_seen = None
            self.P = self.pos_point(kf.x[:2])
            self.log["saves"].append(dict(t=round(t, 2), ball=np.round(kf.x[:2], 2).tolist(), v=np.round(kf.x[3:5], 2).tolist()))
            self.set_mode(d, "save")
            return
        if kf.x is not None and self.cl.in_area(kf.x[:2]) and kf.speed() < SLOW:
            if self.mode != "clear":
                self.set_mode(d, "clear")
        elif self.mode == "clear" and self.cl.mode not in ("kick", "app") and not self.calming(d):   # 寄って蹴る方策は、蹴った後に自分で止まるまで続ける
            self.set_mode(d, "pos")

    def calming(self, d):
        """蹴り出しの 1 歩の後、まだ勢いが残っていてその場に立っている間（KEEPER_CLEAR_CALM）。"""
        cl = self.cl
        if not CLEAR_CALM or cl.mode != "after" or not cl.log["hands"]:
            return False
        dt = float(d.time) - cl.log["hands"][-1]["t"]
        slow = np.linalg.norm(d.qvel[self.eye.v0:self.eye.v0 + 2]) < HAND_V
        return dt < CLEAR_CALM[1] and not (slow and dt >= CLEAR_CALM[0])

    # ------------------------------------------------------------------ 0.02 秒ごと
    def act(self, d):
        """関節の目標を出す（0.02 秒ごと）。"""
        kf = self.eye.kf
        if self.mode == "getup":
            self.eye.getup_step(d)
        elif self.mode == "save":
            P, phi = self.P
            self.save.set_target(P[0], P[1], phi)
            self.save.set_ball(kf.x[:2], kf.x[3:5])
            self.save.act_step(d)
        elif self.mode == "clear":
            self.cl.step(d)
        elif self.mode == "stand":
            self.walk.act_step(d)
        else:                                                           # 位置取り
            if kf.x is None:
                p, yaw = self.walk.pose(d)
                self.walk.set_target(p[0], p[1], yaw)
            else:
                P, phi = self.block_point() or self.pos_point(kf.x[:2])
                if self.pos_tgt is None or np.linalg.norm(P - self.pos_tgt[0]) > POS_STEP or abs(wrap(phi - self.pos_tgt[1])) > POS_YAW:
                    self.pos_tgt = (P, phi)
                self.cl.go(d, *self.pos_tgt, lim=RAMP_D if float(d.time) - self.t_walk < RAMP else None)
            self.walk.act_step(d)
