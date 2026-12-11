"""キーパーの蹴り出し（K3）：自分のキーパーエリアの中で止まったボールを、エリアの外へ蹴り出す頭脳。学習はしない。

1. 寄る（keeper1、keeper.KeeperController）：ボールの後ろの「蹴る立ち位置」へ、蹴る向きを向いて動いて止まる。
   立ち位置は pass12 の学習の置き方と同じ：ボールが胴の前 BX・蹴る足の線（横 FOOT_Y）に来る所。
   蹴る向きは相手のゴールの真ん中へ。立ち位置がエリアの外になる時は、向きを横へ回して、エリアの中に立てる向きにする。
   キーパーがボールより前にいる時は、ボールに当たらないように、ボールの斜め後ろを回ってから立ち位置へ行く。
2. 蹴る（pass12、biped-pass-shoot の止まって蹴る方策）：その場で足踏みし、学習と同じ決め方で蹴る 1 歩を決めて蹴る。
   足踏みの間は、ボールが立ち位置に来るように前・横・向きを少しだけ直す（学習の範囲の中）。
ボールの位置は、キーパーの目とカルマンフィルタで測ったもの（eye.kf）だけを使う。
"""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

import match
from keeper import KeeperController

_spec = importlib.util.spec_from_file_location("approach_cmd", Path(__file__).resolve().parent / "learn" / "approach_cmd.py")
ac = importlib.util.module_from_spec(_spec)                         # 寄って蹴る指令の式（学習と同じファイル）
_spec.loader.exec_module(ac)

BX = float(os.environ.get("CLEAR_BX", 0.30))   # 蹴る時、胴からボールまでの前の間合い（pass12 の学習の ball_x 0.15〜0.45 の真ん中。CLEAR_BX で替える。比べるため）
BX_WAIT = 0.50                  # 寄って止まる所の間合い。足踏みの間に前へ出て、蹴る 1 歩の真ん中で BX にする（ボールのすぐ前で長く足踏みすると足が当たった）
FOOT_Y = match.SHOOT["foot_y"]  # 股関節の横の位置
VT = float(os.environ.get("CLEAR_VT", 5.0))   # 蹴ったボールの速さの目標（pass12 の学習の範囲 1.5〜6.5 m/s。CLEAR_VT で替える。比べるため）
KICK = os.environ.get("CLEAR_KICK", "pass12")  # 止まって蹴る方策（CLEAR_KICK で替える。比べるため）
MARGIN = 0.15                   # 立ち位置は、エリアの縁からこれだけ内側
AIM_TRY = (0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75)   # 相手のゴールの向きから回してみる角度（度）
REACH_D, REACH_YAW = 0.06, 0.10  # 立ち位置に着いた（keeper1 が止まる近さより少し広い）
GO_ROUND = (-0.40, -0.15)       # 胴がボールよりこれ（蹴る向きで）より後ろへ来たら立ち位置へ向かい、これより前へ出たら斜め後ろを回り直す
CLEAR_R = 0.65                  # 寄る道がボールにこれより近づくなら、ボールの横の点（CLEAR_R + 0.15）を通る
YAW_STEP = 0.45                 # keeper1 に渡す向きの差の上限（学習の目標は ±0.5 rad）。大きい時は先にその場で回る
TURN_D = 0.2                    # その場で回る間も、目標の位置は w の方へこれだけ以内に置く（今の所にすると、回る間のずれがそのまま残り、
                                # 位置取りのまま横へ 1.5 m 滑ってエリアの外へ出た。種 31）
TURN_RESET = 0.5                # 回る間の目標から、これだけ離れたら置き直す
REL_LO, REL_HI = (-0.6, -1.2), (0.5, 1.2)   # keeper1 に渡す目標の、胴から見た前後・横の範囲（学習の目標は前後 ±0.6・横 ±1.5 m）。遠い所へは少しずつ近づく。
                                              # 後ろは 0.25 m まで（0.5 m だと後ろ向きに約 1.5 m/s で歩いて倒れた）
LOST = 1.0                      # ボールがこれだけ見えなければ、その場で回って探す（首だけでは後ろが見えない）
KICK_LEAD = float(os.environ.get("CLEAR_LEAD", 1.6))   # 蹴る 1 歩の始まりまで、これだけ足踏みする（pass12 の学習の kick_lead。CLEAR_LEAD で替える。素早く蹴る方策と比べるため）
SHOW = float(os.environ.get("CLEAR_SHOW", 0.75))   # 蹴る 1 歩の始まりのこれだけ前から、ボールを観測に入れる（学習の place_lead。pass12〜kick_stand4 は 0.6〜0.9 秒）
AFTER = float(os.environ.get("CLEAR_AFTER_T", 0.6))   # 蹴る 1 歩の終わりから、これだけ蹴りの方策で足踏みしてから止まる（学習では、蹴る 1 歩の後 1.0 秒は同じ指令）
HAND = set(os.environ.get("CLEAR_HAND", "").split(","))   # keeper1 への渡し方（比べるため）。""：今の所で止まる。calm：胴が HAND_V より遅くなるまで蹴りの方策で足踏みを続ける。
                                # ahead：止まる所を、胴の進む向きの前（速さ × AHEAD_T、長くて AHEAD_MAX）に置く（蹴った勢いを、前へ足を出して受け止める）
HAND_V, HAND_MAX = 0.2, 2.0     # calm：これより遅くなったら渡す。遅くならなくても、AFTER の後これだけで渡す
AHEAD_T, AHEAD_MAX = 0.5, 0.4   # ahead
MIRROR = bool(int(os.environ.get("CLEAR_MIRROR", 0)))   # 1：右足で蹴る時は足踏みの位相を 0.5 から始める（左足で蹴る時のちょうど鏡写し）。0 は左右とも 0 から始め、
                                # 右足の時だけ最初の 1 歩で近くのボールに触れた（kick_stand5・足踏み 0.5 秒の種 1〜48 で 7 回。左足は 0 回）
POST0 = 0.25                    # post0：蹴る 1 歩の終わりからこれだけ後は、蹴りの観測を 0（学習の「蹴る予定がない」）にする。学習ではボールは当てて 2 秒で片付き、
                                # 板で跳ね返って戻ることもない（calm で蹴りの方策のまま足踏みを続けると、当てて 1〜2 秒後に 13/48 倒れた）
START_V = float(os.environ.get("CLEAR_START_V", 99))   # 胴がこれより遅くなってから蹴ると決める（試合では寄った勢いのまま 0.6〜1.0 m/s で蹴り始め、
                                # 蹴った直後に倒れた。kick_stand5・足踏み 0.5 秒。助走なしの蹴りの試験では、当てた時 0.3 m/s ほど）
WALK = bool(int(os.environ.get("CLEAR_WALK", 0)))   # 1：止まらずに、歩く勢いのまま蹴る（kick_walk1。歩いて 0〜0.8 m/s で蹴り、蹴った後は惰性で進んでから
                                # 少しずつ止まる練習をした）。蹴る線の上を立ち位置へ歩いて来ていれば、着く前に蹴ると決める
WALK_V = 0.8                    # 蹴る前に歩く速さの指令の上限（kick_walk1 の学習の kick_vx 0〜0.8）
WALK_D = 0.5                    # 蹴る線の上で、立ち位置のこれだけ手前から蹴ると決めてよい
WALK_LAT, WALK_YAW = 0.05, 0.12   # その時の、蹴る線からの横のずれ（m）と向きのずれ（rad）の上限
WALK_HOLD = 0.3                 # 蹴る 1 歩の後、同じ指令をこれだけ続ける（惰性で進む。学習の kick_hold 0.2〜1.0 秒）
WALK_RAMP = 1.0                 # その後、速さの指令を 0 へ、床に着いている割合を WALK_DUTY へ、これだけかけて少しずつ変える（学習の brake_ramp 0.8〜1.2 秒）
WALK_DUTY = float(os.environ.get("CLEAR_WALK_DUTY", 0.6))                # 止まる時の床に着いている割合（学習の brake_duty）
WALK_POST = bool(int(os.environ.get("CLEAR_WALK_POST", 1)))   # 0：蹴った後は蹴りの方策で止まらず、AFTER 秒で keeper1 へ渡す（HAND の渡し方）。蹴りの方策のまま
                                # 止まると、助走なしの試験で蹴って 1.6〜2.3 秒後に横へ流れて倒れた（kick_walk1：42/48。渡すと 2/48）
DEBUG = int(os.environ.get("CLEAR_DEBUG", 0))                # 0 以外：この枚数ごとに寄る様子を出す（調べるため）
APP = os.environ.get("CLEAR_APP", "")   # 寄って蹴る方策（kick_app1 など。2026-12-08）。あれば、止まったボールが APP_D m 以内になったら、keeper1 から替えて、
                                # 寄るところから蹴るまでをこの方策でする（学習と同じ式 approach_cmd で歩く指令と蹴る 1 歩を決める）
APP_D = 2.5                     # 学習のボールの距離 0.6〜2.5 m
APP_AIM = 0.6                   # 蹴る向きは、胴からボールへの向きから ±これだけ（学習は ±0.7 rad）
APP_LEAD = 0.5                  # 蹴る 1 歩の始まりまでの最短（学習は 0.3〜0.8 秒）
APP_HOLD = 0.6                  # 蹴る 1 歩の後、同じ指令を続ける（学習は 0.2〜1.0 秒）。その後 APP_RAMP 秒かけて止まり、keeper1 へ渡す
APP_RAMP = 1.0                  # 学習の brake_ramp 0.8〜1.2 秒
APP_HAND = float(os.environ.get("CLEAR_APP_HAND", 0)) or None   # 秒：蹴る 1 歩の終わりからこれだけで keeper1 へ渡す（kick_walk1 の CLEAR_WALK_POST=0 と同じ。
                                # 方策のまま止まると、蹴って 0.3〜0.7 秒後から沈んで倒れた：kick_app1 の種 1〜48 で 46/48）。なければ止まるまで方策のまま
APP_V = float(os.environ.get("CLEAR_APP_V", 0)) or None   # m/s：替えてよくなっても、胴がこれより速ければ keeper1 でその場に止まってから替える。学習の始めは
                                # 止まった keeper1 の構え・立ち姿勢だけ（回り込む途中の 0.65〜1.06 m/s で替えると、蹴る 1 歩の前に倒れた：種 1〜48 で 8 回）。なければすぐ替える
APP_NEAR = bool(int(os.environ.get("CLEAR_APP_NEAR", 0)))   # 1：plan の向きがボールへの向きから遠い時、近い向き（±APP_AIM の端）で蹴ってよい（app_ready）
APP_KICKED_V = 1.0              # 蹴る 1 歩の 0.3 秒前から後に、目で見たボールがこれより速くなったら「当てた」
ROLL_DECEL = match.scene.ROLL_DECEL   # ボールの転がりの減速（m/s²。当てた後の観測を作る）
APP_LOST = 2.0                  # 寄る間にボールがこれだけ見えなければ、keeper1 へ戻して探す
RETRY = 0.8                     # 蹴った後もボールがエリアの中なら、これだけ待って寄り直す


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def ang_obs(kick):
    """斜めに蹴る方策（kick_ang1〜）か：蹴る予定の観測の最後に、狙う向きを胴の正面からどれだけ回すか（rad、左が +）を渡す。
    立ち位置と向きは、胴の向き（狙う向き − その角）で決める（学習ではボールは胴の正面の向きの所に置いた）。"""
    return bool(json.loads((match.ROOT / "models" / kick / "config.json").read_text())["env"].get("kick_ang_obs", False))


class KickController(match.ShootController):
    """pass12：shoot1 と同じ観測に、蹴ったボールの速さの目標（1 個）を足したもの。"""
    def __init__(self, m, prefix="", kick=None):
        kick = kick or KICK                                          # 方策の名前（なければ CLEAR_KICK。キッカーだけ斜めに蹴る方策にする時に渡す）
        self.ang_obs = ang_obs(kick)
        self.n_extra = 10 + self.ang_obs
        super().__init__(m, match.load_mean_policy(kick, obs=(86 + self.ang_obs, 123 + self.ang_obs)), prefix)
        self.kobs = np.zeros(self.n_extra, np.float32)
        self.s_perm, self.s_sign = np.r_[self.s_perm, len(self.s_perm)], np.r_[self.s_sign, 1.0]
        if self.ang_obs:                                                  # 斜めに蹴る向きは、左右で符号が変わる
            self.s_perm, self.s_sign = np.r_[self.s_perm, len(self.s_perm)], np.r_[self.s_sign, -1.0]
        self.duty = match.SHOOT["duty"]

    def obs(self, d):
        o = super().obs(d)
        o[74] = self.duty                                            # 床に着いている割合（止まる時は学習の brake と同じく少しずつ上げる）
        return o


class AppKickController(KickController):
    """寄って蹴る方策（approach_env）：pass12 の観測（速さの目標まで）に、ドリブルと同じ並びの 7 個（ボールの位置・速さ・蹴る向きとのずれ・0）を足したもの。"""
    def __init__(self, m, prefix, name):
        self.ang_obs, self.n_extra = False, 10
        match.ShootController.__init__(self, m, match.load_mean_policy(name, obs=(86 + match.dc.N_DB, 123 + match.dc.N_DB)), prefix)
        self.kobs = np.zeros(self.n_extra, np.float32)
        self.s_perm, self.s_sign = np.r_[self.s_perm, len(self.s_perm)], np.r_[self.s_sign, 1.0]
        n = len(self.s_perm)
        self.s_perm_db, self.s_sign_db = np.r_[self.s_perm, n + np.arange(match.dc.N_DB)], np.r_[self.s_sign, match.dc.DB_SIGN]
        self.db_policy, self.db_on = self.policy, True
        self.duty = match.SHOOT["duty"]


class Clearer:
    def __init__(self, m, eye, goal_x, attack_x, area_d, area_w, prefix="", kick=None, bx=None):
        """eye：目とカルマンフィルタ（match.Player）。goal_x：自分のゴールの線の x。attack_x：相手のゴールの向き（+1・−1）。"""
        self.m, self.eye, self.gx, self.ax, self.area_d, self.area_w = m, eye, goal_x, attack_x, area_d, area_w
        self.walk = KeeperController(m, "keeper1", prefix)
        self.kick = KickController(m, prefix, kick)
        self.bx = BX if bx is None else bx                           # 蹴る時の、胴からボールまでの前の間合い
        self.start_v = START_V                                       # 胴がこれより遅くなってから蹴ると決める（歩く勢いのまま蹴る時も）
        self.walk_start = WALK                                       # 歩く勢いのまま蹴る（CLEAR_WALK）。False なら立ち位置で止まってから蹴る
        self.app_lim = None                                          # 立ち位置へ寄る時、keeper1 の目標を今の所からこれだけ以内にする（ゆっくり寄る）
        self.app = AppKickController(m, prefix, APP) if APP else None   # 寄って蹴る方策（CLEAR_APP）
        self.hand_from = self.kick                                   # keeper1 へ渡す時に、前の出力を受け継ぐ方策
        self.walk.engage()
        self.mode, self.side, self.a, self.plan_b = "approach", 0, 0.0, None
        self.ang = 0.0                                               # 狙う向き self.a を、胴の正面からこれだけ回す（斜めに蹴る。胴の向きは self.a − self.ang）
        self.search, self.behind = None, False
        self.k_start = self.k_end = None
        self.t_kick_end = self.t_done = None
        self.log = dict(kicks=[], aims=[], hands=[])

    # ------------------------------------------------------------------ 決め方
    def in_area(self, p, margin=0.0):
        x = (p[0] - self.gx) * self.ax
        return margin <= x <= self.area_d - margin and abs(p[1]) <= self.area_w - margin

    def spot(self, b, a, side):
        u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        lat = FOOT_Y if side == 0 else -FOOT_Y                   # 左足（side 0）はボールが胴の左に来る
        return b - BX_WAIT * u - lat * n

    def plan(self, b, p):
        """蹴る向き・蹴る足：相手のゴールの真ん中へ。立ち位置がエリアの中に入る向きのうち、一番近いもの。"""
        a0 = float(np.arctan2(-b[1], -self.gx - b[0]))              # 相手のゴールの線は x = −gx
        for da in np.radians(AIM_TRY):
            a = a0 + da
            n = np.array([-np.sin(a), np.cos(a)])
            side = 0 if (p - b) @ n < 0 else 1                       # ボールが胴の左に来る側なら左足
            for s in (side, 1 - side):
                if self.in_area(self.spot(b, a, s), MARGIN):
                    return a, s
        return a0, 0

    def avoid(self, p, b, w):
        """p から w へまっすぐ行くとボールに近づきすぎるなら、ボールの横（p の側）の点を先に通る。"""
        v = w - p
        L = float(np.linalg.norm(v))
        if L < 1e-6:
            return w
        e = v / L
        s_ = float(np.clip((b - p) @ e, 0.0, L))
        if np.linalg.norm(p + s_ * e - b) >= CLEAR_R or np.linalg.norm(w - b) < CLEAR_R:
            return w
        perp = np.array([-e[1], e[0]])
        if (p - b) @ perp < 0:
            perp = -perp
        return b + (CLEAR_R + 0.15) * perp

    def go(self, d, w, a, lim=None):
        """keeper1 に目標を渡す。向きの差が YAW_STEP より大きければ、その場で YAW_STEP ずつ回ってから動く（学習の範囲の中に保つ）。
        lim：目標を今の所からこれだけ以内にする（ゆっくり動き出す時）。"""
        p, yaw = self.walk.pose(d)
        e = wrap(a - yaw)
        if abs(e) > YAW_STEP + 0.05:
            t = self.walk.target
            if t is None or abs(wrap(t[2] - yaw)) < 0.1 or np.linalg.norm(t[:2] - p) > TURN_RESET:
                q = self.toward(p, yaw, w, TURN_D)
                self.walk.set_target(q[0], q[1], yaw + np.sign(e) * YAW_STEP)
        else:
            q = self.toward(p, yaw, w, lim)
            self.walk.set_target(q[0], q[1], a)

    @staticmethod
    def toward(p, yaw, w, lim=None):
        """今の所 p から目標 w へ向かう点（胴から見て REL_LO〜REL_HI の中、lim があればその距離以内）。"""
        cy, sy = np.cos(yaw), np.sin(yaw)
        v = w - p
        r = np.clip([cy * v[0] + sy * v[1], -sy * v[0] + cy * v[1]], REL_LO, REL_HI)
        if lim is not None and np.linalg.norm(r) > lim:
            r = r * lim / np.linalg.norm(r)
        return p + np.array([cy * r[0] - sy * r[1], sy * r[0] + cy * r[1]])

    def clip_area(self, w):
        lo = np.array([min(self.gx, self.gx + self.ax * self.area_d), -self.area_w]) + MARGIN
        hi = np.array([max(self.gx, self.gx + self.ax * self.area_d), self.area_w]) - MARGIN
        return np.clip(w, lo, hi)

    # ------------------------------------------------------------------ 0.02 秒ごと
    def step(self, d):
        """0.02 秒ごとに呼ぶ。関節の目標を出す。"""
        kf = self.eye.kf
        t = float(d.time)
        if (kf.x is None or t - self.eye.last_seen > LOST) and self.mode not in ("kick", "app"):   # 見えない：その場で左へ 0.5 rad ずつ回って探す
            p, yaw = self.walk.pose(d)
            if self.search is None or abs(wrap(self.search[2] - yaw)) < 0.1:
                self.search = np.array([p[0], p[1], yaw + 0.5])
            self.walk.set_target(*self.search)
            self.walk.act_step(d)
            return
        self.search = None
        b = kf.x[:2].copy()
        p, yaw = self.walk.pose(d)
        if self.mode == "approach" and self.app_ready(b, p):
            if APP_V is not None and np.linalg.norm(d.qvel[self.walk.base_v:self.walk.base_v + 2]) >= APP_V:
                if self.walk.target is None or np.linalg.norm(self.walk.target[:2] - p) > 0.3:   # その場で止まる（止まる所は一度だけ決める）
                    self.walk.set_target(p[0], p[1], yaw)
                self.walk.act_step(d)
                return
            self.start_app(d, b, p)
        if self.mode == "app":
            self.app_step(d, b)
            return
        if self.mode == "approach":
            if self.plan_b is None or np.linalg.norm(b - self.plan_b) > 0.10:   # ボールが動いたら決め直す
                self.a, self.side = self.plan(b, p)
                self.plan_b = b.copy()
                self.log["aims"].append(dict(t=round(t, 2), aim=round(float(np.degrees(self.a)), 1), side="左右"[self.side], ball=np.round(b, 2).tolist()))
            a = self.a - self.ang                                    # 胴の向き（斜めに蹴らなければ狙う向き）
            u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
            S = self.spot(self.plan_b, a, self.side)
            along = float((p - b) @ u)
            if along < GO_ROUND[0]:
                self.behind = True
            elif along > GO_ROUND[1]:
                self.behind = False
            if not self.behind:                                      # ボールより前にいる：斜め後ろを回る
                s = 1.0 if (p - b) @ n >= 0 else -1.0
                w = self.clip_area(b - 0.7 * u + s * 0.5 * n)
            else:
                w = S
            w = self.clip_area(self.avoid(p, b, w)) if np.linalg.norm(w - S) > 1e-9 else self.avoid(p, b, w)
            self.go(d, w, a, self.app_lim)
            self.walk.act_step(d)
            r = self.walk.rel(d)
            if DEBUG and int(round(t / 0.02)) % DEBUG == 0:
                print(f"[寄] {t:5.2f} 胴 {np.round(p, 2)} 向き {np.degrees(yaw):6.1f} ボール {np.round(b, 2)} 目標 {np.round(w, 2)} 立ち位置 {np.round(S, 2)}"
                      f" 狙い {np.degrees(a):5.1f} 前 {(p - b) @ u:5.2f} 残り {np.round(r, 2)} 足踏み {self.walk.gait:.0f}", flush=True)
            if (self.behind and np.linalg.norm(r[:2]) < REACH_D and abs(r[2]) < REACH_YAW and kf.speed() < 0.1
                    and np.linalg.norm(d.qvel[self.walk.base_v:self.walk.base_v + 2]) < self.start_v):
                self.start_kick(d)
            elif self.walk_start and self.behind and kf.speed() < 0.1:
                cy, sy = np.cos(yaw), np.sin(yaw)
                rb = np.array([cy * (b - p)[0] + sy * (b - p)[1], -sy * (b - p)[0] + cy * (b - p)[1]])
                lat = FOOT_Y if self.side == 0 else -FOOT_Y
                v = d.qvel[self.walk.base_v:self.walk.base_v + 2]
                if (abs(rb[1] - lat) < WALK_LAT and abs(wrap(a - yaw)) < WALK_YAW and BX_WAIT - REACH_D <= rb[0] <= BX_WAIT + WALK_D
                        and np.linalg.norm(v) < self.start_v):
                    v0 = max(float(cy * v[0] + sy * v[1]), 0.25)
                    half = (1 - match.SHOOT["duty"]) / (2 * self.kick.freq)
                    self.start_kick(d, lead=float(np.clip((rb[0] - self.bx) / v0 - half, KICK_LEAD, 1.6)))
            return
        if self.mode == "kick":
            self.kick_step(d, b)
            return
        # 蹴った後：止まって立つ。ボールがまだエリアの中で止まっていれば、寄り直す
        if self.t_done is None:
            self.t_done = t
            self.walk.set_target(*self.hand_target(d))
            self.walk.reset()
            self.walk.last_act = self.hand_from.last_act.copy()
        self.walk.act_step(d)
        if t - self.t_done > RETRY and self.in_area(b) and kf.speed() < 0.1:
            self.mode, self.plan_b, self.t_done, self.behind = "approach", None, None, False

    # ------------------------------------------------------------------ 寄って蹴る方策（CLEAR_APP）
    def app_ready(self, b, p):
        """寄って蹴る方策に替えてよいか：ボールが止まっていて APP_D m 以内、plan の蹴る向きが胴からボールへの向きから ±APP_AIM の中
        （外なら keeper1 でボールの後ろへ回ってから替える。向きを寄せると、自分のゴールへ蹴り込んだ：種 1〜48 で 3 回）。"""
        if self.app is None or self.eye.kf.speed() >= 0.1 or np.linalg.norm(b - p) >= APP_D:
            return False
        a0, _ = self.plan(b, p)
        br = float(np.arctan2(*(b - p)[::-1]))
        self.app_a = a0
        if abs(wrap(a0 - br)) <= APP_AIM:
            return True
        if not APP_NEAR:
            return False
        # APP_NEAR：ボールへの向きから ±APP_AIM の端のうち plan の向きに近い方が、相手のゴールの向きから AIM_TRY の範囲（±75°）の中で、
        # 自分のゴールへ向かわなければ、その向きで蹴る（回り込まない。keeper1 で回り込む途中に倒れた：種 1〜48 で 4 回）
        a = br + float(np.sign(wrap(a0 - br))) * APP_AIM
        goal = float(np.arctan2(-b[1], -self.gx - b[0]))
        ok = getattr(self, "aim_ok", None)
        if abs(wrap(a - goal)) <= np.radians(max(AIM_TRY)) and (ok(b, a) if ok else np.cos(a) * self.ax > -0.5):
            self.app_a = a
            return True
        return False

    def start_app(self, d, b, p):
        """keeper1 から寄って蹴る方策へ替える。蹴る向きは app_ready で決めた plan の向き（決めたまま）。"""
        self.a = self.app_a
        k = self.app
        k.phase, k.last_act, k.cmd, k.duty = 0.0, self.walk.last_act.copy(), np.zeros(3), match.SHOOT["duty"]
        self.k_start = self.k_end = self.t_kick_end = None
        self.app_vx, self.app_hit, self.mode, self.hand_from = 0.0, None, "app", k
        self.log["aims"].append(dict(t=round(float(d.time), 2), aim=round(float(np.degrees(self.a)), 1), app=True, ball=np.round(b, 2).tolist()))

    def app_step(self, d, b):
        """学習（approach_env）と同じ決め方：式で歩く指令を作り、蹴る 1 歩の真ん中でボールがよい所に来るなら蹴る 1 歩を決める。"""
        k, t, kf = self.app, float(d.time), self.eye.kf
        p, yaw = self.walk.pose(d)
        cy, sy = np.cos(yaw), np.sin(yaw)
        to = lambda v: np.array([cy * v[0] + sy * v[1], -sy * v[0] + cy * v[1]])
        bw = kf.x[3:5].copy()
        if self.app_hit is not None:                                 # 当てた 0.1 秒後からは、ボールがまっすぐ転がり続けたとして観測を作る（学習の場には板がない。
            if t < self.app_hit + 0.1:                               #  板で跳ね返ってこちらへ来るボールを見せると、蹴った後に倒れた：sim2sim_approach.py で 24/30 → 0/30）
                self.app_b0 = (b.copy(), bw.copy(), t)
            else:
                b0, w0, t0 = self.app_b0
                sp = float(np.hypot(*w0))
                s_ = max(sp - ROLL_DECEL * (t - t0), 0.0)
                u = w0 / max(sp, 1e-9)
                b, bw = b0 + u * (sp ** 2 - s_ ** 2) / (2 * ROLL_DECEL), u * s_
        rel, bv = to(b - p), to(bw)
        e = float(wrap(self.a - yaw))
        cmd, side = ac.approach_command(e, rel)
        f, du = k.freq, match.SHOOT["duty"]
        if self.k_start is None:                                     # 寄る：蹴る 1 歩を決めてよいか
            if t - self.eye.last_seen > APP_LOST:                    # 見失った：keeper1 へ戻して探す
                self.hand(d)
                return
            ph = (k.phase + (0.0 if side == 0 else 0.5)) % 1.0
            delta = (du - ph) % 1.0
            extra = np.ceil(max(APP_LEAD * f - delta, 0.0))
            t_start = t + (delta + extra) / f
            t_mid = t_start - t + (1 - du) / (2 * f)
            if ac.kick_ok(e, rel, int(side), cmd[0], t_mid):
                self.side, self.k_start, self.k_end, self.app_vx = int(side), t_start, t_start + (1 - du) / f, float(cmd[0])
                self.log["kicks"].append(dict(t=round(t, 2), side="左右"[self.side], aim=round(float(np.degrees(self.a)), 1), start=round(self.k_start, 2),
                                              pos=np.round(p, 2).tolist(), v=round(float(np.linalg.norm(d.qvel[self.walk.base_v:self.walk.base_v + 2])), 2), app=True))
        if self.k_start is not None and self.app_hit is None and t >= self.k_start - 0.3 and kf.speed() > APP_KICKED_V:
            self.app_hit = t
        if self.k_start is not None and self.app_hit is None and t > self.k_end + 0.3:   # 当たらないまま蹴る 1 歩を過ぎた：寄り直す
            self.k_start = self.k_end = None
        if self.k_start is None:
            k.cmd, k.kobs = cmd, np.zeros(10, np.float32)
        elif APP_HAND is not None and self.app_hit is not None and t >= self.k_end + APP_HAND:   # 蹴った：keeper1 へ渡す
            self.hand(d)
            return
        elif t <= self.k_end + APP_HOLD:                             # 蹴る予定の間と、蹴る 1 歩の後 APP_HOLD 秒：前の速さは決めた時のまま
            k.cmd = np.array([self.app_vx, np.clip(cmd[1], -0.1, 0.1), np.clip(cmd[2], -0.3, 0.3)])
            k.kobs = np.hstack([1.0, self.side == 0, self.side == 1, np.clip(self.k_start - t, 0.0, 1.5), self.k_start <= t <= self.k_end,
                                rel, bv, getattr(self, "vt", VT)]).astype(np.float32)
        else:                                                        # 止まる：APP_RAMP 秒かけて速さの指令を 0、床に着いている割合を WALK_DUTY へ
            if self.t_kick_end is None:
                self.t_kick_end, self.cmd_kick = t, k.cmd.copy()
            r_ = float(np.clip((t - self.t_kick_end) / APP_RAMP, 0.0, 1.0))
            k.cmd, k.kobs = self.cmd_kick * (1.0 - r_), np.zeros(10, np.float32)   # 床に着いている割合の観測は変えない（学習は止まる間も 0.38 のまま）
            if r_ >= 1.0:
                self.hand(d)
                return
        k.dbobs = np.array([rel[0], rel[1], bv[0], bv[1], np.cos(e), np.sin(e), 0.0], np.float32)
        k.act_step(d)
        self.walk.last_act = k.last_act.copy()

    def hand(self, d):
        """寄って蹴る方策から keeper1 へ渡す（蹴った後の after と同じ）。"""
        self.log["hands"].append(dict(t=round(float(d.time), 2), v=round(float(np.linalg.norm(d.qvel[self.walk.base_v:self.walk.base_v + 2])), 2), app=True))
        self.mode, self.k_start, self.k_end, self.t_done = "after", None, None, None

    def hand_target(self, d):
        """蹴った後に keeper1 へ渡す時の、止まる所と向き。"""
        p, yaw = self.walk.pose(d)
        if "ahead" in HAND:
            s = d.qvel[self.walk.base_v:self.walk.base_v + 2] * AHEAD_T
            p = p + s * min(1.0, AHEAD_MAX / max(float(np.linalg.norm(s)), 1e-6))
        return p[0], p[1], yaw

    def start_kick(self, d, lead=None):
        """足踏みを始め、学習と同じ決め方で蹴る 1 歩を決める（eval_kick.KickController.schedule と同じ）。"""
        k = self.kick
        k.phase, k.last_act, k.cmd = (0.5 if MIRROR and self.side == 1 else 0.0), self.walk.last_act.copy(), np.zeros(3)
        f = k.freq
        ph = (k.phase + (0.0 if self.side == 0 else 0.5)) % 1.0
        delta = (match.SHOOT["duty"] - ph) % 1.0
        extra = np.ceil(max((KICK_LEAD if lead is None else lead) * f - delta, 0.0))
        k.duty, self.t_kick_end, self.hand_from = match.SHOOT["duty"], None, k
        self.k_start = float(d.time) + (delta + extra) / f
        self.k_end = self.k_start + (1 - match.SHOOT["duty"]) / f
        self.mode = "kick"
        self.log["kicks"].append(dict(t=round(float(d.time), 2), side="左右"[self.side], aim=round(float(np.degrees(self.a)), 1),
                                      start=round(self.k_start, 2), pos=np.round(self.walk.pose(d)[0], 2).tolist(),
                                      v=round(float(np.linalg.norm(d.qvel[self.walk.base_v:self.walk.base_v + 2])), 2)))

    def kick_step(self, d, b):
        k, t = self.kick, float(d.time)
        p, yaw = self.walk.pose(d)
        cy, sy = np.cos(yaw), np.sin(yaw)
        to = lambda v: np.array([cy * v[0] + sy * v[1], -sy * v[0] + cy * v[1]])
        rel = to(b - p)
        lat = FOOT_Y if self.side == 0 else -FOOT_Y
        if t < self.k_start - 0.1:                                   # 足踏みの間：蹴る 1 歩の真ん中でボールが BX に来るように前へ出る（学習の指令の範囲の中）
            t_mid = max((self.k_start + self.k_end) / 2 - t, 0.3)
            vx = float(np.clip((rel[0] - self.bx) / t_mid, 0.0, WALK_V if WALK else 0.2))
            vy = float(np.clip(3.0 * (rel[1] - lat), -0.1, 0.1))
            wz = float(np.clip(2.0 * wrap(self.a - self.ang - yaw), -0.3, 0.3))
            k.cmd = np.array([vx, vy, wz])
        show = t >= self.k_start - SHOW
        t_to = float(np.clip(self.k_start - t, 0.0, 1.5))
        during = self.k_start <= t <= self.k_end
        bv = to(self.eye.kf.x[3:5])
        k.kobs = np.hstack([1.0, self.side == 0, self.side == 1, t_to, during, rel if show else (0.0, 0.0), bv if show else (0.0, 0.0), VT]
                           + ([self.ang] if k.ang_obs else [])).astype(np.float32)
        if "post0" in HAND and t >= self.k_end + POST0:
            k.kobs = np.zeros_like(k.kobs)
        if WALK and WALK_POST and t > self.k_end:                    # 蹴った後：惰性で進んでから、少しずつ止まる（学習の brake と同じ下げ方）
            if self.t_kick_end is None:
                self.t_kick_end, self.cmd_kick = t, k.cmd.copy()
            r_ = float(np.clip((t - self.k_end - WALK_HOLD) / WALK_RAMP, 0.0, 1.0))
            k.cmd = self.cmd_kick * (1.0 - r_)
            k.duty = match.SHOOT["duty"] + (WALK_DUTY - match.SHOOT["duty"]) * r_
        k.act_step(d)
        self.walk.last_act = k.last_act.copy()
        v = d.qvel[self.walk.base_v:self.walk.base_v + 2]
        if WALK and WALK_POST:
            t_hand = self.k_end + WALK_HOLD + WALK_RAMP
            hand = t >= t_hand and (np.linalg.norm(v) < HAND_V or t >= t_hand + HAND_MAX)
        else:
            hand = t >= self.k_end + AFTER and not ("calm" in HAND and np.linalg.norm(v) > HAND_V and t < self.k_end + AFTER + HAND_MAX)
        if hand:
            self.log["hands"].append(dict(t=round(t, 2), v=round(float(np.linalg.norm(v)), 2)))
            self.mode = "after"
            k.kobs = np.zeros_like(k.kobs)
