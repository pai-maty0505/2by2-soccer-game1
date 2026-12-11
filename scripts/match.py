#!/usr/bin/env python3
"""ロボット対戦：敵と味方の Booster T1 が 1 体ずつ、先にゴールを決めたほうが勝ち。

  ・それぞれのロボットが自分の目（2208×1242・1 秒 50 枚のステレオカメラ）でボールを測り、自分のカルマンフィルタに毎枚入れる
  ・「ボールの後ろへ回り込む → ボールへ走る → 走りながら相手のゴールへ蹴る」をくり返す（走る・蹴るは段階 11 の方策）
  ・--tactics を付けると、作戦の方策（2 次元の場で学習）がどう走るかと蹴り始めるかを決める：相手のボールを取る・シュートを防ぐ・相手を避ける
  ・--getup を付けると、倒れても起き上がりの方策で立ち直って試合を続ける（付けなければ倒れた時点で試合終了）
  ・競技場は高さ 30 cm の板で囲ってあり、ボールは外へ出ない
  ・ゴールの判定と倒れた判定だけシミュレーターの正解を使う（審判の役）

    .venv/bin/python scripts/match.py --seed 1 --video out/match/seed1.mp4
    .venv/bin/python scripts/match.py --seed 1 --solo     # 1 体だけで、ゴールへ蹴り込めるか試す
  既定は soccer の #28 の設定（shoot1・tactics12・getup7_1・補正 左 +4°・右 −6°・--hybrid）
"""
import argparse
import collections
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "rl"))
import cycle_policy as cp  # noqa: E402
import run_env as re_  # noqa: E402
import run_kick as rkk  # noqa: E402
import run_kick_env as rk  # noqa: E402
import scene  # noqa: E402
import tactics_db_env as tde  # noqa: E402
import tactics_env as te  # noqa: E402
from run_kick import (AFTER_RUN, FREQ, K_HEAD, LAT_COMMIT, LEAD, LINE_Y, MIRROR_AIM_BIAS, SHOW, SHOW_MOVE, STEER_STOP, V_MEET, VY_MAX, X_OFF, XOFF,  # noqa: E402
                      RunKickController, kick_plan, mirror_joints, mirror_obs, rot, yaw_of)
from track_ball import FONT, FPS, LATENCY, NECK_SPEED, BallFilter, Eyes, neck_ik, overlay_eye  # noqa: E402

_spec = importlib.util.spec_from_file_location("dribble_cmd", Path(__file__).resolve().parent / "learn" / "dribble_cmd.py")
dc = importlib.util.module_from_spec(_spec)                         # ドリブルの走る指令の式（学習と同じファイル。scripts/learn は名前が重なるので path に入れない）
_spec.loader.exec_module(dc)

ROOT = scene.ROOT
DEBUG = bool(os.environ.get("MATCH_DEBUG"))
POLICY = "runkickL6_best"
AFTER_KICK = 0.6                 # 蹴った後に走り続ける時間（AFTER_RUN より短く、すぐ次の動きへ）
BEHIND = 2.0                     # ボールのこれだけ後ろへ回り込む
RUN_D = (1.6, 13.0)              # ボールまでの前の距離がこの範囲なら、ボールへ走り始める
RUN_ROOM = 1.7                   # 蹴る向きの後ろに要る走る場所
RUN_LAT = 1.3                    # 蹴る向きの線からの横のずれがこれより小さければ、ボールへ走り始める
RUN_YAW = np.radians(40)         # 蹴る向きとの差がこれより小さければ、ボールへ走り始める
CLEAR = 0.6                      # 前を回って後ろへ行く時に、ボールから離れる距離
LINE_IN, LINE_OUT = 0.3, 1.3     # 蹴る線の上の点まで、これより近づいたら向きを蹴る向きに合わせる（横歩きは小さなずれだけ）。それまでは点の方を向いて歩く（横向きに歩くと不自然）
LINE_SLOW = (0.3, 0.8)           # 点へ近づく速さの上限：0.3 + 0.8 × 点までの距離（m/s）。速いまま着くと通り過ぎた
LINE_LAT = 0.15                  # 向きを合わせる間、蹴る線からの横のずれがこれより大きければ前へ進まない（ずれたままボールに近づきすぎた）
WZ_MAX = 1.2                     # 回る速さの指令の上限。学習した範囲（±0.5）より大きいが、走ったまま 1.86 rad/s で回れて倒れなかった（logs/match/turn_test.py）
V_RATE = float(os.environ.get("V_RATE", 2.0))   # 走る速さの指令の変化の上限（m/s²。回り込む・作戦の方策の時だけ）
WZ_RATE = 2.0                    # 回る指令の変化の上限（rad/s²）。1.2 → −1.2 に 1.2 秒
V_TURN = 0.6                     # 大きく向きを変える間も、この速さで走り続ける
WALL_ROOM = te.WALL_ROOM         # 走り始める所は、板からこれだけ内側
FIELD_MARGIN = 0.8               # 回り込む所は、板からこれだけ内側
FALL_Z = 0.5                     # 胴の高さがこれより低ければ倒れた
FENCE_D, FENCE_MIN, FENCE_K = 1.6, 0.8, 1.0   # 板からこの距離で速さを落とし始める。この距離で止まる。速さの割合
WALL_TURN_WANT = True            # 板のそばで回る向き：頭脳が回りたい向きでも板から顔がそれるなら、その向き（False：いつも競技場の真ん中の向き）
WALL_LOOK, WALL_KEEP = 0.5, 0.3   # 胴の前この距離の点が、板からこれより近ければ、板の方へ進まない
KICKOFF_R, KICKOFF_MAX = 1.5, 8.0   # キックオフで、相手が蹴るまでボールからこれだけ離れて待つ。この秒数で待つのをやめる
AROUND_MAX = 8.0                 # 回り込みがこの秒数で終わらなければ、蹴る向きの候補を広げる
LOST_TURN = 2.0                  # ボールをこれだけ見失ったら、体ごと回って探す
RUN_TIMEOUT = 8.0                # ボールへ走り始めてこれだけたっても蹴る予定が決まらなければ、回り込み直す
# シュートの方策（biped-pass-shoot の手順で学び直した shoot1）。蹴る向きは、当たった瞬間の胴の正面
SHORT = dict(lead=0.6, v_range=(0.4, 1.4), d=(0.8, 1.6))   # ボールが近い時は、短い助走で学習した方策（shoot3）で蹴る（--short）
AIM_FROM_ME = np.radians(float(os.environ.get("AIM_FROM_ME", 0)))   # 回り込まずに蹴ってよい、ゴールの向きとのずれ
SHOOT_MARGIN = 0.65               # ボールの後ろの点は、板からこれだけ内側
PATH_CLEAR = float(os.environ.get("PATH_CLEAR", 0.8))   # ボールの横にいても、ボールの後ろの点へまっすぐ行く線がボールからこれより離れていれば、まっすぐ行く（0 以下：前の決め方）
FACE_LAT = float(os.environ.get("FACE_LAT", 1.5))   # 胴がもう蹴る向きから FACE_YAW 以内を向いていて、蹴る線からの横のずれがこれより小さければ、蹴る向きを向いたまま
FACE_YAW = np.radians(float(os.environ.get("FACE_YAW", 60)))   # 斜め前・横へ歩いて線に乗る（0 で使わない）。方策は前へしか歩けないので、前は後ろ横の点へ振り向いて歩き、
FACE_D = 1.6                       # 着いてからまた向き直っていた（初めから 5° しかずれていない種 6 で 228°）。ボールまでの前の距離がこれより長い間は斜め前へ、
FACE_TILT = np.radians(45)         # 短くなったら横だけへ歩く（助走の長さを残す）。斜めの向きは蹴る向きから最大これだけ。ボールは胴の前にあるので見失わない
SLIP = np.radians(float(os.environ.get("SLIP", 15)))   # ボールの後ろの点へ歩く間、胴を点の向きから蹴る向きの側へこれだけ向け、ずれは横歩きで埋める（行きと向き直りで回る量が減る。0 で使わない）
SHOOT = dict(lead=1.0, x_off=0.28, foot_y=0.106, gain=1.14, v_range=(0.85, 1.75), lat_commit=0.15, duty=0.38, kicked_v=6.0, kobs_after=0.3,
             show_static=0.75, show_moving=1.25, lim=0.3, behind=2.2, room=1.9, run_d=1.5, carrot=1.0, v_turn=0.5, v_max=1.5,
             head_run=0.2, head_kick=0.03, dv=0.3, run_lat=0.45, yaw_commit=0.3, lat_abort=0.4, yaw_abort=0.35)
AREA_D, AREA_W = 2.0, 2.0          # キーパーエリア：ゴールの線からの奥行き・横の半分（1.1 の A2）
CLEAR_AFTER = 1.5                  # 蹴り出しの試験：ボールがエリアの外へ出た後、キーパーがエリアの中にいるかをこれだけ見る
KEEP_OFF = float(os.environ.get("KEEP_OFF", 0))   # 蹴る動きの外で、胴の前のボールにこれより近づかない（m、0 で使わない）
TRACE = os.environ.get("TRACE") == "1"   # 調べるため：0.1 秒ごとの動きを結果の JSON に書く
HYBRID_D = 1.8                   # 相手がこれより遠ければ、作戦の方策を使わず、決まった動きで蹴りに行く（--hybrid）
GETUP_N = 70                     # 起き上がりの方策の観測の大きさ
GETUP_SCALE = 1.5
GETUP_MAX = 7.0                  # 起き上がりの方策の 1 回の長さ（学習と同じ）
TILT_FALL = 0.5                  # 胴の上向きの成分がこれより小さければ倒れている
TACTICS_EVERY = 5                # 作戦の方策は 5 枚に 1 回（0.1 秒ごと）
OPP_HUE = {"": 174, scene.PREFIX_B: 113}   # 相手のチームの色の色相（青は赤を、赤は青を探す）。赤はボールの橙（3〜32）と重ならない深い赤
TEAM = {"": ("青", (0.12, 0.30, 0.85, 1), (120, 170, 255)), scene.PREFIX_B: ("赤", (0.80, 0.05, 0.20, 1), (255, 130, 130))}
MODE_NAME = dict(look="ボールを探す", around="ボールの後ろへ回り込む", run="ボールへ走る", kick="蹴る", after="蹴った後", down="倒れた", getup="起き上がる", stand="立て直す", tactic="作戦の方策で動く",
                 dribble="ドリブル")
# ドリブル（--dribble）：ゴールから遠いボールは、すぐ後ろに付いてゴールの近くまで運び、運んだまま同じ方策で蹴る（学習の段階 2 と同じ）
DRIBBLE = dict(shoot_r=float(os.environ.get("DB_SHOOT_R", 4.0)),   # ボールがゴールの真ん中からこれより近ければ、ドリブルをやめて蹴る（m）
               behind=0.55,                    # 付く所：運ぶ向きのボールの後ろ（m）
               enter_x=(0.15, 0.95), enter_y=0.35, enter_yaw=0.6,   # ドリブルを始める：胴から見たボールの前・横の範囲と、運ぶ向きとの差（rad）
               lose=1.5, lose_back=-0.3,       # ボールが胴からこれより離れたか、胴より後ろへ行ったら、失ったとしてやめる（m。学習の場と同じ）
               v=float(os.environ.get("DB_V", 1.0)),   # 運ぶ速さ（m/s。学習は 0.5〜1.3）
               slow_ball=0.8,                  # ボールがこれより遅ければ、ドリブルで取りに行ってよい（m/s）
               unseen=0.4,                     # ドリブルの間に、ボールがこれより長く見えなければやめる（秒）
               kick_ok=(0.15, 0.9, 0.35),       # 蹴る予定を出してよいボールの所：胴の前の範囲・横（±）（学習と同じ）
               kick_yaw=float(np.radians(float(os.environ.get("DB_KICK_YAW", 8)))),   # 蹴る予定を出すのは、胴の向きとゴールの向きの差がこれより小さい時
               kick_lead=0.6,                  # 予定を出してから、蹴る 1 歩が始まるまでの最短（秒。学習は 0.6〜1.2）
               true_ball=os.environ.get("DB_TRUE_BALL") == "1",   # 調べるためだけ：ドリブルの方策と指令に、目で測った位置ではなくボールの本当の位置・速さを渡す
               kick=os.environ.get("DB_KICK"))   # ゴールに近づいた後の蹴り方：shoot1＝ドリブルをやめて shoot1 で蹴る・policy＝ドリブルの方策のまま蹴る。既定は方策の学習の段階で決める（段階 2 以上なら policy）   # 調べるためだけ：ドリブルの方策と指令に、目で測った位置ではなくボールの本当の位置・速さを渡す


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Tactics:
    """作戦の方策（scripts/rl/train_tactics.py）を numpy で動かす。"""

    def __init__(self, name):
        z = np.load(ROOT / "models" / name / "tactics.npz", allow_pickle=True)
        self.pi = [(np.asarray(w), np.asarray(b)) for w, b in z["params"].item()["pi"]]
        self.name = name
        self.db = self.pi[0][0].shape[0] == tde.N_OBS                  # ドリブルありの場（tactics_db_env.py）で学習した方策

    def __call__(self, o):
        x = np.asarray(o, np.float32)
        for w, b in self.pi[:-1]:
            x = np.tanh(x @ w + b)
        a = x @ self.pi[-1][0] + self.pi[-1][1]
        cmd = (np.tanh(a[:3]) + 1) / 2 * (np.asarray(te.CMD_HI) - np.asarray(te.CMD_LO)) + np.asarray(te.CMD_LO)
        return cmd, bool(a[3] > 0)


class DualKickController(RunKickController):
    """1 つの方策で左右どちらの足でも蹴る。右足の時（mirror）だけ、観測と出力を左右反転する。"""
    mirror = False

    def obs(self, d):
        o = super().obs(d)
        return mirror_obs(o, self.n_extra) if self.mirror else o

    def act_step(self, d, scale=0.5):
        a = self.policy(self.obs(d))
        if self.mirror:
            a = mirror_joints(a)
        self.last_act = a
        d.ctrl[self.act] = self.ctrl0 + a * scale
        self.phase = (self.phase + self.freq * self.dt) % 1.0


class ShootController:
    """シュートの方策：左右対称の包み（元の学習と同じ）を numpy で作り、21 関節の目標を出す。"""
    freq, dt, n_extra, mirror = 1.8, 0.02, 9, False

    def __init__(self, m, policy, prefix):
        z = np.load(ROOT / "models" / "shoot_mirror.npz")
        self.m, self.policy, self.prefix = m, policy, prefix
        self.s_perm, self.s_sign, self.a_perm, self.a_sign = z["s_perm"], z["s_sign"], z["a_perm"], z["a_sign"]
        self.kp, self.kv, self.names = z["kp"], z["kv"], [str(n) for n in z["names"]]
        self.ctrl0 = z["ctrl0"]
        A = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + n)
        self.act = np.array([A(n) for n in self.names[2:23]])
        tj = [m.actuator_trnid[a][0] for a in self.act]
        self.qadr = np.array([m.jnt_qposadr[j] for j in tj])
        self.dadr = np.array([m.jnt_dofadr[j] for j in tj])
        self.trunk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + "Trunk")
        self.feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + n) for n in ("left_foot_link", "right_foot_link")]
        self.base_v = m.jnt_dofadr[m.body_jntadr[self.trunk]]
        self.last_act, self.phase, self.cmd = np.zeros(21), 0.0, np.zeros(3)
        self.kobs = np.zeros(9, np.float32)
        self.db_policy, self.db_on, self.dbobs = None, False, np.zeros(dc.N_DB, np.float32)   # ドリブルの方策（観測の最後に dbobs を足す）
        n = len(self.s_perm)
        self.s_perm_db, self.s_sign_db = np.r_[self.s_perm, n + np.arange(dc.N_DB)], np.r_[self.s_sign, dc.DB_SIGN]

    def engage(self):
        m = self.m
        for i, n in enumerate(self.names):
            a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, self.prefix + n)
            m.actuator_gainprm[a, 0], m.actuator_biasprm[a, 1], m.actuator_biasprm[a, 2] = self.kp[i], -self.kp[i], -self.kv[i]

    def obs(self, d):
        R = d.xmat[self.trunk].reshape(3, 3)
        return np.hstack([R.T @ np.array([0.0, 0.0, -1.0]), d.qvel[self.base_v + 3:self.base_v + 6], d.qpos[self.qadr] - self.ctrl0, d.qvel[self.dadr] * 0.1,
                          self.last_act, self.cmd, np.cos(2 * np.pi * self.phase), np.sin(2 * np.pi * self.phase), SHOOT["duty"], self.freq, self.kobs]
                         + ([self.dbobs] if self.db_on else [])).astype(np.float32)

    def act_step(self, d, scale=0.5):
        o = self.obs(d)
        pol, perm, sign = (self.db_policy, self.s_perm_db, self.s_sign_db) if self.db_on else (self.policy, self.s_perm, self.s_sign)
        # 学習の左右対称の包み（sym_net）と同じく、行動の平均を tanh の前で平均してから tanh をかける。
        # 前は tanh の後で平均していて、2 つの出力が食い違う時に、学習した方策と関節の目標が最大 0.4 ずれていた（ドリブルで倒れた原因）
        a = np.tanh((pol(o) + pol(o[perm] * sign)[self.a_perm] * self.a_sign) / 2)
        self.last_act = a
        d.ctrl[self.act] = self.ctrl0 + a * scale
        self.phase = (self.phase + self.freq * self.dt) % 1.0


class Player:
    def __init__(self, m, d, policy, prefix, attack_x, renderer, tactics=None, getup=None, shoot=False, aim_bias=(0.0, 0.0)):
        self.m, self.prefix, self.attack_x, self.tactics, self.getup = m, prefix, attack_x, tactics, getup
        self.shoot, self.aim_bias = shoot, aim_bias
        self.aim_y = 0.0                                                # 狙う所：相手のゴールの線の上の横の位置（キーパー単体の試験で種ごとに変える。K4）
        self.ctl = ShootController(m, policy, prefix) if shoot else DualKickController(m, policy, prefix=prefix)
        self.ctl.engage()
        self.trunk = self.ctl.trunk
        self.feet = self.ctl.feet
        self.q0 = m.jnt_qposadr[m.body_jntadr[self.trunk]]
        self.v0 = m.jnt_dofadr[m.body_jntadr[self.trunk]]
        A = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + n)
        self.a_yaw, self.a_pitch = A(scene.NECK_YAW), A(scene.NECK_PITCH)
        self.eyes, self.kf = Eyes(m, prefix, renderer, OPP_HUE[prefix] if tactics is not None else None), BallFilter()
        self.neck = np.array([0.0, 0.65])                              # 始めの首：下向き 0.65 rad（胴の前 0.5 m〜9 m の床が見える。0.2 では足元のボールが見えず、探して回り続けた）
        self.mode = "look"
        self.side = 0
        self.a = 0.0 if attack_x > 0 else np.pi
        self.pending, self.last_seen, self.t_next = [], -0.5, 0.0
        self.k_start = self.k_end = self.t_mid_plan = self.cmd_fixed = None
        self.t_contact, self.t_run, self.t_after, self.hits0 = None, 0.0, 0.0, 0
        self.path, self.seen = None, None
        self.opp_p, self.opp_t = np.array([-attack_x * 3.0, 0.0]), 0.0  # 相手の位置（最後に見えた所）と、その時刻
        self.t_up = self.t_getup = 0.0
        self.get_act = np.zeros(21, np.float32)
        self.t_hit, self.hits_seen, self.last = -9.0, 0, 0.0           # 最後にボールが当たった時刻。始まりは「ずっと前」（9.0 だと、最初に触れるまで作戦の方策の観測が負になっていた）
        self.frame = 0
        self.pol_short, self.pol_main, self.use_short = None, None, False
        self.t_abort = -9.0
        self.lined = False
        self.sidestep = False
        self.wall_turn = False
        self.hybrid = False
        self.wz_prev = 0.0
        self.vxy_prev = np.zeros(2)
        self.tac_cmd = None                                             # 作戦の方策が出した指令（次に方策に聞くまで、毎枚ここへ向けて少しずつ変える）
        self.t_stuck = None
        self.branch = "look"
        self.wait_kickoff = False
        self.turn_sign = 0.0
        self.t_db = 0.0
        self.stop_at_goal, self.arrived = False, False                  # ドリブルの試験（--dribble_test）：ゴールの近くまで運んだら終わる
        jb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
        self.ball_q, self.ball_v = m.jnt_qposadr[jb], m.jnt_dofadr[jb]
        self.hist = collections.deque(maxlen=FPS)                      # 倒れた原因を見るため：直前 1 秒の動き・指令・速さ
        self.ball_touch = (-9.0, None)                                  # このロボットが最後にボールに触れた時刻と所
        self.log = dict(team=TEAM[prefix][0], kicks=[], touches=0, trunk_z_min=1.0, falls=0, getups=[], steals=0, dribbles=[], fall_info=[])

    def pos(self, d):
        return d.qpos[self.q0:self.q0 + 2].copy()

    def speed(self, d):
        return float(np.hypot(*d.qvel[self.v0:self.v0 + 2]))

    def set_side(self, side):
        self.side = side
        self.ctl.mirror = side == 1 and not self.shoot                                     # 右足は左足用の方策を左右反転して使う

    def ball_at(self, t):
        if self.path is None:
            return self.kf.x[:2].copy()
        return self.path[min(int(round(max(t, 0.0) / 0.02)), len(self.path) - 1)][1]

    def aim(self, b, wide=False):
        """ボールの位置 b から蹴る向き：相手のゴールの真ん中へ。板のそばで、その向きの後ろに走る場所がなければ、
        後ろに場所のある、ゴールに一番近い向きにする。ずれは 90° までで、後ろへ蹴るのは行き詰まった時（wide）だけ。"""
        v = np.array([self.attack_x * (scene.FIELD_X + 0.2), self.aim_y]) - b
        a0 = float(np.arctan2(v[1], v[0]))
        lim = np.array([scene.FIELD_X, scene.FIELD_Y]) - WALL_ROOM
        for da in np.radians(np.array(te.AIM_TRY if not wide else te.AIM_TRY + (110, -110, 130, -130, 150, -150, 180), float)):
            u = np.array([np.cos(a0 + da), np.sin(a0 + da)])
            if (np.abs(b - (SHOOT["room"] if self.shoot else RUN_ROOM) * u) <= (np.array([scene.FIELD_X, scene.FIELD_Y]) - SHOOT_MARGIN if self.shoot else lim)).all():
                return a0 + float(da)
        return a0

    @staticmethod
    def plausible(p):
        """競技場（ゴールの中を含む）の中で、床より上の点か。"""
        return (abs(p[0]) < scene.FIELD_X + scene.GOAL_D + 0.2 and abs(p[1]) < scene.FIELD_Y + 0.2 and -0.03 < p[2] < 1.5)

    def see(self, d):
        seen = self.eyes.look(d)
        self.seen = seen
        self.pending.append((d.time, seen))
        t_use, use = self.pending.pop(0) if len(self.pending) > 1 else (None, None)    # 1 枚遅れて使う
        if DEBUG and use is not None and use["pos"] is not None:
            bt = d.qpos[d.model.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")]:][:3]
            e_ = np.linalg.norm(use["pos"][:2] - bt[:2])
            if e_ > 0.7:
                dl, dr = use["det"]["left_eye"], use["det"]["right_eye"]
                print(f"[目] {d.time:5.2f} {TEAM[self.prefix][0]} 測 {np.round(use['pos'], 2)} 本当 {np.round(bt, 2)} 差 {e_:.2f} 左 {np.round(dl, 1)} 右 {np.round(dr, 1)}"
                      f" KF {np.round(self.kf.x[:2], 2) if self.kf.x is not None else None}", flush=True)
        if use is not None and use["pos"] is not None and self.plausible(use["pos"]):
            self.kf.update(t_use, use["pos"], float(np.linalg.norm(use["pos"] - d.cam_xpos[self.eyes.cam["left_eye"]])))
        if self.kf.x is not None:
            self.kf.predict(d.time)
            lim = np.array([scene.FIELD_X + scene.GOAL_D, scene.FIELD_Y])
            self.kf.x[:2] = np.clip(self.kf.x[:2], -lim, lim)           # 板の外へは行かない
        if use is not None and use["ray"] is not None:
            self.last_seen = d.time
        if use is not None and use.get("opp") is not None and self.plausible(use["opp"] * [1, 1, 0]):
            self.opp_p, self.opp_t = use["opp"][:2].copy(), t_use

    def tactic_step(self, d):
        """作戦の方策：今の見えている様子から、走る速さの指令と、蹴り始めるかを決める。自分が +x を攻める形に直して渡す。"""
        kf, sg = self.kf, self.attack_x
        yaw_w = yaw_of(d, self.trunk)
        yaw = wrap(yaw_w + (0.0 if sg > 0 else np.pi))
        p, ball, bv, opp = self.pos(d) * sg, kf.x[:2] * sg, kf.x[3:5] * sg, self.opp_p * sg
        to = lambda q: rot(-yaw, q - p)
        v_body = rot(-yaw_w, d.qvel[self.v0:self.v0 + 2])
        toward = max(-bv[0], 0.0)
        if_y = ball[1] + bv[1] * (ball[0] + te.FX) / max(-bv[0], 0.2)
        a = float(te.aim_of(ball))
        u = np.array([np.cos(a), np.sin(a)])
        D, lat = float((ball - p) @ u), abs(float((ball - p) @ np.array([-u[1], u[0]])))
        can = te.RUN_D[0] <= D <= te.RUN_D[1] and lat <= te.RUN_LAT and abs(wrap(a - yaw)) <= te.RUN_YAW
        o = np.hstack([to(ball) / 5.0, rot(-yaw, bv) / 4.0, to(opp) / 5.0, min(d.time - self.opp_t, 3.0) / 3.0,
                       to(np.array([te.FX, 0.0])) / 7.0, to(np.array([-te.FX, 0.0])) / 7.0, p / np.array([te.FX, te.FY]), np.cos(yaw), np.sin(yaw),
                       v_body, d.qvel[self.v0 + 5], float(self.mode in ("run", "kick")), self.last, min(d.time - self.t_hit, 3.0) / 3.0,
                       toward / 5.0, np.clip(if_y / te.GOAL_Y, -3.0, 3.0) / 3.0, float(abs(if_y) < te.GOAL_Y and toward > 0.3), float(can)])
        if self.tactics.db:                                             # ドリブルありの場で学習した方策：観測の並びは tactics_db_env.obs と同じ
            a_db = self.db_dir(kf.x[:2].copy())
            e = wrap(a_db - yaw_w)
            bw = kf.x[:2].copy()
            u = np.array([np.cos(a_db), np.sin(a_db)])
            dribbling = self.mode == "dribble"
            o = np.hstack([o[:18], float(dribbling), o[19:24], 0.0 if dribbling else float(self.db_can(d)),
                           rot(-yaw_w, bw - DRIBBLE["behind"] * u - self.pos(d)) / 5.0, np.cos(e), np.sin(e),
                           float(np.linalg.norm(kf.x[:2] - self.opp_p) < 0.8)])
            cmd, go = self.tactics(o)
            self.last_obs = o
            if dribbling:                                               # ドリブルの間は「蹴るか」だけを聞く（走る指令はドリブルの式）
                return go
            cmd[0] = min(cmd[0], SHOOT["v_max"]) if self.shoot else cmd[0]
            self.ctl.cmd = tde.limit_cmd(cmd, np)
            self.tac_cmd = self.ctl.cmd.copy()                          # smooth_cmd は ctl.cmd を書き換えるので、目標は別に持つ（持たないと、方策に聞く 5 枚に 1 枚しか動かず、変化が 1/5 になっていた）
            if go and self.db_can(d):                                   # ドリブルを始める
                self.db_start(d)
            return
        cmd, kick = self.tactics(o)
        if self.shoot:
            cmd[0] = min(cmd[0], SHOOT["v_max"])
        self.ctl.cmd = cmd
        self.tac_cmd = np.array(cmd, dtype=float)
        if kick and can:                                                # 蹴り始める：ここからは走りながら蹴る動き
            self.a = self.aim(kf.x[:2].copy())
            rel = self.pos(d) - kf.x[:2]
            self.set_side(0 if float(rel @ np.array([-np.sin(self.a), np.cos(self.a)])) < 0 else 1)
            self.mode, self.t_run = "run", d.time

    def is_down(self, d):
        return float(d.xmat[self.trunk][8]) < TILT_FALL or d.qpos[self.q0 + 2] < FALL_Z

    def fall_info(self, d):
        """倒れた時の記録：その時の動き、直前 1 秒の動きと指令と速さ、倒れた向き、直前にボール・板・相手に触れたか。"""
        yaw = yaw_of(d, self.trunk)
        z = d.xmat[self.trunk].reshape(3, 3)[:, 2]                      # 胴の上向きの軸（世界の座標）
        lean = rot(-yaw, z[:2])                                         # 胴の向きの座標で、前（+）・左（+）へ傾いた分
        h = list(self.hist)
        modes = {}
        for _, mo, _, _ in h:
            modes[mo] = modes.get(mo, 0) + 1
        t = float(d.time)
        bt, bpart = self.ball_touch
        return dict(t=round(t, 2), mode=self.mode, modes_1s=modes, way="前" if lean[0] > abs(lean[1]) else ("後ろ" if -lean[0] > abs(lean[1]) else "横"),
                    cmd_max=np.round(np.max(np.abs([c for _, _, c, _ in h]), axis=0), 2).tolist() if h else None,
                    v_max=round(max((v for *_, v in h), default=0.0), 2),
                    ball=dict(dt=round(t - bt, 2), part=bpart) if t - bt < 1.0 else None,
                    wall=t - self.log.get("wall_t", -9.0) < 1.0, opp=t - self.log.get("opp_t", -9.0) < 1.0)

    def getup_step(self, d):
        """起き上がりの方策で、21 関節の目標を出す。"""
        R = d.xmat[self.trunk].reshape(3, 3)
        ctl = self.ctl
        t = (d.time - self.t_getup) % GETUP_MAX
        o = np.hstack([R.T @ np.array([0.0, 0.0, -1.0]), d.qvel[self.v0 + 3:self.v0 + 6], d.qpos[ctl.qadr] - ctl.ctrl0, d.qvel[ctl.dadr] * 0.1, self.get_act, t / GETUP_MAX])
        self.get_act = self.getup(o.astype(np.float32))
        d.ctrl[ctl.act] = ctl.ctrl0 + self.get_act * GETUP_SCALE

    def to_point(self, d, w, face=None):
        """点 w へ走る指令。止まらずに、走りながら向きを変える。w の近くでは向き face を向く。"""
        p, yaw = self.pos(d), yaw_of(d, self.trunk)
        v = w - p
        dist = float(np.linalg.norm(v))
        head = float(np.arctan2(v[1], v[0])) if (dist > 0.5 or face is None) else face
        err = wrap(head - yaw)
        if abs(err) > 2.6 and self.turn_sign != 0:                      # 真後ろの近くでは、右回り・左回りを行ったり来たりしない
            err = self.turn_sign * abs(err)
        self.turn_sign = 1.0 if err >= 0 else -1.0
        vmax, vturn = (SHOOT["v_max"], SHOOT["v_turn"]) if self.shoot else (1.1, V_TURN)
        vx = max(vmax * max(np.cos(err), 0.0) ** 2, vturn) * min(1.0, 0.6 + dist)
        if self.shoot and face is not None and dist < 0.7 and abs(err) > 0.3:   # 着いた：通り過ぎないように、遅くして向きを合わせる
            vx = 0.15
        return np.array([min(vx, self.speed(d) + 0.6), 0.0, float(np.clip(2.5 * err, -WZ_MAX, WZ_MAX))])

    def around(self, d):
        """ボールの後ろへ回り込む。ボールが動いていれば、止まりそうな所へ。"""
        kf = self.kf
        p, yaw = self.pos(d), yaw_of(d, self.trunk)
        b = self.ball_at(1.5)
        lim = np.array([scene.FIELD_X, scene.FIELD_Y]) - FIELD_MARGIN
        if self.t_stuck is None:
            self.t_stuck = d.time
        self.a = self.aim(b, wide=d.time - self.t_stuck > AROUND_MAX)
        if self.shoot and AIM_FROM_ME > 0:                              # 今いる側からゴールまでのずれが小さければ、回り込まずにその向きで蹴る
            a_me = float(np.arctan2(b[1] - p[1], b[0] - p[0]))
            da = wrap(a_me - self.a)
            if abs(da) <= AIM_FROM_ME:
                self.a = a_me
        u, n_ = np.array([np.cos(self.a), np.sin(self.a)]), np.array([-np.sin(self.a), np.cos(self.a)])
        rel = p - b
        D, lat = float(-rel @ u), float(rel @ n_)
        run_lat = SHOOT["run_lat"] if self.shoot else RUN_LAT
        if (self.shoot and self.pol_short is not None and SHORT["d"][0] <= D < SHOOT["run_d"] and abs(lat) <= 0.25
                and abs(wrap(self.a - yaw)) <= 0.3 and not kf.sliding):          # 近くで線に乗っている：そのまま短い助走で蹴りに行く
            self.mode, self.t_run, self.t_stuck = "run", d.time, None
            self.set_side(0 if lat < 0 else 1)
            return
        if D >= (SHOOT["run_d"] if self.shoot else RUN_D[0]) and D <= RUN_D[1] and abs(lat) <= run_lat and abs(wrap(self.a - yaw)) <= RUN_YAW and not kf.sliding:
            self.mode, self.t_run, self.t_stuck = "run", d.time, None
            self.set_side(0 if lat < 0 else 1)                          # ボールが胴の左にあれば左足（ボールを足の線へ寄せやすい）
            return
        if DEBUG and self.frame % 25 == 0:
            print(f"[回] {d.time:5.2f} 胴 {np.round(p, 2)} 向き {np.degrees(yaw):6.1f} ボール {np.round(b, 2)} 狙い {np.degrees(self.a):6.1f} D {D:.2f} 横 {lat:.2f} 向きずれ {np.degrees(wrap(self.a - yaw)):6.1f}", flush=True)
        w = b - (SHOOT["behind"] if self.shoot else BEHIND) * u
        if self.shoot:
            lim2 = np.array([scene.FIELD_X, scene.FIELD_Y]) - SHOOT_MARGIN
            L = SHOOT["behind"]
            while L > SHOOT["run_d"] and not (np.abs(b - L * u) <= lim2).all():
                L -= 0.1
            off = (1.0 if lat >= 0 else -1.0) * SHOOT["foot_y"] * n_
            w_line = b - L * u + off
            seg = w_line - p                                            # 今いる所からボールの後ろの点までの線が、ボールからどれだけ離れているか
            k_ = float(np.clip((b - p) @ seg / max(seg @ seg, 1e-9), 0.0, 1.0))
            clear_path = PATH_CLEAR > 0 and float(np.linalg.norm(p + k_ * seg - b)) > PATH_CLEAR
        if self.shoot:                                                  # 胴がもう蹴る向きに近い：蹴る向きを向いたまま、斜め前・横へ歩いて線に乗る（FACE_LAT）
            err = wrap(self.a - yaw)
            e_lat = lat - (1.0 if lat >= 0 else -1.0) * SHOOT["foot_y"]
            if self.sidestep and (abs(err) > FACE_YAW + 0.35 or D < SHORT["d"][0] or abs(e_lat) > FACE_LAT + 0.3):
                self.sidestep = False
            elif not self.sidestep and FACE_LAT > 0 and abs(err) < FACE_YAW and D >= SHORT["d"][0] + 0.1 and abs(e_lat) < FACE_LAT:
                self.sidestep = True
            if self.sidestep:
                room = D - FACE_D
                tilt = min(FACE_TILT, abs(e_lat)) if room > 0.2 else 0.0
                eh = wrap(self.a - np.sign(e_lat) * tilt - yaw)
                self.ctl.cmd = np.array([0.5 if room > 0.1 and abs(eh) < 0.4 else 0.0, float(np.clip(-e_lat, -0.3, 0.3)), float(np.clip(2.5 * eh, -WZ_MAX, WZ_MAX))])
                return
        if self.shoot and (D >= 1.2 or clear_path):                     # ボールの後ろの線の上の点へ行き、そこで向きを合わせてから走り込む
            w = w_line                                                  # （ボールの横でも、まっすぐ行ってボールに当たらないなら、横へ出て下がる点を通らない。
            dist = float(np.linalg.norm(w - p))                         #  その点は今いる所のすぐそばのことがあり、そこで向きを変えながら 1 周した。種 27）
            if dist < LINE_IN:
                self.lined = True
            elif dist > LINE_OUT:
                self.lined = False
            if self.lined:
                err = wrap(self.a - yaw)
                e_lat = lat - (1.0 if lat >= 0 else -1.0) * SHOOT["foot_y"]
                self.ctl.cmd = np.array([0.15 if abs(err) > 0.25 or abs(e_lat) > LINE_LAT else 0.5, float(np.clip(-e_lat, -0.3, 0.3)), float(np.clip(2.5 * err, -WZ_MAX, WZ_MAX))])
                return
            self.ctl.cmd = self.to_point(d, w)
            self.ctl.cmd[0] = min(self.ctl.cmd[0], LINE_SLOW[0] + LINE_SLOW[1] * dist)
            if SLIP > 0:
                head_w = float(np.arctan2(w[1] - p[1], w[0] - p[0]))
                s_ = 1.0 if wrap(self.a - head_w) >= 0 else -1.0
                self.ctl.cmd[1] = -s_ * min(0.3, self.ctl.cmd[0] * np.tan(SLIP))
                self.ctl.cmd[2] = float(np.clip(2.5 * wrap(head_w + s_ * SLIP - yaw), -WZ_MAX, WZ_MAX))
            return
        if D < 1.2:                                                     # ボールの横か前にいる：ボールを避けて横へ出て、横のずれを保って後ろへ下がる
            s = 1.0 if lat >= 0 else -1.0
            if abs(lat) < CLEAR:
                w = b + s * (CLEAR + 0.5) * n_ - D * u
            else:
                w = b + s * abs(lat) * n_ - 1.6 * u
        self.ctl.cmd = self.to_point(d, np.clip(w, -lim, lim), self.a)

    # ---------------------------------------------------------------- ドリブル（--dribble）
    def goal_c(self):
        return np.array([self.attack_x * (scene.FIELD_X + 0.2), 0.0])

    def db_dir(self, b):
        """運ぶ向き：ボールから相手のゴールの真ん中へ。板のそばで、ボールの後ろに付く場所がなければ、場所のある一番近い向き（tactics_db_env.db_aim と同じ）。"""
        sg = self.attack_x
        bb = b * sg                                                     # 自分が +x を攻める形
        a0 = float(np.arctan2(-bb[1], tde.FX + 0.2 - bb[0]))
        for da in tde.AIM_TRY:
            th = a0 + np.radians(da)
            back = bb - tde.DB_ROOM * np.array([np.cos(th), np.sin(th)])
            if (np.abs(back) <= np.array([tde.FX, tde.FY]) - tde.DB_WALL).all():
                a0 = th
                break
        return float(wrap(a0 + (0.0 if sg > 0 else np.pi)))

    def db_wanted(self):
        """ドリブルで運ぶか：ドリブルの方策があり、ボールが遅く、蹴っても入りにくいほどゴールから遠い。"""
        kf = self.kf
        return (getattr(self.ctl, "db_policy", None) is not None and kf.speed() < DRIBBLE["slow_ball"]
                and np.linalg.norm(self.goal_c() - kf.x[:2]) > DRIBBLE["shoot_r"] + 0.3)

    def db_approach(self, d):
        """ボールのすぐ後ろ（運ぶ向きの後ろ）へ行き、ボールが胴の前にあって向きが合えば、ドリブルを始める。"""
        S, kf = DRIBBLE, self.kf
        p, yaw = self.pos(d), yaw_of(d, self.trunk)
        b = self.ball_at(0.5)
        a = self.db_dir(b)
        u, n_ = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        D, lat = float((b - p) @ u), float((p - b) @ n_)
        if self.db_can(d):
            self.db_start(d)
            return
        lim = np.array([scene.FIELD_X, scene.FIELD_Y]) - FIELD_MARGIN
        if D >= 0.3:                                                    # ボールの後ろの側：すぐ後ろの点へ。着いたら運ぶ向きを向く
            w = b - S["behind"] * u
        else:                                                           # ボールの横か前：ボールを避けて横へ出て、後ろへ回る
            sg = 1.0 if lat >= 0 else -1.0
            w = b + sg * max(abs(lat), CLEAR + 0.3) * n_ - 0.8 * u
        self.ctl.cmd = self.to_point(d, np.clip(w, -lim, lim), a)

    def db_can(self, d):
        """ドリブルを始められるか：ボールが胴の前のすぐ近くにあり、胴が運ぶ向きを向いていて、ボールが遅い（tactics_db_env.can_db と同じ）。"""
        S, kf = DRIBBLE, self.kf
        p, yaw = self.pos(d), yaw_of(d, self.trunk)
        rel = rot(-yaw, kf.x[:2] - p)
        return bool(S["enter_x"][0] <= rel[0] <= S["enter_x"][1] and abs(rel[1]) <= S["enter_y"]
                    and abs(wrap(self.db_dir(kf.x[:2].copy()) - yaw)) <= S["enter_yaw"] and kf.speed() < S["slow_ball"])

    def db_start(self, d):
        self.mode, self.t_db, self.t_stuck = "dribble", d.time, None
        self.ctl.db_on, self.ctl.kobs = True, np.zeros(9, np.float32)
        self.log["dribbles"].append(dict(t=round(float(d.time), 2), pos=np.round(self.kf.x[:2], 2).tolist()))
        self.dribble_step(d)

    def db_end(self, d, why):
        self.mode, self.t_mid_plan, self.t_stuck = "around", None, None
        self.ctl.db_on = False
        if self.log["dribbles"]:
            r = self.log["dribbles"][-1]
            r.update(end=why, sec=round(float(d.time) - r["t"], 2), to=np.round(self.kf.x[:2], 2).tolist())

    def db_ball(self, d):
        """ドリブルに使うボールの位置と速さ（ふだんは目で測ったもの。DB_TRUE_BALL=1 の時だけ本当の値）。"""
        if DRIBBLE["true_ball"]:
            return d.qpos[self.ball_q:self.ball_q + 2].copy(), d.qvel[self.ball_v:self.ball_v + 2].copy()
        return self.kf.x[:2].copy(), self.kf.x[3:5].copy()

    def dribble_step(self, d):
        """ドリブルの方策で、ボールを相手のゴールの真ん中の向きへ運ぶ。ゴールに近づいてゴールを向いたら、同じ方策に蹴る予定を渡す。"""
        S, kf = DRIBBLE, self.kf
        p, yaw = self.pos(d), yaw_of(d, self.trunk)
        b, bvel = self.db_ball(d)
        rel = rot(-yaw, b - p)
        if np.hypot(*rel) > S["lose"] or rel[0] < S["lose_back"]:       # ボールを失った
            self.db_end(d, "失った")
            return
        if d.time - self.last_seen > S["unseen"] and not S["true_ball"]:   # ボールが見えない：目で測った位置が古く、後ろへ転がったのに気づかない（種 5 の赤）
            self.db_end(d, "見えない")
            return
        e = wrap(self.db_dir(b) - yaw)
        v_t = S["v"]
        self.ctl.cmd = dc.dribble_command(e, rel, v_t)
        self.ctl.dbobs = np.hstack([rel, rot(-yaw, bvel), np.cos(e), np.sin(e), v_t]).astype(np.float32)
        ok = S["kick_ok"][0] < rel[0] < S["kick_ok"][1] and abs(rel[1]) < S["kick_ok"][2]
        if self.stop_at_goal and np.linalg.norm(self.goal_c() - b) < S["shoot_r"]:
            self.arrived = True
            self.db_end(d, "運んだ")
            return
        if S["kick"] == "shoot1" and np.linalg.norm(self.goal_c() - b) < S["shoot_r"]:   # ゴールに近い：ドリブルをやめ、shoot1 で回り込んで蹴る
            self.db_end(d, "運んだ")
            return
        want = False
        if self.tactics is not None and self.tactics.db and self.frame % TACTICS_EVERY == 0:
            want = self.tactic_step(d)                                  # 方策が「ここから蹴る」と決めた（ゴールから遠くても。少ない回数でゴールする）
        g = self.goal_c() - b
        e_goal = wrap(float(np.arctan2(g[1], g[0])) - yaw)
        if ok and ((np.linalg.norm(g) < S["shoot_r"] and abs(e) < S["kick_yaw"]) or (want and abs(e_goal) < S["kick_yaw"])):
            # ゴールに近く、ゴールを向いている：蹴る予定を出す。蹴る足はボールのある側、その足が次に振られる kick_lead 秒以上先の 1 歩
            ctl, side = self.ctl, (0 if rel[1] >= 0 else 1)
            self.set_side(side)
            ph = (ctl.phase + (0.0 if side == 0 else 0.5)) % 1.0
            delta = (SHOOT["duty"] - ph) % 1.0
            extra = np.ceil(max(S["kick_lead"] * ctl.freq - delta, 0.0))
            self.k_start = d.time + (delta + extra) / ctl.freq
            self.k_end = self.k_start + (1 - SHOOT["duty"]) / ctl.freq
            self.mode, self.t_contact, self.hits0 = "kick", None, kf.hits
            self.log["kicks"].append(dict(t=round(float(d.time), 2), side="左右"[side], aim=round(float(np.degrees(self.db_dir(b))), 1),
                                          pos=np.round(p, 2).tolist(), dribble=True, goal_d=round(float(np.linalg.norm(g)), 2), by_policy=bool(want)))
            self.db_end(d, "蹴る")
            self.mode, self.ctl.db_on = "kick", True
            self.db_kick_step(d)

    def db_kick_step(self, d):
        """ドリブルから蹴る：ドリブルを続けながら、蹴る予定の観測（shoot1 と同じ 9 個）を渡す。蹴る 1 歩の 0.2 秒前からは、横・回る指令を小さく。"""
        S, kf = DRIBBLE, self.kf
        p, yaw = self.pos(d), yaw_of(d, self.trunk)
        b, bv_w = self.db_ball(d)
        rel = rot(-yaw, b - p)
        e = wrap(self.db_dir(b) - yaw)
        v_t = S["v"]
        c = dc.dribble_command(e, rel, v_t)
        if d.time >= self.k_start - 0.2:
            c[1], c[2] = np.clip(c[1], -0.1, 0.1), np.clip(c[2], -0.1, 0.1)
        self.ctl.cmd = c
        self.ctl.dbobs = np.hstack([rel, rot(-yaw, bv_w), np.cos(e), np.sin(e), v_t]).astype(np.float32)
        t_to = self.k_start - d.time
        during = self.k_start <= d.time <= self.k_end
        t_mid = (self.k_start + self.k_end) / 2 - d.time
        rel_mid = rot(-yaw, self.ball_at(max(t_mid, 0.0)) - p)
        bvel = rot(-yaw, kf.x[3:5])
        kicked = self.t_contact is not None
        self.ctl.kobs = np.hstack([1.0, self.side == 0, self.side == 1, np.clip(t_to, 0.0, 1.5), during,
                                   (0.0, 0.0) if kicked else rel_mid, (0.0, 0.0) if kicked else bvel]).astype(np.float32)
        done_at = (self.t_contact + 0.3) if kicked else self.k_end + 0.6
        if d.time >= done_at:
            self.mode, self.t_after = "after", d.time
            self.ctl.kobs = np.zeros(9, np.float32)
            self.ctl.db_on = False

    def plan_shoot(self, p, u, S=None):
        """蹴る足の 1 歩のうち、学習した速さで間に合う一番早いもの：(走る速さの指令, 始まりまでの時間, 真ん中までの時間)。"""
        S, ctl = {**SHOOT, **(S or {})}, self.ctl
        for k in range(8):
            ph = (ctl.phase + (0.0 if self.side == 0 else 0.5)) % 1.0
            t_start = (((S["duty"] - ph) % 1.0) + k) / ctl.freq
            if t_start < S["lead"]:
                continue
            t_mid = t_start + (1 - S["duty"]) / (2 * ctl.freq)
            v = (float((self.ball_at(t_mid) - p) @ u) - S["x_off"]) / t_mid / S["gain"]
            if S["v_range"][0] <= v <= S["v_range"][1]:
                return v, t_start, t_mid
        return None

    def run_up_shoot(self, d):
        """ボールへ走る：胴の向きを蹴る向きに合わせ、蹴る足の線がボールを通るように寄せる。蹴る向きは、当たった瞬間の胴の正面。"""
        S, kf, side = SHOOT, self.kf, self.side
        a = self.a + self.aim_bias[side]
        yaw, p = yaw_of(d, self.trunk), self.pos(d)
        u, n_ = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        lat_sign = 1.0 if side == 0 else -1.0
        t_aim = (self.k_start + self.k_end) / 2 - d.time if self.mode == "kick" else (self.t_mid_plan if self.t_mid_plan is not None else 0.0)
        b = self.ball_at(t_aim)
        D = float((b - p) @ u)
        e_lat = float((p - b) @ n_ + lat_sign * S["foot_y"])
        # 蹴る向きは当たった瞬間の胴の正面なので、胴の向きは蹴る向きから大きくずらさない。横のずれは主に横へ走って直す
        lim_h = S["head_kick"] if self.mode == "kick" else S["head_run"]
        head = a - float(np.clip(np.arctan(K_HEAD * e_lat / max(D - S["x_off"], 0.8)), -lim_h, lim_h))
        wz = float(np.clip(2.0 * wrap(head - yaw), -0.5, 0.5))
        vy = float(np.clip(-1.0 * e_lat, -VY_MAX, VY_MAX))
        if self.mode == "kick":
            if d.time < self.k_start - STEER_STOP:
                # 蹴る 1 歩の真ん中でボールが胴の x_off 前に来るように、予定の速さを少しだけ直す（当たる所が左足で前すぎ、右足で近すぎた）
                t_m = max((self.k_start + self.k_end) / 2 - d.time, 0.2)
                vx = float(np.clip((D - S["x_off"]) / t_m / S["gain"], self.cmd_fixed[0] - S["dv"], self.cmd_fixed[0] + S["dv"]))
                self.ctl.cmd = np.array([vx, float(np.clip(vy, -S["lim"], S["lim"])), float(np.clip(wz, -S["lim"], S["lim"]))])
            if d.time < self.k_start and (abs(e_lat) > S["lat_abort"] or abs(wrap(a - yaw)) > S["yaw_abort"]):   # 合わなくなったら蹴るのをやめる
                self.mode, self.t_mid_plan, self.t_run = "run", None, d.time
                self.t_abort = d.time
                self.ctl.kobs = np.zeros(9, np.float32)
            return
        self.a = self.aim(b)
        plan = self.plan_shoot(p, u)
        self.use_short = False
        if plan is None and self.pol_short is not None and SHORT["d"][0] <= D <= SHORT["d"][1]:   # 近い：短い助走で蹴る
            plan = self.plan_shoot(p, u, SHORT)
            self.use_short = plan is not None
        self.t_mid_plan = plan[2] if plan is not None else None
        v_now = self.speed(d)
        vx = plan[0] if plan is not None else (SHOOT["v_range"][1] if D > 3.0 else 0.7)
        self.ctl.cmd = np.array([min(vx, max(v_now, 0.3) + 0.5), vy, wz])
        if D < 0.9 or abs(e_lat) > RUN_LAT + 0.7 or d.time - self.t_run > RUN_TIMEOUT:
            self.mode, self.t_mid_plan = "around", None
            return
        lead = SHORT["lead"] if self.use_short else S["lead"]
        if (plan is not None and plan[1] <= lead + 1.0 / self.ctl.freq and abs(plan[0] * S["gain"] - v_now) < 0.35 + 0.2 * self.use_short and abs(e_lat) < S["lat_commit"]
                and abs(wrap(a - yaw)) < S["yaw_commit"] and d.time - self.t_abort > 1.0):   # やめた直後は入り直さない                # 蹴る向きは胴の正面なので、向きが合ってから蹴りに入る
            self.mode = "kick"
            if self.use_short:
                self.ctl.policy = self.pol_short
            self.k_start = d.time + plan[1]
            self.k_end = self.k_start + (1 - S["duty"]) / self.ctl.freq
            self.cmd_fixed = np.array([plan[0], float(np.clip(vy, -S["lim"], S["lim"])), float(np.clip(wz, -S["lim"], S["lim"]))])
            self.ctl.cmd = self.cmd_fixed.copy()
            self.t_contact, self.hits0 = None, kf.hits
            self.log["kicks"].append(dict(t=round(float(d.time), 2), side="左右"[side], aim=round(float(np.degrees(a)), 1), pos=np.round(p, 2).tolist()))

    def kick_obs_shoot(self, d):
        S, kf, yaw = SHOOT, self.kf, yaw_of(d, self.trunk)
        t_to = self.k_start - d.time
        during = self.k_start <= d.time <= self.k_end
        t_mid = (self.k_start + self.k_end) / 2 - d.time
        p = self.pos(d)
        moving = self.path is not None
        show = t_mid <= S["show_moving"] if moving else t_to <= S["show_static"]
        rel = rot(-yaw, self.ball_at(max(t_mid, 0.0)) - p)
        bvel = rot(-yaw, kf.x[3:5])
        kicked = self.t_contact is not None and d.time - self.t_contact < S["kobs_after"]
        if kicked:                                                      # 当たった直後：ボールは胴の正面へ飛んでいると見込む
            rel, bvel, show = rot(-yaw, self.b_touch - p), np.array([S["kicked_v"], 0.0]), True
        self.ctl.kobs = np.hstack([1.0, self.side == 0, self.side == 1, np.clip(t_to, 0.0, 1.5), during, rel if show else (0.0, 0.0), bvel if show else (0.0, 0.0)]).astype(np.float32)
        done_at = (self.t_contact + 0.3) if self.t_contact is not None else self.k_end + 0.6
        if d.time >= done_at or (kf.hits > self.hits0 and self.t_contact is None and d.time < self.k_start):
            self.mode, self.t_after = "after", d.time
            self.ctl.kobs = np.zeros(9, np.float32)
            self.ctl.policy = self.pol_main

    def run_up(self, d):
        """run_kick.run の「ボールへ走る」と同じ：蹴る足の線がボールを通るように走り、間に合う 1 歩を選んで予定を決める。"""
        kf, side = self.kf, self.side
        a, yaw, p = self.a, yaw_of(d, self.trunk), self.pos(d)
        u, n_ = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        lat_sign = 1.0 if side == 0 else -1.0
        line_y, x_off = LINE_Y[0], XOFF[0]

        def meet():
            if self.path is None:
                return None
            for tau, pb, _ in self.path:
                if tau >= 0.6 and np.linalg.norm(pb - x_off * u - lat_sign * line_y * n_ - p) <= V_MEET * tau:
                    return tau
            return None
        t_meet = meet() if self.mode == "run" else None
        if self.mode == "kick":
            t_aim = (self.k_start + self.k_end) / 2 - d.time
        else:
            t_aim = t_meet if t_meet is not None else (self.t_mid_plan if self.t_mid_plan is not None else 0.0)
        b = self.ball_at(t_aim)
        D = float((b - p) @ u)
        e_lat = float((p - b) @ n_ + lat_sign * line_y)
        head = a - np.arctan(K_HEAD * e_lat / max(D - X_OFF, 0.8))
        wz = float(np.clip(2.0 * wrap(head - yaw), -0.5, 0.5))
        vy = float(np.clip(-1.0 * e_lat, -VY_MAX, VY_MAX))
        if self.mode == "kick":
            if d.time < self.k_start - STEER_STOP:
                self.ctl.cmd = np.array([self.cmd_fixed[0], float(np.clip(vy, -0.1, 0.1)), float(np.clip(wz, -0.1, 0.1))])
            return
        if not self.kf.sliding:
            a_new = self.aim(b)                                         # 予定を決めるまでは、狙う向きをボールの位置から決め直す
            self.a = a_new
        plan = kick_plan(self.ctl.phase, side, lambda t: float((self.ball_at(t) - p) @ u), x_off=x_off, t_pref=t_meet)
        self.t_mid_plan = plan[2] if plan is not None else self.t_mid_plan
        vx = plan[0] if plan is not None else 0.9
        v_now = self.speed(d)
        self.ctl.cmd = np.array([min(vx, v_now + 0.6), vy, wz])
        if D < 0.7 or abs(e_lat) > RUN_LAT + 0.7 or d.time - self.t_run > RUN_TIMEOUT:
            self.mode, self.t_mid_plan = "around", None
            return
        if plan is not None and plan[1] <= LEAD and abs(plan[0] - v_now) < 0.35 and abs(e_lat) < LAT_COMMIT and not kf.sliding:
            self.mode = "kick"
            self.k_start = d.time + plan[1]
            self.k_end = self.k_start + (1 - float(re_.duty_of(plan[0]))) / FREQ
            self.cmd_fixed = np.array([plan[0], float(np.clip(vy, -0.1, 0.1)), float(np.clip(wz, -0.1, 0.1))])
            self.ctl.cmd = self.cmd_fixed.copy()
            self.t_contact, self.hits0 = None, kf.hits
            self.log["kicks"].append(dict(t=round(float(d.time), 2), side="左右"[side], aim=round(float(np.degrees(a)), 1), pos=np.round(p, 2).tolist()))

    def kick_obs(self, d):
        kf, yaw = self.kf, yaw_of(d, self.trunk)
        t_to = self.k_start - d.time
        during = self.k_start <= d.time <= self.k_end
        t_mid = (self.k_start + self.k_end) / 2 - d.time
        v_ball = self.path[0][2] if self.path is not None else np.zeros(2)
        rel = rot(-yaw, self.ball_at(t_mid) - self.pos(d))
        aim_rel = wrap(self.a + MIRROR_AIM_BIAS - yaw)
        moving = self.path is not None
        show = t_to <= (SHOW_MOVE if moving else SHOW)
        ko = [1.0, self.side == 0, self.side == 1, np.clip(t_to, 0.0, 1.5), during, *(rel if show else (0.0, 0.0)), aim_rel]
        if self.ctl.n_extra > rk.N_EXTRA:
            ko += list(rot(-yaw, v_ball) if show else (0.0, 0.0))
        self.ctl.kobs = np.array(ko, np.float32)
        done_at = (self.t_contact + 0.3) if self.t_contact is not None else self.k_end + 0.6
        if d.time >= done_at or (kf.hits > self.hits0 and self.t_contact is None and d.time < self.k_start):   # 蹴る前に誰かがボールを動かした
            self.mode, self.t_after = "after", d.time
            self.ctl.kobs = np.zeros(self.ctl.n_extra, np.float32)

    def think(self, d):
        kf = self.kf
        if self.mode == "down":
            return
        self.frame += 1
        if self.mode in ("getup", "stand"):                             # 立つまでは目は動かしたまま
            self.see(d)
            if self.mode == "getup" and d.qpos[self.q0 + 2] > 0.58 and float(d.xmat[self.trunk][8]) > 0.9 and np.linalg.norm(d.qvel[self.v0:self.v0 + 3]) < 1.2:
                self.mode, self.t_up = "stand", d.time
                self.log["getups"].append(round(float(d.time - self.t_getup), 2))
                self.ctl.phase, self.ctl.last_act, self.ctl.cmd = 0.0, np.zeros_like(self.ctl.last_act), np.zeros(3)
                self.ctl.kobs = np.zeros(self.ctl.n_extra, np.float32)
                self.ctl.mirror = False
                self.ctl.db_on = False
            if self.mode == "stand" and d.time - self.t_up > 0.5:
                self.mode, self.t_mid_plan = "around", None
            if kf.x is not None:
                self.look_around(d)
            return
        self.see(d)
        self.hist.append((float(d.time), self.mode, self.ctl.cmd.copy(), self.speed(d)))
        if kf.x is None:                                                # 見つかるまで、首を振りながら体ごと回る
            if d.time > 0.5:
                self.ctl.cmd = np.array([0.3, 0.0, WZ_MAX])
            self.keep_off_walls(d)
            self.look_around(d)
            return
        self.path = kf.path(4.0, 0.02) if kf.speed() > 0.15 else None
        if self.mode == "around" and d.time - self.last_seen > LOST_TURN:   # 見失った：その場で、最後に見た所の向きへ回って探す
            bl = kf.x[:2] - self.pos(d)                                 # （いつも左回りだと、右へ向き直る途中で見失った時に逆へ 1 周近く回った。種 8）
            s_ = 1.0 if wrap(float(np.arctan2(bl[1], bl[0])) - yaw_of(d, self.trunk)) >= 0 else -1.0
            self.ctl.cmd = np.array([0.3, 0.0, s_ * WZ_MAX])
            self.keep_off_walls(d)
            self.look_around(d)
            return
        if self.mode == "look" and d.time > 0.4:
            self.mode = "around"
        n_hits = kf.hits
        if n_hits > self.hits_seen:                                     # ボールが何かに当たった
            self.hits_seen, self.t_hit = n_hits, d.time
            self.last = 1.0 if (self.t_contact is not None and d.time - self.t_contact < 0.2) else -1.0
        if self.wait_kickoff:
            if d.time > KICKOFF_MAX or (kf.speed() > 0.3 and kf.hits > 0):
                self.wait_kickoff = False
            else:
                w = kf.x[:2] + np.array([-self.attack_x * KICKOFF_R, 1.2 * (1.0 if self.attack_x > 0 else -1.0)])   # シュートの線から外れて待つ
                self.ctl.cmd = self.to_point(d, w, 0.0 if self.attack_x > 0 else np.pi) * (np.linalg.norm(w - self.pos(d)) > 0.4)
                self.look_around(d)
                return
        if self.mode != "around":
            self.branch = self.mode
            self.tac_cmd = None
        if self.mode == "around" and self.tactics is not None and self.tactics.db and self.ctl.db_policy is not None:
            self.branch = "tactic"                                      # ドリブルありの作戦の方策：回り込み・ドリブルを始めるのも方策が決める
            if self.frame % TACTICS_EVERY == 0:
                self.tactic_step(d)
            elif self.tac_cmd is not None:
                self.ctl.cmd = self.tac_cmd.copy()
        elif self.mode == "around":
            free = self.tactics is None or (self.hybrid and np.linalg.norm(self.opp_p - self.pos(d)) > HYBRID_D)
            if free and self.db_wanted():
                self.branch = "db_approach"
                self.db_approach(d)                                     # ゴールから遠い：ボールのすぐ後ろに付いて、ドリブルで運ぶ
            elif self.tactics is None:
                self.branch = "around"
                self.around(d)
            elif self.hybrid and np.linalg.norm(self.opp_p - self.pos(d)) > HYBRID_D and kf.speed() < 0.5:
                self.branch = "around"
                self.around(d)                                          # 相手が遠く、ボールが止まっている：まっすぐ蹴りに行く
            elif self.frame % TACTICS_EVERY == 0:
                self.branch = "tactic"
                self.tactic_step(d)
            elif self.branch == "tactic" and self.tac_cmd is not None:
                self.ctl.cmd = self.tac_cmd.copy()
        elif self.mode == "dribble":
            self.dribble_step(d)
        elif self.mode == "kick" and self.ctl.db_on:
            self.db_kick_step(d)
        if self.mode in ("run", "kick") and not getattr(self.ctl, "db_on", False):
            (self.run_up_shoot if self.shoot else self.run_up)(d)
        if self.mode == "kick" and not getattr(self.ctl, "db_on", False):
            (self.kick_obs_shoot if self.shoot else self.kick_obs)(d)
        if self.mode == "after" and d.time - self.t_after >= AFTER_KICK:
            self.mode, self.t_mid_plan = "around", None
        if KEEP_OFF > 0 and self.mode not in ("run", "kick", "dribble"):
            self.keep_off_ball(d)
        self.keep_off_walls(d)
        self.smooth_cmd()
        self.look_around(d)
        if TRACE and self.frame % 5 == 0:                               # 調べるため：0.1 秒ごとの動き（TRACE=1）
            p = self.pos(d)
            self.log.setdefault("trace", []).append(dict(t=round(float(d.time), 2), mode=self.mode, br=self.branch, p=np.round(p, 2).tolist(),
                                                         yaw=round(float(np.degrees(yaw_of(d, self.trunk))), 0), ball=np.round(d.qpos[self.ball_q:self.ball_q + 2], 2).tolist(),
                                                         kf=np.round(kf.x[:2], 2).tolist(), opp=np.round(self.opp_p, 2).tolist(),
                                                         cmd=np.round(self.ctl.cmd, 2).tolist(), v=round(self.speed(d), 2),
                                                         obs=np.round(getattr(self, "last_obs", np.zeros(0)), 3).tolist()))

    def keep_off_ball(self, d):
        """蹴る動きの外では、ボールに足を当てない：胴の前のボールが KEEP_OFF より近ければ、前へ進まず、横へよける。"""
        yaw = yaw_of(d, self.trunk)
        r = rot(-yaw, self.kf.x[:2] - self.pos(d))                     # 胴から見たボール（前・左）
        if r[0] < -0.15 or np.hypot(*r) > KEEP_OFF or abs(r[1]) > 0.5:
            return
        c = self.ctl.cmd
        c[0] = min(c[0], -0.2 if r[0] < KEEP_OFF - 0.25 else 0.0)
        c[1] = -0.3 if r[1] >= 0 else 0.3
        self.log["keep_off"] = self.log.get("keep_off", 0) + 1

    def smooth_cmd(self):
        """回る指令を急に変えない（走りながら右いっぱい→左いっぱいへ切り替えると倒れた：logs/match/turn_test2.py）。"""
        c = self.ctl.cmd
        rate = 2 * WZ_RATE if self.wall_turn else WZ_RATE               # 板が近い時は早く向きを変える
        self.wall_turn = False
        c[2] = self.wz_prev + float(np.clip(c[2] - self.wz_prev, -rate / FPS, rate / FPS))
        self.wz_prev = float(c[2])
        if self.mode in ("around", "look", "stand"):                    # 走る速さの指令も急に変えない（速く走っている時に後ろ向きの指令へ切り替えて倒れた：種 5 の赤）
            c[:2] = self.vxy_prev + np.clip(c[:2] - self.vxy_prev, -V_RATE / FPS, V_RATE / FPS)
        self.vxy_prev = c[:2].copy()

    def keep_off_walls(self, d):
        """板の柵：板へ向かう速さを、板までの距離に応じて落とす。近ければ後ろへ下がり、競技場の真ん中の側へ曲がる。"""
        p, yaw = self.pos(d), yaw_of(d, self.trunk)
        lim = np.array([scene.FIELD_X, scene.FIELD_Y])
        heading = np.array([np.cos(yaw), np.sin(yaw)])
        room = lim - np.abs(p)                                          # 板までの距離（x・y）
        out = heading * np.sign(p)                                      # 板へ向かう成分
        vmax, near = 9.0, False
        for i in range(2):
            if out[i] > 0.1 and room[i] < FENCE_D:
                vmax = min(vmax, (room[i] - FENCE_MIN) / out[i] * FENCE_K)
                near = True
        if not near:
            return
        if self.mode in ("run", "kick") and self.t_contact is None:     # 蹴りに行く途中で板に近づいたら、蹴るのをやめる
            if vmax > 0.6:
                return
            self.mode, self.t_mid_plan = "around", None
            self.t_abort = d.time
            self.ctl.kobs = np.zeros(self.ctl.n_extra, np.float32)
            self.ctl.db_on = False
        err = wrap(float(np.arctan2(-p[1], -p[0])) - yaw)
        turn = 1.0 if err >= 0 else -1.0
        want = float(self.ctl.cmd[2])
        if WALL_TURN_WANT and abs(want) > 0.05:                         # 頭脳が回りたい向きでも板から顔がそれるなら、その向きに回る
            dh = np.sign(want) * np.array([-np.sin(yaw), np.cos(yaw)])   # その向きに回った時の、胴の向きの変わり方
            if all(dh[i] * np.sign(p[i]) <= 0 for i in range(2) if out[i] > 0.1 and room[i] < FENCE_D):
                turn = float(np.sign(want))                             # （真ん中の向きへ回ると、蹴る向きまで遠回りで 1 回転近く回った：K4 の種 26 の赤）
        self.ctl.cmd = np.array([float(np.clip(min(self.ctl.cmd[0], vmax), -0.3, 1.5)), self.ctl.cmd[1], WZ_MAX * turn])
        self.wall_turn = True

    def look_around(self, d):
        if d.time - self.last_seen > 0.8 or self.kf.x is None:
            # まだ一度も位置を測れていない時は、片目だけに映った（last_seen を進める）ことで振り方を始めからやり直さない
            # （やり直すと右へ振るところばかり繰り返し、左のボールを 20 秒見つけられなかった。measure_straight の種 1〜48 で 19 回。2026-12-08）
            st_ = d.time if self.kf.x is None else d.time - self.last_seen - 0.8
            goal = np.array([1.45 * np.sin(3.0 * st_), 0.75 - 0.35 * np.cos(1.2 * st_)])
        else:
            need = np.array(neck_ik(d, self.m, self.kf.ahead(d.time + LATENCY + 0.05), self.prefix))
            goal = np.array([np.clip(need[0], *scene.NECK_YAW_RANGE), np.clip(need[1], *scene.NECK_PITCH_RANGE)])
        self.neck = self.neck + np.clip(goal - self.neck, -NECK_SPEED / FPS, NECK_SPEED / FPS)
        d.ctrl[self.a_yaw], d.ctrl[self.a_pitch] = self.neck


def load_mean_policy(name, obs):
    """左右対称の包みで学習した方策（shoot1・dribble1 など）→ 観測から、行動の平均（tanh の前）を返す関数。
    tanh は ShootController.act_step で、左右反転の 2 つを平均した後にかける（学習の sym_net と同じ順）。"""
    import jax
    import jax.numpy as jp
    from brax.io import model as brax_model
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks
    net = json.loads((ROOT / "models" / name / "config.json").read_text())["network"]
    nets = ppo_networks.make_ppo_networks(
        {"state": (obs[0],), "privileged_state": (obs[1],)}, 21, preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=tuple(net["policy_hidden_layer_sizes"]), value_hidden_layer_sizes=tuple(net["value_hidden_layer_sizes"]),
        policy_obs_key=net["policy_obs_key"], value_obs_key=net["value_obs_key"])
    params = brax_model.load_params(str(ROOT / "models" / name / "params.pkl"))
    f = jax.jit(lambda o: nets.policy_network.apply(params[0], params[1], {"state": o[None], "privileged_state": jp.zeros((1, obs[1]))})[0, :21])
    return lambda o: np.asarray(f(jp.asarray(o, dtype=jp.float32)))


def load_policy(name):
    conf = json.loads((ROOT / "models" / name / "config.json").read_text())
    vel = bool(conf["env"].get("ball_vel_obs", False))
    ne = rk.N_EXTRA + (2 if vel else 0)
    p = cp.load_policy(name, obs=(rk.N_STATE_RUN + ne, rk.N_PRIV_RUN + ne + rk.N_PRIV_EXTRA))
    p.ball_vel_obs, p.name = vel, name
    return p


def paint(m, prefix, rgba):
    """ロボットの胴と腕・腿を、チームの色に塗る（見分けるため）。ボールの色とは重ならない。"""
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if b != 0 and n != "ball" and scene.PREFIXES[scene.robot_index(n)] == prefix and m.geom_contype[g] == 0:
            m.geom_matid[g] = -1
            m.geom_rgba[g] = rgba


def start_state(m, rng, solo, kickoff=False):
    """2 体を離して置く。ボールは真ん中の近く。kickoff：ボールは真ん中で、片方が先に蹴る（どちらが先かはシードで決まる）。"""
    q, c = scene.stand_state(m, ("", scene.PREFIX_B))
    first = 1 if rng.random() < 0.5 else -1
    if kickoff:
        ball = (0.0, 0.0)
        near, far = float(rng.uniform(2.5, 3.2)), float(rng.uniform(3.5, 4.5))
        places = {"": (-(near if first > 0 else far), float(rng.uniform(-0.5, 0.5)), 0.0),
                  scene.PREFIX_B: ((near if first < 0 else far), float(rng.uniform(-0.5, 0.5)), np.pi)}
    else:
        ball = (float(rng.uniform(-0.8, 0.8)), float(rng.uniform(-1.0, 1.0)))
        places = {"": (-float(rng.uniform(3.0, 4.5)), float(rng.uniform(-1.5, 1.5)), 0.0),
                  scene.PREFIX_B: (float(rng.uniform(3.0, 4.5)), float(rng.uniform(-1.5, 1.5)), np.pi)}
    if solo:
        places[scene.PREFIX_B] = (0.0, scene.FIELD_Y + 3.0, np.pi)      # 使わないほうは競技場の外に置く
    return ball, q, c, places, first


def shot_place(rng):
    """シュートの試験の置き方（K0 ①・K4 の --keeper_test で同じものを使う）：ボールは +x のゴールの真ん中から 3〜6 m・
    ゴールの正面から ±55° の所。キッカーは、ボールから見てゴールと反対の側（±70°）の 2〜3.5 m に、ボールの方を向いて立つ。"""
    r, phi = float(rng.uniform(3.0, 6.0)), float(rng.uniform(-np.radians(55), np.radians(55)))
    ball = np.array([scene.FIELD_X - r * np.cos(phi), np.clip(r * np.sin(phi), -(scene.FIELD_Y - 0.7), scene.FIELD_Y - 0.7)])
    a0 = float(np.arctan2(-ball[1], scene.FIELD_X + 0.2 - ball[0]))
    th = a0 + np.pi + float(rng.uniform(-np.radians(70), np.radians(70)))
    p = ball + float(rng.uniform(2.0, 3.5)) * np.array([np.cos(th), np.sin(th)])
    p = np.clip(p, [-scene.FIELD_X + 0.6, -(scene.FIELD_Y - 0.6)], [scene.FIELD_X - 0.6, scene.FIELD_Y - 0.6])
    yaw = float(np.arctan2(*(ball - p)[::-1])) + float(rng.uniform(-0.5, 0.5))
    return (float(ball[0]), float(ball[1])), (float(p[0]), float(p[1]), yaw)


def clear_place(rng):
    """蹴り出しの試験の置き方（K3）：青のゴール（x = −7）のキーパーエリアの中に、止まったボールとキーパー（0.7 m 以上離す）。
    キーパーは競技場の方を向く（±0.8 rad）。"""
    G = -scene.FIELD_X
    ball = np.array([G + rng.uniform(0.3, AREA_D - 0.3), rng.uniform(-(AREA_W - 0.3), AREA_W - 0.3)])
    while True:
        p = np.array([G + rng.uniform(0.3, AREA_D - 0.3), rng.uniform(-(AREA_W - 0.3), AREA_W - 0.3)])
        if np.linalg.norm(p - ball) >= 0.7:
            break
    return (float(ball[0]), float(ball[1])), (float(p[0]), float(p[1]), float(rng.uniform(-0.8, 0.8)))


def in_area(x, y, r=0.0):
    """青のキーパーエリアの中か（r：はみ出してよい分）。"""
    return -scene.FIELD_X - r <= x <= -scene.FIELD_X + AREA_D + r and abs(y) <= AREA_W + r


def run(args):
    if args.shot_test or args.clear_test:
        args.solo = True
    rng = np.random.default_rng(args.seed)
    spec, m = scene.build(ball_pos=(0.0, 0.0), field=True)
    ball, q, c, places, first = start_state(m, rng, args.solo, args.kickoff)
    if args.straight:                                                   # 真っ直ぐ蹴る試験：ボールの真後ろから走り込む（足はシードで交互）
        ball = (float(rng.uniform(-1.5, 3.0)), float(rng.uniform(-2.5, 2.5)))
        g = np.array([scene.FIELD_X + 0.2, 0.0]) - np.array(ball)
        a0 = float(np.arctan2(g[1], g[0]))
        u0, n0 = np.array([np.cos(a0), np.sin(a0)]), np.array([-np.sin(a0), np.cos(a0)])
        lean = (1.0 if args.seed % 2 else -1.0) * SHOOT["foot_y"]
        p0 = np.array(ball) - 4.5 * u0 + lean * n0
        places[""] = (float(p0[0]), float(p0[1]), a0)
    elif args.dribble_test:                                             # ドリブルの試験：ゴールから遠いボールの、運ぶ向きの少し後ろに立って始める
        ball = (float(rng.uniform(-5.0, -1.0)), float(rng.uniform(-3.0, 3.0)))
        g = np.array([scene.FIELD_X + 0.2, 0.0]) - np.array(ball)
        a0 = float(np.arctan2(g[1], g[0])) + float(rng.uniform(-0.3, 0.3))
        p0 = np.array(ball) - float(rng.uniform(0.6, 1.5)) * np.array([np.cos(a0), np.sin(a0)])
        places[""] = (float(p0[0]), float(p0[1]), a0)
    elif args.far_test:                                                 # 反対側からの試験：自分のゴールの近くのボールを、相手のゴールまでドリブルで運んで蹴り込む
        ball = (float(rng.uniform(-5.0, -4.5)), float(rng.uniform(-2.0, 2.0)))
        g = np.array([scene.FIELD_X + 0.2, 0.0]) - np.array(ball)
        a0 = float(np.arctan2(g[1], g[0])) + float(rng.uniform(-0.3, 0.3))
        p0 = np.array(ball) - float(rng.uniform(0.6, 1.5)) * np.array([np.cos(a0), np.sin(a0)])
        places[""] = (float(p0[0]), float(p0[1]), a0)
    elif args.shot_test:
        ball, places[""] = shot_place(rng)
    elif args.clear_test:
        ball, places[""] = clear_place(rng)
    elif args.shots:
        ball = (float(rng.uniform(-5.0, 5.0)), float(rng.uniform(-3.5, 3.5)))
        th = float(rng.uniform(-np.pi, np.pi))
        places[""] = (float(np.clip(ball[0] + 3.5 * np.cos(th), -6, 6)), float(np.clip(ball[1] + 3.5 * np.sin(th), -3.8, 3.8)), float(rng.uniform(-np.pi, np.pi)))
    d = mujoco.MjData(m)
    d.qpos[:] = q
    d.ctrl[:] = c
    J = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    bq, bv = m.jnt_qposadr[J("ball_free")], m.jnt_dofadr[J("ball_free")]
    d.qpos[bq:bq + 3] = [ball[0], ball[1], scene.BALL_R]
    for pre, (x, y, yaw) in places.items():
        t = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pre + scene.TORSO)
        a_ = m.jnt_qposadr[m.body_jntadr[t]]
        d.qpos[a_:a_ + 2] = x, y
        d.qpos[a_ + 3:a_ + 7] = np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)
    for pre, (_, rgba, _) in TEAM.items():
        paint(m, pre, rgba)
    mujoco.mj_forward(m, d)
    shoot = args.policy.startswith("shoot")
    if args.policy == "shoot3":                                         # 助走が短くても蹴れる方策
        SHOOT.update(lead=0.6, run_d=1.1, behind=1.6, room=1.2, v_range=(0.4, 1.6))
    policy = load_mean_policy(args.policy, obs=(85, 122)) if shoot else load_policy(args.policy)
    bias = tuple(np.radians(float(x)) for x in args.aim_bias.split(","))
    short_pol = load_mean_policy("shoot3", obs=(85, 122)) if (args.short and shoot) else None
    db_pol = load_mean_policy(args.dribble, obs=(85 + dc.N_DB, 122 + dc.N_DB)) if (args.dribble and shoot) else None
    if args.dribble and DRIBBLE["kick"] is None:
        lv = json.loads((ROOT / "models" / args.dribble / "config.json").read_text())["env"]["level"]
        DRIBBLE["kick"] = "policy" if lv >= 2 else "shoot1"
    shared = mujoco.Renderer(m, scene.EYE_H, scene.EYE_W)
    tac = Tactics(args.tactics_name) if args.tactics != "none" else None
    getup = cp.load_policy(args.getup, obs=(GETUP_N, GETUP_N + 27)) if args.getup else None
    players = [Player(m, d, policy, "", +1, shared, tac if args.tactics in ("blue", "both") else None, getup, shoot, bias)]
    if not args.solo:
        players.append(Player(m, d, policy, scene.PREFIX_B, -1, shared, tac if args.tactics in ("red", "both") else None, getup, shoot, bias))
    for p in players:
        p.hybrid = args.hybrid
        p.pol_main = p.ctl.policy
        p.pol_short = short_pol if (args.short and shoot) else None
        p.ctl.db_policy = db_pol
        p.stop_at_goal = args.dribble_test
        p.wait_kickoff = args.kickoff and p.attack_x != first and not args.solo          # 相手が蹴るまで、ボールから離れて待つ
    ball_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
    ball_body = m.geom_bodyid[ball_geom]
    floor_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    root = m.body_rootid

    ff = view = None
    if args.video:
        out = Path(args.video)
        out.parent.mkdir(parents=True, exist_ok=True)
        view = mujoco.Renderer(m, 720, 1280)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.0, 0.0, 0.0]
        cam.distance, cam.azimuth, cam.elevation = 17.0, 90.0, -42.0
        f_big, f_small = ImageFont.truetype(FONT, 28, index=0), ImageFont.truetype(FONT, 20, index=0)
        ff = subprocess.Popen([shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1600x900", "-r", str(FPS),
                               "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)

    result = dict(seed=args.seed, solo=args.solo, ball0=np.round(ball, 2).tolist(), places={TEAM[k][0]: np.round(v, 2).tolist() for k, v in places.items()},
                  winner=None, end=None, t_end=None, goal_kind=None, ball_speed_max=0.0, kf_err_cm=[], touches=[])
    t_clear = None                                                      # 蹴り出しの試験：ボールがエリアの外へ出た時刻
    if args.clear_test:
        result.update(keeper_out=False, t_out=None, out_pos=None)
    done = False
    last_touch = None                                                   # 審判の記録：最後にボールに触れたロボットと、触れた所（ゴールが狙った蹴りかを決める）
    n_after, t_end_show, lost = 0, None, []
    pend = []
    for k in range(int(args.seconds * FPS)):
        t_frame = k / FPS
        while d.time < t_frame - 1e-9 and not done:
            for p in players:
                if d.time >= p.t_next - 1e-9:
                    p.t_next = d.time + 0.02
                    if p.mode == "down":
                        continue
                    if p.mode == "getup":
                        p.getup_step(d)
                    else:
                        p.ctl.act_step(d)
            scene.step(m, d)
            bp = d.qpos[bq:bq + 3]
            result["ball_speed_max"] = max(result["ball_speed_max"], float(np.linalg.norm(d.qvel[bv:bv + 3])))
            for cc in d.contact[:d.ncon]:                               # 記録：ボールに触れたロボットと所。蹴る動きの中で、蹴る足で当てたものだけを「蹴り」とする
                if ball_geom not in (cc.geom1, cc.geom2):
                    continue
                ob = m.geom_bodyid[cc.geom2 if cc.geom1 == ball_geom else cc.geom1]
                p = next((q for q in players if root[ob] == root[q.trunk]), None)
                if p is None:
                    continue
                part = "蹴り" if (p.mode == "kick" and ob == p.feet[p.side]) else ("足" if ob in p.feet else "体")
                if last_touch is None or last_touch[1] is not p or last_touch[2] != part or d.time - last_touch[0] > 0.1:
                    result["touches"].append(dict(t=round(float(d.time), 2), team=TEAM[p.prefix][0], part=part, mode=p.mode, v=round(p.speed(d), 2),
                                                   hybrid=bool(p.hybrid and np.linalg.norm(p.opp_p - p.pos(d)) > HYBRID_D)))
                last_touch = (float(d.time), p, part)
                p.ball_touch = (float(d.time), part if part != "体" else mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, ob).removeprefix(p.prefix))
            if int(round(d.time / m.opt.timestep)) % 10 == 0:           # 記録：板と相手に最後に触れた時刻（倒れた原因を見るため）
                for cc in d.contact[:d.ncon]:
                    g1, g2 = sorted((cc.geom1, cc.geom2))
                    b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
                    for p in players:
                        mine = (lambda b: root[b] == root[p.trunk])
                        other = next((b for a, b in ((b1, b2), (b2, b1)) if mine(a)), None)
                        if other is None or other == ball_body:
                            continue
                        if other == 0 and (g1 != floor_geom):
                            p.log["wall_t"] = round(float(d.time), 2)
                        elif other != 0 and not mine(other):
                            p.log["opp_t"] = round(float(d.time), 2)
            for item in [x for x in pend if d.time >= x[0]]:            # 記録：蹴った直後のボールの向きが、相手のゴールへ向かっているか
                pend.remove(item)
                _, p_, rec = item
                vb = d.qvel[bv:bv + 2]
                rec["v"] = round(float(np.hypot(*vb)), 2)                # 当たった 0.25 秒後のボールの速さ
                if np.hypot(*vb) > 0.5:
                    gx = p_.attack_x * scene.FIELD_X
                    rec["dir_err"] = round(float(np.degrees(wrap(np.arctan2(vb[1], vb[0]) - np.arctan2(-bp[1], p_.attack_x * (scene.FIELD_X + 0.2) - bp[0])))), 1)
                    rec["aim_err"] = round(float(np.degrees(wrap(np.arctan2(vb[1], vb[0]) - np.radians(rec["aim"])))), 1)   # 蹴る時に狙った向きとのずれ
                    rec["yaw_err"] = round(float(np.degrees(wrap(yaw_of(d, p_.trunk) - np.radians(rec["aim"])))), 1)    # 胴の向きと狙いのずれ（蹴った 0.25 秒後）
                    tt = (gx - bp[0]) / vb[0] if abs(vb[0]) > 0.05 else -1.0
                    rec["on_goal"] = bool(tt > 0 and abs(bp[1] + vb[1] * tt) < scene.GOAL_Y)
            for p in players:
                z = float(d.qpos[p.q0 + 2])
                p.log["trunk_z_min"] = min(p.log["trunk_z_min"], z)
                if p.mode not in ("down", "getup") and p.is_down(d):
                    p.log["falls"] += 1
                    p.log["fall_info"].append(p.fall_info(d))
                    p.hist.clear()
                    if p.getup is None:
                        p.mode = "down"
                        result.update(end=f"{TEAM[p.prefix][0]}が倒れた", t_end=round(float(d.time), 2))
                        done = True
                    else:
                        p.mode, p.t_getup = "getup", float(d.time)
                        p.get_act = np.zeros_like(p.get_act)
                if p.t_contact is None and p.mode == "kick" and np.hypot(*(bp[:2] - p.pos(d))) < 1.0:
                    for cc in d.contact[:d.ncon]:
                        if ball_geom in (cc.geom1, cc.geom2):
                            ob = m.geom_bodyid[cc.geom2 if cc.geom1 == ball_geom else cc.geom1]
                            if ob in p.feet:
                                p.t_contact = float(d.time)
                                if p.kf.x is not None and p.log["kicks"]:         # 記録：当たった時の、目で測ったボールの位置の誤差（胴の向きの座標で前・横、cm）
                                    p.log["kicks"][-1]["est_err"] = np.round(rot(-yaw_of(d, p.trunk), p.kf.x[:2] - bp[:2]) * 100, 1).tolist()
                                    p.log["kicks"][-1]["ball_rel"] = np.round(rot(-yaw_of(d, p.trunk), bp[:2] - p.pos(d)) * 100, 1).tolist()
                                p.b_touch = p.kf.x[:2].copy() if p.kf.x is not None else bp[:2].copy()
                                p.log["touches"] += 1
                                p.log["kicks"][-1]["contact"] = round(p.t_contact, 2)
                                p.log["kicks"][-1]["ball_c"] = np.round(bp[:2], 2).tolist()   # 当たった時のボールの所（本当の位置。記録だけ）
                                pend.append((d.time + 0.25, p, p.log["kicks"][-1]))
                                other = next((q for q in players if q is not p), None)
                                if other is not None and (other.mode in ("run", "kick") or np.hypot(*(bp[:2] - other.pos(d))) < 2.0):
                                    p.log["steals"] += 1             # 相手が取りに来ているボールを先に蹴った
                                break
            if args.clear_test and not done:                            # 蹴り出しの試験：ボール全体がエリアの外へ出たら、キーパーを止めて CLEAR_AFTER 秒見る
                pk = players[0].pos(d)
                if not result["keeper_out"] and not in_area(*pk):
                    result.update(keeper_out=True, t_out=round(float(d.time), 2), out_pos=np.round(pk, 2).tolist())
                if t_clear is None and not in_area(bp[0], bp[1], scene.BALL_R):
                    t_clear = float(d.time)
                    result.update(t_clear=round(t_clear, 2), ball_out=np.round(bp[:2], 2).tolist())
                if t_clear is not None and d.time >= t_clear + CLEAR_AFTER:
                    result.update(end="出した", t_end=round(float(d.time), 2))
                    done = True
            if args.shot_test and not done:                             # シュートの試験：蹴ったボールがゴールの線に着いた時刻・所・速さを記録して終わる
                kk = [x for x in players[0].log["kicks"] if "contact" in x]
                if kk:
                    rec = kk[-1]
                    sp = float(np.hypot(*d.qvel[bv:bv + 2]))
                    if "t_line" not in rec and bp[0] >= scene.FIELD_X - scene.BALL_R:
                        rec.update(t_line=round(float(d.time - rec["contact"]), 2), y_line=round(float(bp[1]), 2), v_line=round(sp, 2))
                        if abs(bp[1]) >= scene.GOAL_Y:
                            result.update(end="枠の外", t_end=round(float(d.time), 2))
                            done = True
                    elif d.time - rec["contact"] > 0.5 and sp < 0.05:
                        result.update(end="止まった", t_end=round(float(d.time), 2))
                        done = True
            if abs(bp[0]) > scene.FIELD_X + scene.BALL_R and abs(bp[1]) < scene.GOAL_Y:   # ボール全体がゴールの線を越えた
                sign = 1.0 if bp[0] > 0 else -1.0
                scorer = next((p for p in players if p.attack_x == sign), None)
                result.update(winner=TEAM[scorer.prefix][0] if scorer else "（いない側）", end="ゴール", t_end=round(float(d.time), 2))
                if last_touch is None:
                    result["goal_kind"] = "誰も触れず"
                elif last_touch[1] is not scorer:
                    result["goal_kind"] = "自分のゴールへ"
                else:
                    result["goal_kind"] = "狙った蹴り" if last_touch[2] == "蹴り" else last_touch[2] + "が当たった"
                done = True
        if done:
            t_end_show = t_end_show if t_end_show is not None else d.time
            n_after += 1
        else:
            for p in players:
                if t_clear is not None and p.mode not in ("down", "getup", "stand"):   # 蹴り出した後：その場に止まる（試合では位置取りへ戻る）
                    p.ctl.cmd = np.zeros(3)
                    p.ctl.kobs = np.zeros_like(p.ctl.kobs)
                    p.ctl.policy = p.pol_main
                    p.mode = "after"
                    continue
                p.think(d)
                p.log["frames"] = p.log.get("frames", 0) + 1
                p.log["slow"] = p.log.get("slow", 0) + (p.speed(d) < 0.3)
                modes = p.log.setdefault("modes", {})
                modes[p.mode] = modes.get(p.mode, 0) + 1
                if p.kf.x is not None:                                  # 比べるための記録：見えている時の誤差と、見失っている時の誤差
                    e_ = round(float(np.linalg.norm(p.kf.x[:2] - d.qpos[bq:bq + 2])) * 100, 1)
                    (result["kf_err_cm"] if d.time - p.last_seen < 0.2 else lost).append(e_)
                    if DEBUG and e_ > 100 and k % 10 == 0:
                        print(f"[KF] {d.time:5.2f} {TEAM[p.prefix][0]} 誤差 {e_:.0f} cm KF {np.round(p.kf.x[:2], 2)} 本当 {np.round(d.qpos[bq:bq + 2], 2)} 最後に見た {p.last_seen:.2f} 速さ {p.kf.speed():.2f}", flush=True)
            if any(p.arrived for p in players):                         # ドリブルの試験：ゴールの近くまで運んだ
                result.update(end="運んだ", t_end=round(float(d.time), 2), ball_end=np.round(d.qpos[bq:bq + 2], 2).tolist())
                done = True
        if args.log_every and k % args.log_every == 0:
            print(" ".join(f"{d.time:5.2f} {TEAM[p.prefix][0]} {p.mode:6s} 胴 {np.round(p.pos(d), 2)} 向き {np.degrees(yaw_of(d, p.trunk)):6.1f}"
                           f" 指令 {np.round(p.ctl.cmd, 2)} 速さ {p.speed(d):.2f}" for p in players)
                  + f" ボール {np.round(d.qpos[bq:bq + 2], 2)} 速さ {np.hypot(*d.qvel[bv:bv + 2]):.2f}", flush=True)
        if ff is not None:
            if args.follow:                                             # 青のロボットを近くから追いかける（ドリブルの様子を見るため）
                cam.lookat[:] = [*players[0].pos(d), 0.3]
                cam.distance, cam.azimuth, cam.elevation = 5.0, 120.0, -28.0
            view.update_scene(d, camera=cam)
            frame = Image.new("RGB", (1600, 900), (0, 0, 0))
            frame.paste(Image.fromarray(view.render()), (0, 0))
            dr = ImageDraw.Draw(frame)
            dr.line([(1280, 0), (1280, 720)], fill=(90, 90, 90), width=2)
            dr.line([(0, 720), (1600, 720)], fill=(90, 90, 90), width=2)
            for i, p in enumerate(players):
                if p.seen is not None:
                    im = overlay_eye(p.seen["imgs"]["left_eye"], p.seen["det"]["left_eye"], f"{TEAM[p.prefix][0]}の左目", f_small).resize((320, 180))
                    frame.paste(im, (1280, 180 * i))
            title = (f"ドリブルの試験（{args.dribble}）：ゴールから {DRIBBLE['shoot_r']:.0f} m まで運ぶ" if args.dribble_test
                     else f"反対側からドリブルしてシュート（{args.dribble}）" if args.far_test
                     else "シュートの試験（3〜6 m から 1 回蹴る）" if args.shot_test
                     else "蹴り出しの試験（エリアの中のボールを外へ）" if args.clear_test
                     else "ロボット対戦（先にゴールしたほうが勝ち）")
            dr.text((20, 728), f"{d.time:5.1f} 秒　{title}", fill=(255, 255, 255), font=f_big)
            for i, p in enumerate(players):
                dr.text((20, 772 + 34 * i), f"{TEAM[p.prefix][0]}：{MODE_NAME[p.mode]}　胴の速さ {p.speed(d):.2f} m/s", fill=TEAM[p.prefix][2], font=f_small)
            dr.text((820, 772), f"ボールの速さ {np.hypot(*d.qvel[bv:bv + 2]):4.2f} m/s", fill=(255, 255, 255), font=f_small)
            if result["end"]:
                msg = (("ゴール！" if args.far_test else f"{result['winner']}の勝ち！") if result["winner"]
                       else (f"終わり：{result['end']}" if (args.dribble_test or args.far_test) else f"試合終了：{result['end']}"))
                dr.text((820, 728), msg, fill=(255, 220, 80), font=f_big)
            ff.stdin.write(np.asarray(frame).tobytes())
        if done and n_after > 2 * FPS:
            break
    if ff is not None:
        ff.stdin.close()
        ff.wait()
    if result["end"] is None:
        result.update(end="時間切れ", t_end=round(float(d.time), 2))
    result.setdefault("ball_end", np.round(d.qpos[bq:bq + 2], 2).tolist())
    result["ball_speed_max"] = round(result["ball_speed_max"], 2)
    e_ = np.array(result["kf_err_cm"] or [0.0])
    result["kf_err_cm"] = dict(median=round(float(np.median(e_)), 1), p95=round(float(np.percentile(e_, 95)), 1), max=round(float(e_.max()), 1),
                               lost_frames=len(lost), lost_mean=round(float(np.mean(lost)), 1) if lost else None)
    result["players"] = [dict(p.log, trunk_z_min=round(p.log["trunk_z_min"], 2), hits_seen=p.kf.hits) for p in players]
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--policy", default="shoot1")
    ap.add_argument("--solo", action="store_true", help="青だけで、ゴールへ蹴り込めるか試す")
    ap.add_argument("--tactics", choices=["none", "blue", "red", "both"], default="both", help="作戦の方策を使うチーム")
    ap.add_argument("--tactics_name", default="tactics12")
    ap.add_argument("--getup", default="getup7_1", help="起き上がりの方策の名前（none で使わない）")
    ap.add_argument("--short", action="store_true", help="ボールが近い時は、短い助走で学習した方策（shoot3）で蹴る")
    ap.add_argument("--dribble", default=None, help="ドリブルの方策の名前（例 dribble1）。ゴールから遠いボールは、ゴールの近くまで運んでから蹴る")
    ap.add_argument("--hybrid", action=argparse.BooleanOptionalAction, default=True, help="相手が遠い時は決まった動きで蹴りに行く")
    ap.add_argument("--aim_bias", default="4,-6", help="蹴る向きの補正（度、左足・右足）。＋は左。1 体の試験で測った片寄りの分")
    ap.add_argument("--straight", action="store_true", help="1 体だけで、ボールの真後ろから走り込んで蹴り、狙った向きとのずれを測る試験")
    ap.add_argument("--shots", action="store_true", help="1 体だけで、ランダムな所のボールをゴールへ蹴る試験")
    ap.add_argument("--dribble_test", action="store_true", help="1 体だけで、ゴールから遠いボールを、ゴールから DB_SHOOT_R の所までドリブルで運ぶ試験（--solo --dribble と使う）")
    ap.add_argument("--far_test", action="store_true", help="1 体だけで、自分のゴールの近く（x −5〜−4.5）のボールを、相手のゴールまで運んで蹴り込む試験（--dribble と使う）")
    ap.add_argument("--shot_test", action="store_true", help="1 体だけで、相手のゴールから 3〜6 m の色々な所のボールを 1 回蹴り、蹴ったボールの速さ・向き・ゴールの線までの時間を測る（K0 ①）")
    ap.add_argument("--clear_test", action="store_true", help="1 体だけで、自分のキーパーエリアの中に止まったボールを、エリアの外へ蹴り出す試験（K3）")
    ap.add_argument("--kickoff", action="store_true", help="ボールを真ん中に置き、片方が先に蹴る（既定は、2 体が同時に向かう）")
    ap.add_argument("--video", default=None)
    ap.add_argument("--follow", action="store_true", help="動画のカメラで、青のロボットを近くから追いかける")
    ap.add_argument("--out", default=None, help="結果の JSON を書くファイル")
    ap.add_argument("--log_every", type=int, default=0, help="この枚数ごとに様子を出す")
    args = ap.parse_args()
    args.getup = None if args.getup == "none" else args.getup
    if args.dribble_test or args.far_test:                              # ドリブルの試験は 1 体だけ。相手がいないので作戦の方策は使わない
        args.solo, args.tactics = True, "none"
    res = run(args)
    print(json.dumps(res, ensure_ascii=False), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
