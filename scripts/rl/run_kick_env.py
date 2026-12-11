"""段階 10：走る勢いのまま、止まらずにボールを蹴る強化学習の環境（T1）。

段階 7.2 の走る環境（run_env.Run）に、ボールと「蹴る予定」を足したもの。走る方策 run3 の重みから続けて学習する。

- 蹴る予定：ときどき（約 2〜4 秒ごと）、どちらの足で蹴るかと狙う向きを決め、その足が次に振られる（1.6 秒以上先の）1 歩を「蹴る 1 歩」にする。
  その間は前へ走る速さの指令を変えない
- ボール：蹴る 1 歩の約 0.6〜0.9 秒前に、その 1 歩で振る足先が通るあたり（指令の速さで進んだ先の、胴の前 約 0.2 m・
  蹴る足の線の上。前後・横を少しずらす）に置く。置くのは学習の時だけ（本番では、ボールの所で蹴る 1 歩が来るように、上の制御が決める）
- 方策に渡すもの：走る環境と同じもの ＋ 蹴る予定があるか・蹴る足・蹴る 1 歩が始まるまでの時間・蹴る 1 歩の最中か・
  胴から見たボールの位置（前・横。置いた後だけ）・狙う向き（胴の向きから）。本番では、ボールの位置は目で測ったもの
- 報酬：走る環境と同じもの（蹴る 1 歩では、蹴る足の高さの報酬は使わない）＋ 蹴る 1 歩で足先がボールへ近づく・
  蹴る足で当てた直後のボールの、狙う向きの速さ・向きのずれの小ささ − 蹴る足以外で（または蹴る 1 歩の外で）ボールに触れる
- 段階（level）で、蹴る時の前へ走る速さの指令を上げる（1：0.6〜1.2 m/s、2：0.9〜1.6 m/s）
- runkick2 からの設定（--v2）：太もも・すねとボールも当たる（本番の場面と同じ）・向きの報酬を強く・速さの報酬は 5 m/s で頭打ち・
  ボールを置く前後の範囲を広く（本番では、実際の走る速さが指令より速く、ボールが予定より手前に来た）
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

import kick_cycle_env as ke
import run_env as re_

N_ACT = ke.N_ACT
BALL_R = ke.BALL_R
PARK = (0.0, 100.0)                                # ボールを使わない時に置いておく所（走っても届かない遠く）
TOE = ke.TOE
LEVELS = {1: (0.6, 1.2), 2: (0.9, 1.6)}           # 蹴る時の前へ走る速さの指令（m/s）
N_STATE_RUN, N_PRIV_RUN = 76, 105                  # 走る環境の観測の大きさ（方策・価値）
N_EXTRA = 8                                        # 足した観測：予定・蹴る足 2・始まるまで・最中・ボール 2・狙う向き
N_PRIV_EXTRA = 6                                   # 価値だけに渡す：ボールの本当の位置（胴から、3）と速さ（3）
FOOT_Y = 0.106                                     # 蹴る足の線（胴の中心から横）
NEVER = 10 ** 7
PATH_IN = 0.8                                      # 当てる点：ボールの中心から、狙う向きの後ろへ BALL_R × これだけ（表面より少し中）
PATH_H = 0.08                                      # 当てる点の高さ（ボールの中心 0.11 より少し下）
PATH_LIFT = 0.04                                   # 道筋の途中で足先を上げる量
PATH_FOLLOW = 0.15                                 # 当てた後に狙う向きへ振り抜く距離
OBS_CLIP = 100.0                                   # 観測の値の上限（絶対値）
ROLL_DECEL = 0.643                                  # 転がりの減速（scene.ROLL_DECEL と同じ。roll=True の時）


def default_config(level=1) -> config_dict.ConfigDict:
    cfg = re_.default_config(3)
    cfg.level = level
    cfg.vx_max = 1.6
    cfg.naconmax = 16 * 8192
    cfg.kick_vx = list(LEVELS[level])
    cfg.kick_vy = [-0.1, 0.1]
    cfg.kick_wz = [-0.1, 0.1]
    cfg.kick_first = [1.5, 3.5]                    # 最初の蹴る予定を決める時刻（秒）
    cfg.kick_gap = [1.0, 2.5]                      # ボールを片付けてから、次の予定を決めるまで（秒）
    cfg.kick_lead = 1.6                            # 予定を決めてから、蹴る 1 歩が始まるまでの最短（秒。指令の速さに慣れる時間）
    cfg.place_lead = [0.6, 0.9]                    # ボールを置くのは、蹴る 1 歩が始まるこれだけ前（秒）
    cfg.ball_x = [0.14, 0.26]                      # 当たる時の、胴から前へのボールの中心（予定）
    cfg.leg_ball = False                           # 太もも・すねとボールも当たるか
    cfg.roll = False                               # ボールの転がりの摩擦を本番と同じにする（約 0.76 m/s² で減速）
    cfg.moving_p = 0.0                             # 蹴る予定のうち、ボールを転がして置く割合（段階 11）
    cfg.ball_v = [0.3, 1.2]                        # 転がすボールの、蹴る 1 歩の真ん中の時刻の速さ（m/s）
    cfg.ball_come = 1.05                           # 転がすボールの来る向き：真正面からロボットへ向かう向きから ±この角度（rad）
    cfg.roll_t = [1.0, 1.5]                        # 転がすボールを置くのは、蹴る 1 歩の真ん中のこれだけ前（秒）
    cfg.ball_vel_obs = False                       # 方策にボールの速さ（胴の向きの座標、2）も渡す
    cfg.touch_dv = 0.3                             # 当たったとみなす、0.02 秒でのボールの速さの変わり（m/s）
    cfg.obs_bias_v = [0.0, 0.0]                    # 目で測るボールの速さの片寄りの大きさ（前・横、m/s、1 回の蹴りの間は一定）
    cfg.obs_bias_p = 0.0                           # 目で測るボールの位置の一定の片寄りの大きさ（m）
    cfg.mirror_p = 0.0                             # 左右反転の練習（右足で蹴る。方策から見ると左足）の割合。1 回の練習（20 秒）ごとに決める
    cfg.ball_y = 0.04                              # 蹴る足の線からの横のずれ（±）
    cfg.aim = [-0.15, 0.15]                        # 狙う向き（予定を決めた時の胴の向きから、rad）
    cfg.kick_left_p = 0.5                          # 左足で蹴る予定の割合
    cfg.kick_win = 0.3                             # 当てた後、ボールの速さを見る時間（秒）
    rs = cfg.reward_config.scales
    rs.kick_reach = 5.0                            # 蹴る 1 歩で、足先がボールの中心へ近づく
    rs.kick_path = 0.0                             # 蹴る 1 歩で、足先が道筋の目標に沿う（config_v4 から使う）
    rs.kick_align = 0.0                            # 蹴る足で当てた瞬間、ボールの中心と足先の中心の横のずれが小さい（config_v7 から使う）
    rs.post_tilt = 0.0                             # 蹴る 1 歩の始まりから、終わりの 1 秒後まで：胴の傾き（config_v10 から使う）
    rs.post_angvel = 0.0                           # 同じ間：胴が前後・左右に回る速さ
    rs.post_fall = 0.0                             # 同じ間に倒れる
    rs.ball_speed = 30.0                           # 蹴る足で当てた直後の、狙う向きのボールの速さ（6 m/s で 1）
    rs.ball_dir = 10.0                             # 当てた直後のボールの向きが、狙う向きに合う
    rs.bad_touch = -100.0                          # 蹴る足以外で、または蹴る 1 歩の外でボールに触れる（1 回ごと）
    cfg.ball_v_cap = 6.0                           # ball_speed の頭打ち（m/s）
    cfg.reward_config.sigma_reach = 0.01
    cfg.reward_config.sigma_path = 0.004           # 道筋の目標とのずれ（約 6 cm で点が 1/e）
    cfg.reward_config.sigma_align = 0.0004         # 当てた瞬間の横のずれ（約 2 cm で点が 1/e）
    cfg.reward_config.sigma_dir = 0.02
    return cfg


def config_v2(cfg):
    cfg.leg_ball = True
    cfg.ball_x = [0.10, 0.45]
    cfg.ball_v_cap = 5.0
    cfg.reward_config.scales.ball_speed = 20.0
    cfg.reward_config.scales.ball_dir = 30.0
    cfg.reward_config.sigma_dir = 0.01
    return cfg


def config_v3(cfg):
    """段階 11：転がってくるボールも蹴る。ボールの転がりを本番と同じにし、方策にボールの速さも渡す。"""
    cfg = config_v2(cfg)
    cfg.roll = True
    cfg.moving_p = 0.6
    cfg.ball_vel_obs = True
    return cfg


# 左右反転（scripts/run_kick.py の mirror_joints・mirror_obs と同じ）。21 関節の並び（腕 8・腰 1・脚 12）で、左右を入れ替え、
# 横に倒す・ひねる関節（ロール・ヨー・腰）は向きを逆にする
MIRROR_PERM = np.r_[4:8, 0:4, 8, 15:21, 9:15]
MIRROR_SIGN = np.array([1, -1, 1, -1] * 2 + [-1] + [1, -1, -1, 1, 1, -1] * 2, np.float32)


def mirror_joints(v):
    return jp.asarray(MIRROR_SIGN) * v[..., MIRROR_PERM]


def mirror_state(o, n_extra):
    """方策の観測（走る 76 ＋ 蹴る予定 n_extra）を左右反転する。"""
    o = o.at[jp.array([1, 3, 5, 70, 71, 72, 73])].multiply(-1.0)        # 重力の横・回る速さ（前後・縦の軸）・指令の横と回る・位相
    for a in (6, 27, 48):
        o = o.at[a:a + 21].set(mirror_joints(o[a:a + 21]))
    k = N_STATE_RUN
    o = o.at[k + 1].set(o[k + 2]).at[k + 2].set(o[k + 1])               # 蹴る足
    o = o.at[jp.array([k + 6, k + 7])].multiply(-1.0)                    # ボールの横・狙う向き
    if n_extra > N_EXTRA:
        o = o.at[k + 9].multiply(-1.0)                                   # ボールの横の速さ
    return o


def mirror_priv(p, n_extra):
    """価値に渡す観測（方策の観測 ＋ 体の速さ 3・高さ・足の高さ 2・関節の力 23 ＋ ボール 6）を左右反転する。"""
    n = N_STATE_RUN + n_extra
    p = p.at[:n].set(mirror_state(p[:n], n_extra))
    p = p.at[n + 1].multiply(-1.0)                                       # 体の横の速さ
    p = p.at[n + 4].set(p[n + 5]).at[n + 5].set(p[n + 4])                # 足の高さ（左右）
    p = p.at[n + 6].multiply(-1.0)                                       # 首の横の関節の力
    p = p.at[n + 8:n + 29].set(mirror_joints(p[n + 8:n + 29]))
    p = p.at[jp.array([n + 30, n + 33])].multiply(-1.0)                  # ボールの横の位置・横の速さ
    return p


def clean(x):
    """観測に壊れた値（nan・無限大）が混じったら 0 にし、大きすぎる値は切る。runkick4 の初めの学習は、1 億 2 千万回を過ぎた所で
    計算が壊れ、そのまま重みまで nan になった（観測の平均・ばらつきの見積もりに nan が入ると、元に戻らない）"""
    return jp.clip(jp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -OBS_CLIP, OBS_CLIP)


def config_v4(cfg):
    """段階 11 の 2 つ目：蹴る 1 歩の、振る足の道筋の目標を足す（向きを正確に、左右差を減らすため）。転がすのは半分。"""
    cfg = config_v3(cfg)
    cfg.moving_p = 0.5
    cfg.reward_config.scales.kick_path = 6.0
    cfg.reward_config.scales.kick_reach = 2.0
    return cfg


def config_v5(cfg):
    """段階 11 の 3 つ目：向きの正確さを一番大事にする。ボールの速さの点は 3 m/s で頭打ち（3 m 以上転がれば足りる。
    それまではボールが 8〜16 m も飛ぶ強い蹴りで、向きが ±20° ほど散らばった）、向きの点を強く、許す幅を狭く（約 4°）。"""
    cfg = config_v3(cfg)
    cfg.ball_v_cap = 3.0
    cfg.reward_config.scales.ball_speed = 10.0
    cfg.reward_config.scales.ball_dir = 40.0
    cfg.reward_config.sigma_dir = 0.005
    return cfg


def config_v6(cfg):
    """段階 11 の 4 つ目：v5 に加えて、ボールを置く横の範囲を蹴る足の線から ±4 → ±8 cm に広げる。本番では当たった瞬間の
    ボールと足の横のずれが −10〜+14 cm 散らばり、向きのずれはそれでほぼ決まっていた（1 cm で約 2〜3°）。方策の足はボールの
    横の位置に合わせきれていなかった（相関 0.67）ので、足を横に合わせる練習を増やす。"""
    cfg = config_v5(cfg)
    cfg.ball_y = 0.08
    return cfg


def config_v7(cfg):
    """段階 11 の 5 つ目：v6 に加えて、蹴る足で当てた瞬間のボールの中心と足先の中心の横のずれ（狙う向きに直角）が小さいほど
    点を入れる（1 回の当たりで最大 300 × 0.02 = 6）。本番では向きのずれがこの横のずれでほぼ決まっていた（1 cm で約 2〜3°）。"""
    cfg = config_v6(cfg)
    cfg.reward_config.scales.kick_align = 300.0
    return cfg


def config_v8(cfg):
    """段階 11 の 6 つ目：v7 の、当てた瞬間の横のずれの点をさらに強く（重み 300 → 500、許す幅 約 2 → 約 1.7 cm）。
    v7 で向きのばらつきが ±9〜12° → ±3〜6° に減った、一番効いた点なので。"""
    cfg = config_v7(cfg)
    cfg.reward_config.scales.kick_align = 500.0
    cfg.reward_config.sigma_align = 0.0003
    return cfg


def config_v9(cfg):
    """段階 11 の 7 つ目：v8 に加えて、練習の半分を左右反転（観測を反転して方策に入れ、出力を反転して体に返す）にして、右足でも蹴る。
    本番の右足は左足用の方策を左右反転して使うが、体のわずかな左右差は学んでいなかった（右足だけ倒れる・触れずが多かった）。"""
    cfg = config_v8(cfg)
    cfg.mirror_p = 0.5
    return cfg


def config_v10(cfg):
    """段階 11 の 8 つ目：v8 に加えて、蹴る 1 歩の始まりから終わりの 1 秒後まで、胴の傾き・回る速さを強く減点し、倒れたら大きく減点する。
    横のずれの点を強くするほど倒れやすくなり（学習の場の試しの長さが約 830 → 690 → 630）、本番でも蹴った直後に倒れる回が残っていた。"""
    cfg = config_v8(cfg)
    cfg.reward_config.scales.post_tilt = -20.0
    cfg.reward_config.scales.post_angvel = -0.5
    cfg.reward_config.scales.post_fall = -100.0
    return cfg


def config_v11(cfg):
    """段階 11 の 9 つ目：v10 ＋ 練習の半分を左右反転（v9 と同じ）。"""
    cfg = config_v10(cfg)
    cfg.mirror_p = 0.5
    return cfg


def config_v13(cfg):
    """中が空のボール（転がりの減速 0.643 m/s²）で学び直す。v8 ＋ 速く回る指令（±1.2、対戦で使う）。"""
    cfg = config_v8(cfg)
    cfg.wz = [-1.2, 1.2]
    return cfg


def config_v12(cfg):
    """段階 11 の 10 個目：v8 に加えて、方策に渡すボールの値に、本番の場面と同じくらいの目の片寄りを足す。本番の場面では、
    方策に渡す「蹴る 1 歩の真ん中の時刻のボールの位置」が前後に最大 19 cm ずれていた（速さの誤差 10 cm/s ほどが、1 秒先の予測で広がる）。
    学習で足していた誤差（±2 cm）の 2〜10 倍で、倒れた回はこれが原因だった（方策に渡す値だけ本当の値にすると 9 回中 6 回倒れなくなった）。"""
    cfg = config_v8(cfg)
    cfg.obs_bias_v = [0.10, 0.02]
    cfg.obs_bias_p = 0.03
    return cfg


class RunKick(re_.Run):
    def __init__(self, config: config_dict.ConfigDict = default_config(),
                 config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None):
        mjx_env.MjxEnv.__init__(self, config, config_overrides)
        m = ke.build_model(0.43, leg_ball=self._config.leg_ball, roll=self._config.roll)
        self._n_extra = N_EXTRA + (2 if self._config.ball_vel_obs else 0)
        self._decel = ROLL_DECEL if self._config.roll else 0.0
        m.opt.timestep = self.sim_dt
        self._mj_model = m
        self._mjx_model = mjx.put_model(m, impl=self._config.impl)
        self._xml_path = ke.T1_XML.as_posix()
        q0 = np.concatenate([ke.home_qpos(), [PARK[0], PARK[1], BALL_R, 1, 0, 0, 0]])
        self._q0 = jp.array(q0)
        self._ctrl0 = jp.array(q0[7:7 + m.nu])
        self._act_idx = jp.arange(2, 2 + N_ACT)
        self._trunk = m.body("Trunk").id
        self._feet = np.array([m.body("left_foot_link").id, m.body("right_foot_link").id])
        self._bq = m.jnt_qposadr[m.joint("ball_free").id]
        self._bv = m.jnt_dofadr[m.joint("ball_free").id]
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in range(2, 2 + N_ACT)]
        self._arm_mask = jp.array([not any(k in n for k in ("Hip", "Knee", "Ankle")) for n in names], dtype=jp.float32)
        jid = [m.actuator_trnid[a, 0] for a in range(2, 2 + N_ACT)]
        rng = np.array([m.jnt_range[j] for j in jid])
        mid, half = rng.mean(axis=1), (rng[:, 1] - rng[:, 0]) / 2
        self._q_lo, self._q_hi = jp.array(mid - 0.95 * half), jp.array(mid + 0.95 * half)

    # ---------------------------------------------------------------- 蹴る予定
    def _steps(self, sec):
        return jp.round(sec / self.dt).astype(jp.int32)

    def _uni(self, key, lo_hi):
        return jax.random.uniform(key, minval=lo_hi[0], maxval=lo_hi[1])

    def _schedule(self, info, data, rng):
        """蹴る足・狙う向き・蹴る 1 歩の始まり／終わり・ボールを置く時刻を決め、指令を前へ走る速さにする。"""
        c = self._config
        k = jax.random.split(rng, 12)
        cmd = jp.array([self._uni(k[0], c.kick_vx), self._uni(k[1], c.kick_vy), self._uni(k[2], c.kick_wz)])
        side = 1 - jax.random.bernoulli(k[3], c.kick_left_p).astype(jp.int32)   # 0：左足で蹴る、1：右足で蹴る
        side = jp.where(info["mirror"], 1, side)                            # 左右反転の練習では右足（方策から見ると左足）
        d = re_.duty_of(cmd[0])
        f = info["freq"]
        ph = jp.mod(info["phase"] + jp.where(side == 0, 0.0, 0.5), 1.0)
        delta = jp.mod(d - ph, 1.0)                                        # その足が次に振られ始めるまで（位相）
        extra = jp.ceil(jp.maximum(c.kick_lead * f - delta, 0.0))          # 足りなければ、何往復か先の 1 歩にする
        start = info["step"] + jp.round((delta + extra) / (f * self.dt)).astype(jp.int32)
        swing = jp.round((1 - d) / (f * self.dt)).astype(jp.int32)
        R = data.xmat[self._trunk].reshape(3, 3)
        yaw = jp.arctan2(R[1, 0], R[0, 0])
        move = jax.random.bernoulli(k[8], c.moving_p)
        mid = start + swing // 2
        place = jp.where(move, mid - self._steps(self._uni(k[9], c.roll_t)), start - self._steps(self._uni(k[4], c.place_lead)))
        return dict(command=cmd, k_side=side, k_start=start, k_end=start + swing,
                    k_place=jp.maximum(place, info["step"] + 1),
                    k_move=move, k_vc=self._uni(k[10], c.ball_v), k_phi=self._uni(k[11], (-c.ball_come, c.ball_come)),
                    k_aim=yaw + self._uni(k[5], c.aim),
                    k_bx=self._uni(k[6], c.ball_x), k_by=self._uni(k[7], (-c.ball_y, c.ball_y)),
                    k_active=jp.array(True), k_touch=jp.array(-1, jp.int32), k_good=jp.array(False),
                    k_park=jp.array(NEVER, jp.int32), cmd_next=start + swing + self._steps(1.0),
                    k_ob=self._obs_bias(k[11]))

    def _obs_bias(self, rng):
        """1 回の蹴りの間ずっと同じ、目で測る値の片寄り：速さ（胴の向きの座標の前・横）と、位置の一定の片寄り（前・横）。"""
        c = self._config
        k1, k2 = jax.random.split(jax.random.fold_in(rng, 7))
        bv = jp.array(c.obs_bias_v)
        ev = jax.random.uniform(k1, (2,), minval=-1.0, maxval=1.0) * bv
        ep = jax.random.uniform(k2, (2,), minval=-1.0, maxval=1.0) * c.obs_bias_p
        return jp.hstack([ev, ep])

    def _ball_spot(self, data, info):
        """蹴る 1 歩の真ん中の時刻に、振る足先が通るはずの所（指令の速さで進んだ先）。
        ならした速さで見込むと、予定の前に横へ動いていた分が残って、横に 20 cm 以上ずれた"""
        R = data.xmat[self._trunk].reshape(3, 3)
        yaw = jp.arctan2(R[1, 0], R[0, 0])
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        t_c = (info["k_start"] + info["k_end"]) / 2 * self.dt - info["step"] * self.dt
        v = info["command"]
        v_w = jp.array([cy * v[0] - sy * v[1], sy * v[0] + cy * v[1]])
        lat = jp.where(info["k_side"] == 0, FOOT_Y, -FOOT_Y) + info["k_by"]
        off = jp.array([cy * info["k_bx"] - sy * lat, sy * info["k_bx"] + cy * lat])
        return data.xpos[self._trunk, :2] + v_w * t_c + off

    def _set_ball_moving(self, data, info, spot, cond):
        """蹴る 1 歩の真ん中の時刻に spot をちょうど速さ k_vc で通るように、ボールを手前に置いて転がす（一定の減速）。"""
        R = data.xmat[self._trunk].reshape(3, 3)
        yaw = jp.arctan2(R[1, 0], R[0, 0])
        phi = yaw + jp.pi + info["k_phi"]                                 # ボールの進む向き（ロボットへ向かう向きから ±）
        u = jp.array([jp.cos(phi), jp.sin(phi)])
        T = ((info["k_start"] + info["k_end"]) / 2 - info["step"]) * self.dt
        s0 = info["k_vc"] + self._decel * T
        p0 = spot - u * (info["k_vc"] * T + 0.5 * self._decel * T ** 2)
        q = jp.array([p0[0], p0[1], BALL_R, 1.0, 0.0, 0.0, 0.0])
        v = jp.array([u[0] * s0, u[1] * s0, 0.0, -u[1] * s0 / BALL_R, u[0] * s0 / BALL_R, 0.0])
        qpos = jp.where(cond, data.qpos.at[self._bq:self._bq + 7].set(q), data.qpos)
        qvel = jp.where(cond, data.qvel.at[self._bv:self._bv + 6].set(v), data.qvel)
        return data.replace(qpos=qpos, qvel=qvel)

    def _predict(self, p, v, t):
        """一定の減速で転がるボールの、t 秒後の位置。"""
        sp = jp.linalg.norm(v)
        t_stop = sp / jp.maximum(self._decel, 1e-6)
        tt = jp.minimum(t, t_stop)
        return p + v / jp.maximum(sp, 1e-6) * (sp * tt - 0.5 * self._decel * tt ** 2)

    def _set_ball(self, data, xy, cond):
        q = jp.array([xy[0], xy[1], BALL_R, 1.0, 0.0, 0.0, 0.0])
        qpos = jp.where(cond, data.qpos.at[self._bq:self._bq + 7].set(q), data.qpos)
        qvel = jp.where(cond, data.qvel.at[self._bv:self._bv + 6].set(0.0), data.qvel)
        return data.replace(qpos=qpos, qvel=qvel)

    def _kick_init(self, rng):
        c = self._config
        return dict(k_side=jp.array(0, jp.int32), k_start=jp.array(NEVER, jp.int32), k_end=jp.array(NEVER, jp.int32),
                    k_place=jp.array(NEVER, jp.int32), k_aim=jp.zeros(()), k_bx=jp.zeros(()), k_by=jp.zeros(()),
                    k_move=jp.array(False), k_vc=jp.zeros(()), k_phi=jp.zeros(()), k_toe0=jp.zeros(3), k_c=jp.zeros(3), k_ob=jp.zeros(4),
                    k_active=jp.array(False), k_touch=jp.array(-1, jp.int32), k_good=jp.array(False),
                    k_park=jp.array(NEVER, jp.int32), k_next=self._steps(self._uni(rng, c.kick_first)))

    # ---------------------------------------------------------------- 本体
    def reset(self, rng: jax.Array) -> mjx_env.State:
        c = self._config
        rng, k1, k2, k3, k4, k5, k6 = jax.random.split(rng, 7)
        nq = self._q0.shape[0]
        q = self._q0.at[7:nq - 7].add(jax.random.uniform(k1, (nq - 14,), minval=-0.03, maxval=0.03))
        data = mjx_env.make_data(self.mj_model, qpos=q, qvel=jp.zeros(self.mjx_model.nv), ctrl=self._ctrl0,
                                 impl=self.mjx_model.impl.value, naconmax=c.naconmax, njmax=c.njmax)
        data = mjx.forward(self.mjx_model, data)
        info = {"rng": rng, "step": 0, "last_act": jp.zeros(N_ACT),
                "command": self._sample_command(k2),
                "cmd_next": jp.round(jax.random.uniform(k3, minval=c.cmd_interval[0], maxval=c.cmd_interval[1]) / self.dt).astype(jp.int32),
                "freq": jax.random.uniform(k4, minval=c.freq[0], maxval=c.freq[1]),
                "phase": jp.zeros(()),
                "feet_prev": data.xpos[self._feet],
                "v_avg": jp.zeros(3),
                "push_next": jp.round(jax.random.uniform(k5, minval=c.push_interval[0], maxval=c.push_interval[1]) / self.dt).astype(jp.int32),
                "push_vec": jp.zeros(3), "push_left": 0}
        info.update(self._kick_init(k6))
        info["ball_v_prev"] = jp.zeros(2)
        info["rng"], km = jax.random.split(info["rng"])
        info["mirror"] = jax.random.bernoulli(km, c.mirror_p)              # この練習は左右反転（右足で蹴る）か
        info["first"] = {k: info[k] for k in ("command", "cmd_next", "freq", "feet_prev", "push_next", "k_next")}
        metrics = {f"reward/{k}": jp.zeros(()) for k in c.reward_config.scales.keys()}
        metrics.update(vel_err=jp.zeros(()), yaw_err=jp.zeros(()), flight=jp.zeros(()), contact_ok=jp.zeros(()),
                       kicks=jp.zeros(()), kick_good=jp.zeros(()), kick_bad=jp.zeros(()), kick_speed=jp.zeros(()),
                       kick_dir_ok=jp.zeros(()), kick_align_cm=jp.zeros(()))
        obs = self._get_obs(data, info)
        return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        info, c = state.info, self._config
        action = jp.where(info["mirror"], mirror_joints(action), action)    # 左右反転の練習：方策の出力を反転して体に返す
        ctrl = self._ctrl0.at[self._act_idx].add(action * c.action_scale)
        info["rng"], k1, k2, k3, k4, k5, k6, k7 = jax.random.split(info["rng"], 8)
        start_push = info["step"] >= info["push_next"]
        ang = jax.random.uniform(k1, minval=-jp.pi, maxval=jp.pi)
        mag = jax.random.uniform(k2, minval=c.push_force[0], maxval=c.push_force[1])
        info["push_vec"] = jp.where(start_push, jp.array([jp.cos(ang), jp.sin(ang), 0.0]) * mag, info["push_vec"])
        info["push_left"] = jp.where(start_push, 5, info["push_left"])
        info["push_next"] = jp.where(start_push, info["step"] + jp.round(
            jax.random.uniform(k3, minval=c.push_interval[0], maxval=c.push_interval[1]) / self.dt).astype(jp.int32), info["push_next"])
        xfrc = jp.zeros((self.mjx_model.nbody, 6)).at[self._trunk, :3].set(jp.where(info["push_left"] > 0, info["push_vec"], 0.0))
        data = state.data.replace(xfrc_applied=xfrc)
        info["push_left"] = jp.maximum(info["push_left"] - 1, 0)
        data = mjx_env.step(self.mjx_model, data, ctrl, self.n_substeps)
        info["step"] = info["step"] + 1
        info["phase"] = jp.mod(info["phase"] + info["freq"] * self.dt, 1.0)
        # 指令をときどき変える（蹴る予定の間は変えない：cmd_next を蹴る 1 歩の後にしてある）
        new_cmd = info["step"] >= info["cmd_next"]
        info["command"] = jp.where(new_cmd, self._sample_command(k4), info["command"])
        info["cmd_next"] = jp.where(new_cmd, info["step"] + jp.round(
            jax.random.uniform(k5, minval=c.cmd_interval[0], maxval=c.cmd_interval[1]) / self.dt).astype(jp.int32), info["cmd_next"])

        # 蹴る予定を決める
        sched = (~info["k_active"]) & (info["step"] >= info["k_next"])
        new = self._schedule(info, data, k6)
        for k, v in new.items():
            info[k] = jp.where(sched, v, info[k])
        # ボールを置く
        place = info["k_active"] & (info["step"] == info["k_place"])
        spot = self._ball_spot(data, info)
        data = self._set_ball(data, spot, place & ~info["k_move"])
        data = self._set_ball_moving(data, info, spot, place & info["k_move"])
        # 当たったか：置いた後、ボールが動き出したら、一番近い足で当たったとみなす
        bp = data.qpos[self._bq:self._bq + 3]
        bv = data.qvel[self._bv:self._bv + 3]
        placed = info["k_active"] & (info["step"] > info["k_place"])
        touch = placed & (info["k_touch"] < 0) & (jp.linalg.norm(bv[:2] - info["ball_v_prev"]) > c.touch_dv)
        dist = jp.linalg.norm(data.xpos[self._feet, :2] - bp[:2], axis=1)
        foot = jp.argmin(dist)
        good = (foot == info["k_side"]) & (info["step"] >= info["k_start"] - 3) & (info["step"] <= info["k_end"] + 5)
        info["k_touch"] = jp.where(touch, info["step"], info["k_touch"])
        info["k_good"] = jp.where(touch, good, info["k_good"])
        # 蹴る 1 歩の始まり：振る足の道筋の始まり（足先の位置）と、当てる点（真ん中の時刻にボールが来る所の、狙う向きの真後ろ）を決める
        at_start = info["k_active"] & (info["step"] == info["k_start"])
        t_half = (info["k_end"] - info["k_start"]) / 2 * self.dt
        bm = self._predict(bp[:2], bv[:2], t_half)
        a_dir = jp.array([jp.cos(info["k_aim"]), jp.sin(info["k_aim"])])
        c_pt = jp.hstack([bm - a_dir * BALL_R * PATH_IN, PATH_H])
        info["k_toe0"] = jp.where(at_start, self._toe(data, info["k_side"]), info["k_toe0"])
        info["k_c"] = jp.where(at_start, c_pt, info["k_c"])
        # 片付ける：当てたら 2 秒後、当てなければ蹴る 1 歩の 0.6 秒後
        park_at = jp.where(info["k_touch"] >= 0, info["k_touch"] + self._steps(2.0), info["k_end"] + self._steps(0.6))
        park = info["k_active"] & (info["step"] >= park_at)
        data = self._set_ball(data, jp.array(PARK), park)
        info["k_active"] = info["k_active"] & ~park
        info["k_next"] = jp.where(park, info["step"] + self._steps(self._uni(k7, c.kick_gap)), info["k_next"])
        info["k_start"] = jp.where(park, NEVER, info["k_start"])
        info["k_end"] = jp.where(park, NEVER, info["k_end"])
        info["k_place"] = jp.where(park, NEVER, info["k_place"])
        info["k_touch"] = jp.where(park, -1, info["k_touch"])
        info["ball_v_prev"] = data.qvel[self._bv:self._bv + 2]

        obs = self._get_obs(data, info)
        done = self._get_termination(data)
        rewards, extra = self._get_reward(data, action, info, done)
        rewards["bad_touch"] = (touch & ~good).astype(jp.float32)
        # 蹴る足で当てた瞬間の、ボールの中心と足先の中心の横のずれ（狙う向きに直角な向き）
        a_n = jp.array([-jp.sin(info["k_aim"]), jp.cos(info["k_aim"])])
        lat_off = jp.dot(bp[:2] - self._toe(data, info["k_side"])[:2], a_n)
        rewards["kick_align"] = jp.where(touch & good, jp.exp(-jp.square(lat_off) / c.reward_config.sigma_align), 0.0)
        rewards = {k: v * c.reward_config.scales[k] for k, v in rewards.items()}
        reward = jp.clip(jp.nan_to_num(sum(rewards.values()) * self.dt, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
        info["last_act"] = action
        info["feet_prev"] = data.xpos[self._feet]
        info["v_avg"] = extra.pop("v_avg_new")
        # やり直す時（倒れた時・20 秒たった時）：体は最初の状態に戻るので、ほかも最初に戻す
        restart = done | (info["step"] >= c.episode_length)
        info["step"] = jp.where(restart, 0, info["step"])
        info["last_act"] = jp.where(restart, jp.zeros(N_ACT), info["last_act"])
        info["phase"] = jp.where(restart, 0.0, info["phase"])
        info["v_avg"] = jp.where(restart, jp.zeros(3), info["v_avg"])
        info["push_left"] = jp.where(restart, 0, info["push_left"])
        init = self._kick_init(k7)
        for k in init:
            if k != "k_next":
                info[k] = jp.where(restart, init[k], info[k])
        for k in ("command", "cmd_next", "freq", "feet_prev", "push_next", "k_next"):
            info[k] = jp.where(restart, info["first"][k], info[k])
        for k, v in rewards.items():
            state.metrics[f"reward/{k}"] = v
        state.metrics.update(**extra)
        state.metrics.update(kick_align_cm=jp.where(touch & good, jp.abs(lat_off) * 100, 0.0))
        state.metrics.update(kicks=touch.astype(jp.float32), kick_good=(touch & good).astype(jp.float32),
                             kick_bad=(touch & ~good).astype(jp.float32))
        return state.replace(data=data, obs=obs, reward=reward, done=done.astype(reward.dtype), info=info)

    # ---------------------------------------------------------------- 観測と報酬
    def _kick_obs(self, data, info):
        R = data.xmat[self._trunk].reshape(3, 3)
        yaw = jp.arctan2(R[1, 0], R[0, 0])
        cy, sy = jp.cos(yaw), jp.sin(yaw)
        act = info["k_active"]
        seen = act & (info["step"] >= info["k_place"])
        bp, bvw = data.qpos[self._bq:self._bq + 2], data.qvel[self._bv:self._bv + 2]
        v = bp - data.xpos[self._trunk, :2]
        rel = jp.array([cy * v[0] + sy * v[1], -sy * v[0] + cy * v[1]])
        # 方策に渡すボールの位置は、蹴る 1 歩の真ん中の時刻にボールが来る所（止まったボールなら今の位置と同じ）
        t_mid = jp.maximum(((info["k_start"] + info["k_end"]) / 2 - info["step"]) * self.dt, 0.0)
        vp = self._predict(bp, bvw, t_mid) - data.xpos[self._trunk, :2]
        rel_mid = jp.array([cy * vp[0] + sy * vp[1], -sy * vp[0] + cy * vp[1]])
        # 当たる前は、目で測る値の片寄りを足す：速さの片寄りは、先の予測ほど位置のずれに広がる（本番の場面の誤差と同じ形）
        before = info["k_touch"] < 0
        ob = info["k_ob"]
        rel_mid = rel_mid + jp.where(before, ob[:2] * t_mid + ob[2:], 0.0)
        bv_loc = jp.array([cy * bvw[0] + sy * bvw[1], -sy * bvw[0] + cy * bvw[1]]) + jp.where(before, ob[:2], 0.0)
        t_to = jp.clip((info["k_start"] - info["step"]) * self.dt, 0.0, 1.5)
        during = act & (info["step"] >= info["k_start"]) & (info["step"] <= info["k_end"])
        aim = jp.mod(info["k_aim"] - yaw + jp.pi, 2 * jp.pi) - jp.pi
        side = jp.array([info["k_side"] == 0, info["k_side"] == 1], dtype=jp.float32) * act
        ko = [act.astype(jp.float32), side, jp.where(act, t_to, 0.0), during.astype(jp.float32),
              jp.where(seen, rel_mid, 0.0), jp.where(act, aim, 0.0)]
        if self._config.ball_vel_obs:                                    # ボールの速さ（胴の向きの座標）
            ko.append(jp.where(seen, bv_loc, 0.0))
        return jp.hstack(ko), rel

    def _get_obs(self, data, info):
        base = super()._get_obs(data, info)
        ko, rel = self._kick_obs(data, info)
        info["rng"], k = jax.random.split(info["rng"])
        ko = ko.at[5:7].add(jax.random.uniform(k, (2,), minval=-0.02, maxval=0.02) * ko[0])   # 目で測る誤差（±2 cm）
        if self._config.ball_vel_obs:
            info["rng"], k = jax.random.split(info["rng"])
            ko = ko.at[8:10].add(jax.random.uniform(k, (2,), minval=-0.05, maxval=0.05) * ko[0])   # 速さの誤差（±5 cm/s）
        R = data.xmat[self._trunk].reshape(3, 3)
        bv = R.T @ data.qvel[self._bv:self._bv + 3]
        bz = data.qpos[self._bq + 2] - data.xpos[self._trunk, 2]
        p = base["privileged_state"]
        st = jp.hstack([base["state"], ko])
        pv = jp.hstack([p[:N_STATE_RUN], ko, p[N_STATE_RUN:], rel, bz, bv])
        st = jp.where(info["mirror"], mirror_state(st, self._n_extra), st)  # 左右反転の練習：観測を反転して方策に入れる
        pv = jp.where(info["mirror"], mirror_priv(pv, self._n_extra), pv)
        return {"state": clean(st), "privileged_state": clean(pv)}

    def _get_termination(self, data):
        """倒れた時に加えて、体やボールの速さが壊れた値（nan・とても大きい）になった時も終わりにする。"""
        bad = jp.isnan(data.qvel).any() | (jp.abs(data.qvel).max() > 1e3)
        return super()._get_termination(data) | bad

    def _toe(self, data, side):
        """蹴る足の足先（前の面の真ん中、足の原点から前へ TOE・下へ 1 cm）の位置。"""
        fk = jp.where(side == 0, self._feet[0], self._feet[1])
        return data.xpos[fk] + data.xmat[fk].reshape(3, 3) @ jp.array([TOE, 0.0, -0.01])

    def _path_target(self, info):
        """蹴る 1 歩の、足先の道筋の目標（段階 6.x と同じ考え方）。振り始めの足先から当てる点へ動かし、近づくほど狙う向きの
        まっすぐな線に乗せる（横のずれは残りの割合の 2 乗で消す）。当てる点は 1 歩の真ん中。その後は狙う向きへ振り抜く。"""
        s = jp.clip((info["step"] - info["k_start"]) / jp.maximum(info["k_end"] - info["k_start"], 1), 0.0, 1.0)
        r = jp.clip(s / 0.5, 0.0, 1.0)
        a = jp.array([jp.cos(info["k_aim"]), jp.sin(info["k_aim"])])
        C, P0 = info["k_c"], info["k_toe0"]
        rel = P0[:2] - C[:2]
        along = jp.dot(rel, a)
        lat = rel - along * a
        before = C[:2] + a * along * (1 - r) + lat * (1 - r) ** 2
        after = C[:2] + a * PATH_FOLLOW * (s - 0.5) / 0.5
        xy = jp.where(s <= 0.5, before, after)
        z = jp.where(s <= 0.5, C[2] + (P0[2] - C[2]) * (1 - r) + PATH_LIFT * jp.sin(jp.pi * r), C[2])
        return jp.hstack([xy, z]), s

    def _get_reward(self, data, action, info, done):
        rewards, extra = super()._get_reward(data, action, info, done)
        c = self._config.reward_config
        ph, d, stance, s = self._desired(info)
        during = info["k_active"] & (info["step"] >= info["k_start"]) & (info["step"] <= info["k_end"])
        kick_foot = jp.array([info["k_side"] == 0, info["k_side"] == 1])
        # 蹴る 1 歩では、蹴る足の高さの報酬は使わない
        heights = self._foot_low(data)
        h_tgt = self._config.swing_h * jp.sin(jp.pi * s)
        use = ~stance & ~(during & kick_foot)
        swing_err = jp.sum(jp.where(use, jp.square(heights - h_tgt), 0.0))
        rewards["swing_height"] = jp.exp(-swing_err / 0.002) * jp.any(use).astype(jp.float32)
        # 足先がボールへ近づく
        fk = jp.where(info["k_side"] == 0, self._feet[0], self._feet[1])
        Rk = data.xmat[fk].reshape(3, 3)
        toe = data.xpos[fk] + Rk @ jp.array([TOE, 0.0, -0.01])
        bp = data.qpos[self._bq:self._bq + 3]
        reach = during & (info["k_touch"] < 0)
        rewards["kick_reach"] = jp.where(reach, jp.exp(-jp.sum(jp.square(toe - bp)) / c.sigma_reach), 0.0)
        # 足先が道筋の目標に沿う（振り抜きの途中まで）
        tgt, s_k = self._path_target(info)
        on_path = during & (s_k <= 0.75)
        rewards["kick_path"] = jp.where(on_path, jp.exp(-jp.sum(jp.square(toe - tgt)) / c.sigma_path), 0.0)
        # 当てた直後のボール
        win = info["k_good"] & (info["k_touch"] >= 0) & (info["step"] - info["k_touch"] < self._steps(self._config.kick_win))
        bv = data.qvel[self._bv:self._bv + 2]
        a = jp.array([jp.cos(info["k_aim"]), jp.sin(info["k_aim"])])
        v_along = jp.dot(bv, a)
        ang = jp.arctan2(a[0] * bv[1] - a[1] * bv[0], v_along)
        sp = jp.linalg.norm(bv)
        rewards["ball_speed"] = jp.where(win, jp.clip(v_along, 0.0, self._config.ball_v_cap) / self._config.ball_v_cap, 0.0)
        rewards["ball_dir"] = jp.where(win & (sp > 0.5), jp.exp(-jp.square(ang) / c.sigma_dir), 0.0)
        rewards["bad_touch"] = jp.zeros(())
        # 蹴る 1 歩の始まりから、終わりの 1 秒後まで：胴を崩さない（倒れないように）
        post = info["k_active"] & (info["step"] >= info["k_start"]) & (info["step"] <= info["k_end"] + self._steps(1.0))
        Rt = data.xmat[self._trunk].reshape(3, 3)
        g_t = Rt.T @ jp.array([0.0, 0.0, -1.0])
        rewards["post_tilt"] = jp.where(post, jp.sum(jp.square(g_t[:2])), 0.0)
        rewards["post_angvel"] = jp.where(post, jp.sum(jp.square(data.qvel[3:5])), 0.0)
        rewards["post_fall"] = (post & done).astype(jp.float32)
        extra["kick_speed"] = jp.where(win, v_along, 0.0)
        # 当てて 0.16 秒後のボールの向きが、狙う向きから 10° 以内か（1 回の蹴りに 1 回数える）
        extra["kick_dir_ok"] = (info["k_good"] & (info["step"] - info["k_touch"] == 8) & (jp.abs(ang) < jp.radians(10.0))).astype(jp.float32)
        return rewards, extra
