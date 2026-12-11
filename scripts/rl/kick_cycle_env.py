"""蹴る動きの土台の強化学習の環境：両足で立つ → 片足へ体重を移す → 反対の脚を浮かせて振る → 足を下ろして安定する（T1）。

1 回の練習（エピソード、12 秒）の中で、この流れ（1 回分を「サイクル」と呼ぶ）を左右の足を変えながら続けてくり返す。
段階 6.1〜6.7（プログラムの中では level 1〜7）：6.1〜6.3 で振る大きさと速さを上げ、6.4〜6.6 で振る足の通り道にボールを置き
（0.10 → 0.25 → 0.43 kg）、6.7 で歩いて止まった直後の立ち方から始める（段階 7 で、歩いた後にそのまま蹴るため）。

- 体：mujoco_menagerie の Booster T1。当たり判定は足の裏の箱と床だけ。関節の強さは Booster の実機の設定
  （腰・股関節・膝 kp 200、足首 kp 50、腕 kp 20、首 kp 20）
- 方策が動かす関節：腕 8 ＋ 腰 1 ＋ 脚 12 ＝ 21。出力は立つ姿勢からのずれ
- 方策に渡す指令：どちらの足で立つか・今の段（両足／体重を移す／振る／安定する）とその中の進み具合・
  振る足の目標（今と 0.2 秒先。立つ足の向きの座標で、立った時の位置からのずれ）・重心の目標
- 報酬（動きのバランス）：重心が目標に沿う・重心と胴の動き（速さ・回転）が大きすぎない・
  床からの力の中心（重心の加速度から見積もる ZMP）が支える足の範囲に入る・立つ足が滑らない／浮かない・
  振る足が目標に沿う・安定する段では両足で立って体が止まる・倒れない
- 強くする工夫：床の摩擦・体の重さ・関節の摩擦を少し変える。ときどき胴を軽く押す
"""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

ROOT = Path(__file__).resolve().parents[2]
T1_XML = ROOT / "third_party" / "booster_t1" / "scene.xml"
N_ACT = 21                                    # 腕 8 ＋ 腰 1 ＋ 脚 12（アクチュエータの 2〜22 番）
FOOT_HALF = (0.1115, 0.05)                    # 足の裏の箱の半分の長さ（前後、横）
FOOT_CTR = 0.01                               # 足の裏の箱の真ん中（足の部品の原点から前へ）
SOLE = 0.03                                   # 足の部品の原点から足の裏まで（下へ）
STANCE_W = 0.212                              # 立った時の両足の横の間
TRUNK_H0 = 0.665
G = 9.81
# 段（サイクルの中）
DS, SHIFT, SWING, STAB = 0, 1, 2, 3

# 段階 6.1〜6.3（level 1〜3）：振る大きさ（後ろ・前・上げる高さ、m）と、振る時間（秒）の範囲
LEVELS = {
    1: dict(back=(0.03, 0.08), fwd=(0.05, 0.15), lift=(0.04, 0.08), swing_t=(0.9, 1.3)),     # 小さく、ゆっくり
    2: dict(back=(0.08, 0.15), fwd=(0.15, 0.25), lift=(0.06, 0.10), swing_t=(0.7, 1.0)),
    3: dict(back=(0.15, 0.22), fwd=(0.22, 0.30), lift=(0.07, 0.12), swing_t=(0.65, 0.9)),    # 蹴る大きさ・速さへ（振る足の速さ 2.2〜4.3 m/s）
}
# 段階 6.4〜6.6（level 4〜6）：段階 6.3 と同じ振り方で、振る足の通り道にボールを置く（軽いボールから本物の重さへ）
BALL_MASS = {4: 0.10, 5: 0.25, 6: 0.43, 7: 0.43}
for _lv in BALL_MASS:
    LEVELS[_lv] = dict(LEVELS[3])
# 段階 6.7（level 7）：歩いて止まった直後の立ち方（足が広い・前後にずれる・膝が伸びる）から始める。
# 練習の何割をそこから始めるかと、その状態（collect_walk_stops.py で集めたもの）
WALK_START = {7: 0.7}
WALK_STOPS = ROOT / "data" / "walk_stops.npz"
CYCLE_KEYS = ("cyc_t0", "stance", "d_ds", "d_shift", "d_swing", "d_stab", "sw_back", "sw_fwd", "sw_lift", "sw_aim")
BLEND = 0.35                                  # 振る足を、今の位置から標準の通り道へつなぐ割合（振る時間の初めの 35 %、足を後ろへ引く間）
BALL_R = 0.11
TOE = 0.1215                                  # 足の部品の原点から、足先の前の面まで
BALL_THROUGH = 0.03                           # ボールは、足先の通り道よりこれだけ手前（足の中へ食い込む側）に置く
BALL_CLEAR = 0.02                             # 置いた時に、床にある振る足の足先とボールの間をこれだけあける
BALL_JITTER = 0.02                            # ボールの位置を毎回ずらす大きさ（前後・横）
PARK = (5.0, 5.0)                             # ボールを使わない時に置いておく所


def gains():
    out = {}
    for n in ("AAHead_yaw", "Head_pitch"):
        out[n] = (20.0, 0.2)
    for s in ("Left", "Right"):
        for j in ("Shoulder_Pitch", "Shoulder_Roll", "Elbow_Pitch", "Elbow_Yaw"):
            out[f"{s}_{j}"] = (20.0, 0.5)
        for j in ("Hip_Pitch", "Hip_Roll", "Hip_Yaw", "Knee_Pitch"):
            out[f"{s}_{j}"] = (200.0, 5.0)
        for j in ("Ankle_Pitch", "Ankle_Roll"):
            out[f"{s}_{j}"] = (50.0, 1.0)
    out["Waist"] = (200.0, 5.0)
    return out


LEG_BODIES = ("Hip_Yaw_Left", "Shank_Left", "Hip_Yaw_Right", "Shank_Right")


def build_model(ball_mass=None, leg_ball=False, roll=False):
    """ball_mass：ボールを置く（段階 6.4〜6.6）時の重さ（kg）。None ならボールなし。
    leg_ball：太もも・すねの円柱（本番の場面にある当たり判定）とボールも当たるようにする（段階 10）。床・足とは当たらない
    roll：ボールの転がりの摩擦を本番の場面と同じにする（接触の自由度 6・転がり 0.012、約 0.76 m/s² で減速。段階 11）。
          入れないと、転がるボールはほとんど遅くならない"""
    spec = mujoco.MjSpec.from_file(str(T1_XML))
    spec.meshdir = str(T1_XML.parent / "assets")
    feet = ("left_foot_link", "right_foot_link")
    for g in spec.geoms:                                         # 当たり判定は足の裏の箱と床だけ
        if g.name == "floor":
            continue
        body = g.parent.name if g.parent is not None else ""
        if body in feet and g.type == mujoco.mjtGeom.mjGEOM_BOX:
            g.contype, g.conaffinity = 1, 1
            g.condim = 3
            g.friction = [0.4, 0.005, 0.0001]                    # 床（0.5〜1.2 で変える）の方が大きいので、床の値が使われる
        elif leg_ball and body in LEG_BODIES and g.type == mujoco.mjtGeom.mjGEOM_CYLINDER:
            g.contype, g.conaffinity = 2, 0                      # ボール（受ける側 2）とだけ当たる
            g.condim = 3
        else:
            g.contype, g.conaffinity = 0, 0
    if ball_mass is not None:                                    # ボール（5 号球の大きさ、弾み方は本番の場面と同じ）
        b = spec.worldbody.add_body(name="ball", pos=[PARK[0], PARK[1], BALL_R])
        b.add_freejoint(name="ball_free")
        b.add_geom(name="ball_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_R, 0, 0], mass=ball_mass,
                   rgba=[1.0, 0.45, 0.05, 1], condim=6 if roll else 3, friction=[0.8, 0.005, 0.012016 if roll else 0.0001],
                   solref=[0.03, 0.07], priority=1,
                   conaffinity=3 if leg_ball else 1, typeinertia=mujoco.mjtGeomInertia.mjINERTIA_SHELL)   # 中が空の球（本番の場面と同じ）
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    for k in list(spec.keys):
        spec.delete(k)
    m = spec.compile()
    gk = gains()
    for a in range(m.nu):
        kp, kv = gk[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)]
        m.actuator_gainprm[a, 0] = kp
        m.actuator_biasprm[a, 1] = -kp
        m.actuator_biasprm[a, 2] = -kv
    return m


def home_qpos():
    orig = mujoco.MjModel.from_xml_path(str(T1_XML))
    return orig.key_qpos[mujoco.mj_name2id(orig, mujoco.mjtObj.mjOBJ_KEY, "home")].copy()


def default_config(level=1) -> config_dict.ConfigDict:
    lv = LEVELS[level]
    return config_dict.create(
        ctrl_dt=0.02,
        sim_dt=0.002,
        episode_length=600,                     # 12 秒（サイクル 3 回ほど）
        action_repeat=1,
        action_scale=0.5,
        impl="warp",
        naconmax=(16 if level in BALL_MASS else 8) * 8192,
        njmax=64,
        level=level,
        ball=level in BALL_MASS,
        ball_mass=BALL_MASS.get(level, 0.0),
        walk_start=WALK_START.get(level, 0.0),  # 歩いて止まった直後の状態から始める割合
        left_p=0.5,                             # 左足で蹴る（右足で立つ）練習の割合
        blend=level in WALK_START,              # 振る足の目標を、サイクルの始めの実際の足の位置からつなぐ
        ds_t=[0.4, 0.8], shift_t=[0.6, 0.9], stab_t=[0.9, 1.3],
        back=list(lv["back"]), fwd=list(lv["fwd"]), lift=list(lv["lift"]), swing_t=list(lv["swing_t"]),
        aim=[-0.15, 0.15],                      # 振る向き（rad）
        push_interval=[3.0, 6.0], push_force=[10.0, 40.0],
        noise_config=config_dict.create(level=1.0, scales=config_dict.create(
            joint_pos=0.02, joint_vel=1.0, gravity=0.05, gyro=0.2)),
        reward_config=config_dict.create(
            scales=config_dict.create(
                swing_track=3.0,                # 振る足が目標に沿う
                com_track=2.0,                  # 重心が目標（両足の間 → 立つ足 → 両足の間）に沿う
                zmp_in=-3.0,                    # 床からの力の中心（見積もり）が支える範囲の外へ出た距離
                com_vel=-0.5,                   # 重心の速さが目標の速さから外れる
                ang_vel=-0.05,                  # 胴の回転
                upright=1.0,
                height=0.5,
                stance_slip=-2.0,               # 床に着いているはずの足が滑る
                stance_air=-2.0,                # 床に着いているはずの足が浮く
                swing_touch=-1.0,               # 振っている足が床に触れる
                settle=1.0,                     # 安定する段：両足で立ち、体が止まっている
                action_rate=-0.02,
                torques=-1e-4,
                termination=-100.0,
                alive=0.5,
            ),
            sigma_track=0.002, sigma_com=0.002, sigma_up=0.02, sigma_h=0.002, sigma_settle=0.02,
        ),
    )


def mj(s):
    s = jp.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


class KickCycle(mjx_env.MjxEnv):
    def __init__(self, config: config_dict.ConfigDict = default_config(),
                 config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None):
        super().__init__(config, config_overrides)
        self._ball = bool(self._config.ball)
        m = build_model(self._config.ball_mass if self._ball else None)
        m.opt.timestep = self.sim_dt
        self._mj_model = m
        self._mjx_model = mjx.put_model(m, impl=self._config.impl)
        self._xml_path = T1_XML.as_posix()
        q0 = home_qpos()
        if self._ball:
            q0 = np.concatenate([q0, [PARK[0], PARK[1], BALL_R, 1, 0, 0, 0]])
            self._bq = m.jnt_qposadr[m.joint("ball_free").id]
            self._bv = m.jnt_dofadr[m.joint("ball_free").id]
            self._ball_body = m.body("ball").id
        self._q0 = jp.array(q0)
        if self._config.walk_start > 0:
            ws = np.load(WALK_STOPS)
            wq = ws["qpos"]
            if self._ball:
                wq = np.concatenate([wq, np.tile([PARK[0], PARK[1], BALL_R, 1, 0, 0, 0], (len(wq), 1))], axis=1)
            self._walk_q, self._walk_v = jp.array(wq), jp.array(np.pad(ws["qvel"], ((0, 0), (0, m.nv - ws["qvel"].shape[1]))))
        self._ctrl0 = jp.array(q0[7:7 + m.nu])
        self._act_idx = jp.arange(2, 2 + N_ACT)
        self._trunk = m.body("Trunk").id
        self._feet = np.array([m.body("left_foot_link").id, m.body("right_foot_link").id])

    @property
    def action_size(self) -> int:
        return N_ACT

    @property
    def xml_path(self) -> str:
        return self._xml_path

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model

    # ---------------------------------------------------------------- サイクル（両足 → 移す → 振る → 安定する）
    def _new_cycle(self, info, rng, t0):
        c = self._config
        ks = jax.random.split(rng, 10)
        u = lambda k, r: jax.random.uniform(k, minval=r[0], maxval=r[1])
        steps = lambda x: jp.round(x / self.dt).astype(jp.int32)
        info["cyc_t0"] = t0
        info["stance"] = jax.random.bernoulli(ks[0], c.left_p).astype(jp.int32)   # 0：左で立つ（右を振る）、1：右で立つ（左を振る）
        info["d_ds"], info["d_shift"] = steps(u(ks[1], c.ds_t)), steps(u(ks[2], c.shift_t))
        info["d_swing"], info["d_stab"] = steps(u(ks[3], c.swing_t)), steps(u(ks[4], c.stab_t))
        info["sw_back"], info["sw_fwd"] = u(ks[5], c.back), u(ks[6], c.fwd)
        info["sw_lift"], info["sw_aim"] = u(ks[7], c.lift), u(ks[8], c.aim)
        return info

    def _phase(self, info, ahead=0):
        k = info["step"] + ahead - info["cyc_t0"]
        e1 = info["d_ds"]
        e2 = e1 + info["d_shift"]
        e3 = e2 + info["d_swing"]
        ph = jp.where(k < e1, DS, jp.where(k < e2, SHIFT, jp.where(k < e3, SWING, STAB)))
        prog = jp.where(ph == DS, k / jp.maximum(e1, 1), jp.where(ph == SHIFT, (k - e1) / jp.maximum(info["d_shift"], 1),
               jp.where(ph == SWING, (k - e2) / jp.maximum(info["d_swing"], 1), (k - e3) / jp.maximum(info["d_stab"], 1))))
        return ph, jp.clip(prog, 0.0, 1.0)

    def _swing_target(self, info, ahead=0):
        """振る足の目標（立つ足の向きの座標で、立った時の位置からのずれ：前・外・上）。後ろへ引く → 前へ振る → 戻して下ろす。"""
        ph, s = self._phase(info, ahead)
        b, f, h = info["sw_back"], info["sw_fwd"], info["sw_lift"]
        x = jp.where(s < 0.35, -b * mj(s / 0.35), jp.where(s < 0.7, -b + (b + f) * mj((s - 0.35) / 0.35),
                     f * (1 - mj((s - 0.7) / 0.3))))
        z = h * 0.5 * (1 - jp.cos(2 * jp.pi * s))
        ca, sa = jp.cos(info["sw_aim"]), jp.sin(info["sw_aim"])
        p = jp.array([x * ca, x * sa, z])
        if not self._config.blend:
            return jp.where(ph == SWING, p, jp.zeros(3)), ph
        # 段階 6.7：振る間だけ、サイクルの始めの足の位置（標準からのずれ off）から、足を後ろへ引く間に標準の通り道へつなぐ。
        # 両足で立つ間の目標は 0 のまま（段階 6.6 の方策は、ここが 0 でないと跳ねて倒れた）
        off = jp.array([info["sw_off"][0], info["sw_off"][1], 0.0])
        p = p + off * (1 - mj(s / BLEND))
        return jp.where(ph == SWING, p, jp.zeros(3)), ph

    def _com_target(self, info, ahead=0):
        """重心の目標（立つ足の向きの座標で、立つ足の裏の真ん中から）。両足の間 → 立つ足 → 両足の間。"""
        ph, s = self._phase(info, ahead)
        side = jp.where(info["stance"] == 0, -1.0, 1.0)                  # 振る足の向き（立つ足から見て横）
        mid = jp.array([0.0, side * STANCE_W / 2])
        a = jp.where(ph == DS, 0.0, jp.where(ph == SHIFT, mj(s), jp.where(ph == SWING, 1.0, 1.0 - mj(s / 0.5))))
        return mid * (1 - a)

    def _start_offset(self, data, stance):
        """サイクルの始めの、振る足の標準の位置（立つ足の横 STANCE_W）からのずれ（立つ足の向きの座標で、前・横）。"""
        return self._frames(data, stance)["sw"][:2]

    def _place_ball(self, data, info, rng):
        """振る足が前へ振られて一番速くなるあたりの通り道に、ボールを置く（立つ足の位置・向きから）。"""
        if not self._ball:
            return data
        stance = info["stance"]
        fs = jp.where(stance == 0, self._feet[0], self._feet[1])
        ps = data.xpos[fs]
        Rs = data.xmat[fs].reshape(3, 3)
        yaw = jp.arctan2(Rs[1, 0], Rs[0, 0])
        side = jp.where(stance == 0, -1.0, 1.0)
        b, f, a = info["sw_back"], info["sw_fwd"], info["sw_aim"]
        x_mid = (f - b) / 2                                               # 前へ振る途中（一番速い所）の足の位置
        # 振る足は始めは床にある（足先は立った時の位置から TOE 前）。そこに食い込まないよう、ボールはそれより前に置く
        d = jp.maximum(x_mid + TOE + BALL_R * 0.9 - BALL_THROUGH, TOE + BALL_R + BALL_CLEAR + BALL_JITTER)
        if self._config.blend:                                           # 振る足が前にずれて置かれていても、足先と重ならないように
            d = jp.maximum(d, info["sw_off"][0] + TOE + BALL_R + BALL_CLEAR + BALL_JITTER)
        j = jax.random.uniform(rng, (2,), minval=-BALL_JITTER, maxval=BALL_JITTER)
        local = jp.array([d * jp.cos(a) + j[0], side * STANCE_W + d * jp.sin(a) + j[1]])
        c, s_ = jp.cos(yaw), jp.sin(yaw)
        world = ps[:2] + jp.array([c * local[0] - s_ * local[1], s_ * local[0] + c * local[1]])
        qpos = data.qpos.at[self._bq:self._bq + 7].set(jp.array([world[0], world[1], BALL_R, 1.0, 0.0, 0.0, 0.0]))
        qvel = data.qvel.at[self._bv:self._bv + 6].set(0.0)
        return data.replace(qpos=qpos, qvel=qvel)

    # ---------------------------------------------------------------- 体の量
    def _frames(self, data, stance):
        fs = jp.where(stance == 0, self._feet[0], self._feet[1])
        fw = jp.where(stance == 0, self._feet[1], self._feet[0])
        ps, pw = data.xpos[fs], data.xpos[fw]
        Rs = data.xmat[fs].reshape(3, 3)
        yaw = jp.arctan2(Rs[1, 0], Rs[0, 0])
        c, s = jp.cos(yaw), jp.sin(yaw)
        Rz = jp.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        side = jp.where(stance == 0, -1.0, 1.0)
        rel = Rz @ (pw - ps)
        sw = jp.array([rel[0], rel[1] - side * STANCE_W, pw[2] - SOLE])
        com = data.subtree_com[self._trunk]
        ctr = ps[:2] + Rs[:2, 0] * FOOT_CTR
        com_rel = Rz[:2, :2] @ (com[:2] - ctr)
        return dict(ps=ps, pw=pw, Rz=Rz, sw=sw, com=com, com_rel=com_rel, ctr=ctr, fs=fs, fw=fw, side=side)

    # ---------------------------------------------------------------- reset / step
    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, k1, k2, k3, k4, k5 = jax.random.split(rng, 6)
        q = self._q0.at[7:].add(jax.random.uniform(k1, (self._q0.shape[0] - 7,), minval=-0.03, maxval=0.03))
        qv = jp.zeros(self.mjx_model.nv)
        if self._config.walk_start > 0:                                  # 段階 6.7：歩いて止まった直後の状態から始める
            i = jax.random.randint(k4, (), 0, self._walk_q.shape[0])
            use = jax.random.bernoulli(k5, self._config.walk_start)
            q, qv = jp.where(use, self._walk_q[i], q), jp.where(use, self._walk_v[i], qv)
        data = mjx_env.make_data(self.mj_model, qpos=q, qvel=qv, ctrl=self._ctrl0,
                                 impl=self.mjx_model.impl.value, naconmax=self._config.naconmax, njmax=self._config.njmax)
        data = mjx.forward(self.mjx_model, data)
        c = self._config
        info = {"rng": rng, "step": 0, "last_act": jp.zeros(N_ACT),
                "com_vel_prev": jp.zeros(3), "foot0": jp.zeros((2, 3)),
                "push_next": jp.round(jax.random.uniform(k3, minval=c.push_interval[0], maxval=c.push_interval[1]) / self.dt).astype(jp.int32),
                "push_vec": jp.zeros(3), "push_left": 0}
        info = self._new_cycle(info, k2, 0)
        info["foot0"] = data.xpos[self._feet]
        info["sw_off"] = self._start_offset(data, info["stance"]) if self._config.blend else jp.zeros(2)
        # やり直す時（倒れた時・12 秒たった時）は、体とボールが最初の状態に戻る（BraxAutoResetWrapper）。
        # サイクルの条件も最初のものに戻して、立つ足・ボールの置き場所・足のずれが合うようにする
        info["first_cycle"] = {k: info[k] for k in CYCLE_KEYS + ("sw_off", "foot0")}
        info["rng"], kb = jax.random.split(info["rng"])
        data = self._place_ball(data, info, kb)
        if self._ball:
            data = mjx.forward(self.mjx_model, data)
        metrics = {f"reward/{k}": jp.zeros(()) for k in c.reward_config.scales.keys()}
        metrics.update(swing_err=jp.zeros(()), zmp_out=jp.zeros(()), cycles=jp.zeros(()), ball_v=jp.zeros(()))
        info["cycles"] = 0
        obs = self._get_obs(data, info)
        return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        info = state.info
        c = self._config
        ctrl = self._ctrl0.at[self._act_idx].add(action * c.action_scale)
        info["rng"], k1, k2, k3 = jax.random.split(info["rng"], 4)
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
        # サイクルが終わったら次のサイクル（足の位置の基準も今の位置にする）
        cyc_len = info["d_ds"] + info["d_shift"] + info["d_swing"] + info["d_stab"]
        cyc_done = info["step"] - info["cyc_t0"] >= cyc_len
        info["rng"], k = jax.random.split(info["rng"])
        nxt = self._new_cycle(dict(info), k, info["step"])
        for key in CYCLE_KEYS:
            info[key] = jp.where(cyc_done, nxt[key], info[key])
        info["cycles"] = info["cycles"] + cyc_done.astype(jp.int32)
        info["foot0"] = jp.where(cyc_done, data.xpos[self._feet], info["foot0"])
        if self._config.blend:
            info["sw_off"] = jp.where(cyc_done, self._start_offset(data, info["stance"]), info["sw_off"])
        if self._ball:
            info["rng"], kb = jax.random.split(info["rng"])
            placed = self._place_ball(data, info, kb)
            data = data.replace(qpos=jp.where(cyc_done, placed.qpos, data.qpos), qvel=jp.where(cyc_done, placed.qvel, data.qvel))

        obs = self._get_obs(data, info)
        done = self._get_termination(data)
        rewards, extra = self._get_reward(data, action, info, done)
        rewards = {k: v * c.reward_config.scales[k] for k, v in rewards.items()}
        reward = sum(rewards.values()) * self.dt
        info["last_act"] = action
        info["com_vel_prev"] = extra["com_vel"]
        # エピソードの終わり：info を初めに戻す
        restart = done | (info["step"] >= c.episode_length)
        info["rng"], k1, k2 = jax.random.split(info["rng"], 3)
        info["step"] = jp.where(restart, 0, info["step"])
        info["last_act"] = jp.where(restart, jp.zeros(N_ACT), info["last_act"])
        info["com_vel_prev"] = jp.where(restart, jp.zeros(3), info["com_vel_prev"])
        info["push_left"] = jp.where(restart, 0, info["push_left"])
        info["push_next"] = jp.where(restart, jp.round(jax.random.uniform(k2, minval=c.push_interval[0], maxval=c.push_interval[1]) / self.dt).astype(jp.int32), info["push_next"])
        for key in CYCLE_KEYS + ("sw_off", "foot0"):
            info[key] = jp.where(restart, info["first_cycle"][key], info[key])
        info["cycles"] = jp.where(restart, 0, info["cycles"])
        for k, v in rewards.items():
            state.metrics[f"reward/{k}"] = v
        state.metrics.update(swing_err=extra["swing_err"], zmp_out=extra["zmp_out"], cycles=info["cycles"].astype(jp.float32),
                             ball_v=jp.linalg.norm(data.qvel[self._bv:self._bv + 3]) if self._ball else jp.zeros(()))
        return state.replace(data=data, obs=obs, reward=reward, done=done.astype(reward.dtype), info=info)

    def _get_termination(self, data):
        up = data.xmat[self._trunk].reshape(3, 3)[2, 2]
        return (up < 0.5) | (data.xpos[self._trunk, 2] < 0.40) | jp.isnan(data.qpos).any()

    def _get_obs(self, data, info):
        info["rng"], *keys = jax.random.split(info["rng"], 5)
        nz = self._config.noise_config

        def noisy(x, scale, key):
            return x + (2 * jax.random.uniform(key, shape=x.shape) - 1) * nz.level * scale

        R = data.xmat[self._trunk].reshape(3, 3)
        gravity = R.T @ jp.array([0.0, 0.0, -1.0])
        q = data.qpos[7:][self._act_idx]
        dq = data.qvel[6:][self._act_idx]
        tgt, ph = self._swing_target(info)
        tgt2, _ = self._swing_target(info, ahead=10)
        com_t = self._com_target(info)
        com_t2 = self._com_target(info, ahead=10)
        _, prog = self._phase(info)
        stance = info["stance"].astype(jp.float32) * 2 - 1
        state = jp.hstack([
            noisy(gravity, nz.scales.gravity, keys[0]),
            noisy(data.qvel[3:6], nz.scales.gyro, keys[1]),
            noisy(q, nz.scales.joint_pos, keys[2]) - self._ctrl0[self._act_idx],
            noisy(dq, nz.scales.joint_vel, keys[3]) * 0.1,
            info["last_act"],
            jp.array([stance, prog]), jax.nn.one_hot(ph, 4),
            tgt, tgt2 - tgt, com_t, com_t2 - com_t,
        ])
        fr = self._frames(data, info["stance"])
        privileged = jp.hstack([state, data.qpos[:7], data.qvel[:6], fr["sw"], fr["com_rel"], data.actuator_force])
        return {"state": state, "privileged_state": privileged}

    def _get_reward(self, data, action, info, done):
        c = self._config.reward_config
        fr = self._frames(data, info["stance"])
        tgt, ph = self._swing_target(info)
        com_t = self._com_target(info)
        com_t_next = self._com_target(info, ahead=1)
        sw_err = jp.linalg.norm(fr["sw"] - tgt)
        R = data.xmat[self._trunk].reshape(3, 3)
        g = R.T @ jp.array([0.0, 0.0, -1.0])
        com_vel = data.subtree_linvel[self._trunk]
        com_acc = (com_vel - info["com_vel_prev"]) / self.dt
        # 床からの力の中心の見積もり（倒立振子）：ZMP = 重心 − (高さ / g) × 重心の加速度（水平）
        zmp = fr["com"][:2] - (fr["com"][2] / G) * com_acc[:2]
        zmp_rel = fr["Rz"][:2, :2] @ (zmp - fr["ctr"])
        single = ph == SWING
        # 支える範囲：片足の間は立つ足の裏、両足の間は両足の裏を囲む長方形（立つ足の向きの座標）
        y_lo = jp.where(single, -FOOT_HALF[1], jp.minimum(-FOOT_HALF[1], fr["side"] * STANCE_W - FOOT_HALF[1]))
        y_hi = jp.where(single, FOOT_HALF[1], jp.maximum(FOOT_HALF[1], fr["side"] * STANCE_W + FOOT_HALF[1]))
        out_x = jp.maximum(jp.abs(zmp_rel[0]) - FOOT_HALF[0], 0.0)
        out_y = jp.maximum(zmp_rel[1] - y_hi, 0.0) + jp.maximum(y_lo - zmp_rel[1], 0.0)
        zmp_out = jp.minimum(out_x + out_y, 0.3)
        # 足の接地（足の裏の高さで見る）と滑り
        heights = data.xpos[self._feet, 2] - SOLE
        on = heights < 0.006
        fvel = jp.linalg.norm(data.cvel[self._feet][:, 3:5], axis=1)
        sw_idx = jp.where(info["stance"] == 0, 1, 0)
        should_touch = jp.where(single, jp.arange(2) != sw_idx, jp.ones(2, bool))
        slip = jp.sum(jp.where(should_touch & on, jp.square(fvel), 0.0))
        air = jp.sum(should_touch & ~on).astype(jp.float32)
        sw_touch = single & (tgt[2] > 0.02) & on[sw_idx]
        com_v_ref = (com_t_next - com_t) / self.dt
        com_v_rel = fr["Rz"][:2, :2] @ com_vel[:2]
        settle = (ph == STAB) & jp.all(on)
        still = jp.exp(-(jp.sum(jp.square(com_vel)) + 0.1 * jp.sum(jp.square(data.qvel[3:6]))) / c.sigma_settle)
        rewards = {
            "swing_track": jp.exp(-jp.square(sw_err) / c.sigma_track),
            "com_track": jp.exp(-jp.sum(jp.square(fr["com_rel"] - com_t)) / c.sigma_com),
            "zmp_in": zmp_out,
            "com_vel": jp.minimum(jp.sum(jp.square(com_v_rel - com_v_ref)), 1.0),
            "ang_vel": jp.minimum(jp.sum(jp.square(data.qvel[3:6])), 25.0),
            "upright": jp.exp(-(g[0] ** 2 + g[1] ** 2) / c.sigma_up),
            "height": jp.exp(-jp.square(data.xpos[self._trunk, 2] - TRUNK_H0) / c.sigma_h),
            "stance_slip": jp.minimum(slip, 1.0),
            "stance_air": air,
            "swing_touch": sw_touch.astype(jp.float32),
            "settle": jp.where(settle, still, 0.0),
            "action_rate": jp.sum(jp.square(action - info["last_act"])),
            "torques": jp.sum(jp.square(data.actuator_force)),
            "termination": done.astype(jp.float32),
            "alive": jp.array(1.0),
        }
        return rewards, dict(swing_err=sw_err, zmp_out=zmp_out, com_vel=com_vel)


def domain_randomize(model: mjx.Model, rng: jax.Array, env: KickCycle):
    floor = env.mj_model.geom("floor").id

    @jax.vmap
    def rand(rng):
        rng, k1, k2, k3 = jax.random.split(rng, 4)
        geom_friction = model.geom_friction.at[floor, 0].set(jax.random.uniform(k1, minval=0.5, maxval=1.2))
        frictionloss = model.dof_frictionloss.at[6:].set(
            model.dof_frictionloss[6:] * jax.random.uniform(k2, shape=(model.nv - 6,), minval=0.5, maxval=2.0))
        body_mass = model.body_mass * jax.random.uniform(k3, shape=(model.nbody,), minval=0.92, maxval=1.08)
        return geom_friction, frictionloss, body_mass

    geom_friction, frictionloss, body_mass = rand(rng)
    in_axes = jax.tree_util.tree_map(lambda x: None, model)
    in_axes = in_axes.tree_replace({"geom_friction": 0, "dof_frictionloss": 0, "body_mass": 0})
    model = model.tree_replace({"geom_friction": geom_friction, "dof_frictionloss": frictionloss, "body_mass": body_mass})
    return model, in_axes
