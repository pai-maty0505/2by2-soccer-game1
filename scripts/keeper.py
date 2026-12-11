"""キーパーの方策を、対戦の体（MuJoCo、numpy）で動かす。

KeeperController：構えと横移動の方策（keeper1、scripts/learn/keeper_env.py で学習）に、行きたい所（部屋の座標の x・y・向き）を渡して動かす。
観測の作り方・足踏みを始める／止める近さは学習の場と同じ。方策は左右対称の包み（sym_net）と同じく、左右反転の 2 つの出力を
tanh の前で平均する（one-on-one-soccer issue #3 の誤りを繰り返さない）。体の関節の強さ・立つ姿勢・左右反転の対応は、
学習の体と同じ値を models/shoot_mirror.npz から読む（観測の並びは shoot1 の頭の 76 個と同じ）。
"""
import importlib.util
import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("keeper_cmd", ROOT / "scripts" / "learn" / "keeper_cmd.py")
ke = importlib.util.module_from_spec(_spec)                       # キーパーの決まりの数字（学習と同じファイル。scripts/learn は名前が重なるので path に入れない）
_spec.loader.exec_module(ke)

N_STATE = 76


def load_mean_policy(name, n_state=N_STATE, n_priv=N_STATE + 29):
    """学習した方策 → 観測から、行動の平均（tanh の前）を返す関数（match.load_mean_policy と同じ作り）。"""
    import jax
    import jax.numpy as jp
    from brax.io import model as brax_model
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks
    net = json.loads((ROOT / "models" / name / "config.json").read_text())["network"]
    nets = ppo_networks.make_ppo_networks(
        {"state": (n_state,), "privileged_state": (n_priv,)}, 21, preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=tuple(net["policy_hidden_layer_sizes"]), value_hidden_layer_sizes=tuple(net["value_hidden_layer_sizes"]),
        policy_obs_key=net["policy_obs_key"], value_obs_key=net["value_obs_key"])
    params = brax_model.load_params(str(ROOT / "models" / name / "params.pkl"))
    f = jax.jit(lambda o: nets.policy_network.apply(params[0], params[1], {"state": o[None], "privileged_state": jp.zeros((1, n_priv))})[0, :21])
    return lambda o: np.asarray(f(jp.asarray(o, dtype=jp.float32)))


class KeeperController:
    dt = 0.02
    freq = 2.0                                       # 足踏みの周波数（学習は 1.6〜2.4 Hz）

    def __init__(self, m, name="keeper1", prefix=""):
        z = np.load(ROOT / "models" / "shoot_mirror.npz")
        self.m, self.prefix, self.name = m, prefix, name
        self.policy = self._load(name)
        self.s_perm, self.s_sign = z["s_perm"][:N_STATE], z["s_sign"][:N_STATE]
        self.a_perm, self.a_sign = z["a_perm"], z["a_sign"]
        assert self.s_perm.max() < N_STATE
        self.kp, self.kv, self.names, self.ctrl0 = z["kp"], z["kv"], [str(n) for n in z["names"]], z["ctrl0"]
        A = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + n)
        self.act = np.array([A(n) for n in self.names[2:23]])
        tj = [m.actuator_trnid[a][0] for a in self.act]
        self.qadr = np.array([m.jnt_qposadr[j] for j in tj])
        self.dadr = np.array([m.jnt_dofadr[j] for j in tj])
        self.trunk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + "Trunk")
        self.base_v = m.jnt_dofadr[m.body_jntadr[self.trunk]]
        self.duty = ke.DUTY_WALK
        self.target = None
        self.reset()

    def reset(self):
        self.last_act, self.phase, self.gait = np.zeros(21), 0.0, 0.0

    def _load(self, name):
        return load_mean_policy(name)

    def engage(self):
        """関節の強さを、学習の体の値にする。"""
        m = self.m
        for i, n in enumerate(self.names):
            a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, self.prefix + n)
            m.actuator_gainprm[a, 0], m.actuator_biasprm[a, 1], m.actuator_biasprm[a, 2] = self.kp[i], -self.kp[i], -self.kv[i]

    def pose(self, d):
        R = d.xmat[self.trunk].reshape(3, 3)
        return d.xpos[self.trunk, :2].copy(), float(np.arctan2(R[1, 0], R[0, 0]))

    def set_target(self, x, y, yaw):
        self.target = np.array([x, y, yaw], float)

    def rel(self, d):
        """胴から見た目標：前・横の距離と、向きの差（学習の Keeper._rel と同じ）。"""
        p, yaw = self.pose(d)
        e = self.target[:2] - p
        cy, sy = np.cos(yaw), np.sin(yaw)
        da = self.target[2] - yaw
        return np.array([cy * e[0] + sy * e[1], -sy * e[0] + cy * e[1], np.arctan2(np.sin(da), np.cos(da))])

    def obs(self, d):
        R = d.xmat[self.trunk].reshape(3, 3)
        r = self.rel(d)
        dist = np.linalg.norm(r[:2])
        r[:2] *= min(1.0, ke.OBS_D / max(dist, 1e-6))
        g = self.gait
        return np.hstack([R.T @ np.array([0.0, 0.0, -1.0]), d.qvel[self.base_v + 3:self.base_v + 6], d.qpos[self.qadr] - self.ctrl0, d.qvel[self.dadr] * 0.1,
                          self.last_act, r, g * np.cos(2 * np.pi * self.phase), g * np.sin(2 * np.pi * self.phase), self.duty, g * self.freq]).astype(np.float32)

    def act_step(self, d, scale=0.5):
        """0.02 秒ごとに呼ぶ。足踏みを始める／止めるを決め、方策の出力を関節の目標にする。"""
        r = self.rel(d)
        dist = np.linalg.norm(r[:2])
        if dist > ke.GO_D or abs(r[2]) > ke.GO_YAW:
            self.gait = 1.0
        elif dist < ke.STOP_D and abs(r[2]) < ke.STOP_YAW:
            self.gait = 0.0
        o = self.obs(d)
        a = np.tanh((self.policy(o) + self.policy(o[self.s_perm] * self.s_sign)[self.a_perm] * self.a_sign) / 2)
        self.last_act = a
        d.ctrl[self.act] = self.ctrl0 + a * scale
        self.phase = (self.phase + self.freq * self.dt) % 1.0 if self.gait > 0 else 0.0


class SaveController(KeeperController):
    """セーブの方策（keeper2、学習の場 keeper_env.Save）。KeeperController の観測の後ろに、ボールの位置・速さ（目とカルマンフィルタで
    測ったもの、胴から）とゴールの真ん中（胴から）を足す。目標（set_target）は位置取りの点とボールの向き。"""
    N_EXTRA = ke.N_BALL

    def __init__(self, m, name="keeper2", prefix=""):
        super().__init__(m, name, prefix)
        n = N_STATE
        self.s_perm = np.r_[self.s_perm, n + np.arange(self.N_EXTRA)]
        self.s_sign = np.r_[self.s_sign, np.tile([1.0, -1.0], self.N_EXTRA // 2)]
        self.ball = np.zeros(4)                                          # ボールの位置・速さ（部屋の座標）
        self.goal = np.zeros(2)                                          # 自分のゴールの真ん中（部屋の座標）

    def _load(self, name):
        return load_mean_policy(name, n_state=N_STATE + self.N_EXTRA, n_priv=N_STATE + self.N_EXTRA + 29 + ke.N_PRIV_BALL)

    def set_ball(self, pos, vel):
        self.ball = np.r_[pos[:2], vel[:2]]

    def obs(self, d):
        o = super().obs(d)
        p, yaw = self.pose(d)
        cy, sy = np.cos(yaw), np.sin(yaw)
        to = lambda v: np.array([cy * v[0] + sy * v[1], -sy * v[0] + cy * v[1]])
        return np.r_[o, to(self.ball[:2] - p), to(self.ball[2:]), to(self.goal - p)].astype(np.float32)
