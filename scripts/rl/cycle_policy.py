"""学習した「両足 → 体重を移す → 脚を振る → 下ろして安定する」の方策を、ふつうの MuJoCo（CPU）の場面で動かす。

学習した環境（kick_cycle_env.KickCycle）と同じ観測を numpy で作り、方策（Brax の PPO、JAX）に入れて、
腕・腰・脚 21 関節の目標を出す。関節の強さは学習の時と同じ（Booster の実機の設定）にしてから動かす。
サイクル（振る足・振る大きさ・時間）は、呼ぶ側が決める（同じ条件で何度も試せるように）。
"""
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.io import model as brax_model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kick_cycle_env as ke  # noqa: E402

ROOT = ke.ROOT


def load_policy(name, obs=(85, 126)):
    """obs：方策と価値の観測の大きさ（段階 6.x は 85・126、段階 7.2 の走る方策は 76・105）。"""
    conf = json.loads((ROOT / "models" / name / "config.json").read_text())
    net = conf["network"]
    obs_size = {"state": (obs[0],), "privileged_state": (obs[1],)}
    nets = ppo_networks.make_ppo_networks(
        obs_size, ke.N_ACT, preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=tuple(net["policy_hidden_layer_sizes"]),
        value_hidden_layer_sizes=tuple(net["value_hidden_layer_sizes"]),
        policy_obs_key=net["policy_obs_key"], value_obs_key=net["value_obs_key"])
    params = brax_model.load_params(str(ROOT / "models" / name / "params.pkl"))
    infer = jax.jit(ppo_networks.make_inference_fn(nets)(params, deterministic=True))
    pol = lambda o: np.asarray(infer({"state": jp.asarray(o)[None], "privileged_state": jp.zeros((1, obs[1]))},
                                     jax.random.PRNGKey(0))[0][0])
    pol.blend = bool(conf["env"].get("blend", False))       # 段階 6.7：振る足の目標をサイクルの始めの足の位置からつなぐ
    return pol


def mj(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


class CycleController:
    """1 つの MjModel（場面）の上で、方策で T1 を動かす。cycle は dict(stance=0/1, ds, shift, swing, stab（秒）, back, fwd, lift, aim)。
    段階 6.7 の方策では、サイクルの始めに start(d, cycle) を呼んで、振る足の標準の位置からのずれ（off）を入れる。"""

    def __init__(self, m, policy, dt=0.02):
        self.m, self.policy, self.dt = m, policy, dt
        A = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        names = [mujoco.mj_id2name(ke.build_model(), mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(2, 2 + ke.N_ACT)]
        self.act = np.array([A(n) for n in names])
        J = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        tj = [m.actuator_trnid[a][0] for a in self.act]
        self.qadr = np.array([m.jnt_qposadr[j] for j in tj])
        self.dadr = np.array([m.jnt_dofadr[j] for j in tj])
        home = ke.home_qpos()
        tm = ke.build_model()
        self.ctrl0 = np.array([home[tm.jnt_qposadr[tm.actuator_trnid[i][0]]] for i in range(2, 2 + ke.N_ACT)])
        self.trunk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "Trunk")
        self.feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("left_foot_link", "right_foot_link")]
        self.last_act = np.zeros(ke.N_ACT)
        self.saved = None
        self.blend = getattr(policy, "blend", False)

    def start(self, d, cyc):
        """サイクルの始め：振る足の、標準の位置（立つ足の横 STANCE_W）からのずれを cyc["off"] に入れる。"""
        cyc["off"] = self.frames(d, cyc["stance"])["sw"][:2].copy() if self.blend else np.zeros(2)
        return cyc

    def engage(self):
        gk = ke.gains()
        m = self.m
        self.saved = (m.actuator_gainprm.copy(), m.actuator_biasprm.copy())
        for a in range(m.nu):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
            if n in gk:
                kp, kv = gk[n]
                m.actuator_gainprm[a, 0], m.actuator_biasprm[a, 1], m.actuator_biasprm[a, 2] = kp, -kp, -kv

    def release(self):
        if self.saved is not None:
            self.m.actuator_gainprm[:], self.m.actuator_biasprm[:] = self.saved
            self.saved = None

    # サイクルの段と目標（kick_cycle_env と同じ式）
    @staticmethod
    def phase(cyc, t):
        e1, e2, e3 = cyc["ds"], cyc["ds"] + cyc["shift"], cyc["ds"] + cyc["shift"] + cyc["swing"]
        if t < e1:
            return ke.DS, t / e1
        if t < e2:
            return ke.SHIFT, (t - e1) / cyc["shift"]
        if t < e3:
            return ke.SWING, (t - e2) / cyc["swing"]
        return ke.STAB, min((t - e3) / cyc["stab"], 1.0)

    def swing_target(self, cyc, t):
        ph, s = self.phase(cyc, t)
        off = np.array([*cyc.get("off", np.zeros(2)), 0.0]) if self.blend else np.zeros(3)
        if ph != ke.SWING:
            return np.zeros(3), ph
        b, f, h = cyc["back"], cyc["fwd"], cyc["lift"]
        x = -b * mj(s / 0.35) if s < 0.35 else (-b + (b + f) * mj((s - 0.35) / 0.35) if s < 0.7 else f * (1 - mj((s - 0.7) / 0.3)))
        z = h * 0.5 * (1 - np.cos(2 * np.pi * s))
        dy = cyc.get("dy", 0.0) * mj(s / ke.BLEND)          # 段階 7：振る通り道を横へずらす（ボールの来る所に合わせる。足を引く間につなぐ）
        return np.array([x * np.cos(cyc["aim"]), x * np.sin(cyc["aim"]) + dy, z]) + off * (1 - mj(s / ke.BLEND)), ph

    def com_target(self, cyc, t):
        ph, s = self.phase(cyc, t)
        side = -1.0 if cyc["stance"] == 0 else 1.0
        mid = np.array([0.0, side * ke.STANCE_W / 2])
        a = {ke.DS: 0.0, ke.SHIFT: mj(s), ke.SWING: 1.0}.get(ph, 1.0 - mj(s / 0.5))
        return mid * (1 - a)

    def obs(self, d, cyc, t):
        R = d.xmat[self.trunk].reshape(3, 3)
        grav = R.T @ np.array([0.0, 0.0, -1.0])
        q = d.qpos[self.qadr]
        dq = d.qvel[self.dadr]
        tgt, ph = self.swing_target(cyc, t)
        tgt2, _ = self.swing_target(cyc, t + 10 * self.dt)
        ct, ct2 = self.com_target(cyc, t), self.com_target(cyc, t + 10 * self.dt)
        _, prog = self.phase(cyc, t)
        stance = cyc["stance"] * 2 - 1.0
        return np.hstack([grav, d.qvel[3:6], q - self.ctrl0, dq * 0.1, self.last_act, [stance, prog], np.eye(4)[ph],
                          tgt, tgt2 - tgt, ct, ct2 - ct]).astype(np.float32)

    def act_step(self, d, cyc, t, scale=0.5):
        a = self.policy(self.obs(d, cyc, t))
        self.last_act = a
        d.ctrl[self.act] = self.ctrl0 + a * scale
        return a

    def frames(self, d, stance):
        fs, fw = (self.feet[0], self.feet[1]) if stance == 0 else (self.feet[1], self.feet[0])
        Rs = d.xmat[fs].reshape(3, 3)
        yaw = np.arctan2(Rs[1, 0], Rs[0, 0])
        Rz = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        side = -1.0 if stance == 0 else 1.0
        rel = Rz @ (d.xpos[fw][:2] - d.xpos[fs][:2])
        sw = np.array([rel[0], rel[1] - side * ke.STANCE_W, d.xpos[fw][2] - ke.SOLE])
        ctr = d.xpos[fs][:2] + Rs[:2, 0] * ke.FOOT_CTR
        com = d.subtree_com[self.trunk]
        return dict(sw=sw, com_rel=Rz @ (com[:2] - ctr), Rz=Rz, ctr=ctr, com=com, side=side, fs=fs, fw=fw)

    def ball_place(self, d, cyc, jitter=(0.0, 0.0)):
        """kick_cycle_env と同じ式で、振る足が一番速くなるあたりの通り道に置くボールの位置（部屋の座標、xy）。"""
        fs = self.feet[0] if cyc["stance"] == 0 else self.feet[1]
        Rs = d.xmat[fs].reshape(3, 3)
        yaw = np.arctan2(Rs[1, 0], Rs[0, 0])
        side = -1.0 if cyc["stance"] == 0 else 1.0
        x_mid = (cyc["fwd"] - cyc["back"]) / 2
        dd = max(x_mid + ke.TOE + ke.BALL_R * 0.9 - ke.BALL_THROUGH, ke.TOE + ke.BALL_R + ke.BALL_CLEAR + ke.BALL_JITTER)
        if self.blend:
            dd = max(dd, cyc.get("off", np.zeros(2))[0] + ke.TOE + ke.BALL_R + ke.BALL_CLEAR + ke.BALL_JITTER)
        local = np.array([dd * np.cos(cyc["aim"]) + jitter[0], side * ke.STANCE_W + dd * np.sin(cyc["aim"]) + jitter[1]])
        c, s_ = np.cos(yaw), np.sin(yaw)
        return d.xpos[fs][:2] + np.array([c * local[0] - s_ * local[1], s_ * local[0] + c * local[1]])
