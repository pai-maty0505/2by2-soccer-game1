"""Booster Robotics が公開している T1 の学習済みの歩行の方策（Booster Gym の deploy/models/T1.pt、Apache-2.0）で歩かせる。

方策は 1 秒に 50 回（0.02 秒ごと）、次の 47 個の値を見て、脚 12 関節の目標角度（立つ姿勢からのずれ）を出す：
  胴から見た重力の向き 3・胴の角速度 3・歩く速さの指令（前 m/s・横 m/s・回る rad/s）3・歩く周期の cos/sin 2・
  脚 12 関節の角度（立つ姿勢から）・脚 12 関節の速さ × 0.1・前回の出力 12
関節は、方策を学習した時と同じ強さの位置の制御で動かす（股関節・膝 kp 200 kv 5、足首 kp 50 kv 1）。
観測の作り方は、Booster Gym の deploy/utils/policy.py と play_mujoco.py に合わせた。
"""
from pathlib import Path

import mujoco
import numpy as np

import scene

POLICY = scene.ROOT / "third_party" / "booster_gym" / "deploy" / "models" / "T1.pt"
WEIGHTS = POLICY.with_name("T1_weights.npz")   # T1.pt の重みを numpy で書き出したもの（torch なしで動かすため。出力の差 < 1e-5）


class _MLP:
    """T1.pt と同じ計算：全結合 47 → 256 → 128 → 128 → 12、間は ELU。"""

    def __init__(self, path):
        w = np.load(path)
        self.layers = [(w[f"w{i}"].astype(np.float64), w[f"b{i}"].astype(np.float64)) for i in (0, 2, 4, 6)]

    def __call__(self, x):
        h = np.asarray(x, np.float64)
        for i, (W, b) in enumerate(self.layers):
            h = h @ W.T + b
            if i < 3:
                h = np.where(h > 0, h, np.expm1(np.minimum(h, 0)))
        return h.astype(np.float32)
LEGS = [f"{s}_{j}" for s in ("Left", "Right")
        for j in ("Hip_Pitch", "Hip_Roll", "Hip_Yaw", "Knee_Pitch", "Ankle_Pitch", "Ankle_Roll")]
DEFAULT = np.array([-0.2, 0, 0, 0.4, -0.25, 0] * 2, dtype=np.float32)       # 方策の「立つ姿勢」
KP = np.array([200, 200, 200, 200, 50, 50] * 2, dtype=np.float32)
KV = np.array([5, 5, 5, 5, 1, 1] * 2, dtype=np.float32)
DT_POLICY = 0.02
GAIT_FREQ = 1.0                                                              # 歩く周期（Hz）。deploy の設定


class BoosterWalker:
    def __init__(self, m):
        self.m = m
        self.policy = _MLP(WEIGHTS)
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in LEGS]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.dadr = np.array([m.jnt_dofadr[j] for j in jid])
        self.act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in LEGS])
        self.saved = None
        self.reset()

    def reset(self):
        self.actions = np.zeros(12, dtype=np.float32)
        self.cmd = np.zeros(3, dtype=np.float32)
        self.smooth = np.zeros(3, dtype=np.float32)
        self.phase, self.freq = 0.0, 0.0
        self.targets = DEFAULT.copy()
        self.t_next = None

    def engage(self):
        """脚の関節の強さを、方策を学習した時の値にする（元の値は覚えておく）。"""
        m = self.m
        self.saved = (m.actuator_gainprm[self.act].copy(), m.actuator_biasprm[self.act].copy())
        m.actuator_gainprm[self.act, 0] = KP
        m.actuator_biasprm[self.act, 1] = -KP
        m.actuator_biasprm[self.act, 2] = -KV

    def release(self):
        """脚の関節の強さを元に戻す。"""
        if self.saved is not None:
            self.m.actuator_gainprm[self.act], self.m.actuator_biasprm[self.act] = self.saved
            self.saved = None

    def set_command(self, vx, vy, wz):
        self.cmd[:] = (vx, vy, wz)

    def step(self, d):
        """毎ステップ呼ぶ。0.02 秒ごとに方策を動かし、脚の関節の目標を d.ctrl に入れる。"""
        if self.t_next is None or d.time >= self.t_next - 1e-9:
            self.t_next = d.time + DT_POLICY
            self.smooth += np.clip(self.cmd - self.smooth, -DT_POLICY, DT_POLICY)    # 指令は 1 秒に 1 まで変える
            self.freq = GAIT_FREQ if np.linalg.norm(self.smooth) >= 1e-5 else 0.0
            walking = self.freq > 1e-8
            q = d.qpos[3:7]                                                  # 胴の向き（w, x, y, z）
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, q)
            grav = R.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])             # 胴から見た重力の向き
            obs = np.zeros(47, dtype=np.float32)
            obs[0:3] = grav
            obs[3:6] = d.qvel[3:6]                                           # 胴の角速度（胴の座標）
            obs[6:9] = self.smooth * walking
            obs[9] = np.cos(2 * np.pi * self.phase) * walking
            obs[10] = np.sin(2 * np.pi * self.phase) * walking
            obs[11:23] = d.qpos[self.qadr] - DEFAULT
            obs[23:35] = d.qvel[self.dadr] * 0.1
            obs[35:47] = self.actions
            a = self.policy(obs)
            self.actions[:] = np.clip(a, -1.0, 1.0)
            self.targets = DEFAULT + self.actions
            self.phase = np.fmod(self.phase + DT_POLICY * self.freq, 1.0)
        d.ctrl[self.act] = self.targets
