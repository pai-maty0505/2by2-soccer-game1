"""立ったままのバランス：重心が足の真上から前後・左右にずれたら、足首で踏ん張って戻す（足首戦略）。

重心（全身の質量の中心）と、その速さを毎ステップ求め、両足首の前後（pitch）・左右（roll）の目標角度を
  足首 = 立つ姿勢の角度 + Kp ×（重心のずれ）+ Kd ×（重心の速さ）
で足す。足首の関節は位置の制御なので、目標を変えると足の裏が床を押す向きが変わり、体が戻る。
"""
import mujoco
import numpy as np


class AnkleBalance:
    def __init__(self, m, ctrl0, kp=(3.0, 2.0), kd=(0.6, 0.4),
                 pitch=("Left_Ankle_Pitch", "Right_Ankle_Pitch"), roll=("Left_Ankle_Roll", "Right_Ankle_Roll"),
                 feet=("left_foot_link", "right_foot_link"), root="Trunk"):
        self.m = m
        self.ctrl0 = ctrl0.copy()
        a = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        self.pitch = [a(n) for n in pitch]
        self.roll = [a(n) for n in roll]
        self.feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in feet]
        self.root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, root)
        self.kp, self.kd = np.array(kp), np.array(kd)
        self.ref = None

    def __call__(self, d):
        if not d.xmat[self.feet[0]].any():                                  # まだ一度も順運動学を計算していない
            mujoco.mj_forward(self.m, d)
        mujoco.mj_subtreeVel(self.m, d)
        com = d.subtree_com[self.root]
        vel = d.subtree_linvel[self.root]
        mid = 0.5 * (d.xpos[self.feet[0]] + d.xpos[self.feet[1]])
        yaw = d.xmat[self.feet[0]].reshape(3, 3)[:, 0]                       # 足の向き（前）
        fwd = np.array([yaw[0], yaw[1], 0.0]) / np.hypot(yaw[0], yaw[1])
        left = np.array([-fwd[1], fwd[0], 0.0])
        e = np.array([fwd @ (com - mid), left @ (com - mid)])
        v = np.array([fwd @ vel, left @ vel])
        if self.ref is None:
            self.ref = e.copy()                                             # 立った時の重心の位置を基準にする
        u = self.kp * (e - self.ref) + self.kd * v
        for i in range(2):
            d.ctrl[self.pitch[i]] = self.ctrl0[self.pitch[i]] + u[0]
            d.ctrl[self.roll[i]] = self.ctrl0[self.roll[i]] - u[1]
        return e - self.ref
