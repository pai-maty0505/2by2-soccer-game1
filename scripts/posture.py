"""上体を前へ倒す姿勢（股関節で前かがみ）を、重心が両足の真上に残るように求める。

上体（胴）を前へ φ 倒すと、重心が前へ出て倒れる。人はお尻を後ろへ引いて釣り合いを取る。
ここでは左右対称に、股関節・膝・足首の前後の角度（h, k, a）と胴の位置・傾きを、次の条件で解く（ガウス・ニュートン法）。
  1. 胴の前への傾き = φ
  2. 足の裏は床に平らなまま（足の傾き 0）
  3. 足の位置（前後・高さ）は立った時のまま
  4. 重心の前後の位置は、立った時と同じ（足に対して）
  5. 残りの自由（お尻の高さ）は、膝の角度が立った時からなるべく変わらない方を選ぶ
こうして φ ごとの (h, k, a) の表を作り、動かすときは φ から表を補間して関節の目標にする。
"""
import mujoco
import numpy as np

import scene

PITCH_JOINTS = ("Hip_Pitch", "Knee_Pitch", "Ankle_Pitch")


class BendTable:
    def __init__(self, m, qpos_stand, phis=np.linspace(0.0, 0.9, 19)):
        self.m = m
        d = mujoco.MjData(m)
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.qadr = {f"{s}_{j}": m.jnt_qposadr[jid(f"{s}_{j}")] for s in ("Left", "Right") for j in PITCH_JOINTS}
        foot = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, scene.FEET[0])
        root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, scene.TORSO)
        q0 = qpos_stand.copy()
        h0, k0, a0 = (q0[self.qadr[f"Left_{j}"]] for j in PITCH_JOINTS)

        def state(x, phi):
            # x = [胴の x, 胴の z, h, k, a]。胴の傾きは φ（y 軸まわり）
            q = q0.copy()
            q[0], q[2] = x[0], x[1]
            q[3:7] = [np.cos(phi / 2), 0, np.sin(phi / 2), 0]
            for s in ("Left", "Right"):
                for j, v in zip(PITCH_JOINTS, x[2:]):
                    q[self.qadr[f"{s}_{j}"]] = v
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            R = d.xmat[foot].reshape(3, 3)
            return d.xpos[foot].copy(), np.arctan2(-R[2, 0], R[0, 0]), d.subtree_com[root][0]

        foot0, _, com0 = state(np.array([q0[0], q0[2], h0, k0, a0]), 0.0)
        self.com_ref = com0 - foot0[0]

        def resid(x, phi):
            fp, fpitch, com = state(x, phi)
            return np.array([fp[0] - foot0[0], fp[2] - foot0[2], fpitch, com - fp[0] - self.com_ref,
                             0.3 * (x[3] - k0)])

        self.phis, rows = phis, []
        x = np.array([q0[0], q0[2], h0, k0, a0])
        for phi in phis:
            for _ in range(30):
                r = resid(x, phi)
                J = np.zeros((len(r), len(x)))
                for i in range(len(x)):
                    dx = np.zeros(len(x))
                    dx[i] = 1e-6
                    J[:, i] = (resid(x + dx, phi) - r) / 1e-6
                step = np.linalg.lstsq(J, -r, rcond=None)[0]
                x = x + step
                if np.linalg.norm(step) < 1e-9:
                    break
            rows.append(x.copy())
        self.table = np.array(rows)           # 列：胴の x, 胴の z, h, k, a
        self.resid_max = float(max(np.abs(resid(xr, p)[:4]).max() for xr, p in zip(self.table, phis)))

    def joints(self, phi):
        """前かがみ φ の時の (h, k, a)。"""
        phi = float(np.clip(phi, self.phis[0], self.phis[-1]))
        return np.array([np.interp(phi, self.phis, self.table[:, i]) for i in (2, 3, 4)])


class StandGravity:
    """両足で立っている時に、脚の関節が支えるトルク（重力の分）を求め、位置の制御の目標をその分ずらす。

    MuJoCo の qfrc_bias は体が宙に浮いている前提の値なので、床に立つ脚には使えない。
    足が床に固定されていると見なし、関節 j より胴の側にある体の重さが関節 j の軸まわりに作るトルクを足し合わせる：
      τ_j = 軸_j ・ Σ (c_b − p_j) × (m_b g)
    胴の側の体 = その脚で関節 j より上の部品 ＋ 上体（両脚以外）の半分（両足で半分ずつ支える）。
    位置の制御は「力 = kp ×（目標 − 角度）」なので、目標を τ_j / kp だけずらすと、重さで関節がたわまない。
    """

    def __init__(self, m, joints=PITCH_JOINTS + ("Hip_Roll", "Ankle_Roll")):
        self.m = m
        legs = {}
        for s in ("Left", "Right"):
            root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"Hip_Pitch_{s}")
            legs[s] = [b for b in range(m.nbody) if self._under(b, root)]
        self.upper = [b for b in range(1, m.nbody) if b not in legs["Left"] + legs["Right"]
                      and self._under(b, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, scene.TORSO))]
        self.items = []
        for s in ("Left", "Right"):
            for j in joints:
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_{j}")
                aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{s}_{j}")
                bj = m.jnt_bodyid[jid]
                above = [b for b in legs[s] if not self._under(b, bj)]   # その脚で関節より胴の側
                self.items.append((jid, aid, above))
        self.mass = m.body_mass

    def _under(self, b, root):
        while b > 0:
            if b == root:
                return True
            b = self.m.body_parentid[b]
        return root == 0

    def offsets(self, d):
        """{アクチュエータ番号: 目標をずらす角度}。"""
        g = self.m.opt.gravity
        m_up = sum(self.mass[b] for b in self.upper)
        c_up = sum(self.mass[b] * d.xipos[b] for b in self.upper) / m_up
        out = {}
        for jid, aid, above in self.items:
            p, axis = d.xanchor[jid], d.xaxis[jid]
            tau = axis @ np.cross(c_up - p, 0.5 * m_up * g)
            for b in above:
                tau += axis @ np.cross(d.xipos[b] - p, self.mass[b] * g)
            out[aid] = tau / self.m.actuator_gainprm[aid][0]
        return out


if __name__ == "__main__":
    spec, m = scene.build()
    q, c = scene.stand_state(m)
    bt = BendTable(m, q)
    print("残差の最大", bt.resid_max)
    for p, r in zip(bt.phis, bt.table):
        print(f"φ {np.degrees(p):5.1f}°  胴 x {r[0]:+.3f} z {r[1]:.3f}  股 {r[2]:+.3f} 膝 {r[3]:+.3f} 足首 {r[4]:+.3f}")
