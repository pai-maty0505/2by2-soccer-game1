"""段階 4：立ったまま、止まったボールを蹴る。

流れ
  1. 目（ステレオ）でボールの位置を測る（段階 3 と同じ）
  2. 全身の動きを先に計算する（全身の逆運動学、plan_kick）
       立つ足を動かさない・重心を立つ足の上へ移す・胴をまっすぐに保つ・蹴る足を決めた道筋に沿わせる、を
       時刻ごとに、ヤコビアンを使った重み付き最小二乗で少しずつ解いて並べる
  3. 計算した関節の角度を目標にして動かす。位置の制御（kp 75）がたわまないように、
     足が床から受ける力まで入れた重力のトルク（static_torques）を目標に足す。重心のずれは立つ足の足首で直す
"""
from dataclasses import dataclass

import mujoco
import numpy as np

import scene

LIM_MARGIN = 0.12                 # 関節の端から、この角度より内側に入ったら押し戻す（rad）
W_LIM = 40.0                      # その強さ
WIDE_INSET = 0.04                 # 足の間が広い時、重心を立つ足の真ん中から内側へ寄せる量の上限
W_POSTURE = 20.0                  # 関節の角度を寄せる強さ
STEP_MAX = 0.05                   # 全身の逆運動学の 1 回で動かす角度の上限（rad）
LEG_JOINTS = ("Hip_Pitch", "Hip_Roll", "Hip_Yaw", "Knee_Pitch", "Ankle_Pitch", "Ankle_Roll")
TOE = 0.1215                      # 足の部品の原点から、足先の前の面まで（足の箱の前の端）
SOLE = 0.030                      # 足の部品の原点から、足の裏まで


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


def hermite(p0, v0, p1, v1, T, t):
    """3 次のエルミート補間（位置と速さを両端で合わせる）。"""
    s = np.clip(t / T, 0.0, 1.0)
    h00, h10, h01, h11 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    return h00 * p0 + h10 * T * v0 + h01 * p1 + h11 * T * v1


def slerp(q0, q1, a):
    """2 つの向き（クォータニオン）の間を、割合 a で補間する。"""
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)


def quintic(p0, v0, p1, v1, T, t):
    """5 次の補間：両端の位置・速さを合わせ、加速度は両端で 0（つなぎ目で加速度が急に変わらない）。"""
    s = np.clip(t / T, 0.0, 1.0)
    h0 = 1 - 10 * s ** 3 + 15 * s ** 4 - 6 * s ** 5
    h1 = s - 6 * s ** 3 + 8 * s ** 4 - 3 * s ** 5
    h5 = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    h4 = -4 * s ** 3 + 7 * s ** 4 - 3 * s ** 5
    return h0 * p0 + h1 * T * v0 + h5 * p1 + h4 * T * v1


@dataclass
class KickParams:
    t_shift: float = 0.9          # 重心を立つ足の上へ移す
    t_back: float = 0.5           # 蹴る足を上げて後ろへ引く
    t_swing: float = 0.20         # 前へ振ってボールに当たるまで
    t_follow: float = 0.25        # 振り抜く
    t_return: float = 0.6         # 足を元の所へ戻して下ろす
    t_unshift: float = 0.8        # 重心を両足の真ん中へ戻す
    back: float = 0.22            # 後ろへ引く距離（当たる所から）
    lift: float = 0.07            # 引いた時の足の高さ（足の原点、立った時から）
    hit_h: float = 0.10           # ボールに当てる高さ（足先の面の真ん中、床から）
    v_kick: float = 2.5           # 当たる時の足の速さ（m/s）
    follow: float = 0.20          # 振り抜く距離
    through: float = 0.08         # 当たる点を、ボールの表面よりこれだけ前（ボールの中）に置く。足は遅れるので、速いうちに当たる
    aim: float = 0.0              # 蹴る向き（rad、+x から左が＋）。足の道筋と足の向きをこの向きに回す
    # 蹴り終わり方：
    #   "return"：振り抜いたらすぐ、足を元の位置へ引き戻して下ろす（段階 4・5 の初めの形）
    #   "extend"：人のように、蹴った方向へ大きく振り抜き、足を伸ばしたまましばらく片足で立ち、足は前に下ろす
    finish: str = "return"
    follow_ext: float = 0.30      # "extend"：振り抜く距離
    follow_up: float = 0.12       # "extend"：振り抜いた足の高さ（当たる所から上へ）
    t_follow_ext: float = 0.35    # "extend"：振り抜いて止まるまで
    t_hold: float = 0.8           # "extend"：足を伸ばしたまま片足で立つ時間
    t_lower: float = 0.5          # "extend"：足を前に下ろす
    land_back: float = 0.08       # "extend"：下ろす所は、振り抜いた所よりこれだけ手前


class Planner:
    """全身の逆運動学。計算用に別の MjData を使う（シミュレーションの体には触らない）。"""

    def __init__(self, m, limits=False):
        self.m = m
        self.d = mujoco.MjData(m)
        self.use_limits = limits                          # 関節の範囲を守るか（守ると段階 4 の蹴りが倒れたので、ふだんは使わない）
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        self.root = bid(scene.TORSO)
        self.feet = {s: bid(f) for s, f in zip(("Left", "Right"), scene.FEET)}
        # 動かす自由：胴の 6 ＋ 腰 1 ＋ 脚 12（腕・首・ボールは動かさない）
        self.dofs = list(range(6)) + [m.jnt_dofadr[jid(scene.WAIST)]] + \
            [m.jnt_dofadr[jid(f"{s}_{j}")] for s in ("Left", "Right") for j in LEG_JOINTS]
        self.robot_q = [i for i in range(m.nq) if i < m.jnt_qposadr[jid("ball_free")]]
        # 関節の動ける範囲（端から 0.02 rad 内側まで）。計算の各回の後に、範囲の中へ戻す
        self.lim = [(m.jnt_qposadr[j], m.jnt_range[j][0] + 0.02, m.jnt_range[j][1] - 0.02) for j in range(m.njnt)
                    if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.jnt_limited[j]
                    and m.jnt_dofadr[j] in self.dofs]
        self.qadr_to_col = {m.jnt_qposadr[j]: self.dofs.index(m.jnt_dofadr[j]) for j in range(m.njnt)
                            if m.jnt_dofadr[j] in self.dofs and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE}

    def _set(self, q):
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def _body_task(self, b, pos_d, quat_d):
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jacBody(self.m, self.d, jp, jr, b)
        e_p = pos_d - self.d.xpos[b]
        r = np.zeros(3)
        mujoco.mju_subQuat(r, quat_d, self.d.xquat[b])        # 今の向きから見た、目標の向きとの差
        e_r = self.d.xmat[b].reshape(3, 3) @ r
        return jp[:, self.dofs], e_p, jr[:, self.dofs], e_r

    def _com_task(self):
        jc = np.zeros((3, self.m.nv))
        mujoco.mj_jacSubtreeCom(self.m, self.d, jc, self.root)
        return jc[:2, self.dofs], self.d.subtree_com[self.root][:2].copy()

    def solve(self, q, targets, iters=4):
        """重み付き最小二乗で 1 回ずつ近づけ、毎回、関節の範囲の中へ戻す。"""
        """targets: stance（足）, swing（足）, swing_pos, swing_quat, com_xy, trunk_quat。q を動かして返す。"""
        q = q.copy()
        W = dict(stance=100.0, swing_p=40.0, swing_r=10.0, com=60.0, trunk=10.0, reg=0.05)
        for _ in range(iters):
            self._set(q)
            rows, errs = [], []
            st = targets["stance"]
            Jp, ep, Jr, er = self._body_task(self.feet[st], targets["stance_pos"], targets["stance_quat"])
            rows += [W["stance"] * Jp, W["stance"] * Jr]
            errs += [W["stance"] * ep, W["stance"] * er]
            if targets.get("swing"):
                Jp, ep, Jr, er = self._body_task(self.feet[targets["swing"]], targets["swing_pos"], targets["swing_quat"])
                rows += [W["swing_p"] * Jp, W["swing_r"] * Jr]
                errs += [W["swing_p"] * ep, W["swing_r"] * er]
            Jc, c = self._com_task()
            rows.append(W["com"] * Jc)
            errs.append(W["com"] * (targets["com_xy"] - c))
            _, _, Jr, er = self._body_task(self.root, self.d.xpos[self.root], targets["trunk_quat"])
            rows.append(W["trunk"] * Jr)
            errs.append(W["trunk"] * er)
            # 関節の範囲：端から LIM_MARGIN より内側へ入ったら、その分を押し戻す（柔らかい範囲。急に止めると加速度が跳ねる）
            n = len(self.dofs)
            for a, lo, hi in (self.lim if self.use_limits else []):
                k = self.qadr_to_col[a]
                push = (lo + LIM_MARGIN - q[a]) if q[a] < lo + LIM_MARGIN else (hi - LIM_MARGIN - q[a]) if q[a] > hi - LIM_MARGIN else 0.0
                if push != 0.0:
                    row = np.zeros(n)
                    row[k] = W_LIM
                    rows.append(row[None, :])
                    errs.append(np.array([W_LIM * push]))
            for a, v in targets.get("posture", {}).items():     # 関節の角度を、決めた値へ寄せる（腰を落とす時など）
                row = np.zeros(n)
                row[self.qadr_to_col[a]] = W_POSTURE
                rows.append(row[None, :])
                errs.append(np.array([W_POSTURE * (v - q[a])]))
            A = np.vstack(rows)
            b = np.concatenate(errs)
            dq_s = np.linalg.solve(A.T @ A + W["reg"] ** 2 * np.eye(n), A.T @ b)
            if self.use_limits:
                dq_s = np.clip(dq_s, -STEP_MAX, STEP_MAX)  # 1 回で大きく動かさない（条件どうしがぶつかった時に振動しないように）
            dq = np.zeros(self.m.nv)
            dq[self.dofs] = dq_s
            mujoco.mj_integratePos(self.m, q, dq, 1.0)
            for a, lo, hi in (self.lim if self.use_limits else []):   # 念のため、範囲の外へは出さない
                q[a] = min(max(q[a], lo), hi)
        return q


def plan_kick(m, q0, ball, kick_side="Right", P=KickParams(), dt=0.005, com_end=None):
    """立った姿勢 q0 から、ボール（部屋の座標の中心）を +x の向きへ蹴る全身の動きを計算する。
    返り値：時刻ごとの qpos・重心の目標・各足の支える割合、と、道筋の要所の時刻。"""
    pl = Planner(m)
    pl._set(q0)
    stance = "Left" if kick_side == "Right" else "Right"
    f_st, f_sw = pl.feet[stance], pl.feet[kick_side]
    st_pos, st_quat = pl.d.xpos[f_st].copy(), pl.d.xquat[f_st].copy()
    sw0, sw_quat = pl.d.xpos[f_sw].copy(), pl.d.xquat[f_sw].copy()
    trunk_quat = pl.d.xquat[pl.root].copy()
    com0 = pl.d.subtree_com[pl.root][:2].copy()
    com_st = st_pos[:2] + np.array([0.02, 0.0])                # 立つ足の真ん中（足の箱は原点より 1 cm 前）の少し前
    width = abs(st_pos[1] - sw0[1])
    if width > 0.212:                                          # 足の間が立った時より広い：重心は立つ足の内側寄りまで（足の裏の中、最大 4 cm）
        com_st[1] -= np.sign(st_pos[1] - sw0[1]) * min(width - 0.212, WIDE_INSET)
    # 蹴る足の道筋（足の原点）：当たる所 → その手前の引いた所 → 振り抜いた所
    dz = scene.BALL_R - P.hit_h
    reach = np.sqrt(max(scene.BALL_R ** 2 - dz ** 2, 1e-6))   # ボールの中心から、当てる高さの表面まで（前後）
    z_hit = P.hit_h + SOLE - 0.015                             # 足先の面の真ん中が hit_h になる足の原点の高さ
    u = np.array([np.cos(P.aim), np.sin(P.aim), 0.0])          # 蹴る向き
    flat = lambda v: np.array([v[0], v[1], 0.0])
    p_hit = flat(ball) - (reach + TOE - P.through) * u + [0, 0, z_hit]
    p_back = p_hit - P.back * u + [0, 0, sw0[2] + P.lift - z_hit]
    ext = P.finish == "extend"
    p_follow = p_hit + (P.follow_ext * u + [0, 0, P.follow_up] if ext else P.follow * u + [0, 0, 0.04])
    p_over = sw0 + np.array([0, 0, 0.03])
    p_land = flat(p_follow) - P.land_back * u + [0, 0, sw0[2]]   # "extend"：足を下ろす所（床の上）
    v_hit = P.v_kick * u
    yq = np.array([np.cos(P.aim / 2), 0, 0, np.sin(P.aim / 2)])
    sw_quat_kick = np.zeros(4)
    mujoco.mju_mulQuat(sw_quat_kick, yq, sw_quat)               # 蹴る間の足の向き（狙う向きへ回す）
    if ext:
        T = np.cumsum([0, P.t_shift, P.t_back, P.t_swing, P.t_follow_ext, P.t_hold, P.t_lower, P.t_unshift])
    else:
        T = np.cumsum([0, P.t_shift, P.t_back, P.t_swing, P.t_follow, P.t_return, 0.2, P.t_unshift])
    keys = dict(shift_end=T[1], back_end=T[2], hit=T[3], follow_end=T[4], return_end=T[5], down_end=T[6], end=T[7])

    def swing_target(t):
        if t < T[1]:
            return None
        if t < T[2]:
            s = min_jerk((t - T[1]) / P.t_back)
            mid = np.array([sw0[0], sw0[1], sw0[2] + P.lift])
            if s < 0.5:                                        # まず上げて、それから後ろへ・ボールの線へ
                return sw0 + (mid - sw0) * min_jerk(2 * s)
            return mid + (p_back - mid) * min_jerk(2 * s - 1)
        if t < T[3]:
            return hermite(p_back, np.zeros(3), p_hit, v_hit, P.t_swing, t - T[2])
        if t < T[4]:
            if ext:                                            # 振り抜き：加速度もなめらかに（止める所で急に変わらない）
                return quintic(p_hit, v_hit, p_follow, np.zeros(3), T[4] - T[3], t - T[3])
            return hermite(p_hit, v_hit, p_follow, np.zeros(3), T[4] - T[3], t - T[3])
        if ext:
            if t < T[5]:                                       # 足を伸ばしたまま、片足で立つ
                return p_follow.copy()
            if t < T[6]:                                       # 足を前に下ろす
                return p_follow + (p_land - p_follow) * min_jerk((t - T[5]) / P.t_lower)
            return None
        if t < T[5]:
            return p_follow + (p_over - p_follow) * min_jerk((t - T[4]) / P.t_return)
        if t < T[6]:
            return p_over + (sw0 - p_over) * min_jerk((t - T[5]) / 0.2)
        return None

    if ext:                                                    # 足を前に下ろした後は、両足の間（前後にずれた両足の真ん中）へ
        c_final = (com_st + flat(p_land)[:2] + np.array([0.02, 0.0])) / 2
    else:                                                      # 蹴り終わって戻す重心（先に重心を移していた時は、両足の真ん中）
        c_final = com0 if com_end is None else np.asarray(com_end)

    def com_target(t):
        if t < T[1]:
            return com0 + (com_st - com0) * min_jerk(t / P.t_shift)
        if t < T[6]:
            return com_st
        c_end = c_final
        return com_st + (c_end - com_st) * min_jerk((t - T[6]) / P.t_unshift)

    ts = np.arange(0.0, T[7] + 1e-9, dt)
    qs, coms, shares = [], [], []
    q = q0.copy()
    for t in ts:
        sw = swing_target(t)
        tg = dict(stance=stance, stance_pos=st_pos, stance_quat=st_quat, com_xy=com_target(t), trunk_quat=trunk_quat)
        if sw is not None:
            t_end_turn = (T[6] - t) / P.t_lower if ext else (T[5] - t) / P.t_return
            a = np.clip(min((t - T[1]) / P.t_back, t_end_turn) * 2, 0, 1)   # 上げてから向きを変え、下ろす前に戻す
            tg.update(swing=kick_side, swing_pos=sw, swing_quat=slerp(sw_quat, sw_quat_kick, a))
        else:                                                  # 両足が床にある間は、蹴る足も動かさない
            tg.update(swing=kick_side, swing_pos=sw0, swing_quat=sw_quat)
        q = pl.solve(q, tg)
        qs.append(q.copy())
        c = com_target(t)
        # 立つ足の支える割合：重心が両足の真ん中から立つ足の上へ移った割合（足が床を離れている間は 1）
        ref = c_final
        lam = np.clip(np.dot(c - ref, com_st - ref) / max(np.dot(com_st - ref, com_st - ref), 1e-9), 0, 1)
        if sw is not None and t >= T[1] and t < T[6]:
            lam = 1.0
        share = {stance: 0.5 + 0.5 * lam, kick_side: 0.5 - 0.5 * lam}
        coms.append(c)
        shares.append(share)
    Q = np.array(qs)
    # 計画した動きの速さ・加速度（差分）と、それを出すのに要る関節のトルク（逆動力学）。
    # 片足立ちの間は、床からの力まで入れて全身の関節のトルクを求める。両足が床にある間は LegGravity（つり合い）で求める
    V = np.zeros((len(ts), m.nv))
    for i in range(1, len(ts)):
        mujoco.mj_differentiatePos(m, V[i], dt, Q[i - 1], Q[i])
    Acc = np.gradient(V, dt, axis=0)
    tau = np.zeros((len(ts), m.nv))
    air = np.array([(t >= T[1]) and (t < T[6]) for t in ts])    # 蹴る足が床を離れている（片足立ち）
    zmp = np.full((len(ts), 2), np.nan)
    dd = mujoco.MjData(m)
    for i in range(len(ts)):
        dd.qpos[:], dd.qvel[:] = Q[i], V[i]
        mujoco.mj_forward(m, dd)
        dd.qacc[:] = Acc[i]
        mujoco.mj_rne(m, dd, 1, tau[i])                        # 体が宙に浮いている前提の、要る力（胴の 6 ＋ 関節）
        if air[i]:
            # 片足立ち：胴の 6 つの式から、立つ足が床から受ける力とモーメント w（足の原点まわり）が 1 通りに決まる
            #   tau[:6] = J_c[:, :6]^T w   →   関節のトルク = tau − J_c^T w
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacBody(m, dd, jp, jr, f_st)
            Jc = np.vstack([jp, jr])
            w = np.linalg.solve(Jc[:, :6].T, tau[i][:6])
            tau[i] = tau[i] - Jc.T @ w
            f, n = w[:3], w[3:]
            o = dd.xpos[f_st]
            dz = (o[2] - SOLE) - o[2]
            zmp[i] = [o[0] + (dz * f[0] - n[1]) / f[2], o[1] + (n[0] + dz * f[1]) / f[2]]   # 床からの力の中心
    return dict(t=ts, q=Q, qvel=V, tau=tau, air=air, zmp=zmp, finish=P.finish, com=np.array(coms), share=shares, keys=keys, stance=stance,
                kick=kick_side, p_hit=p_hit, p_back=p_back, v_hit=v_hit, st_pos=st_pos)


class LegGravity:
    """脚の関節が支えるトルク（重力と、足が床から受ける力）を求め、位置の制御の目標をずらす。

    関節 j の先（足の側）の体について、力のつり合いから：
      τ_j = −軸_j ・ [ Σ_{足の側の体 b} (c_b − p_j) × m_b g  ＋  (r − p_j) × f ]
    f は、その足が床から受ける力（体全体の重さ × その足の支える割合、上向き）、r はその力の中心（足の裏の上の、重心の真下に近い所）。
    足が床を離れている脚は f = 0 で、ぶら下がった足の重さだけを支える。
    """

    def __init__(self, m):
        self.m = m
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        self.root = bid(scene.TORSO)
        self.robot_bodies = [b for b in range(1, m.nbody) if self._under(b, self.root)]
        self.M = sum(m.body_mass[b] for b in self.robot_bodies)
        self.feet = {s: bid(f) for s, f in zip(("Left", "Right"), scene.FEET)}
        self.items = []
        for s in ("Left", "Right"):
            for j in LEG_JOINTS:
                ji = jid(f"{s}_{j}")
                bj = m.jnt_bodyid[ji]
                below = [b for b in self.robot_bodies if self._under(b, bj)]
                self.items.append((s, ji, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{s}_{j}"), below))

    def _under(self, b, root):
        while b > 0:
            if b == root:
                return True
            b = self.m.body_parentid[b]
        return False

    def cop(self, d, share):
        """各足の力の中心：足の真ん中を、重心の真下が力の中心の重み付き平均になるようにずらす（足の箱の中に収める）。"""
        com = d.subtree_com[self.root][:2]
        ctr = {s: d.xpos[self.feet[s]][:2] + d.xmat[self.feet[s]].reshape(3, 3)[:2, 0] * 0.01 for s in self.feet}
        wsum = sum(share[s] * ctr[s] for s in self.feet)
        out = {}
        for s in self.feet:
            r = ctr[s] + (com - wsum)
            R = d.xmat[self.feet[s]].reshape(3, 3)[:2, :2]
            loc = np.clip(R.T @ (r - ctr[s]), [-0.10, -0.045], [0.10, 0.045])
            out[s] = np.array([*(ctr[s] + R @ loc), 0.0])
        return out

    def offsets(self, d, share):
        g = self.m.opt.gravity
        cops = self.cop(d, share)
        out = {}
        for s, ji, ai, below in self.items:
            p, axis = d.xanchor[ji], d.xaxis[ji]
            mom = sum(np.cross(d.xipos[b] - p, self.m.body_mass[b] * g) for b in below)
            f = -share[s] * self.M * g
            mom = mom + np.cross(cops[s] - p, f)
            out[ai] = -(axis @ mom) / self.m.actuator_gainprm[ai][0]
        return out


def plan_crouch(m, q0, q_ref, T=1.0, dt=0.005):
    """両足を動かさずに、脚の関節を q_ref（段階 4 の立つ姿勢）へ寄せる。重心は両足の真ん中、胴はまっすぐのまま。
    歩いて止まった後は膝がほとんど伸びきっていて（0.03 rad）、そのままでは重心を片足へ移せないので、蹴る前に腰を落とす。"""
    pl = Planner(m)
    pl._set(q0)
    feet = {s: (pl.d.xpos[pl.feet[s]].copy(), pl.d.xquat[pl.feet[s]].copy()) for s in ("Left", "Right")}
    ctr = lambda s: feet[s][0][:2] + pl.d.xmat[pl.feet[s]].reshape(3, 3)[:2, 0] * 0.01
    com_mid = (ctr("Left") + ctr("Right")) / 2
    com0 = pl.d.subtree_com[pl.root][:2].copy()
    yaw = np.arctan2(pl.d.xmat[pl.root][3], pl.d.xmat[pl.root][0])
    trunk_quat = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])     # 胴はまっすぐ（向きだけ今のまま）
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    adrs = [m.jnt_qposadr[jid(f"{s}_{j}")] for s in ("Left", "Right") for j in ("Hip_Pitch", "Knee_Pitch", "Ankle_Pitch")]
    ts = np.arange(0.0, T + 1e-9, dt)
    qs, coms = [], []
    q = q0.copy()
    for t in ts:
        a = min_jerk(t / T)
        post = {k: q0[k] + (q_ref[k] - q0[k]) * a for k in adrs}
        c = com0 + (com_mid - com0) * a
        tg = dict(stance="Left", stance_pos=feet["Left"][0], stance_quat=feet["Left"][1], com_xy=c, trunk_quat=trunk_quat,
                  swing="Right", swing_pos=feet["Right"][0], swing_quat=feet["Right"][1], posture=post)
        q = pl.solve(q, tg)
        qs.append(q.copy())
        coms.append(c)
    Q = np.array(qs)
    V = np.zeros((len(ts), m.nv))
    for i in range(1, len(ts)):
        mujoco.mj_differentiatePos(m, V[i], dt, Q[i - 1], Q[i])
    n = len(ts)
    return dict(t=ts, q=Q, qvel=V, tau=np.zeros((n, m.nv)), air=np.zeros(n, bool), com=np.array(coms),
                share=[{"Left": 0.5, "Right": 0.5}] * n, keys=dict(end=T), stance="Left", kick=None, zmp=np.zeros((n, 2)))
