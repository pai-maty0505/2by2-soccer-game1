"""歩く動きの計算（学習なし）。

  1. 足を置く場所を決める（plan_footsteps）
  2. 床からの力の中心（ZMP）の目標を、足を置く場所から作る：両足の間は前の足から次の足へ移し、片足の間は立つ足の真ん中
  3. 重心の動きを、倒立振子モデルの ZMP 予見制御（梶田ら 2003）で求める：先の ZMP の目標まで見越して、
     ZMP が目標に沿うような重心の動きを決める（Preview）
  4. 蹴る足と同じく、時刻ごとに全身の逆運動学で関節の角度を解き（kick.Planner）、
     片足の間は床からの力まで入れた逆動力学、両足の間はつり合いの重力のトルクを足す
返り値は kick.plan_kick と同じ形の辞書なので、kick_ball.py の同じ動かし方で歩ける。
"""
import mujoco
import numpy as np

import kick

G = 9.81


class Preview:
    """倒立振子モデル（重心の高さ zc 一定）の ZMP 予見制御。状態 x = (位置, 速さ, 加速度)、入力 = 加加速度。"""

    def __init__(self, zc, dt=0.01, horizon=1.6, qe=1.0, r=1e-6):
        self.dt, self.n = dt, int(horizon / dt)
        A = np.array([[1, dt, dt ** 2 / 2], [0, 1, dt], [0, 0, 1]])
        B = np.array([[dt ** 3 / 6], [dt ** 2 / 2], [dt]])
        C = np.array([[1, 0, -zc / G]])
        # 誤差の積分を入れた拡大系
        At = np.block([[np.eye(1), C @ A], [np.zeros((3, 1)), A]])
        Bt = np.vstack([C @ B, B])
        Q = np.zeros((4, 4))
        Q[0, 0] = qe
        P = Q.copy()
        for _ in range(5000):                                  # 離散リカッチ方程式を繰り返しで解く
            K = np.linalg.solve(r + Bt.T @ P @ Bt, Bt.T @ P @ At)
            Pn = Q + At.T @ P @ At - At.T @ P @ Bt @ K
            if np.abs(Pn - P).max() < 1e-12:
                P = Pn
                break
            P = Pn
        S = r + Bt.T @ P @ Bt
        It = np.array([[1.0], [0], [0], [0]])
        Ft = np.vstack([C @ A, A])
        self.Gi = np.linalg.solve(S, Bt.T @ P @ It).item()
        self.Gx = np.linalg.solve(S, Bt.T @ P @ Ft).ravel()
        Ac = At - Bt @ np.linalg.solve(S, Bt.T @ P @ At)
        X = -Ac.T @ P @ It
        gd = [-self.Gi]
        for _ in range(1, self.n):
            gd.append(np.linalg.solve(S, Bt.T @ X).item())
            X = Ac.T @ X
        self.Gd = np.array(gd)
        self.A, self.B, self.C = A, B, C

    def run(self, zmp_ref, x0):
        """zmp_ref：dt ごとの ZMP の目標（1 軸）。重心の位置・速さ・加速度と、計算上の ZMP を返す。"""
        N = len(zmp_ref)
        ref = np.concatenate([zmp_ref, np.full(self.n, zmp_ref[-1])])
        x = np.array(x0, float).reshape(3, 1)
        e_sum, out, zmp = 0.0, [], []
        for k in range(N):
            p = (self.C @ x).item()
            e_sum += p - ref[k]
            u = -self.Gi * e_sum - self.Gx @ x.ravel() - self.Gd @ ref[k + 1:k + 1 + self.n]
            x = self.A @ x + self.B * u
            out.append(x.ravel().copy())
            zmp.append((self.C @ x).item())
        return np.array(out), np.array(zmp)


def plan_footsteps(start, goal, first_swing="Right", step_len=0.15, step_side=0.06):
    """両足の今の位置 start = {"Left": xy, "Right": xy} から、最後に goal の位置に両足を置くまでの、足を置く場所の列。
    まっすぐ前（+x）を向いたまま歩く。返り値：[(動かす足, 置く場所), ...]"""
    steps, cur, swing = [], {k: np.array(v, float) for k, v in start.items()}, first_swing
    for _ in range(40):
        other = "Left" if swing == "Right" else "Right"
        d = goal[swing] - cur[swing]
        if np.linalg.norm(d) < 1e-3 and np.linalg.norm(goal[other] - cur[other]) < 1e-3:
            break
        # 一歩の大きさを制限する：前後は相手の足から ±step_len まで、横は今の所から ±step_side まで。
        # 両足の横の間は 16 cm 以上あける（足がぶつからないように）
        tgt = np.array([np.clip(goal[swing][0], cur[other][0] - step_len, cur[other][0] + step_len),
                        cur[swing][1] + np.clip(goal[swing][1] - cur[swing][1], -step_side, step_side)])
        sgn = 1.0 if swing == "Left" else -1.0
        tgt[1] = cur[other][1] + sgn * max(sgn * (tgt[1] - cur[other][1]), 0.16)
        steps.append((swing, tgt.copy()))
        cur[swing] = tgt
        swing = other
    return steps


def plan_walk(m, q0, steps, t_ss=0.6, t_ds=0.25, t_start=0.8, t_end=0.8, lift=0.04, dt=0.005, lean=0.0):
    """足を置く場所の列 steps に沿って歩く全身の動き。kick.plan_kick と同じ形の辞書を返す。
    lean：片足立ちの間、胴を立つ足の側へ傾ける角度（rad）。立つ脚の付け根の横の関節（上限 30 N·m）の負担を減らす
    steps の各要素は (動かす足, 置く場所) か (動かす足, 置く場所, 置いた足の向き（yaw、rad）)。向きを省くと、今の向きのまま"""
    pl = kick.Planner(m)
    pl._set(q0)
    feet0 = {s: pl.d.xpos[pl.feet[s]].copy() for s in ("Left", "Right")}
    fquat = {s: pl.d.xquat[pl.feet[s]].copy() for s in ("Left", "Right")}
    trunk_quat = pl.d.xquat[pl.root].copy()
    com0 = pl.d.subtree_com[pl.root].copy()
    ctr = lambda p: p[:2] + np.array([0.02, 0.0])          # 足の裏の真ん中（足の原点の少し前）

    # 時刻ごとの段：(始め, 終わり, 種類, 動かす足, 動く前, 置く場所)
    segs, t, pos = [], 0.0, {s: feet0[s].copy() for s in feet0}
    first = steps[0][0] if steps else "Right"
    segs.append((t, t + t_start, "ds", None, None, None, "Left" if first == "Right" else "Right"))
    t += t_start
    quat_to = []                                           # 各歩の、置いた足の向き
    for i, (sw, tgt, *yaw) in enumerate(steps):
        st = "Left" if sw == "Right" else "Right"
        p_from = pos[sw].copy()
        p_to = np.array([tgt[0], tgt[1], feet0[sw][2]])
        quat_to.append(np.array([np.cos(yaw[0] / 2), 0.0, 0.0, np.sin(yaw[0] / 2)]) if yaw else None)
        segs.append((t, t + t_ss, "ss", sw, p_from, p_to, st))
        t += t_ss
        pos[sw] = p_to
        nxt = steps[i + 1][0] if i + 1 < len(steps) else None
        if nxt is not None:
            segs.append((t, t + t_ds, "ds", None, None, None, "Left" if nxt == "Right" else "Right"))
            t += t_ds
    segs.append((t, t + t_end, "end", None, None, None, None))
    T = t + t_end

    # ZMP の目標（10 ms ごと）
    dtp = 0.01
    tp = np.arange(0.0, T + 1e-9, dtp)
    zref = np.zeros((len(tp), 2))
    pos = {s: feet0[s].copy() for s in feet0}
    zmp_prev = (ctr(pos["Left"]) + ctr(pos["Right"])) / 2
    quat = {s: fquat[s].copy() for s in fquat}
    seg_feet, seg_quat, k_ss = [], [], 0
    for (a, b, kind, sw, pf, pt, st) in segs:
        seg_feet.append({s: pos[s].copy() for s in pos})
        seg_quat.append({s: quat[s].copy() for s in quat})
        if kind == "ss":
            pos[sw] = pt
            if quat_to[k_ss] is not None:
                quat[sw] = quat_to[k_ss]
            k_ss += 1
    pos = {s: feet0[s].copy() for s in feet0}
    for si, (a, b, kind, sw, pf, pt, st) in enumerate(segs):
        fp = seg_feet[si]
        msk = (tp >= a - 1e-9) & (tp < b - 1e-9)
        s = (tp[msk] - a) / (b - a)
        if kind == "ds":
            z1 = ctr(fp[st])
            zref[msk] = zmp_prev + (z1 - zmp_prev) * kick.min_jerk(s)[:, None]
            zmp_prev = z1
        elif kind == "ss":
            zref[msk] = ctr(fp[st])
            zmp_prev = ctr(fp[st])
        else:
            z1 = (ctr(fp["Left"]) + ctr(fp["Right"])) / 2
            zref[msk] = zmp_prev + (z1 - zmp_prev) * kick.min_jerk(s)[:, None]
    zref[-1] = zref[-2]
    pv = Preview(com0[2] - min(feet0["Left"][2], feet0["Right"][2]) + kick.SOLE, dt=dtp)
    cx, zx = pv.run(zref[:, 0], [com0[0], 0, 0])
    cy, zy = pv.run(zref[:, 1], [com0[1], 0, 0])

    # 全身の逆運動学（5 ms ごと）
    ts = np.arange(0.0, T + 1e-9, dt)
    qs, coms, shares, air, stance_t = [], [], [], [], []
    q = q0.copy()
    for t in ts:
        si = max(i for i, sg in enumerate(segs) if sg[0] <= t + 1e-9)
        a, b, kind, sw, pf, pt, st = segs[si]
        fp, fq = seg_feet[si], seg_quat[si]
        c = np.array([np.interp(t, tp, cx[:, 0]), np.interp(t, tp, cy[:, 0])])
        # 胴の傾き：ZMP の目標が立つ足の側へ寄るのに合わせて、胴をその側へ傾ける
        zr_y = np.interp(t, tp, zref[:, 1])
        mid_y = (ctr(fp["Left"])[1] + ctr(fp["Right"])[1]) / 2
        half = max(abs(ctr(fp["Left"])[1] - ctr(fp["Right"])[1]) / 2, 1e-6)
        roll = -lean * np.clip((zr_y - mid_y) / half, -1, 1)            # 左の足で立つ（ZMP が左）なら、胴を左へ（x 軸まわりに −）
        qr = np.array([np.cos(roll / 2), np.sin(roll / 2), 0, 0])
        tq_ = np.zeros(4)
        mujoco.mju_mulQuat(tq_, qr, trunk_quat)
        if kind == "ss":
            s = (t - a) / (b - a)
            p = pf + (pt - pf) * kick.min_jerk(s)
            p[2] += lift * 0.5 * (1 - np.cos(2 * np.pi * min(max(s, 0), 1)))   # 上げ始め・下ろし終わりで速さ 0
            q_end = seg_quat[si + 1][sw]
            tg = dict(stance=st, stance_pos=fp[st], stance_quat=fq[st], com_xy=c, trunk_quat=tq_,
                      swing=sw, swing_pos=p, swing_quat=kick.slerp(fq[sw], q_end, float(kick.min_jerk(s))))
            share = {st: 1.0, sw: 0.0}
            air.append(True)
        else:
            stn = st or "Left"
            other = "Right" if stn == "Left" else "Left"
            tg = dict(stance=stn, stance_pos=fp[stn], stance_quat=fq[stn], com_xy=c, trunk_quat=tq_,
                      swing=other, swing_pos=fp[other], swing_quat=fq[other])
            zr = np.array([np.interp(t, tp, zref[:, 0]), np.interp(t, tp, zref[:, 1])])
            cl, cr = ctr(fp["Left"]), ctr(fp["Right"])
            lam = np.clip(np.dot(zr - cr, cl - cr) / max(np.dot(cl - cr, cl - cr), 1e-9), 0, 1)
            share = {"Left": float(lam), "Right": float(1 - lam)}
            air.append(False)
        q = pl.solve(q, tg)
        qs.append(q.copy())
        coms.append(c)
        shares.append(share)
        stance_t.append(st if kind == "ss" else None)

    Q = np.array(qs)
    V = np.zeros((len(ts), m.nv))
    for i in range(1, len(ts)):
        mujoco.mj_differentiatePos(m, V[i], dt, Q[i - 1], Q[i])
    Acc = np.gradient(V, dt, axis=0)
    tau = np.zeros((len(ts), m.nv))
    dd = mujoco.MjData(m)
    for i in range(len(ts)):
        if not air[i]:
            continue
        dd.qpos[:], dd.qvel[:] = Q[i], V[i]
        mujoco.mj_forward(m, dd)
        dd.qacc[:] = Acc[i]
        mujoco.mj_rne(m, dd, 1, tau[i])
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacBody(m, dd, jp, jr, pl.feet[stance_t[i]])
        Jc = np.vstack([jp, jr])
        w = np.linalg.solve(Jc[:, :6].T, tau[i][:6])
        tau[i] = tau[i] - Jc.T @ w
    keys = dict(end=T, steps=len(steps))
    return dict(t=ts, q=Q, qvel=V, tau=tau, air=np.array(air), com=np.array(coms), share=shares, stance_t=stance_t,
                zmp_ref=zref, zmp_plan=np.stack([zx, zy], 1), tp=tp, keys=keys, stance=None, kick=None,
                feet_final={s: seg_feet[-1][s].copy() for s in ("Left", "Right")}, segs=segs)
