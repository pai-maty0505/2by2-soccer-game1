"""T1 の体を左右対称にする（biped-pass-shoot の t1.py から写した）。シュートの方策は左右対称の体で学習したので、対戦の体も同じにする。"""
import mujoco
import numpy as np

S = np.diag([1.0, -1.0, 1.0])                 # 左右（y）の反転


def partner(name):
    """左右の相手の名前（真ん中の部品はそのまま）。"""
    for a, b in (("Left", "Right"), ("left", "right"), ("AL", "AR")):
        if a in name:
            return name.replace(a, b)
        if b in name:
            return name.replace(b, a)
    return name


def flips(name):
    """左右反転で符号が変わる関節（横に倒す・ひねる）。"""
    return any(k in name.lower() for k in ("roll", "yaw", "waist"))      # 首は AAHead_yaw（小文字）


# ---------------------------------------------------------------- 左右対称にする
def _quat_mirror(q):
    """部品の向き（四元数 w x y z）を左右反転：回転行列 R → S R S。"""
    return np.array([q[0], -q[1], q[2], -q[3]])


def _quat_avg(a, b):
    if np.dot(a, b) < 0:
        b = -b
    q = a + b
    return q / np.linalg.norm(q)


def _full_inertia(mass_inertia, iquat):
    """主慣性と向き → 部品の座標の慣性行列。"""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, iquat)
    R = R.reshape(3, 3)
    return R @ np.diag(mass_inertia) @ R.T


def _principal(I):
    """慣性行列 → 主慣性と向き（四元数）。"""
    w, V = np.linalg.eigh((I + I.T) / 2)
    if np.linalg.det(V) < 0:
        V[:, 0] = -V[:, 0]
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, V.flatten())
    return w, q


def symmetrize(spec, m):
    """コンパイル済みの元のモデル m の値から、spec の部品・当たり判定・関節を左右対称にする。"""
    done = set()
    for b in range(1, m.nbody):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
        if name in done:
            continue
        pn = partner(name)
        p = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pn)
        pos, quat = m.body_pos[b].copy(), m.body_quat[b].copy()
        ipos, I = m.body_ipos[b].copy(), _full_inertia(m.body_inertia[b], m.body_iquat[b])
        mass = m.body_mass[b]
        # 相手（真ん中なら自分）を鏡に映した値と平均する
        pos = (pos + S @ m.body_pos[p]) / 2
        quat = _quat_avg(quat, _quat_mirror(m.body_quat[p]))
        ipos = (ipos + S @ m.body_ipos[p]) / 2
        I = (I + S @ _full_inertia(m.body_inertia[p], m.body_iquat[p]) @ S) / 2
        mass = (mass + m.body_mass[p]) / 2
        for nm, sign in ((name, False), (pn, True)) if pn != name else ((name, False),):
            sb = spec.body(nm)
            M = S if sign else np.eye(3)
            sb.pos = M @ pos
            sb.quat = _quat_mirror(quat) if sign else quat
            sb.ipos = M @ ipos
            sb.inertia, sb.iquat = _principal(M @ I @ M)
            sb.mass = mass
            sb.explicitinertial = True
            done.add(nm)
        # 当たり判定に使う形（足の裏の箱・すねの円柱）：同じ並びのものを対にする
        gb = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
        gp = [g for g in range(m.ngeom) if m.geom_bodyid[g] == p]
        sgb = [g for g in spec.body(name).geoms]
        sgp = [g for g in spec.body(pn).geoms]
        for i, (g, h) in enumerate(zip(gb, gp)):
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                continue
            gpos = (m.geom_pos[g] + S @ m.geom_pos[h]) / 2
            gs = (m.geom_size[g] + m.geom_size[h]) / 2
            # 向きは元のまま（腕の円柱は軸の向きが左右で同じ形なので、四元数を平均すると 90° 回ってしまった）
            sgb[i].pos, sgb[i].size = gpos, gs
            if pn != name:
                sgp[i].pos, sgp[i].size = S @ gpos, gs
    # 関節の範囲：相手の範囲を（符号が変わる関節なら反転して）平均する
    for j in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        pj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, partner(name))
        lo, hi = m.jnt_range[pj]
        mr = (-hi, -lo) if flips(name) else (lo, hi)
        spec.joint(name).range = ((m.jnt_range[j][0] + mr[0]) / 2, (m.jnt_range[j][1] + mr[1]) / 2)


def build_model(ball=False, leg_ball=False, symmetric=True):
    """学習の環境の体（＋ ボール）。ball：5 号球を置く（使わない時は遠くに置く）。
    leg_ball：太もも・すねの円柱とボールも当たる。symmetric：左右対称にする。"""
    return compile_spec(build_spec(ball, leg_ball, symmetric))


def build_spec(ball=False, leg_ball=False, symmetric=True):
    """build_model の、コンパイルする前のもの（本番の場面で目などを足すため）。"""
    spec = mujoco.MjSpec.from_file(str(T1_XML))
    spec.meshdir = str(T1_XML.parent / "assets")
    if symmetric:
        orig = mujoco.MjModel.from_xml_path(str(T1_XML))
        symmetrize(spec, orig)
    for g in spec.geoms:                                         # 当たり判定は足の裏の箱と床だけ
        if g.name == "floor":
            continue
        body = g.parent.name if g.parent is not None else ""
        if body in FEET and g.type == mujoco.mjtGeom.mjGEOM_BOX:
            g.contype, g.conaffinity = 1, 1
            g.condim = 3
            g.friction = [0.4, 0.005, 0.0001]
        elif leg_ball and body in LEG_BODIES and g.type == mujoco.mjtGeom.mjGEOM_CYLINDER:
            g.contype, g.conaffinity = 2, 0                      # ボール（受ける側 2）とだけ当たる
            g.condim = 3
        else:
            g.contype, g.conaffinity = 0, 0
    if ball:
        b = spec.worldbody.add_body(name="ball", pos=[0.0, 100.0, BALL_R])
        b.add_freejoint(name="ball_free")
        b.add_geom(name="ball_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_R, 0, 0], mass=BALL_MASS,
                   rgba=[1.0, 0.45, 0.05, 1], condim=6, friction=[0.8, 0.005, ROLL_FRICTION],
                   solref=[0.03, 0.07], priority=1, conaffinity=3 if leg_ball else 1,
                   typeinertia=mujoco.mjtGeomInertia.mjINERTIA_SHELL if BALL_SHELL else mujoco.mjtGeomInertia.mjINERTIA_VOLUME)
        # ボールと床の接触は上下の力だけ。床の摩擦は ball_xfrc が毎ステップ計算して加える（soccer の scene.py と同じ）
        spec.add_pair(geomname1="ball_geom", geomname2="floor", condim=1, solref=[0.03, 0.07])
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    for k in list(spec.keys):
        spec.delete(k)
    return spec


def ball_xfrc(xp, qpos, qvel, qacc, xmat, q, v, mass, inertia, dt):
    """床の上のボールの減速（6 個の力とモーメント）。ボールは滑らず転がるものとして、進む向きと逆に ROLL_DECEL だけを加える。
    xp は numpy か jax.numpy。滑りの摩擦は使わない（2026-11-05 ユーザー）。"""
    on = qpos[q + 2] < BALL_R + 0.002
    vx, vy = qvel[v], qvel[v + 1]
    sp = xp.sqrt(vx * vx + vy * vy + 1e-12)
    F = mass * xp.minimum(ROLL_DECEL, sp / dt) * on
    return xp.array([-F * vx / sp, -F * vy / sp, 0.0, 0.0, 0.0, 0.0])


def step_cpu(m, d):
    """1 ステップ（CPU の MuJoCo）。ボールと床の接触が上下だけの場面では、摩擦を足してから進める。"""
    if m.npair:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
        jnt = m.body_jntadr[b]
        d.xfrc_applied[b] = ball_xfrc(np, d.qpos, d.qvel, d.qacc, d.xmat[b].reshape(3, 3), m.jnt_qposadr[jnt], m.jnt_dofadr[jnt],
                                      m.body_mass[b], m.body_inertia[b, 0], m.opt.timestep)
    mujoco.mj_step(m, d)
    if m.npair:                                                    # ボールは跳ねず、床の上を転がるだけ
        d.qpos[m.jnt_qposadr[jnt] + 2] = BALL_R
        d.qvel[m.jnt_dofadr[jnt] + 2] = 0.0


def compile_spec(spec):
    """コンパイルして、関節の強さを Booster の実機の設定にする。"""
    m = spec.compile()
    gk = gains()
    for a in range(m.nu):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
        kp, kv = gk[name if name in gk else name.split("_", 1)[1]]   # 2 台目は名前に前置き（b_）がつく（パスの場面）
        m.actuator_gainprm[a, 0] = kp
        m.actuator_biasprm[a, 1] = -kp
        m.actuator_biasprm[a, 2] = -kv
    return m
