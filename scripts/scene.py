"""Booster T1 に左右の目（ステレオカメラ）を付け、サッカーのボールと囲いを置いた場面を作る。

T1 の首（左右 AAHead_yaw・上下 Head_pitch）と腰（Waist：体のひねり）は、実機と同じ関節をそのまま使う。
目の付け方（左右 64 mm、顔の前面）は、このリポジトリで決めたもの。
"""
from pathlib import Path

import mujoco
import numpy as np

import sym_t1

ROOT = Path(__file__).resolve().parent.parent
T1_DIR = ROOT / "third_party" / "booster_t1"

# 関節・アクチュエータ・体の部品の名前
TORSO = "Trunk"                   # 胴（浮いている根元の部品）。首はここに付く
NECK_YAW, NECK_PITCH, WAIST = "AAHead_yaw", "Head_pitch", "Waist"
HEAD = "H2"                       # 首の上下の関節の先の部品（目が付く）
FEET = ("left_foot_link", "right_foot_link")

# 首の形（胴の座標）：左右の軸は胴の (0.0625, 0, 0.243) を通る縦の線。上下の軸はその 6.185 cm 上
NECK_YAW_POS = np.array([0.0625, 0.0, 0.243])
NECK_PITCH_UP = 0.06185
NECK_YAW_RANGE = (-1.57, 1.57)    # 左右 ±90°
NECK_PITCH_RANGE = (-0.35, 1.22)  # 上 20°・下 70°（正が下向き）
WAIST_RANGE = (-1.57, 1.57)

# ステレオカメラ：左右 64 mm 間隔。頭（H2）の座標で、前へ 7.8 cm・上へ 10 cm（顔の前面）
EYE_BASELINE = 0.064
EYE_POS = np.array([0.078, 0.0, 0.10])
EYE_FOVY = 60.0
EYE_W, EYE_H = 2208, 1242         # ZED の 2K モード（2026-11-05 ユーザー。1 秒に 50 枚：track_ball.FPS）

BALL_R = 0.11                     # 5 号球（直径 22 cm、0.43 kg）
BALL_MASS = 0.43
PEN = (-0.5, 5.0, -2.5, 2.5)      # 囲いの内側（x の下・上、y の下・上）。ロボットは原点で +x を向いて立つ
PEN_AROUND = (-3.0, 3.0, -3.0, 3.0)   # ボールがロボットのまわりを一周する場面の囲い
# 転がりの摩擦（MuJoCo の摩擦は「滑り・ひねり・転がり」の順）。0.012 m で、ボールは速さによらず約 0.76 m/s² で減速する
# （人工芝くらい。摩擦を楕円型にした時の値。秒速 0.3〜3 m で 0.75〜0.77）
ROLL_FRICTION = 0.012016          # 中が空の球（慣性 2/3 m r²）で 0.643 m/s²：摩擦 × 重力 ÷ 半径 ÷ (1 + 2/3)
ROLL_DECEL = 0.643                # 転がる時の減速（2026-11-05 ユーザー）
# ボールの弾み：接触の時定数 0.03 秒・減衰比 0.07。2 m から落とすと 1.28 m 跳ね返る（公式球の基準は 1.2〜1.65 m）。
# 床や足との接触でもボールの値を使うように、priority を上げる（同じ priority だと両方の値が混ざり、ほとんど弾まない）
BALL_SOLREF = (0.03, 0.07)
FIELD_X, FIELD_Y = 9.0, 6.0       # 対戦用の競技場の半分の長さ（x：ゴールの方向）。18 m × 12 m（README 1.1 の A7、2026-12-08）
GOAL_Y, GOAL_D, GOAL_H = 1.3, 0.6, 1.1    # ゴールの半分の幅・奥行き・高さ
PREFIX_B = "b_"                   # 対戦の 2 体目の名前の頭
PREFIXES = ("", PREFIX_B, "c_", "d_")   # 4 体の試合（M1）の名前の頭


def ball_floor_friction(m, d):
    """床の上のボールの減速：ボールは滑らず転がるものとして、進む向きと逆に一定の減速 ROLL_DECEL だけを加える（2026-11-05 ユーザー）。
    滑りの摩擦は使わない。MuJoCo の接触の摩擦も、ボールと床の間では使わない（ボールが跳ね上がるので）。"""
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
    if b < 0:
        return
    jnt = m.body_jntadr[b]
    q, v = m.jnt_qposadr[jnt], m.jnt_dofadr[jnt]
    d.xfrc_applied[b] = 0.0
    if d.qpos[q + 2] >= BALL_R + 0.002:  # 床から離れている
        return
    vx, vy = d.qvel[v], d.qvel[v + 1]
    sp = np.hypot(vx, vy)
    if sp > 1e-9:
        F = m.body_mass[b] * min(ROLL_DECEL, sp / m.opt.timestep)
        d.xfrc_applied[b, :2] = -F * vx / sp, -F * vy / sp


def step(m, d):
    """1 ステップ進める。ボールを床で動かす所はすべて mj_step の代わりにこれを使う。
    ゲームを単純にするため、ボールは跳ねず床の上を転がるだけにする（2026-11-05 ユーザー）。"""
    ball_floor_friction(m, d)
    mujoco.mj_step(m, d)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
    if b >= 0:
        jnt = m.body_jntadr[b]
        d.qpos[m.jnt_qposadr[jnt] + 2] = BALL_R
        d.qvel[m.jnt_dofadr[jnt] + 2] = 0.0


def lookat(pos, target):
    """カメラの xyaxes（右・上）を、pos から target を見る向きで返す（MuJoCo のカメラは −z を見る）。"""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return np.concatenate([x, y]).tolist()


def add_field(spec, wall, t, h, goal_h=GOAL_H):
    """対戦用の競技場：縦 14 m・横 9 m を板（高さ 2h。既定は 30 cm）で囲み、両端の真ん中にゴール（高さ goal_h）を開ける。ボールは外へ出ず、板で跳ね返る。"""
    w = spec.worldbody
    side = (FIELD_Y - GOAL_Y) / 2
    for sx, nm in ((1, "plus"), (-1, "minus")):
        for sy in (1, -1):                                           # ゴールの左右の端の板
            w.add_geom(name=f"wall_{nm}_{sy}", size=[t, side, h], pos=[sx * (FIELD_X + t), sy * (GOAL_Y + side), h], **wall)
        rgba = [0.95, 0.95, 0.95, 1]
        back = sx * (FIELD_X + GOAL_D)
        w.add_geom(name=f"goal_back_{nm}", size=[t, GOAL_Y + 2 * t, goal_h / 2], pos=[back + sx * t, 0, goal_h / 2], **{**wall, "rgba": rgba})
        for sy in (1, -1):
            w.add_geom(name=f"goal_side_{nm}_{sy}", size=[GOAL_D / 2, t, goal_h / 2], pos=[sx * (FIELD_X + GOAL_D / 2), sy * (GOAL_Y + t), goal_h / 2],
                       **{**wall, "rgba": rgba})
        w.add_geom(name=f"goal_top_{nm}", size=[t, GOAL_Y + 2 * t, t], pos=[sx * FIELD_X, 0, goal_h], **{**wall, "rgba": rgba})
    for sy in (1, -1):
        w.add_geom(name=f"wall_side_{sy}", size=[FIELD_X + t, t, h], pos=[0, sy * (FIELD_Y + t), h], **wall)
    line = dict(type=mujoco.mjtGeom.mjGEOM_BOX, rgba=[1, 1, 1, 1], contype=0, conaffinity=0, group=1)
    lw = 0.03
    w.add_geom(name="line_center", size=[lw, FIELD_Y, 0.001], pos=[0, 0, 0.001], **line)
    for sx in (1, -1):
        w.add_geom(name=f"line_goal_{sx}", size=[lw, FIELD_Y, 0.001], pos=[sx * (FIELD_X - lw), 0, 0.001], **line)
    w.add_geom(name="spot", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.1, 0.001, 0], pos=[0, 0, 0.001], rgba=[1, 1, 1, 1], contype=0, conaffinity=0, group=1)


def add_eyes(spec):
    """頭に左右の目（カメラ）を付ける。"""
    head = spec.body(HEAD)
    for name, sy in (("left_eye", 1), ("right_eye", -1)):
        p = EYE_POS + np.array([0, sy * EYE_BASELINE / 2, 0])
        head.add_camera(name=name, pos=p.tolist(), xyaxes=[0, -1, 0, 0, 0, 1], fovy=EYE_FOVY)   # 頭の +x を見る
        head.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.012, 0.004, 0], pos=(p + [0.002, 0, 0]).tolist(),
                      quat=[0.7071, 0, 0.7071, 0], rgba=[0.05, 0.05, 0.08, 1], contype=0, conaffinity=0, group=2,
                      density=0)


def build(ball_pos=(2.0, 0.0), pen=PEN, field=False, n_robots=2, wall_h=0.30, goal_h=GOAL_H):
    """field=True：対戦用の競技場（ゴールつき）に n_robots 体（2 か 4）のロボット。2 体目からの名前には PREFIXES の頭が付く。
    wall_h：囲いの板の高さ。4 体の試合は 1.2 m（30 cm ではロボットが板を越えて外へ倒れ、戻れなかった。2026-11-24 に聞いて決めた）。
    高い板は、上から見る動画で中が見えるように、透明に近い色にする（2026-11-24 に聞いて決めた）。
    goal_h：ゴールの横木の高さ。4 体の試合は 1.5 m（1.1 m ではロボットの頭（上 1.16 m）が当たってゴールの中へ入れず、ゴールの線の上のボールを
    キーパーが後ろから蹴れなかった。2026-11-25 に聞いて決めた）。"""
    spec = mujoco.MjSpec.from_file(str(T1_DIR / "scene.xml"))
    spec.meshdir = str(T1_DIR / "assets")
    orig = mujoco.MjModel.from_xml_path(str(T1_DIR / "scene.xml"))
    if field:                          # シュートの方策を学習した体と同じ、左右対称の体にする
        sym_t1.symmetrize(spec, orig)
    add_eyes(spec)

    # 床（芝の緑）と囲い（ボールが外へ出ないように、高さ 30 cm の板）
    spec.delete(spec.material("groundplane"))
    spec.delete(spec.texture("groundplane"))
    spec.add_texture(name="grass", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.20, 0.45, 0.20], rgb2=[0.18, 0.40, 0.18], width=300, height=300)
    spec.add_material(name="groundplane", textures=["", "grass"], texuniform=True, texrepeat=[4, 4], reflectance=0.0)
    floor = [g for g in spec.worldbody.geoms if g.name == "floor"][0]
    if not field:
        floor.friction = [1.0, 0.005, ROLL_FRICTION]
        floor.condim = 6
    # 対戦の床は、ロボットの学習の場と同じ設定（ボールと床の転がりは ball_floor_friction が計算するので、転がり摩擦の接触は要らない。
    # 転がり摩擦の接触のままだと体にも効いて、起き上がれなかった：学習の体 11/12、対戦の体 3/12）
    x0, x1, y0, y1 = pen
    wall = dict(type=mujoco.mjtGeom.mjGEOM_BOX, rgba=[0.92, 0.92, 0.92, 1], condim=3, friction=[0.4, 0.005, 0.0001])
    t, h = 0.03, wall_h / 2
    if wall_h > 0.5:
        wall["rgba"] = [0.92, 0.92, 0.92, 0.15]
    if field:
        add_field(spec, wall, t, h, goal_h)
    else:
        spec.worldbody.add_geom(name="wall_far", size=[t, (y1 - y0) / 2 + t, h], pos=[x1 + t, (y0 + y1) / 2, h], **wall)
        spec.worldbody.add_geom(name="wall_back", size=[t, (y1 - y0) / 2 + t, h], pos=[x0 - t, (y0 + y1) / 2, h], **wall)
        spec.worldbody.add_geom(name="wall_left", size=[(x1 - x0) / 2 + t, t, h], pos=[(x0 + x1) / 2, y1 + t, h], **wall)
        spec.worldbody.add_geom(name="wall_right", size=[(x1 - x0) / 2 + t, t, h], pos=[(x0 + x1) / 2, y0 - t, h], **wall)

    # ボール：転がり摩擦あり（condim 6）。囲いの板とは少し弾む接触にする
    b = spec.worldbody.add_body(name="ball", pos=[ball_pos[0], ball_pos[1], BALL_R])
    b.add_freejoint(name="ball_free")
    spec.add_material(name="ball_orange", rgba=[1.0, 0.45, 0.05, 1], specular=0.3)
    b.add_geom(name="ball_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_R, 0, 0], mass=BALL_MASS,
               material="ball_orange", condim=6, friction=[0.8, 0.005, ROLL_FRICTION], solref=list(BALL_SOLREF),
               priority=1, typeinertia=mujoco.mjtGeomInertia.mjINERTIA_SHELL)   # 中が空の球（サッカーボール）
    # ボールと床の接触は上下の力だけ（condim 1）。床の減速は ball_floor_friction が毎ステップ加える
    spec.add_pair(geomname1="ball_geom", geomname2="floor", condim=1, solref=list(BALL_SOLREF))

    # 動画用：斜め後ろから見るカメラと、顔を前から大きく見るカメラ
    spec.worldbody.add_camera(name="overview", pos=[-1.9, -2.3, 2.1], xyaxes=lookat([-1.9, -2.3, 2.1], [1.9, 0.0, 0.3]), fovy=58)
    spec.worldbody.add_camera(name="overview_around", pos=[-0.4, -3.3, 2.9], xyaxes=lookat([-0.4, -3.3, 2.9], [0.0, 0.1, 0.45]), fovy=60)
    spec.worldbody.add_camera(name="kick_view", pos=[1.9, -4.6, 1.5], xyaxes=lookat([1.9, -4.6, 1.5], [1.9, 0.0, 0.3]), fovy=40)
    spec.worldbody.add_camera(name="walk_view", pos=[2.8, -6.4, 2.0], xyaxes=lookat([2.8, -6.4, 2.0], [2.8, 0.0, 0.3]), fovy=45)
    spec.worldbody.add_camera(name="cycle_view", pos=[1.3, -2.4, 1.15], xyaxes=lookat([1.3, -2.4, 1.15], [0.0, 0.0, 0.45]), fovy=40)
    spec.worldbody.add_camera(name="face", pos=[0.9, -0.7, 1.15], xyaxes=lookat([0.9, -0.7, 1.15], [0.05, 0.0, 1.0]), fovy=30)
    spec.worldbody.add_light(pos=[1.5, 0, 6], dir=[0, 0, -1], diffuse=[0.6, 0.6, 0.6], castshadow=True)

    # 摩擦は向きによらず同じに効く楕円型にする（既定のピラミッド型では、斜めに転がしたボールが 7〜29° 曲がった）
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.visual.global_.offwidth = max(1280, EYE_W)
    spec.visual.global_.offheight = max(720, EYE_H)
    for k in list(spec.keys):          # ボールの関節を足して qpos の長さが変わったので、元のキーフレームは消す
        spec.delete(k)
    pres = PREFIXES[:n_robots] if field else ("",)
    for pre in pres[1:]:
        child = mujoco.MjSpec.from_file(str(T1_DIR / "t1.xml"))
        child.meshdir = str(T1_DIR / "assets")
        sym_t1.symmetrize(child, orig)
        add_eyes(child)
        for k in list(child.keys) + list(child.lights):          # 2 体目からの体についた明かりは使わない（明るさを 1 体の時と同じにする）
            child.delete(k)
        spec.attach(child, frame=spec.worldbody.add_frame(), prefix=pre)
    m = spec.compile()
    if field:                          # ロボットは床・板・ボール・ほかのロボットと当たり、自分の体どうしは当たらない（起き上がりの学習と同じ）。
        ball_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")   # i 体目の当たりの組は 2 << i（2 体なら前と同じ表：2・4、床・板・ボールは 7）
        bits = [2 << i for i in range(len(pres))]
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if b == 0 or b == ball_id:
                m.geom_conaffinity[g] = 1 | sum(bits)
                if m.geom_contype[g]:
                    m.geom_contype[g] = 1
            elif m.geom_contype[g]:
                i = robot_index(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b))
                m.geom_contype[g], m.geom_conaffinity[g] = bits[i], 1 | (sum(bits) - bits[i])
    return spec, m


def robot_index(body_name):
    """体の部品の名前 → 何体目のロボットか（PREFIXES の順）。"""
    for i, pre in enumerate(PREFIXES[1:], 1):
        if body_name.startswith(pre):
            return i
    return 0


def stand_state(m, prefixes=("",)):
    """menagerie の立つ姿勢（home）を、関節・アクチュエータの名前で写す。prefixes：ロボットの名前の頭（対戦では 2 体）。"""
    orig = mujoco.MjModel.from_xml_path(str(T1_DIR / "scene.xml"))
    key = mujoco.mj_name2id(orig, mujoco.mjtObj.mjOBJ_KEY, "home")
    qpos, ctrl = m.qpos0.copy(), np.zeros(m.nu)
    for pre in prefixes:
        for j in range(orig.njnt):
            name = mujoco.mj_id2name(orig, mujoco.mjtObj.mjOBJ_JOINT, j)
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, pre + name) if name else m.body_jntadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pre + TORSO)]
            n = {0: 7, 1: 4}.get(int(orig.jnt_type[j]), 1)
            qpos[m.jnt_qposadr[jid]:m.jnt_qposadr[jid] + n] = orig.key_qpos[key][orig.jnt_qposadr[j]:orig.jnt_qposadr[j] + n]
        for a in range(orig.nu):
            name = mujoco.mj_id2name(orig, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
            ctrl[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, pre + name)] = orig.key_ctrl[key][a]
    return qpos, ctrl


if __name__ == "__main__":
    spec, m = build()
    print("nq", m.nq, "nv", m.nv, "nu", m.nu, "質量", m.body_subtreemass[1].round(2), "kg")
