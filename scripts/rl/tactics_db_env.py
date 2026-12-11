"""作戦の方策（ドリブルあり）を学習する、競技場の上の 2 次元の場（JAX）。tactics_env.py に、ドリブルで運んでそのまま蹴る動き（dribble2）を入れた。

tactics_env.py とのちがい（9 試合で見つかった、ボールから離れる・無意味にぶつかる動きを直すため。issue #5）：
- 助走をとって shoot1 で蹴る代わりに、ドリブルを始める。ボールのすぐ後ろ（胴の前 0.15〜0.95 m・横 ±0.35 m）で運ぶ向きを向いていて、
  ボールが遅ければ始められる（match.py の db_approach と同じ条件）。蹴るのに、ボールから下がる助走は要らない
- ドリブルの間は方策の指令を使わず、ボールを胴の前に置いて 1.0 m/s で運び、ゴールから 4 m 以内でゴールを向いたら、少し後に蹴る（match.py の dribble_step と同じ）
- ドリブルの間に相手がボールの近くにいると、ボールを失う（9 試合では、相手がいるとドリブルの多くを失った）
- 運ぶ向きは、ボールの後ろに付く場所が板の内側にある向き（角のボールの後ろへ回れず、離れていった種 1 の赤を直す。match.py の db_dir も同じ式）
- 罰を足す：止まったボールから離れる（重くした）、ボールから遠い所で相手に近づく（無意味にぶつかる）
- ドリブルの間も方策に聞き、方策が蹴ると決めて胴がゴールを向いていれば、ゴールから遠くても蹴る（4 m 以内では今までどおり決まりで蹴る）
- ぶつかったり板に当たったりしても試合は終わらず、倒れて FALL_T 秒動けない（起き上がりの時間。ドリブルのボールは離れる）。
  試合が終わると失点を避けられるので、負けそうな時に相手へぶつかるのを覚えた（tactics_db6・8）。Robot.commit を倒れている残りの秒に使う
- ゴールの報酬は、ゴールまでにボールに触れた回数が少ないほど高い（ユーザーの指示）。回数は、運んだ 1.6 m ごとに 1
  （反対側からの試験で測った、1 回触れて進む距離）・蹴る 1。始めてすぐ蹴れば、その場から 1 回でゴールを狙える
- 相手が追いついてドリブルやシュートを邪魔してよい（ユーザーの指示）：ドリブルのボールに追いついた相手は、自分の向いている方へボールを蹴り出す。
  体をぶつけずに（0.9 m まで近づけば）蹴り出せる
- 早くボールを取るほど高い報酬（ユーザーの指示。自分どうしで、2 体ともボールの 1.1〜1.7 m 手前で止まり、時間切れまでにらみ合った：tactics_r9・r10）：
  相手か誰も持っていないボールを取る（ドリブルを始める・相手のドリブルのボールを奪う）と、ボールが誰のものでもなくなってからの時間が短いほど高い。
  相手が先に取れば、その半分を引く。ボールに近づく報酬も、早いほど高い。ゴールへの蹴りも、試合の早いうちほど高い
- 自分からぶつかる・起き上がりに時間がかかることに罰（ユーザーの指示。tactics_e5 から後は、自分どうしで取り合いの衝突が増え、e10 は 9 試合で転倒 35。
  起き上がれずに 80 秒ほど止まった試合は、ほとんどが板のそばで倒れたもの）：
  ぶつかった罰は、自分から近づいた割合で決める（相手が突っ込んできた分は軽く）。相手の 1 m 以内で相手へ向かって動くと、速さに応じて少しずつ罰。
  倒れて動けない間は 1 秒ごとに罰。起き上がるまでの時間は、ぶつかって倒れたら 3〜5 秒、板に当たって倒れたら 10〜30 秒（試合で起き上がれなかったのに近づける）
"""

from typing import NamedTuple

import jax
import jax.numpy as jp

import tactics_env as te
from tactics_env import (CMD_HI, CMD_LO, DT, FX, FY, HIT_D, HORIZON, NEAR_D, SUB, TAU, WALL_D, WZ_CMD, WZ_RATE, WZ_REAL, Robot, ball_line,
                         ball_step, body_block, rot, sees, wrap)

AIM_TRY = te.AIM_TRY
DB_V = 1.0                 # 運ぶ速さ（m/s。match.py の DRIBBLE["v"]）
SPOT = 0.45                # ボールを置く所（胴の前、m。dribble_cmd.py と同じ）
DB_ENTER = (0.15, 0.95, 0.35, 0.6)   # 始められる：胴から見たボールの前の範囲・横（±）・運ぶ向きとのずれ（rad）
DB_SLOW = 0.8              # これより遅いボールなら始められる（m/s）
DB_BEHIND = 0.55           # ボールの後ろに付く所（m）
DB_ROOM = 0.95             # 運ぶ向きの後ろに要る場所（後ろに付く所＋体）。板からの余裕は DB_WALL
DB_WALL = 0.6
DB_SHOOT_R = 4.0           # ゴールの真ん中からこれより近く、ゴールを向いたら蹴る
DB_KICK_YAW = 0.14         # 蹴る予定を出す向きのずれ（rad、8°）
DB_LEAD = 0.8              # 予定から蹴るまで（秒）
DB_KICK_V = (4.5, 6.0)     # 運んだまま蹴ったボールの速さ（反対側からの試験で 5 m/s 前後）
DB_KICK_NOISE = 0.06       # 蹴る向きのばらつき（rad。反対側からの試験でずれ 0〜4°）
DB_LOSE_D = 0.9            # 相手の胴がボールからこれより近いと、失うことがある
TOUCH_D = 1.6              # ドリブルで 1 回触れて進む距離（m。反対側からの試験の中央値）
TOUCH_BONUS = (8.0, 6.0)   # ゴールの報酬に足す分：(8 − 触れた回数) × 6（8 回以上は 0。tactics_db9 までは × 3）
CLEAR_V = (2.0, 4.0)       # 追いついた相手がボールを蹴り出す速さ（m/s）。向きは相手の胴の向き ±0.5 rad
DB_LOSE_P = 0.4            # その時に 0.1 秒で失う割合
SCRIPTED = 0.3            # 相手が決まった動きの試合の割合（残りは自分どうし。対戦は自分どうしなので多くする）
TIMEOUT_R = -15.0         # 時間切れの罰（自分どうしで 82 % が時間切れのにらみ合いになった：tactics_db1）
FALL_T = (3.0, 5.0)      # ぶつかって倒れてから動けるまで（秒。対戦の起き上がり＋立て直しは 3〜5 秒）
FALL_T_WALL = (10.0, 30.0)  # 板に当たって倒れてから動けるまで（試合では、板のそばで倒れると何十秒も起き上がれないことが多い）
DOWN_R = 1.5              # 倒れて動けない間の罰（1 秒あたり）
BUMP_D = 1.0              # 相手のこれより近くで相手へ向かって動くと罰：BUMP_R × 相手へ向かう速さ（1 秒あたり）
BUMP_R = 3.0
EARLY_R = 10.0            # 早くボールを取った報酬：EARLY_R ×（1 − 誰のものでもなくなってからの秒 / EARLY_T）
EARLY_T = 6.0
EARLY_KICK = 10.0         # ゴールへ向けた蹴りに足す分：EARLY_KICK ×（1 − 試合の時間 / HORIZON）。外れた蹴りには足さない
FAR_BALL = 1.5             # ボールからこれより遠い時に相手に近づくと、無意味に近づいたとして罰
N_OBS = 30
N_ACT = 4


class S(NamedTuple):
    a: Robot
    b: Robot
    ball: jax.Array
    ball_v: jax.Array
    t_kick: jax.Array
    last: jax.Array
    opp_p: jax.Array
    opp_age: jax.Array
    opp_b_p: jax.Array
    opp_b_age: jax.Array
    t: jax.Array
    scripted: jax.Array
    skill: jax.Array
    rng: jax.Array
    a_db: jax.Array        # A がドリブルしているか（1/0）
    a_kt: jax.Array        # A の蹴る予定まであと何秒（0：予定なし）
    b_db: jax.Array
    b_kt: jax.Array
    a_n: jax.Array         # A がこの試合でボールに触れた回数（ドリブルの始め・運んだ距離 / TOUCH_D・蹴り）
    b_n: jax.Array
    t_free: jax.Array      # ボールが誰のものでもなくなってからの秒（どちらかがドリブルしている間は 0。始まりも 0）


def db_aim(ball):
    """運ぶ向き（+x を攻める時）：ボールからゴールの真ん中へ。板のそばで、ボールの後ろに付く場所がなければ、場所のある一番近い向き。"""
    v = jp.array([FX + 0.2, 0.0]) - ball
    a0 = jp.arctan2(v[1], v[0])
    th = a0 + jp.radians(jp.array(AIM_TRY, dtype=jp.float32))
    back = ball[None, :] - DB_ROOM * jp.stack([jp.cos(th), jp.sin(th)], axis=1)
    ok = jp.all(jp.abs(back) <= jp.array([FX, FY]) - DB_WALL, axis=1)
    return jp.where(ok.any(), th[jp.argmax(ok)], a0)


def can_db(r, ball, ball_v):
    rel = rot(-r.yaw, ball - r.p)
    return ((rel[0] >= DB_ENTER[0]) & (rel[0] <= DB_ENTER[1]) & (jp.abs(rel[1]) <= DB_ENTER[2])
            & (jp.abs(wrap(db_aim(ball) - r.yaw)) <= DB_ENTER[3]) & (jp.linalg.norm(ball_v) < DB_SLOW))


def reset(rng):
    s = te.reset(rng)
    k = jax.random.fold_in(rng, 7)
    s = s._replace(scripted=jax.random.uniform(k) < SCRIPTED)
    z = jp.zeros(())
    return S(*s, z, z, z, z, z, z, z)


def flip(s):
    """B から見た場：競技場を 180° 回して、自分が +x を攻める形にする。"""
    def fr(r):
        return Robot(-r.p, wrap(r.yaw + jp.pi), r.v, r.commit)
    return s._replace(a=fr(s.b), b=fr(s.a), ball=-s.ball, ball_v=-s.ball_v, last=-s.last, opp_p=-s.opp_b_p, opp_age=s.opp_b_age,
                      opp_b_p=-s.opp_p, opp_b_age=s.opp_age, a_db=s.b_db, a_kt=s.b_kt, b_db=s.a_db, b_kt=s.a_kt, a_n=s.b_n, b_n=s.a_n)


def obs(s):
    """A から見た観測（胴の向きの座標）。B は flip してから使う。match.py の tactic_step と同じ並び。"""
    r = s.a
    to = lambda p: rot(-r.yaw, p - r.p)
    opp_goal, own_goal = jp.array([FX, 0.0]), jp.array([-FX, 0.0])
    a = db_aim(s.ball)
    u = jp.array([jp.cos(a), jp.sin(a)])
    e = wrap(a - r.yaw)
    return jp.hstack([
        to(s.ball) / 5.0, rot(-r.yaw, s.ball_v) / 4.0,
        to(s.opp_p) / 5.0, jp.minimum(s.opp_age, 3.0) / 3.0,
        to(opp_goal) / 7.0, to(own_goal) / 7.0,
        r.p / jp.array([FX, FY]), jp.cos(r.yaw), jp.sin(r.yaw), r.v, s.a_db,
        s.last, jp.minimum(s.t_kick, 3.0) / 3.0,
        ball_line(s), can_db(r, s.ball, s.ball_v),
        to(s.ball - DB_BEHIND * u) / 5.0, jp.cos(e), jp.sin(e),
        jp.linalg.norm(s.ball - s.opp_p) < 0.8,                     # 相手がボールのすぐそばにいる（相手がドリブルしている）
    ]).astype(jp.float32)


def limit_cmd(cmd, xp=jp):
    """走る方策が学習した範囲の指令に収める：回る速さは ±0.5 rad/s まで学習した。前へ走っている時だけ、もっと速く回ってよい
    （走ったまま 1.2 rad/s で回っても倒れなかった：match.py の WZ_MAX）。後ろ・横へ歩きながら速く回ると倒れた（tactics_db1 の対戦で 23 回）。"""
    # 後ろへ歩く・横へ 0.15 m/s より速く歩く指令も、速く動いている時に受けると倒れた（tactics_db6 の対戦で、触れずに倒れた 20 回のほとんど）
    wz_max = xp.clip(0.5 + 1.4 * (cmd[0] - 0.3), 0.5, 1.2)
    return xp.array([xp.clip(cmd[0], 0.0, 1.5), xp.clip(cmd[1], -0.15, 0.15), xp.clip(cmd[2], -wz_max, wz_max)])


def move(r, cmd, db, ball, dt):
    """1 回分進める。ドリブルの間は、運ぶ向きへボールを押す指令（dribble_cmd.py と同じ式）。"""
    a = db_aim(ball)
    rel = rot(-r.yaw, ball - r.p)
    cmd_db = jp.array([jp.clip(DB_V + (rel[0] - SPOT), 0.3, 1.6), jp.clip(rel[1], -0.3, 0.3), jp.clip(1.5 * wrap(a - r.yaw), -0.5, 0.5)])
    down = r.commit > 0                                                  # 倒れている：動けない
    cmd = jp.where(db > 0, cmd_db, limit_cmd(jp.clip(cmd, CMD_LO, CMD_HI)))
    v = jp.where(down, jp.zeros(3), r.v + (cmd - r.v) * dt / TAU)
    v = v.at[2].set(r.v[2] + jp.clip(v[2] - r.v[2], -WZ_RATE * dt, WZ_RATE * dt))
    wz = jp.sign(v[2]) * jp.interp(jp.abs(v[2]), WZ_CMD, WZ_REAL)
    yaw = wrap(r.yaw + wz * dt)
    p = r.p + rot(yaw, v[:2]) * dt
    lim = jp.array([FX, FY]) - WALL_D + 0.05
    p = jp.where(down, r.p, p)
    yaw = jp.where(down, r.yaw, yaw)
    return Robot(jp.clip(p, -lim, lim), yaw, v, jp.maximum(r.commit - dt, 0.0))


def dribble(r, db, kt, other, ball, ball_v, last, tag, want, k, dt):
    """ドリブルの間のボール：胴の前に置いて運ぶ。ゴールを向いていて、ゴールに近いか方策が蹴ると決めたら（want）蹴る予定を出し、
    予定の時刻に蹴る。相手が近いと失う。"""
    k1, k2, k3, k4 = jax.random.split(k, 4)
    on = db > 0
    carried = r.p + rot(r.yaw, jp.array([SPOT, 0.0]))
    goal = jp.array([FX + 0.2, 0.0])
    near_goal = jp.linalg.norm(goal - ball) < DB_SHOOT_R
    facing = jp.abs(wrap(jp.arctan2(*(goal - ball)[::-1]) - r.yaw)) < DB_KICK_YAW
    plan = on & (kt <= 0) & facing & (near_goal | want)
    kt = jp.where(plan, DB_LEAD, kt)
    shoot = on & (kt > 0) & (kt - dt <= 0)
    kt = jp.where(on & (kt > 0), jp.maximum(kt - dt, 0.0), kt)
    d0 = jp.arctan2(*(goal - ball)[::-1]) + DB_KICK_NOISE * jax.random.normal(k1)
    sp = jax.random.uniform(k2, minval=DB_KICK_V[0], maxval=DB_KICK_V[1])
    lose = on & ~shoot & (jp.linalg.norm(other.p - ball) < DB_LOSE_D) & (jax.random.uniform(k3) < DB_LOSE_P * dt / DT)
    th = other.yaw + jax.random.uniform(k4, minval=-0.5, maxval=0.5)          # 追いついた相手が、自分の向いている方へ蹴り出す
    cv = jax.random.uniform(jax.random.fold_in(k4, 1), minval=CLEAR_V[0], maxval=CLEAR_V[1])
    ball = jp.where(on & ~lose & ~shoot, carried, ball)
    ball_v = jp.where(shoot, sp * jp.array([jp.cos(d0), jp.sin(d0)]),
                      jp.where(lose, cv * jp.array([jp.cos(th), jp.sin(th)]), jp.where(on, rot(r.yaw, r.v[:2]), ball_v)))
    last = jp.where(lose, -tag, jp.where(on, tag, last))
    n_add = on * jp.linalg.norm(r.v[:2]) * dt / TOUCH_D + shoot
    db = jp.where(lose | shoot, 0.0, db)
    kt = jp.where(lose | shoot, 0.0, kt)
    return db, kt, ball, ball_v, last, shoot, lose, n_add


def scripted_act(s):
    """決まった動きの相手（flip した場の A として）：ボールのすぐ後ろへ回り（match.py の db_approach と同じ）、着いたらドリブルを始める。"""
    r = s.a
    a = db_aim(s.ball)
    u = jp.array([jp.cos(a), jp.sin(a)])
    n = jp.array([-u[1], u[0]])
    rel = r.p - s.ball
    D, lat = -rel @ u, rel @ n
    sgn = jp.where(lat >= 0, 1.0, -1.0)
    w = jp.where(D >= 0.3, s.ball - DB_BEHIND * u, s.ball + sgn * jp.maximum(jp.abs(lat), 0.9) * n - 0.8 * u)
    v = w - r.p
    dist = jp.linalg.norm(v)
    head = jp.where(dist > 0.5, jp.arctan2(v[1], v[0]), a)
    err = wrap(head - r.yaw)
    vx = jp.maximum(1.1 * jp.maximum(jp.cos(err), 0.0) ** 2, 0.3) * jp.minimum(1.0, 0.6 + dist) * s.skill
    return jp.array([vx, 0.0, jp.clip(2.5 * err, -1.2, 1.2)]), jp.array(True)


def decode(act):
    cmd = (jp.tanh(act[:3]) + 1) / 2 * (CMD_HI - CMD_LO) + CMD_LO
    return cmd, act[3] > 0


def step(s, act_a, act_b):
    """1 回分（0.1 秒）進める。戻り値：(次の状態, A の報酬, 終わったか, 記録)。"""
    rng, *keys = jax.random.split(s.rng, 6)
    s = s._replace(rng=rng)
    cmd_s, go_s = scripted_act(flip(s))
    cmd_p, go_p = decode(act_b)
    cmd_b = jp.where(s.scripted, cmd_s, cmd_p)
    go_b = jp.where(s.scripted, go_s, go_p)
    cmd_a, go_a = decode(act_a)

    to_goal0 = jp.linalg.norm(s.ball - jp.array([FX, 0.0]))
    me_ball0 = jp.linalg.norm(s.ball - s.a.p)
    a, b, ball, ball_v, t_kick, last = s.a, s.b, s.ball, s.ball_v, s.t_kick, s.last
    a_db, a_kt, b_db, b_kt, a_n, b_n = s.a_db, s.a_kt, s.b_db, s.b_kt, s.a_n, s.b_n
    want_a = go_a & (a_db > 0)                                           # ドリブルの間の「蹴る」
    want_b = go_p & (b_db > 0) & ~s.scripted
    # ドリブルを始める（相手がドリブルしていない時だけ）
    start_a = go_a & (a_db <= 0) & (b_db <= 0) & can_db(a, ball, ball_v) & (a.commit <= 0)
    a_db = jp.where(start_a, 1.0, a_db)
    bf = Robot(-b.p, wrap(b.yaw + jp.pi), b.v, b.commit)
    start_b = go_b & (b_db <= 0) & (a_db <= 0) & can_db(bf, -ball, -ball_v) & (b.commit <= 0)
    b_db = jp.where(start_b, 1.0, b_db)
    dt = DT / SUB
    shot_a, lost_a, lost_b, blocked = jp.array(False), jp.array(False), jp.array(False), 0.0
    for i in range(SUB):
        a = move(a, cmd_a, a_db, ball, dt)
        bf = move(Robot(-b.p, wrap(b.yaw + jp.pi), b.v, b.commit), cmd_b, b_db, -ball, dt)
        b = Robot(-bf.p, wrap(bf.yaw + jp.pi), bf.v, bf.commit)
        a_db, a_kt, ball, ball_v, last, sh_a, ls_a, na = dribble(a, a_db, a_kt, b, ball, ball_v, last, 1.0, want_a, keys[i], dt)
        ob = Robot(-a.p, wrap(a.yaw + jp.pi), a.v, a.commit)
        b_db, b_kt, ball_f, ball_vf, last_f, sh_b, ls_b, nb = dribble(bf, b_db, b_kt, ob, -ball, -ball_v, -last, 1.0, want_b, keys[2 + i], dt)
        a_n, b_n = a_n + na, b_n + nb
        ball, ball_v, last = -ball_f, -ball_vf, -last_f
        t_kick = jp.where(sh_a | sh_b, 0.0, t_kick)
        shot_a, lost_a, lost_b = shot_a | sh_a, lost_a | ls_a, lost_b | ls_b
        line = ball_line(s._replace(ball=ball, ball_v=ball_v))[2]
        free = (a_db <= 0) & (b_db <= 0)
        bv1, l1, blk = body_block(a, ball, ball_v, last, 1.0)
        ball_v, last = jp.where(free, bv1, ball_v), jp.where(free, l1, last)
        blocked = blocked + (blk & free & (line > 0) & (ball_v @ ball_v > 4.0))   # 2 m/s より速いシュートを止めた時だけ（遅いボールに何度も当てて稼がない）
        bv2, l2, _ = body_block(b, ball, ball_v, last, -1.0)
        ball_v, last = jp.where(free, bv2, ball_v), jp.where(free, l2, last)
        bp, bvv = ball_step(ball, ball_v, t_kick, dt)
        ball, ball_v = jp.where(free | sh_a | sh_b, bp, ball), jp.where(free | sh_a | sh_b, bvv, ball_v)
        t_kick = t_kick + dt

    gap = a.p - b.p
    dist = jp.linalg.norm(gap) + 1e-6
    close = -(rot(a.yaw, a.v[:2]) - rot(b.yaw, b.v[:2])) @ (gap / dist)
    crash = (dist < HIT_D) & (close > 0.2)
    mine = jp.maximum(-(rot(a.yaw, a.v[:2]) @ (gap / dist)), 0.0)          # 自分が相手へ向かう速さ
    theirs = jp.maximum(rot(b.yaw, b.v[:2]) @ (gap / dist), 0.0)           # 相手が自分へ向かう速さ
    share = mine / (mine + theirs + 1e-3)                                  # ぶつかったうち、自分から近づいた割合
    bump = DT * mine * (dist < BUMP_D) * (a.commit <= 0)
    goal_a = ball[0] > FX + te.BALL_R
    goal_b = ball[0] < -FX - te.BALL_R
    t = s.t + 1
    wall = jp.any(jp.abs(a.p) >= jp.array([FX, FY]) - WALL_D) & (a.commit <= 0)
    wall_b = jp.any(jp.abs(b.p) >= jp.array([FX, FY]) - WALL_D) & (b.commit <= 0)
    fall_a, fall_b = (crash & (a.commit <= 0)) | wall, (crash & (b.commit <= 0)) | wall_b
    inner = lambda p: jp.clip(p, -(jp.array([FX, FY]) - WALL_D - 0.2), jp.array([FX, FY]) - WALL_D - 0.2)   # 起き上がったら板から離れている
    kf = jax.random.split(jax.random.fold_in(keys[-1], 1), 2)
    down_t = lambda k, w: jp.where(w, jax.random.uniform(k, minval=FALL_T_WALL[0], maxval=FALL_T_WALL[1]),
                                   jax.random.uniform(k, minval=FALL_T[0], maxval=FALL_T[1]))
    a = a._replace(commit=jp.where(fall_a, down_t(kf[0], wall), a.commit), v=jp.where(fall_a, jp.zeros(3), a.v), p=jp.where(fall_a, inner(a.p), a.p))
    b = b._replace(commit=jp.where(fall_b, down_t(kf[1], wall_b), b.commit), v=jp.where(fall_b, jp.zeros(3), b.v), p=jp.where(fall_b, inner(b.p), b.p))
    a_db, a_kt = jp.where(fall_a, 0.0, a_db), jp.where(fall_a, 0.0, a_kt)
    b_db, b_kt = jp.where(fall_b, 0.0, b_db), jp.where(fall_b, 0.0, b_kt)
    crash = crash & fall_a
    done = goal_a | goal_b | (t >= HORIZON)

    seen_a = sees(a.yaw, a.p, ball, b.p)
    seen_b = sees(b.yaw, b.p, ball, a.p)
    opp_p = jp.where(seen_a, b.p, s.opp_p)
    opp_age = jp.where(seen_a, 0.0, s.opp_age + DT)
    opp_b_p = jp.where(seen_b, a.p, s.opp_b_p)
    opp_b_age = jp.where(seen_b, 0.0, s.opp_b_age + DT)

    to_goal = jp.linalg.norm(ball - jp.array([FX, 0.0]))
    me_ball = jp.linalg.norm(ball - a.p)
    to_ball = (ball - a.p) / (me_ball + 1e-6)
    away = jp.maximum(-(rot(a.yaw, a.v[:2]) @ to_ball), 0.0) * (me_ball > 0.5) * (ball_v @ ball_v < 1.0) * (a_db <= 0)
    near_far = DT * jp.maximum(NEAR_D - dist, 0.0) * (me_ball > FAR_BALL)      # ボールから遠い所で相手に近い
    vx_g = jp.maximum(ball_v[0], 1e-3)
    y_g = ball[1] + ball_v[1] * (FX - ball[0]) / vx_g
    miss = shot_a * 1.0 * (1.0 - (ball_v[0] > 0.3) * (jp.abs(y_g) < te.GOAL_Y))
    early = jp.maximum(1.0 - s.t_free / EARLY_T, 0.0)
    gain_a = (start_a | lost_b) & (s.last < 1)                               # 相手か誰も持っていないボールを取った（自分で蹴ったボールを取り直しても数えない）
    gain_b = (start_b | lost_a) & (s.last > -1)
    t_free = jp.where((a_db > 0) | (b_db > 0), 0.0, s.t_free + DT)
    bonus = TOUCH_BONUS[1] * jp.maximum(TOUCH_BONUS[0] - a_n, 0.0)            # 少ない回数でゴールするほど高い（ユーザーの指示）
    reward = ((30.0 + 15.0 * (1.0 - t / HORIZON) + bonus) * goal_a - 30.0 * goal_b
              - (5.0 + 45.0 * share) * crash
              # ぶつかった。自分から近づいた割合で重く（tactics_e10 までは 10 + 40 × 自分が向かう速さ。相手が突っ込んできた分まで負うと、ボールへ行かなくなった）。
              # 相手のボールは 0.9 m まで近づけば蹴り出せるので、ボールのそばでも体はぶつけない（軽くした tactics_db6 は、自分どうしの 65 % が衝突で終わった）
              + 0.5 * start_a                                      # ドリブルを始めた（3 だと、始めては失うのを繰り返して稼いだ）
              + 2.0 * lost_b                                       # 相手のドリブルのボールを奪った（8 だと、相手へ突っ込んでぶつかるのを覚えた）
              - 2.0 * lost_a                                       # ドリブルのボールを失った
              + 3.0 * blocked
              + 10.0 * shot_a                                      # ゴールへ向けて蹴った（tactics_db9 までは 6。外れた分は miss で引く）
              + EARLY_KICK * (1.0 - t / HORIZON) * (shot_a - miss)  # 早く蹴るほど高い（ユーザーの指示）
              + EARLY_R * early * (gain_a - 0.5 * gain_b)          # 早くボールを取るほど高い。相手が先に取れば引く（ユーザーの指示）
              + 0.15 * jp.clip(to_goal0 - to_goal, -1.0, 1.0)
              + 1.0 * (1.0 + 2.0 * early) * jp.clip(me_ball0 - me_ball, -0.2, 0.2)   # ボールに近づいた。早いほど最大 3 倍（tactics_r10 までは 1.0、tactics_db9 までは 0.25）
              - 2.0 * DT * jp.maximum(NEAR_D - dist, 0.0)
              - 6.0 * near_far                                     # 無意味に相手に近づいた
              - BUMP_R * bump                                      # 相手のすぐそばで相手へ向かって動いた（ユーザーの指示）
              - DOWN_R * DT * (a.commit > 0)                       # 倒れて動けない（ユーザーの指示）
              - 0.15 * ((a.v[0] ** 2 + a.v[1] ** 2 < 0.09) & (a_db <= 0) & (a.commit <= 0))
              - 8.0 * wall
              - 2.0 * away                                         # 止まったボールから離れた（1 m/s で 1 秒あたり −20。tactics_db9 までは −10）
              - 10.0 * miss
              + 0.1 * can_db(a, ball, ball_v)
              + TIMEOUT_R * ((t >= HORIZON) & ~goal_a & ~goal_b & ~crash & ~wall)
              - 0.03)
    ns = S(a, b, ball, ball_v, t_kick, last, opp_p, opp_age, opp_b_p, opp_b_age, t, s.scripted, s.skill, rng, a_db, a_kt, b_db, b_kt, a_n, b_n, t_free)
    info = dict(fall=fall_a * 1.0, goal_a=goal_a * 1.0, goal_b=goal_b * 1.0, crash=crash * 1.0, wall=wall * 1.0, stolen=lost_b * 1.0, blocked=blocked * 1.0,
                kick=shot_a * 1.0, miss=miss, goal_touch=goal_a * a_n, shot_far=shot_a * jp.linalg.norm(jp.array([FX, 0.0]) - ball), away=away, near_far=near_far, db_start=start_a * 1.0, db_lost=lost_a * 1.0,
                bump=bump, down=DT * (a.commit > 0), win=gain_a * 1.0, win_t=gain_a * s.t_free, win_b=gain_b * 1.0)
    return ns, reward, done, info
