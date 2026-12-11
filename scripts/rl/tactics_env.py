"""作戦の方策を学習する、競技場の上の 2 次元の場（JAX）。

ロボットの体の動きは計算せず、走る方策の動きを「指令に遅れて追いつく点」として置き換える（0.1 秒ごとに 1 回決める）。
方策が決めるのは「どの速さの指令を走る方策へ出すか」と「蹴り始めるか」だけで、体を動かすのは今までの走る・蹴る方策。

- 味方（A）は +x のゴールを攻める。相手（B）は決まった動き（match.py の攻撃と同じ）か、同じ方策
- 蹴る：蹴り始めると、学習した走りながら蹴る動きと同じく、向きをほとんど変えずに走り続け、着いた時にボールが足元にあれば蹴れる
- 相手の位置は目で測る：目はボールを見ているので、視野（±46°）に入っている時だけ更新される
- 報酬：ゴール・相手のボールを取る・シュートを防ぐ。相手にぶつかると大きな罰で試合が終わる
"""

from typing import NamedTuple

import jax
import jax.numpy as jp

DT = 0.1                  # 方策が決める間隔（秒）
SUB = 2
FX, FY = 7.0, 4.5         # 競技場の半分の長さ
GOAL_Y = 1.3              # ゴールの半分の幅
TAU = 0.6                 # 速さが指令に追いつく時間（秒）。シュートの方策で測った値（logs/match/resp_test.py）
CMD_LO = jp.array([-0.3, -0.3, -1.2])
CMD_HI = jp.array([1.5, 0.3, 1.2])
WZ_CMD, WZ_REAL = jp.array([0.0, 0.5, 1.0, 1.2]), jp.array([0.0, 0.45, 0.88, 1.01])   # 回る速さの指令と本当の速さ（シュートの方策で測った：logs/match/resp_test.py）
AIM_TRY = (0, 10, -10, 20, -20, 30, -30, 45, -45, 60, -60, 75, -75, 90, -90)   # 蹴る向きの候補（ゴールからのずれ、度）
RUN_ROOM, WALL_ROOM = 2.0, 0.3   # 蹴る向きの後ろに要る走る場所と、板からの余裕
WZ_RATE = 2.0             # 回る速さの変化の上限（rad/s²）
WALL_D = 0.45             # 胴の中心が板からこれより近いと、板に当たって倒れる
BALL_R = 0.11
BODY_R = 0.30             # ボールが体に当たる半径
HIT_D = 0.60              # 2 体の中心がこれより近いとぶつかった
NEAR_D = 1.3              # これより近づくと少しずつ罰
FOV = 0.8                 # 目の視野の半分（rad）：92° より少し狭く見ておく
HORIZON = 400             # 40 秒
ROLL = 0.643              # ボールの減速（滑らず転がる）
KICK_V = (5.0, 7.5)       # 蹴ったボールの速さ（対戦の測った値）
KICK_NOISE = 0.14         # 蹴る向きのばらつき（rad）
RUN_D = (1.9, 3.5)        # 蹴り始められる、ボールまでの前の距離
RUN_LAT = 0.3             # 蹴り始められる横のずれ
RUN_YAW = 0.3             # 蹴り始められる向きのずれ
N_OBS = 25
N_ACT = 4


class Robot(NamedTuple):
    p: jax.Array          # 位置
    yaw: jax.Array
    v: jax.Array          # 前・横・回る速さ
    commit: jax.Array     # 蹴る予定まであと何秒（0：予定なし）


class S(NamedTuple):
    a: Robot
    b: Robot
    ball: jax.Array       # 位置
    ball_v: jax.Array
    t_kick: jax.Array     # 最後に蹴られてからの時間
    last: jax.Array       # 最後に触った方（0：なし、1：A、-1：B）
    opp_p: jax.Array      # A が覚えている相手の位置（前回見えた所）
    opp_age: jax.Array
    opp_b_p: jax.Array    # B が覚えている相手の位置
    opp_b_age: jax.Array
    t: jax.Array
    scripted: jax.Array   # 相手が決まった動きか
    skill: jax.Array      # 決まった動きの相手の速さの割合
    rng: jax.Array


def rot(yaw, v):
    c, s = jp.cos(yaw), jp.sin(yaw)
    return jp.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def wrap(a):
    return (a + jp.pi) % (2 * jp.pi) - jp.pi


def reset(rng):
    k = jax.random.split(rng, 10)
    pa = jp.array([-jax.random.uniform(k[0], minval=1.5, maxval=5.5), jax.random.uniform(k[1], minval=-3.0, maxval=3.0)])
    pb = jp.array([jax.random.uniform(k[2], minval=1.5, maxval=5.5), jax.random.uniform(k[3], minval=-3.0, maxval=3.0)])
    ball = jp.array([jax.random.uniform(k[4], minval=-5.5, maxval=5.5), jax.random.uniform(k[5], minval=-4.0, maxval=4.0)])
    ya = jax.random.uniform(k[6], minval=-0.6, maxval=0.6)
    yb = jp.pi + jax.random.uniform(k[7], minval=-0.6, maxval=0.6)
    zero = jp.zeros(3)
    # 半分は奪い合いの場面：ボールを 2 体の間に置く
    k2 = jax.random.split(k[9], 4)
    ball2 = jp.array([jax.random.uniform(k2[0], minval=-1.5, maxval=1.5), jax.random.uniform(k2[1], minval=-1.5, maxval=1.5)])
    ball = jp.where(jax.random.uniform(k2[2]) < 0.5, ball2, ball)
    return S(Robot(pa, ya, zero, jp.zeros(())), Robot(pb, yb, zero, jp.zeros(())), ball, jp.zeros(2), jp.array(9.0), jp.zeros(()),
             pb, jp.zeros(()), pa, jp.zeros(()), jp.zeros(()), jax.random.uniform(k[8]) < 0.6,
             jax.random.uniform(k[9], minval=0.5, maxval=1.0), rng)


def flip(s):
    """B から見た場：競技場を 180° 回して、自分が +x を攻める形にする。"""
    def fr(r):
        return Robot(-r.p, wrap(r.yaw + jp.pi), r.v, r.commit)
    return s._replace(a=fr(s.b), b=fr(s.a), ball=-s.ball, ball_v=-s.ball_v, last=-s.last, opp_p=-s.opp_b_p, opp_age=s.opp_b_age,
                      opp_b_p=-s.opp_p, opp_b_age=s.opp_age)


def obs(s):
    """A から見た観測（胴の向きの座標）。B は flip してから使う。"""
    r = s.a
    to = lambda p: rot(-r.yaw, p - r.p)
    opp_goal, own_goal = jp.array([FX, 0.0]), jp.array([-FX, 0.0])
    return jp.hstack([
        to(s.ball) / 5.0, rot(-r.yaw, s.ball_v) / 4.0,
        to(s.opp_p) / 5.0, jp.minimum(s.opp_age, 3.0) / 3.0,
        to(opp_goal) / 7.0, to(own_goal) / 7.0,
        r.p / jp.array([FX, FY]), jp.cos(r.yaw), jp.sin(r.yaw), r.v, r.commit > 0,
        s.last, jp.minimum(s.t_kick, 3.0) / 3.0,
        ball_line(s), can_kick(r, s.ball, jp.array(0.0)),
    ]).astype(jp.float32)


def ball_line(s):
    """ボールが、このまま自分のゴールの方へ転がっているか（速さと向き）。"""
    toward = jp.maximum(-s.ball_v[0], 0.0)
    if_y = s.ball[1] + s.ball_v[1] * (s.ball[0] + FX) / jp.maximum(-s.ball_v[0], 0.2)
    return jp.array([toward / 5.0, jp.clip(if_y / GOAL_Y, -3.0, 3.0) / 3.0, (jp.abs(if_y) < GOAL_Y) * (toward > 0.3)])


def aim_of(ball):
    """+x のゴールを攻める時の蹴る向き：ゴールの真ん中へ。板のそばで後ろに走る場所がなければ、場所のある一番近い向き（match.py の aim と同じ）。"""
    v = jp.array([FX + 0.2, 0.0]) - ball
    a0 = jp.arctan2(v[1], v[0])
    th = a0 + jp.radians(jp.array(AIM_TRY, dtype=jp.float32))
    back = ball[None, :] - RUN_ROOM * jp.stack([jp.cos(th), jp.sin(th)], axis=1)
    ok = jp.all(jp.abs(back) <= jp.array([FX, FY]) - WALL_ROOM, axis=1)
    return jp.where(ok.any(), th[jp.argmax(ok)], a0)


def can_kick(r, ball, _):
    """蹴り始められるか（match.py の「ボールへ走る」に入れる条件）：ボールの後ろにいて、ゴールの方を向いている。"""
    rel = ball - r.p
    a = aim_of(ball)
    u = jp.array([jp.cos(a), jp.sin(a)])
    D = rel @ u
    lat = jp.abs(rel @ jp.array([-u[1], u[0]]))
    return (D >= RUN_D[0]) & (D <= RUN_D[1]) & (lat <= RUN_LAT) & (jp.abs(wrap(a - r.yaw)) <= RUN_YAW) & (r.commit <= 0)


def move(r, cmd, ball, kick_now, dt):
    """1 回分進める。予定の間は、ボールへまっすぐ走る。"""
    D = jp.linalg.norm(ball - r.p)
    start = kick_now & can_kick(r, ball, 0.0)
    commit = jp.where(start, jp.maximum(D - 0.4, 0.2) / 1.0, r.commit)
    head = jp.arctan2(*(ball - r.p)[::-1])
    cmd_c = jp.array([1.0, 0.0, jp.clip(2.0 * wrap(head - r.yaw), -0.3, 0.3)])
    cmd = jp.where(commit > 0, cmd_c, jp.clip(cmd, CMD_LO, CMD_HI))
    v = r.v + (cmd - r.v) * dt / TAU
    v = v.at[2].set(r.v[2] + jp.clip(v[2] - r.v[2], -WZ_RATE * dt, WZ_RATE * dt))     # 回る指令は急に変えない（match.py と同じ）
    wz = jp.sign(v[2]) * jp.interp(jp.abs(v[2]), WZ_CMD, WZ_REAL)
    yaw = wrap(r.yaw + wz * dt)
    p = r.p + rot(yaw, v[:2]) * dt
    lim = jp.array([FX, FY]) - WALL_D + 0.05
    p = jp.clip(p, -lim, lim)
    done_c = (r.commit > 0) & (commit - dt <= 0)
    return Robot(p, yaw, v, jp.maximum(commit - dt, 0.0)), done_c


def kick(r, done_c, ball, ball_v, t_kick, last, tag, k):
    """予定の時刻に、ボールが足元にあれば蹴る。"""
    rel = rot(-r.yaw, ball - r.p)
    hit = done_c & (rel[0] > -0.05) & (rel[0] < 0.75) & (jp.abs(rel[1]) < 0.4)
    k1, k2 = jax.random.split(k)
    sp = jax.random.uniform(k1, minval=KICK_V[0], maxval=KICK_V[1])
    dir_ = aim_of(ball) if tag > 0 else aim_of(-ball) + jp.pi
    dir_ = dir_ + KICK_NOISE * jax.random.normal(k2)
    return (jp.where(hit, sp * jp.array([jp.cos(dir_), jp.sin(dir_)]), ball_v), jp.where(hit, 0.0, t_kick), jp.where(hit, tag, last), hit)


def body_block(r, ball, ball_v, last, tag):
    """ボールが体に当たると、勢いをなくして跳ね返る。"""
    d = ball - r.p
    n = jp.linalg.norm(d) + 1e-6
    u = d / n
    vr = ball_v - rot(r.yaw, r.v[:2])
    hit = (n < BODY_R) & (vr @ u < 0)
    v2 = ball_v - 1.3 * (vr @ u) * u
    return jp.where(hit, v2, ball_v), jp.where(hit, tag, last), hit


def ball_step(ball, ball_v, t_kick, dt):
    sp = jp.linalg.norm(ball_v) + 1e-9
    sp2 = jp.maximum(sp - ROLL * dt, 0.0)
    v = ball_v / sp * sp2
    p = ball + v * dt
    in_goal = jp.abs(p[1]) < GOAL_Y
    vx = jp.where((jp.abs(p[0]) > FX - BALL_R) & ~in_goal, -0.6 * v[0], v[0])
    vy = jp.where(jp.abs(p[1]) > FY - BALL_R, -0.6 * v[1], v[1])
    p = jp.array([jp.where(in_goal, p[0], jp.clip(p[0], -FX + BALL_R, FX - BALL_R)), jp.clip(p[1], -FY + BALL_R, FY - BALL_R)])
    return p, jp.array([vx, vy])


def scripted_act(s):
    """決まった動きの相手（flip した場の A として）：ボールの後ろへ回り込み、並んだら蹴り始める。"""
    r = s.a
    a = aim_of(s.ball)
    u = jp.array([jp.cos(a), jp.sin(a)])
    n = jp.array([-u[1], u[0]])
    rel = r.p - s.ball
    D, lat = -rel @ u, rel @ n
    sgn = jp.where(lat >= 0, 1.0, -1.0)
    w = jp.where(D < 1.2, s.ball + sgn * jp.maximum(jp.abs(lat), 1.5) * n - 1.6 * u, s.ball - 2.0 * u)
    v = w - r.p
    dist = jp.linalg.norm(v)
    head = jp.where(dist > 0.5, jp.arctan2(v[1], v[0]), a)
    err = wrap(head - r.yaw)
    vx = jp.maximum(1.1 * jp.maximum(jp.cos(err), 0.0) ** 2, 0.6) * jp.minimum(1.0, 0.6 + dist) * s.skill
    cmd = jp.array([vx, 0.0, jp.clip(2.5 * err, -1.2, 1.2)])
    return cmd, jp.array(True)


def decode(act):
    cmd = (jp.tanh(act[:3]) + 1) / 2 * (CMD_HI - CMD_LO) + CMD_LO
    return cmd, act[3] > 0


def sees(me_yaw, me_p, ball, other):
    """目はボールの方を見ている。首で ±90° まで回せる。other が視野に入るか。"""
    view = jp.arctan2(*(ball - me_p)[::-1])
    view = me_yaw + jp.clip(wrap(view - me_yaw), -1.57, 1.57)
    to = jp.arctan2(*(other - me_p)[::-1])
    return jp.abs(wrap(to - view)) < FOV


def step(s, act_a, act_b):
    """1 回分（0.1 秒）進める。戻り値：(次の状態, A の報酬, 終わったか, 記録)。"""
    rng, *keys = jax.random.split(s.rng, 6)
    s = s._replace(rng=rng)
    fb = flip(s)
    cmd_s, kick_s = scripted_act(fb)
    cmd_p, kick_p = decode(act_b)
    cmd_b = jp.where(s.scripted, cmd_s, cmd_p)
    kick_b = jp.where(s.scripted, kick_s, kick_p)
    cmd_a, kick_a = decode(act_a)

    dist0 = jp.linalg.norm(s.a.p - s.b.p)
    to_goal0 = jp.linalg.norm(s.ball - jp.array([FX, 0.0]))
    me_ball0 = jp.linalg.norm(s.ball - s.a.p)
    # 相手のボールを奪う：相手が蹴りに来ている・相手のすぐそばにある・最後に相手が触ったボールを、先に蹴る
    b_was_near = (jp.linalg.norm(s.ball - s.b.p) < 2.5) | (s.b.commit > 0) | ((s.last < 0) & (s.t_kick < 6.0))
    a, b, ball, ball_v, t_kick, last = s.a, s.b, s.ball, s.ball_v, s.t_kick, s.last
    dt = DT / SUB
    r_extra, stolen, blocked, shot_a, hit_a = 0.0, 0.0, 0.0, jp.array(False), jp.array(False)
    for i in range(SUB):
        a, done_a = move(a, cmd_a, ball, kick_a, dt)
        b_f, done_b = move(Robot(-b.p, wrap(b.yaw + jp.pi), b.v, b.commit), cmd_b, -ball, kick_b, dt)
        b = Robot(-b_f.p, wrap(b_f.yaw + jp.pi), b_f.v, b_f.commit)
        ball_v, t_kick, last, hit_a = kick(a, done_a, ball, ball_v, t_kick, last, 1.0, keys[i])
        ball_v, t_kick, last, _ = kick(b, done_b, ball, ball_v, t_kick, last, -1.0, keys[2 + i])
        shot_a = shot_a | hit_a
        stolen = stolen + (hit_a & b_was_near)
        line = ball_line(s._replace(ball=ball, ball_v=ball_v))[2]               # シュートが自分のゴールへ向かっている
        ball_v, last, blk = body_block(a, ball, ball_v, last, 1.0)
        blocked = blocked + (blk & (line > 0))
        ball_v, last, _ = body_block(b, ball, ball_v, last, -1.0)
        ball, ball_v = ball_step(ball, ball_v, t_kick, dt)
        t_kick = t_kick + dt

    gap = a.p - b.p
    dist = jp.linalg.norm(gap) + 1e-6
    close = -(rot(a.yaw, a.v[:2]) - rot(b.yaw, b.v[:2])) @ (gap / dist)
    crash = (dist < HIT_D) & (close > 0.2)
    # 自分から近づいた分の罰を重くする（相手が突っ込んできた分まで全部は負わない）
    mine = jp.maximum(-(rot(a.yaw, a.v[:2]) @ (gap / dist)), 0.0)
    goal_a = ball[0] > FX + BALL_R
    goal_b = ball[0] < -FX - BALL_R
    t = s.t + 1
    wall = jp.any(jp.abs(a.p) >= jp.array([FX, FY]) - WALL_D)
    done = goal_a | goal_b | crash | wall | (t >= HORIZON)

    seen_a = sees(a.yaw, a.p, ball, b.p)
    seen_b = sees(b.yaw, b.p, ball, a.p)
    opp_p = jp.where(seen_a, b.p, s.opp_p)
    opp_age = jp.where(seen_a, 0.0, s.opp_age + DT)
    opp_b_p = jp.where(seen_b, a.p, s.opp_b_p)
    opp_b_age = jp.where(seen_b, 0.0, s.opp_b_age + DT)

    to_goal = jp.linalg.norm(ball - jp.array([FX, 0.0]))
    me_ball = jp.linalg.norm(ball - a.p)
    # ボールから遠ざかる速さ（ボールから離れている時）と、ゴールの枠を外れる蹴りへのペナルティ（ユーザーの指示）
    to_ball = (ball - a.p) / (me_ball + 1e-6)
    away = jp.maximum(-(rot(a.yaw, a.v[:2]) @ to_ball), 0.0) * (me_ball > 0.5) * (ball_v @ ball_v < 1.0)
    vx_g = jp.maximum(ball_v[0], 1e-3)
    y_g = ball[1] + ball_v[1] * (FX - ball[0]) / vx_g
    miss = shot_a * 1.0 * (1.0 - (ball_v[0] > 0.3) * (jp.abs(y_g) < GOAL_Y))
    reward = ((40.0 + 20.0 * (1.0 - t / HORIZON)) * goal_a - 20.0 * goal_b        # 先にゴールを決めるほど高い報酬（ユーザーの指示）
              - (10.0 + 10.0 * jp.minimum(mine, 1.0)) * crash
              + 20.0 * stolen                                     # 相手のボールを奪った（ユーザーの指示）
              + 3.0 * blocked                                     # シュートを体で止めた
              + 6.0 * (hit_a * 1.0)                                # 蹴った
              + 0.15 * jp.clip(to_goal0 - to_goal, -1.0, 1.0)     # ボールが相手のゴールへ近づいた
              + 0.25 * jp.clip(me_ball0 - me_ball, -0.2, 0.2)     # ボールへ近づいた
              - 2.0 * DT * jp.maximum(NEAR_D - dist, 0.0)         # 相手に近い
              - 0.15 * (a.v[0] ** 2 + a.v[1] ** 2 < 0.09)          # 立ち止まっている
              - 8.0 * wall                                         # 板に当たった
              - 0.5 * away                                         # ボールと関係ない方へ走った（1 m/s で 1 秒あたり −5）
              - 6.0 * miss                                         # ゴールの枠を外れる向きへ蹴った
              + 0.1 * can_kick(a, ball, 0.0)                       # 蹴る線に乗っている
              - 0.03)                                              # 時間がたつ（早く蹴る）
    ns = S(a, b, ball, ball_v, t_kick, last, opp_p, opp_age, opp_b_p, opp_b_age, t, s.scripted, s.skill, rng)
    info = dict(away=away, miss=miss, wall=wall * 1.0, goal_a=goal_a * 1.0, goal_b=goal_b * 1.0, crash=crash * 1.0, stolen=stolen * 1.0, blocked=blocked * 1.0, kick=hit_a * 1.0)
    return ns, reward, done, info
