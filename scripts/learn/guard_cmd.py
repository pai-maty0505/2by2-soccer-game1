"""キーパーの位置取り・セーブの間の、歩く指令の式（README 1.5 の⑤⑥、段階 S3。2026-12-09）。
学習（guard_env.py）と試合の両方で、このファイルを使う（式を 1 か所にする）。

ゴールの座標：ゴールの真ん中が原点、前（競技場の中へ）が +x、ゴールから見て左が +y。
位置取りの点：ボールとゴールの真ん中を結ぶ線の上の、ゴールの真ん中から depth m の所（KEEP の中に収める）。
シュートが転がってくる間：胴からボールの通る線へ下ろした垂線の足（ボールより先。KEEP の中に収める）。
胴はいつもボールの方を向き、前後・横に歩いて目標の点へ行く（⑥。蹴り出しはキッカーと同じ straight_cmd の式）。
"""

import numpy as np

GOAL_Y = 1.3                                       # ゴールの半分の幅（m）
FIELD_L = 18.0                                     # 自分のゴールの線から相手のゴールの線まで（m。scene.FIELD_X の 2 倍）
AREA_D, AREA_W = 2.0, 2.0                          # キーパーエリア：ゴールの線からの奥行き・横の半分（m）
KEEP = dict(x=(0.3, 1.8), y=1.7)                   # 目標の点を収める所（ゴールの座標：前 [下, 上]・横 ±）
CMD = dict(k=1.5, kw=1.5, vx=(-0.4, 0.8), vy=0.5, wz=0.5)


def wrap(a, xp=np):
    return xp.mod(a + xp.pi, 2 * xp.pi) - xp.pi


def to_goal(G, n, x, xp=np):
    """部屋の座標の点 x → ゴールの座標（前・横）。G はゴールの真ん中、n はゴールの正面の向き（単位ベクトル）。"""
    e = x - G
    return xp.array([e[0] * n[0] + e[1] * n[1], -e[0] * n[1] + e[1] * n[0]])


def from_goal(G, n, g, xp=np):
    return G + g[0] * n + g[1] * xp.array([-n[1], n[0]])


def keep(g, xp=np):
    return xp.array([xp.clip(g[0], *KEEP["x"]), xp.clip(g[1], -KEEP["y"], KEEP["y"])])


def guard_point(G, n, b, depth, xp=np):
    """位置取りの点（部屋の座標）。b はボール。"""
    gb = to_goal(G, n, b, xp)
    u = gb / xp.maximum(xp.sqrt(gb[0] ** 2 + gb[1] ** 2), 1e-6)
    return from_goal(G, n, keep(depth * u, xp), xp)


def intercept_point(G, n, p, b, v, xp=np):
    """シュートが転がってくる間の目標（部屋の座標）。p は胴、b・v はボールの位置・速さ。"""
    sp = xp.sqrt(v[0] ** 2 + v[1] ** 2)
    u = v / xp.maximum(sp, 1e-6)
    s = xp.maximum((p[0] - b[0]) * u[0] + (p[1] - b[1]) * u[1], 0.0)
    return from_goal(G, n, keep(to_goal(G, n, b + s * u, xp), xp), xp)


def guard_target(G, n, p, b, v, depth, live, xp=np):
    """目標の点：シュートがゴールの方へ転がっている間（live）は垂線の足、それ以外は位置取りの点。"""
    toward = (v[0] * n[0] + v[1] * n[1]) < -0.3
    return xp.where(live & toward, intercept_point(G, n, p, b, v, xp), guard_point(G, n, b, depth, xp))


def guard_command(rel, da, xp=np):
    """胴から見た目標の点 rel（前・横）と、ボールの向きと胴の向きの差 da → 歩く指令（前・横・回る）。"""
    return xp.array([xp.clip(CMD["k"] * rel[0], *CMD["vx"]), xp.clip(CMD["k"] * rel[1], -CMD["vy"], CMD["vy"]),
                     xp.clip(CMD["kw"] * da, -CMD["wz"], CMD["wz"])])
