"""ボールへまっすぐ寄って、寄った向きから左右 60° まで蹴る時の、歩く指令の式と、蹴ると決める条件（README 1.5 の①②③、段階 S1）。
学習（straight_env.py）と試合の両方で、このファイルを使う（式を 1 か所にする）。

寄る線：胴がボールの横 FOOT_Y（蹴る足の線）を通る、まっすぐな線。胴はいつもこの線の向きを向いて歩く（回り込まない）。
蹴る向きと胴の向きのずれ（左右 60° まで）は、方策が蹴り方で出す。右へ蹴る時は左足、左へ蹴る時は右足（足の内側で蹴る）。
"""

import numpy as np

FOOT_Y = 0.106                                     # 股関節の横の位置（t1.FOOT_Y と同じ）
BX = 0.35                                          # 立ち位置：胴の前のボールの中心まで（寄る線に沿って）
AIM_MAX = 1.05                                     # 蹴る向き：寄った向きから（±、rad。60°）
CMD = dict(kx=1.0, ky=1.0, kw=1.5, vx=(0.0, 0.8), vy=0.15, wz=0.5)
OK = dict(x=(0.15, 0.45), lat=0.08, yaw=0.15, side=0.15)   # 蹴る 1 歩の真ん中のボールの前の所・蹴る足の線からの横のずれ・寄る線とのずれ・逆の側へ蹴ってよいずれ


def wrap(a, xp=np):
    return xp.mod(a + xp.pi, 2 * xp.pi) - xp.pi


def kick_side(ea, xp=np):
    """蹴る足（0：左、1：右）。ea は蹴る向き − 寄る向き（rad、+ が左）。右へ蹴るなら左足（足の内側で蹴る）。"""
    return xp.where(ea < 0, 0, 1)


def line(rel, side, xp=np):
    """胴から見た、寄る線の向き a（rad）と、線に沿ったボールまでの長さ。ボールが蹴る足の線（横 ±FOOT_Y）に来る線。"""
    fy = xp.where(side == 0, FOOT_Y, -FOOT_Y)
    r = xp.sqrt(rel[0] ** 2 + rel[1] ** 2)
    a = xp.arctan2(rel[1], rel[0]) - xp.arcsin(xp.clip(fy / xp.maximum(r, 1e-6), -1.0, 1.0))
    along = xp.sqrt(xp.maximum(r ** 2 - fy ** 2, 0.0))
    return a, along


def approach_command(rel, side, xp=np):
    """胴から見たボール rel（前・横）と蹴る足 → 歩く指令（前・横・回る）。寄る線の向きを向き、立ち位置まで歩く。"""
    a, along = line(rel, side, xp)
    d = (along - BX) * xp.array([xp.cos(a), xp.sin(a)])
    vx = xp.clip(CMD["kx"] * d[0], *CMD["vx"])
    vy = xp.clip(CMD["ky"] * d[1], -CMD["vy"], CMD["vy"])
    wz = xp.clip(CMD["kw"] * a, -CMD["wz"], CMD["wz"])
    return xp.array([vx, vy, wz])


def kick_ok(e, rel, side, vx, t_mid, xp=np):
    """蹴る 1 歩の真ん中（t_mid 秒後）に、ボールが蹴る足の前のよい所に来るか。e は蹴る向き − 胴の向き。
    胴が寄る線を向いていて、蹴る向きが蹴る足で蹴れる側（左足なら右へ、少しの逆は OK）で、左右 60° の中。"""
    fy = xp.where(side == 0, FOOT_Y, -FOOT_Y)
    a, _ = line(rel, side, xp)
    x_mid = rel[0] - vx * t_mid
    side_ok = xp.where(side == 0, e < OK["side"], e > -OK["side"])
    return ((x_mid > OK["x"][0]) & (x_mid < OK["x"][1]) & (xp.abs(rel[1] - fy) < OK["lat"])
            & (xp.abs(a) < OK["yaw"]) & side_ok & (xp.abs(e) < AIM_MAX + OK["yaw"]))


# ---------------------------------------------------------------- 回り道（README 1.5 の⑩。2026-12-09）
# 縦に蹴りたい向きが、今いる所から寄った向きの ±60° の外の時：先にボールの後ろの点 W（蹴る向きの反対側）へまっすぐ歩き、そこからボールへまっすぐ寄る。
# 今いる所から W への線がボールの近く（WP_CLEAR）を通るなら、その前にボールの横の点 S（自分のいる側）を通る。
WP_BACK = 1.2                                      # W：ボールから蹴る向きの反対へ（m）
WP_SIDE = 0.9                                      # S：ボールから、蹴る向きに直角に、自分のいる側へ（m）
WP_CLEAR = 0.6                                     # 歩く線とボールの間をこれだけ空ける（m）
WP_REACH = 0.25                                    # 点に着いたとする近さ（m）
PCMD = dict(kx=1.0, ky=1.0, kw=1.5, vx=(0.0, 0.8), vy=0.15, wz=0.8)


def need_detour(ea, xp=np):
    """ea は蹴る向き − 寄る向き（胴からボールへの向き）。±60° の外なら回り道。"""
    return xp.abs(wrap(ea, xp)) > AIM_MAX


def detour_points(p, b, aim, xp=np):
    """部屋の座標の胴 p・ボール b・蹴る向き aim → (S, W, S を通るか)。"""
    u = xp.array([xp.cos(aim), xp.sin(aim)])
    W = b - WP_BACK * u
    e = p - b
    sgn = xp.where(u[0] * e[1] - u[1] * e[0] >= 0, 1.0, -1.0)
    S = b + WP_SIDE * sgn * xp.array([-u[1], u[0]])
    seg = W - p
    L2 = xp.maximum(seg[0] ** 2 + seg[1] ** 2, 1e-9)
    s = xp.clip(((b - p)[0] * seg[0] + (b - p)[1] * seg[1]) / L2, 0.0, 1.0)
    c = p + s * seg - b
    return S, W, xp.sqrt(c[0] ** 2 + c[1] ** 2) < WP_CLEAR


def point_command(rel, xp=np):
    """胴から見た点 rel（前・横）→ 歩く指令。点の方を向き、向いてから前へ歩く（前へしか歩かない。キッカーの方策の範囲）。"""
    a = xp.arctan2(rel[1], rel[0])
    d = xp.sqrt(rel[0] ** 2 + rel[1] ** 2)
    vx = xp.clip(PCMD["kx"] * d * xp.maximum(xp.cos(a), 0.0) ** 2, *PCMD["vx"])
    vy = xp.clip(PCMD["ky"] * d * xp.sin(a) * (xp.abs(a) < 0.5), -PCMD["vy"], PCMD["vy"])
    wz = xp.clip(PCMD["kw"] * a, -PCMD["wz"], PCMD["wz"])
    return xp.array([vx, vy, wz])
