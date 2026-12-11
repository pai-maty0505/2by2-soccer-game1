"""助走なしで寄って蹴る時の、歩く指令の式と、蹴ると決める条件。学習（approach_env.py）と試合の両方で、このファイルを使う（式を 1 か所にする）。

ボールの後ろの「蹴る立ち位置」（ボールが胴の前 BX・蹴る足の線に来る所）へ歩き、蹴る向きを向く。遠い時は立ち位置の方を向いて歩き、
近づくにつれて蹴る向きへ回す。歩く速さは VX まで（走らない）。立ち位置に近づくと遅くなり、着いたらその場で足踏みする。
"""

import numpy as np

FOOT_Y = 0.106                                     # 股関節の横の位置（t1.FOOT_Y と同じ）
BX = 0.35                                          # 立ち位置：胴の前のボールの中心まで
CMD = dict(kx=1.0, ky=1.0, kw=1.5, vx=(0.0, 0.8), vy=0.15, wz=0.5, near=0.3, far=1.0)
OK = dict(x=(0.15, 0.45), lat=0.08, yaw=0.15)      # 蹴ると決めてよい：蹴る 1 歩の真ん中のボールの前の所・蹴る足の線からの横のずれ・蹴る向きとのずれ


def wrap(a, xp=np):
    return xp.mod(a + xp.pi, 2 * xp.pi) - xp.pi


def kick_side(e, rel, xp=np):
    """蹴る足（0：左、1：右）。蹴る向きの線から見て、ボールが胴の左にあれば左足。e は蹴る向き − 胴の向き（rad）。"""
    lat = -xp.sin(e) * rel[0] + xp.cos(e) * rel[1]
    return xp.where(lat >= 0, 0, 1)


def spot(e, rel, side, xp=np):
    """胴から見た、蹴る立ち位置（前・横）。"""
    u = xp.array([xp.cos(e), xp.sin(e)])
    n = xp.array([-u[1], u[0]])
    fy = xp.where(side == 0, FOOT_Y, -FOOT_Y)
    return xp.array([rel[0], rel[1]]) - u * BX - n * fy


def approach_command(e, rel, xp=np):
    """蹴る向きとのずれ e（rad、+ が左）・胴から見たボール rel（前・横）→ 歩く指令（前・横・回る）と蹴る足。"""
    side = kick_side(e, rel, xp)
    d = spot(e, rel, side, xp)
    dist = xp.sqrt(d[0] ** 2 + d[1] ** 2)
    w = xp.clip((dist - CMD["near"]) / (CMD["far"] - CMD["near"]), 0.0, 1.0)   # 遠いほど立ち位置の方を向く
    head = w * xp.arctan2(d[1], d[0]) + (1 - w) * e
    vx = xp.clip(CMD["kx"] * d[0], *CMD["vx"])
    vy = xp.clip(CMD["ky"] * d[1], -CMD["vy"], CMD["vy"])
    wz = xp.clip(CMD["kw"] * head, -CMD["wz"], CMD["wz"])
    return xp.array([vx, vy, wz]), side


def kick_ok(e, rel, side, vx, t_mid, xp=np):
    """蹴る 1 歩の真ん中（t_mid 秒後）に、ボールが蹴る足の前のよい所に来るか（胴が指令の速さ vx で進むとして）。"""
    fy = xp.where(side == 0, FOOT_Y, -FOOT_Y)
    x_mid = rel[0] - vx * t_mid
    return ((x_mid > OK["x"][0]) & (x_mid < OK["x"][1]) & (xp.abs(rel[1] - fy) < OK["lat"])
            & (xp.abs(e) < OK["yaw"]))
