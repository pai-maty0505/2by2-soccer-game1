"""ドリブルの走る指令の式。学習（dribble_env.py）と対戦（match.py）の両方で、このファイルを使う（式を 1 か所にする）。"""

import numpy as np

SPOT = 0.45                                        # ボールを置いておきたい所（胴の前、m）
CMD = dict(kx=1.0, ky=1.0, kw=1.5, vx=(0.3, 1.6), vy=0.3, wz=0.5)
N_DB = 7                                           # 方策に足して渡すもの：ボールの位置 2・ボールの速さ 2・運ぶ向き（cos・sin）・運ぶ速さ
DB_SIGN = (1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0)   # その左右反転の符号


def dribble_command(e, rel, v_t, xp=np):
    """運ぶ向きとのずれ e（rad、+ が左）・胴から見たボール rel（前・横）・運ぶ速さ v_t → 走る指令（前・横・回る）。
    ボールが置きたい所より前なら速く、近ければ遅く走り、ボールが横にずれたらその側へ寄り、運ぶ向きへ回る。"""
    vx = xp.clip(v_t + CMD["kx"] * (rel[0] - SPOT), *CMD["vx"])
    vy = xp.clip(CMD["ky"] * rel[1], -CMD["vy"], CMD["vy"])
    wz = xp.clip(CMD["kw"] * e, -CMD["wz"], CMD["wz"])
    return xp.array([vx, vy, wz])
