#!/usr/bin/env python3
"""M1：4 体の試合（キッカー 1 体・キーパー 1 体の 2 対 2。README 1.1）。

- 青は −x のゴールを守り +x を攻める。赤はその逆。名前の頭：青のキーパー ""・赤のキッカー "b_"・青のキッカー "c_"・赤のキーパー "d_"
- キッカー：match.Player（shoot_fast2、ボールが近い時は shoot3。作戦の方策はまだ使わない）。狙う所は、蹴るたびにゴールの線の上の横 ±AIM_Y から選ぶ
  キーパーエリアには入らない（A5）：ボールがエリアの近くにある間はエリアの外で待ち、エリアの線に近づいたら柵のように速さを落として外へ出る
- キーパー：keeper_brain.KeeperBrain（位置取り → セーブ → 起き上がり → 蹴り出し）
- 120 秒の得点数で勝ち負けを決める。点が入ったら、試合の始めと同じ置き方（種から）で置き直して再開する（A6）
- ボールと相手の位置は、どのロボットも自分の目だけで測る。シミュレーターの正解は、審判（ゴール・エリアの出入り・倒れた）と記録にだけ使う

    JAX_PLATFORMS=cpu .venv/bin/python scripts/match2v2.py --seed 1 --video out/video/m1_seed1.mp4
"""
import argparse
import functools
import json
import os
import shutil
import subprocess
import sys
import time
import types
import weakref
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio_ffmpeg  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import match  # noqa: E402
import clear  # noqa: E402
import cycle_policy as cp  # noqa: E402  （match が scripts/rl を path に入れる）
import keeper  # noqa: E402
import scene  # noqa: E402
import keeper_brain as kb  # noqa: E402
from keeper_brain import KeeperBrain  # noqa: E402
from match import AREA_D, AREA_W, rot, wrap, yaw_of  # noqa: E402
import track_ball  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent / "learn"))
import straight_cmd as sc  # noqa: E402
import guard_cmd as gc  # noqa: E402
from track_ball import FONT, FPS, NECK_SPEED, neck_ik, overlay_eye  # noqa: E402

class _HsvOnce:
    """目の画像の色の変換（RGB → HSV）を、同じ画像には 1 回だけにする（ボール・相手・味方を探すたびに 2208×1242 の画像を変換していた）。結果は同じ。"""

    def __init__(self, cv):
        self.cv, self.cache = cv, {}

    def __getattr__(self, name):
        return getattr(self.cv, name)

    def cvtColor(self, img, code):
        k = (id(img), code)
        hit = self.cache.get(k)
        if hit is not None and hit[0]() is img:
            return hit[1]
        out = self.cv.cvtColor(img, code)
        if len(self.cache) > 64:
            self.cache.clear()
        self.cache[k] = (weakref.ref(img), out)
        return out


track_ball.cv2 = _HsvOnce(track_ball.cv2)
track_ball.cv2.setNumThreads(1)                                         # 何試合も同時に動かすので、1 試合の画像の処理は 1 本で（24 本ずつ立てて取り合い、遅くなった）

# 再開のたびに頭脳を作り直すので、方策は 1 回だけ読む
match.load_mean_policy = functools.lru_cache(maxsize=None)(match.load_mean_policy)
keeper.load_mean_policy = functools.lru_cache(maxsize=None)(keeper.load_mean_policy)
cp.load_policy = functools.lru_cache(maxsize=None)(cp.load_policy)

KEEPER_B, KICKER_R, KICKER_B, KEEPER_R = scene.PREFIXES
ROLE = {KEEPER_B: ("青", "キーパー"), KICKER_B: ("青", "キッカー"), KICKER_R: ("赤", "キッカー"), KEEPER_R: ("赤", "キーパー")}
AREAS = ((-scene.FIELD_X, +1.0), (scene.FIELD_X, -1.0))   # キーパーエリア：ゴールの線の x と、競技場の側の向き
AIM_Y = 1.1                     # キッカーの狙う所：相手のゴールの線の上の横 ±1.1 m（キーパー単体の試験と同じ）
KICKER_K1 = os.environ.get("M1_KICKER_K1", "keeper1")   # キッカーが止まる・待つ時の方策（M1_KICKER_K1 で替える。比べるため）
SHOOT = os.environ.get("M1_SHOOT", "shoot_brake1")   # 走る方策（M1_SHOOT で替える。v23 までは shoot_fast1、v24 は shoot_fast2（keeper1 の構えから走り出す練習を足したもの）。
                                                    # shoot_brake1 は shoot_fast2 に、走りながら速さを 0 まで落とす練習を足したもの）
KICKER_GETUP = os.environ.get("M1_KICKER_GETUP", "getup_k3")   # 起き上がりの方策（M1_KICKER_GETUP・M1_KEEPER_GETUP で替える。比べるため）
                                                    # v26 でキッカーも getup7_1 → getup_k3（その場で起き上がる。種 1〜48 で起き上がった直後の倒れ 16 → 0。m1_getup）
KEEPER_GETUP = os.environ.get("M1_KEEPER_GETUP", "getup_k3")
BALL_NEAR = 0.4                 # ボールがキーパーエリアの中か、エリアからこれより近ければ、キッカーは取りに行かずにエリアの外で待つ
                                # （エリアのすぐ外のボールはキーパーが蹴り出す範囲の中。キッカーが取りに行くと、線を越えて入った。種 1〜4 で 14 回）
                                # （前は 0.6 m 外まで待ったが、エリアのすぐ外で止まったボールを誰も取らなかった。キーパーがエリアの外へ出てよいことにした）
LINE_IN_GOAL = 0.3              # ゴールの線の上で止まったボール（中へこれだけまで。全体が越えていないのでゴールではない）も、キーパーが蹴り出す（種 2 で 45 秒誰も蹴らなかった）
IN_GOAL_MAX = 0.42              # キーパーは、ゴールの線の上のボールを後ろから蹴るため、ゴールの中へこれだけ（胴の真ん中。奥の網は 0.6 m）まで入ってよい
FIX = {f for f in os.environ.get("M1_FIX", "pass,goal45,clearmax,calm,brake").split(",") if f}
SWLOG = bool(os.environ.get("M1_SWLOG"))  # 方策を替えた瞬間とその後 2.5 秒の体の状態を記録する（調べるためだけ。動きは変わらない）
FALLLOG = bool(os.environ.get("M1_FALLLOG"))  # 倒れた瞬間の体の状態（qpos・qvel）を記録する（起き上がりの学習の始めの姿勢と試験に使う。動きは変わらない）
WALLLOG = bool(os.environ.get("M1_WALLLOG"))   # 止まって蹴る間の動き（蹴りの段階・胴の高さと速さ）を 0.1 秒ごとに記録する（動きは変わらない）
AROUNDLOG = bool(os.environ.get("M1_AROUNDLOG"))   # 回り込みの間の細かい動き（線に乗る点へ歩く・線の上で向きを合わせる・横へ歩く）を 0.1 秒ごとに記録する（動きは変わらない）
# v19（コミット 4c4c4b4）の後の直し。1 つずつ入れて測るため、M1_FIX で選ぶ（空なら v19 と同じ動き）：
#   aim 助走の点をエリアから離す・pass キーパーのパス・static 止まったボールは探さない・theirs2 相手に任せるのは立っていて近い時だけ・
#   rise15 起き上がり後に 1.5 秒立つ・risepush 起き上がり後に立つ間エリアの外へ・goal45 ゴールの中はポストから 0.45 m・clearmax 寄るのが終わらなければ向きを替える
# v23 の値は、種 1〜16 で 1 つずつ入れて v19 より悪くならなかった pass・goal45・clearmax だけ（aim・static・theirs2・risepush は悪くなるか効かず、rise15 は測る前に外した。issue #8）
# v24 は calm を足し、助走の方策を shoot_fast2 にした（種 1〜24 でキッカーが自分だけで倒れた 71 → 22。sf2calm）
# v25 は brake（走ってきて止まる時、走る方策のまま勢いを落としてから keeper1 へ替える）を足し、走る方策を shoot_brake1 にした
#   （種 1〜48 でキッカーが自分だけで倒れた 65 → 31。brk1）
# v26 はキッカーの起き上がりの方策を getup7_1 → getup_k3 にした（種 1〜48 でキッカーが自分だけで倒れた 31 → 19・エリアに入った 30 → 16。gk3）
#   calm keeper1 から助走の方策へ戻すのは、両足が着いて横に傾いていない時だけ（v23 の自分だけで倒れた 47 回のうち 26 回は、戻した後 2 秒以内。
#        種 1〜16 の戻した 210 回で、片足が浮いていた・横に傾いていた時は 20 % 前後、両足が着いて傾いていない時は 8 % 倒れた。sw23b）
CALM_FZ, CALM_ROLL, CALM_MAX = 0.045, 0.1, 1.5   # calm：足の高さ（両足とも）・重力の横の向き（胴の座標）の上限・待つのを延ばすのは長くてこれだけ（秒）
CLEAR_MAX = 12.0                # 蹴り出し・止まって蹴るのに寄るのがこれだけで終わらなければ、蹴る向きを替える
GATE_DEPTH = 0.15               # 立ち位置がゴールの線からこれより奥の時だけ、ポストの内側を通ってゴールの中へ入る
GATE_CLEAR = 0.45               # ゴールの中へ入る道（ポストの内側の線）は、ボールからこれだけ横に離れている
IN_GOAL_Y = 0.45 if "goal45" in FIX else 0.3                # その時の胴は、ポストからこれだけ内側
KEEPER_RANGE = AREA_D + 1.5     # キーパーは、自分のゴールの線からこれだけまでの遅いボールなら、エリアの外へ出ても蹴り出す（2026-11-24 に聞いて決めた）
WALL_BALL = 0.7                 # ボールが板からこれより近く、遅ければ、キッカーは助走をやめ、止まって蹴る（keeper1 で寄り、pass12 で蹴る。キーパーの蹴り出しと同じ）。
                                # 助走の方策は前へしか歩けず、ボールの後ろに走る場所がないと、回り込みが終わらなかった（隅のボールを 30 秒以上誰も蹴らない）
WALL_IN = 0.6                   # 止まって蹴る立ち位置と、そこへ寄る道は、板からこれだけ内側（0.45 m では隅のボールのまわりを回る間に板に当たって倒れた）
WALL_IN_MIN = 0.45
WALL_MAX = 8.0                  # 止まって蹴るのがこれだけで終わらなければ、いったんやめて回り込み直す
WALL_STAGE = 1.0                # 止まって蹴るのに替える所：ボールから競技場の内側へこれだけ。ここへ助走の方策で歩き、遅くなってから替える
SWITCH_D = 1.2                  # 待つ所・板のそばのボールの内側の所からこれだけの所で、前 0.6 m/s（助走の方策の学習の下限）に落とし、
SWITCH_V = 0.8                  # 胴がこれより遅くなったら keeper1 へ替える。替える時は、止まる所を胴の前 SWITCH_AHEAD に置いて SETTLE 秒そのまま
SWITCH_AHEAD = 0.4              # （助走の方策は前 0.6〜1.8 m/s でしか学習しておらず、待つ所で止まる・ゆっくり寄る指令で後ろへ倒れた。
                                # brake：keeper1 へ替える前に、助走の方策のまま速さの指令を 0 へ下げて勢いを落とす（足踏みで止まる練習をした shoot_brake1）
BRAKE_V, BRAKE_MAX = 0.25, 2.5  # 　胴がこれより遅くなったら keeper1 へ替える（長くてこれだけ）。止まる練習をした助走の方策（shoot_brake1）で使う
BRAKE_RAMP = 1.0                # 　速さの指令を 0 へ、これだけかけて少しずつ下げる（学習は 0.8〜1.2 秒）
LEAVE_V, LEAVE_MAX = 0.15, 1.0  # keeper1 から戻す前に、胴がこれより遅く足踏みも止まるまで待つ（長くてこれだけ）
LEAVE_YAW, LEAVE_TURN = 0.35, 3.0   # leave3：戻す前に、keeper1 のまま行く向き（ボール・待つ所）へこれより小さい差まで向き直る（長くてこれだけ）
SETTLE = 0.6                    #  替える試し：0.6 m/s で前に置くと 0/16 回倒れた。0.9 m/s では 6/16、止まる所を今の所に置くと 5/16）
DEF_WAIT = KEEPER_RANGE + 1.0   # ボールが自分のゴールの側のエリアの近くにある時、キッカーは自分のゴールの線からこれだけの所で待つ（相手のキッカーはエリアの
                                # すぐ外で待つので、同じ所に集まらない。味方のキーパーが蹴り出しに出てくる範囲の外）
THEIRS_X = 0.6                  # 相手の陣地の板のそばのボールとみなすのは、真ん中の線からこれだけ相手の側（真ん中の線の上のボールを、両方のキッカーが目の
                                # わずかなずれで相手の陣地と見て、78 秒誰も取りに行かなかった。種 3。真ん中の近くは両方が取りに行く）
OPP_UP = 0.45                   # 目で見た相手の体の塊の高さがこれより低ければ、倒れている
THEIRS_SEEN, THEIRS_D = 3.0, 3.0   # 相手に任せるのは、相手がボールからこれだけ以内にいるのを、これだけ前までに目で見た時
MINE_V = 2.5                    # これより速いボール（シュート）は、止まる所が味方のキーパーの範囲でも、任せずに動く
YIELD_D = 3.0                   # 相手の陣地の板のそばのボールでは、ボールから自分のゴールの向きへこれだけの所で待つ
                                # （1.8 m では、相手が寄る道の上で待っていて、ぶつかって 2 体とも 86 秒起き上がれなかった。種 1）
OPP_NEAR, OPP_SIDE = 1.0, 0.7   # 目で見た相手のロボットが、胴の前 OPP_NEAR・横 OPP_SIDE 以内なら、前へ進まずに横へよける
OPP_RUN = 0.7                   # 助走の途中でも、相手が前これより近ければ蹴るのをやめる（ぶつかって重なって倒れると、起き上がれなかった）
TURN_SAFE = 0.5                 # 回り込む・寄る間、回る指令がこれより強ければ、前の速さを VX_TURN − |wz|（下は 0.5 m/s）に、横歩きを ±0.1 m/s に抑える
VX_TURN = 1.6                   # （板の柵などで 1.4 m/s のまま 1.2 rad/s で回り、横歩き 0.3 m/s も重なって、自分から倒れた。どれも相手にも板にも触れていない）
SLOW_VX, SLOW_WZ = 0.6, 0.5     # 前の速さの指令が SLOW_VX より遅い時は、回る速さを ±SLOW_WZ・横歩きを ±SLOW_VY まで（方策の学習の範囲：前 0.6〜1.8 m/s・回る ±0.5 rad/s）
SLOW_VY = 0.2
RISE_STAND = 1.5 if "rise15" in FIX else 0.8               # 起き上がった後、keeper1 でその場に立つ時間
RISE_T, RISE_VX, RISE_WZ = 1.5, 0.7, 0.3   # 起き上がって立ち直ってから RISE_T 秒は、前 RISE_VX まで・横歩きなし・回る ±RISE_WZ まで
WALL_PREF = 0.5                 # wallnear：ゴールの向きからのずれ 1 rad を、歩く 0.5 m と同じに見る（前へ蹴るほうを少し選ぶ）
WALL_ROUND = 1.0                # wallnear：ボールより前にいて、斜め後ろを回らないといけない向きには、これを足す
WIDE_AIM = [0] +[s * a for a in range(15, 181, 15) for s in (1, -1)][:-1]   # 止まって蹴る向き：相手のゴールの向きから順に、後ろ向きまで
WAIT_OUT = 1.3                  # 待つ所：ボールのいちばん近いエリアの線から、外へこれだけ
AREA_KEEP = 0.6                 # キッカーの胴は、エリアの線からこれだけ外に保つ（これより近ければ外へ歩く。0.35 m では数 cm 越えて入った）
AREA_FENCE = 2.0                # エリアの線からこれより近い所では、エリアへ向かう速さ（横歩きも含む）を落とす（1.4 m・FENCE_K 1.5 では、走ってきた勢いで越えた）
OPP_WAIT = AREA_D + 1.8        # wait2：ボールが相手のエリアの中の時、相手のゴールの線からこれだけ前で待つ
WAIT_MARGIN = 1.0               # 待つ所は、どのエリアの線からもこれだけ外
FENCE_K = 1.0
MATCH_SECONDS = 120.0
GOAL_H = 1.5                    # ゴールの横木の高さ（A7。1.1 m ではロボットの頭が当たってゴールの中へ入れず、ゴールの線の上のボールをキーパーが後ろから
                                # 蹴れなかった。2026-11-25 に聞いて決めた。ボールは床を転がるので、得点の入り方は変わらない）
WALL_H = 1.2                    # 囲いの板の高さ（A7。30 cm ではロボットが板を越えて外へ倒れ、戻れなかった。2026-11-24 に聞いて決めた）
KO_D, KO_MAX = 2.0, 8.0         # キックオフ：蹴らない側のキッカーは、相手がボールに触れるまで（最長 KO_MAX 秒）、ボールから KO_D 以上離れて待つ
                                # （始めは種で決めたチーム、その後は点が入るたびに青と赤が交互に蹴る。2026-11-24 に聞いて決めた。
                                #  前は 2 体のキッカーが同時にボールへ向かい、ぶつかって倒れた）
KEEP_MAX, KEEP_D = 8.0, 2.0     # キーパーのキープ（A8）：8 秒まで。その間、敵はボールから KEEP_D 以内に入らない（2026-12-09 に聞いて決めた）
KEEP_V, KEEP_R = 0.5, 1.0       # 数え始める：ボールがエリアの中でこれより遅く、キーパーの胴がこれより近く、敵より近い
KEEP_V_END, KEEP_R_END = 1.0, 1.5   # 終わる：ボールがこれより速くなった（蹴り出した）・胴がこれより離れた（エリアの外へ出ても終わる）
KEEP_SPOT = (1.0, 4.0)          # 8 秒を超えた時の再開：ゴールの線から前・横 ±（ボールのあった側）
KEEP_MARGIN = 0.5               # キッカーは、キープの間・再開を待つ間、ボールから KEEP_D + これより遠くにいる
KEEP_LANE, KEEP_SEEN = 1.0, 2.0 # 待つ間、相手（目で KEEP_SEEN 秒以内に見た所）からボールへの線から、これより近ければ横へよける
                                # （待っていたキッカーに、ボールへ寄る相手のキッカーがぶつかって 2 体とも倒れた。8 秒を 1 秒にした種 2）
KEEPER_MODE = dict(pos="位置取り", save="セーブ", getup="起き上がる", stand="立て直す", clear="蹴り出す")
KICKER_MODE = dict(match.MODE_NAME, wait="エリアの外で待つ", ko_wait="相手のキックオフを待つ", keep_wait="相手のキーパーのキープを待つ", wall_go="板のそばのボールへ寄る", wall="止まって蹴る", search="歩きながら探す", str="ボールへまっすぐ寄る", detour="ボールの後ろへ回る", **{"yield": "相手が近いので、ボールとゴールの間で守る"})
MATE_HUE = {KICKER_B: match.OPP_HUE[scene.PREFIX_B], KICKER_R: match.OPP_HUE[""],   # 味方の色相（青の味方は青、赤の味方は赤。相手から見た相手の色）
            KEEPER_B: match.OPP_HUE[scene.PREFIX_B], KEEPER_R: match.OPP_HUE[""]}
MATE_MIN = 0.6                  # 味方とみなすのは、胴からこれより遠いもの（自分の腕・脚は近い）
for pre, (team, _) in ROLE.items():                                     # 4 体の色と名前（チームの色）
    match.TEAM.setdefault(pre, match.TEAM["" if team == "青" else scene.PREFIX_B])
    match.OPP_HUE.setdefault(pre, match.OPP_HUE["" if team == "青" else scene.PREFIX_B])


EYE2_AREA_M = 0.3               # eye2：相手のキーパーエリアからこれより内の候補は、相手のキーパーとして除く（チームの色が同じ。issue #7）
EYE2_TRACK = 1.5                # eye2：少し前に見た相手からこれより近い候補があれば、いちばん大きい塊より先にそれを選ぶ
EYE2_UP = 0.7                   # eye2：目で見た相手の塊の上の縁がこれより低ければ、倒れている
EYE2_LOW_T, EYE2_LOW_N = 0.3, 5 # eye2：倒れたとするのは、この秒数の間に上の縁がこれだけ以上見えて、すべて低かった時（1 回だけ低く見えても倒れたとしない）
EYE2_NO_TOP = 99.0              # eye2：上の縁が画像の端で切れて高さが分からない（倒れたかの判断に使わない）


def pick_opp(cands, gx, ax, last=None):
    """eye2：目で見たロボットの候補（Eyes.find_robots。大きい順）から、相手のキッカーを選ぶ。相手のキーパーエリア（ゴールの線 gx・競技場の側の向き ax）の
    中の候補は除く。last（少し前に見た相手の位置）があれば、その近くの候補を選ぶ。なければ、いちばん大きい塊。"""
    lim = np.array([scene.FIELD_X + scene.GOAL_D, scene.FIELD_Y])
    c = [q for q in cands if area_out(q[0][:2], gx, ax)[0] > EYE2_AREA_M and (np.abs(q[0][:2]) <= lim).all()]
    if not c:
        return None
    if last is not None:
        dist = [float(np.linalg.norm(q[0][:2] - last)) for q in c]
        i = int(np.argmin(dist))
        if dist[i] < EYE2_TRACK:
            return c[i]
    return c[0]


def area_out(p, gx, ax):
    """キーパーエリアの外への距離（中なら負）と、いちばん近い線から外への向き。ゴールの中（線の後ろ）は、前の線から外へ出す。"""
    u, y = (p[0] - gx) * ax, p[1]
    du, dy = u - AREA_D, abs(y) - AREA_W                                # 前の線・横の線から外への距離
    if du <= 0 and dy <= 0:                                             # 中
        if -du < -dy:
            return float(du), np.array([ax, 0.0])
        return float(dy), np.array([0.0, 1.0 if y >= 0 else -1.0])
    o = np.array([max(du, 0.0) * ax, max(dy, 0.0) * (1.0 if y >= 0 else -1.0)])
    dist = float(np.linalg.norm(o))
    return dist, o / dist


def in_area(p, gx, ax, r=0.0):
    u = (p[0] - gx) * ax
    return -r <= u <= AREA_D + r and abs(p[1]) <= AREA_W + r


SEARCH_T = 1.5                  # キッカーが、両目でボールの位置を測れないままこれだけ経てば、歩きながら回って探す（待つ・板のそばへ寄る間も）
SEARCH_VX = 0.6                 # その時の前の速さ（助走の方策の学習の範囲の下限）。回る速さは ±SLOW_WZ（学習の範囲の上限）。
                                # （止まってから keeper1 でその場で回ると、止まる指令（前 0）の間に後ろへ倒れるのをくり返した。種 1〜8 で何にも触れない転倒 10 → 58 回）
                                # （前は 0.3 m/s で回る指令を 0.5 rad/s に抑えていて、待つ・板のそばへ寄る間は探さず、古い位置を見たまま 30 秒以上動かなかった）
PASS_SEEN = 8.0                 # キーパーがパスを出すのは、味方のキッカーをこれだけ前までに目で見た時（味方はボールがキーパーの範囲にある間は立って待っている。2 秒では、キーパーの目に味方が入らずパスにならなかった）
PASS_D = (2.0, 9.0)             # パスを出す味方までの距離
PASS_V = (2.0, 5.0)             # パスの速さ（pass12 の学習の範囲 1.5〜6.5 m/s の中）。味方の所で止まる速さ
AIM_AREA = 0.8                  # 助走の点（ボールの後ろ）は、キーパーエリアからこれだけ外
CONE = np.radians(float(os.environ.get("M1_CONE", 45)))   # cone：今いる側からボールへの向きが、ゴールへの向きからこれ以内なら、回り込まずにその向きで蹴る。
                                # 外なら、この幅の端の向きで蹴る（回り込む量を減らす）。いつもゴールの真ん中へ向けて、ボールの後ろへ回り込んでいた
DIAG_KICK = os.environ.get("M1_DIAG_KICK", "kick_ang4")   # diag：キッカーの止まって蹴る方策（斜めに蹴れる。板のそばのボールもこれで、斜めにせずに蹴る）
DIAG_BX = float(os.environ.get("M1_DIAG_BX", 0.38))     # diag：蹴る時の胴からボールまでの間合い（1 体の試験で 0.30 より速く、ずれも小さかった。bx38_kick_ang4）
DIAG_MIN, DIAG_ANG = np.radians(10), np.radians(float(os.environ.get("M1_DIAG_ANG", 40)))   # diag：寄ってきた向き（今いる所からボールへ）とゴールへの向きの差が
                                # この間なら、回り込まずに止まって、その向きのまま斜めに蹴る（学習は 0〜46°。差が小さければ助走で蹴る）
DIAG_MAX = np.radians(46)       # diag：寄る間にボールが動いて決め直す時、差がこれより大きくなったら斜めにしない
DIAG_START_V = float(os.environ.get("M1_DIAG_START_V", 0.6))   # diagslow：胴がこれより遅くなってから蹴ると決める（試合では keeper1 で寄る勢いのまま 1〜1.5 m/s で
                                # 蹴り始めて倒れた。学習は歩く速さ 0〜0.8 m/s。diag1 の種 1・2・5）
DIAG_LIM = float(os.environ.get("M1_DIAG_LIM", 0.3))   # diaglim：立ち位置へ寄る時、keeper1 の目標を今の所からこれだけ以内にする（ゆっくり寄る）
DIAG_R, DIAG_NEAR, DIAG_KEEP = 2.5, 1.0, 0.6
FWD_V = 0.3                     # fwd：これより遅いボールは、回り込まずに、今いる所からボールへの向き（前）のまま助走で蹴る（後ろへ蹴り出してもよい。板のそばのボールも。
                                # 2026-12-06 に言われた）。その向きが自分のゴールの口へ向かう時は、味方のキーパーへ蹴る（目で最後に見た所。見たことがなければ自分のゴールの前）
FWD_KEEP = 1.0                  # fwd：キーパーを見たことがない時に蹴る所（自分のゴールの線からこれだけ前の真ん中）
FWD_SEEN, FWD_GLANCE, FWD_REGLANCE = 3.0, 0.8, 5.0   # fwd：キーパーへ蹴る時、キーパーを FWD_SEEN 秒より前から見ていなければ、首をキーパーのいる所へ向けて
                                # ちらっと見る（見えるか FWD_GLANCE 秒まで。ボールを SEARCH_T 秒見ないと探し始めるので、それより短く）。見直すのは FWD_REGLANCE 秒あけて
FACE_V = 1.0                    # face：fwd で前に蹴るボールの速さの上限（転がっている間からボールの方を向いて寄る。0.3 m/s では、止まった時に胴がボールから
                                # 100〜170° それて、助走の方策で回れる遅さ（±0.5 rad/s）でその場で回っていた。fwd1 の種 3・4・6）
FACE_VX = 0.6                   # face：ボールの方へ向き直る間の前の速さ（これより遅いと、回る速さが ±0.5 rad/s に抑えられる）
FACE_NEAR_V = 0.8               # face：ボールから 1.6 m より近くでは、寄る速さをこれまでにする（助走を始める前にボールに当たらないように）
PUSH_D, PUSH_YAW = 0.8, np.radians(35)   # face：ボールがこれより近く（短い助走でも蹴れない）、胴の前 ±PUSH_YAW にあれば、そのまま歩いてボールを前へ押し出す
BEND = np.radians(25)           # bend：前の向きから、ゴールの狙う所の側へこれだけまで曲げて蹴る（2026-12-07 に言われた「前に蹴るのはいいけど、ゴールから外れている」）
BEND_LAT = 0.4                  # bend：曲げた蹴る線から今いる所までの横のずれがこれ以内になるだけ曲げる（助走を始められる横のずれは 0.45 m）
BEND_FAR, BEND_BACK = 2.6, 2.0  # bend：ボールまでこれより遠ければ、全部曲げた線の上の、ボールから BEND_BACK 後ろの点へ歩く（走りながら線に乗る）
YIELD_NEAR, YIELD_GAP = 0.9, 0.4   # yield：目で見た相手のキッカー（立っている）がボールからこれより近く、自分より YIELD_GAP 以上近ければ、ぶつかりに行かずに待つ
YIELD_WAIT, YIELD_MAX = 1.5, 4.0   # yield：ボールから自分のゴールの向きへこれだけの所で待つ。待つのはこれだけまで（相手が蹴らなければ取りに行く）
YIELD_V = 0.5                   # yield：これより速いボール（相手が蹴った）は待たない
CFWD_BOX = 0.5                  # cfwd：キーパーは、自分のゴールの前（エリアの奥行き + これ・ポストから外へこれ）を横切る向きには蹴り出さない
OWN_M = 0.8                     # ownaim：キッカーも、自分のゴールの口（ポストからこれだけ外まで）へ向かう向きには蹴らない
                                # （キッカーには向きの制限がなく、止まって蹴るボールが自分のゴールへ入った。v27cS・diag4 の種 1〜48 で 2・2 回。
                                #   後ろ向きまで試す・寄るのが一番短い向きを選ぶ（wallnear）ので、自分のゴールの向きも選んでいた）   # diag：ボールまでがこの間で始める。止まる間はこれまで近くても続ける
RAY_HOLD = 0.8                  # 片目でだけ見えたボールの向きへ、これだけの間は首を向け続ける
RAY_STALE = 1.0
RAY_TRY, RAY_BAN = 1.5, 3.0
SEARCH_NEAR = 1.0               # search2：探す時の行き先（最後に見たボールの所・競技場の真ん中）にこれだけ近づいたら、その場で歩きながら回る
SEARCH_GO_V = 1.0               # search2：行き先へ歩く速さの上限
SEARCH_TURN = 2 * np.pi / SLOW_WZ  # search2：回っても見つからなければ、これだけで真ん中へ行く（1 周の時間）
SEARCH_WZ = 0.4                # search3：keeper1 でその場で回る速さ（rad/s。keeper1 の学習の範囲 ±0.5）
SEARCH_SETTLE = 1.0             # search3：keeper1 に替えてから回り始めるまで
SEARCH_OUT_MAX = 3.0            # searchout：エリアの線から離れるのを待つのは、これだけまで
SEARCH_IN = 1.2                 # search2：行き先は、板・キーパーエリアの線からこれだけ内・外（前の探し方は板に沿って隅へ入り、見つけられずに 45 秒立っていた。種 3）
FORGET = 4.0                    # カルマンフィルタの位置がこれより古ければ捨てて、見失ったとして探す（目がボールでない物を片目でときどきボールと見て、
                                # 「見えた」の時刻だけが新しくなり、10 秒以上前の位置のまま、本物から 5 m 離れた所を歩き回った。種 6）


def forget_stale(pl, d):
    kf = pl.kf
    if kf.x is not None and kf.t_obs is not None and d.time - kf.t_obs > FORGET:
        kf.x = None                 # カルマンフィルタの位置がこれより古ければ、片目で見えた向きを信じて首を向ける


def ray_neck(pl, d):
    """カルマンフィルタにまだ位置がない時、片目でだけ見えたボールの向き（光線）へ首を向けて、画像の真ん中に入れる。
    すぐ前（0.8 m）のボールが画像の端で切れて距離を測れず、首は決まった探し方で振るだけで、キーパーが 22 秒蹴り出さなかった（種 4）。
    首を動かしたら True。"""
    s_ = pl.seen
    stale = pl.kf.x is None or pl.kf.t_obs is None or d.time - pl.kf.t_obs > RAY_STALE   # 位置がない・古い（ゴールの中の古い位置のまま 60 秒、前 0.8 m のボールを測れなかった。種 1）
    banned = d.time < getattr(pl, "ray_ban", -9.0)
    if stale and not banned and s_ is not None and s_.get("ray") is not None:
        cam, r = d.cam_xpos[pl.eyes.cam["left_eye"]], s_["ray"]
        pl.ray_pt = (float(d.time), cam + ((scene.BALL_R - cam[2]) / r[2] * r if r[2] < -0.05 else 3.0 * r))
    rp = getattr(pl, "ray_pt", None)
    if not stale or banned or rp is None or d.time - rp[0] > RAY_HOLD:
        pl.ray_t0 = None
        return False
    if getattr(pl, "ray_t0", None) is None:
        pl.ray_t0 = float(d.time)
    if d.time - pl.ray_t0 > RAY_TRY:                                    # 片目の向きへ首を向けても両目で測れない：ボールでない物（相手の赤い体など）と見て、
        pl.ray_ban, pl.ray_t0, pl.ray_pt = float(d.time) + RAY_BAN, None, None   # しばらく追わずに首を振る（隅で 34 秒、首がその向きのまま探し続けた。種 2）
        return False
    need = np.array(neck_ik(d, pl.m, rp[1], pl.prefix))
    goal = np.array([np.clip(need[0], *scene.NECK_YAW_RANGE), np.clip(need[1], *scene.NECK_PITCH_RANGE)])
    pl.neck = pl.neck + np.clip(goal - pl.neck, -NECK_SPEED / FPS, NECK_SPEED / FPS)
    d.ctrl[pl.a_yaw], d.ctrl[pl.a_pitch] = pl.neck
    return True


def scan_neck(pl, d):
    """首：ボールが見えていればその所へ、見えなければ左右に振る（match.Player.look_around と同じ）。ただし振る時の下向きを 0〜0.8 rad にする
    （前は 0.4〜1.1 rad で、画像の上の端が水平より少し下までしか入らず、6 m より遠いボールが見えなかった）。"""
    t_obs = pl.kf.t_obs if pl.kf.t_obs is not None else 0.0
    if d.time - t_obs > 0.8 or pl.kf.x is None:                         # 振る時刻は、両目で測れた時から数える（片目に映ったボールでない物で
        st_ = d.time - t_obs - 0.8                                      #  数え直すと、首が真ん中のまま振れなかった）
        goal = np.array([1.45 * np.sin(3.0 * st_), 0.4 - 0.4 * np.cos(1.2 * st_)])
        pl.neck = pl.neck + np.clip(goal - pl.neck, -NECK_SPEED / FPS, NECK_SPEED / FPS)
        d.ctrl[pl.a_yaw], d.ctrl[pl.a_pitch] = pl.neck
    else:
        match.Player.look_around(pl, d)


def see_mate(pl, d):
    """味方のロボット（自分のチームの色の一番大きい塊）の位置を目で測る（Eyes.find_robot を味方の色相で使う）。自分の腕・脚が映ったものは、近すぎるので除く。"""
    s_ = pl.seen
    if s_ is None or "imgs" not in s_:
        return
    hue = pl.eyes.opp_hue
    pl.eyes.opp_hue = MATE_HUE[pl.prefix]
    q = pl.eyes.find_robot(d, s_["imgs"])
    pl.eyes.opp_hue = hue
    if q is not None and pl.plausible(q * [1, 1, 0]) and float(np.linalg.norm(q[:2] - pl.pos(d))) > MATE_MIN:
        pl.mate_p, pl.mate_t = q[:2].copy(), float(d.time)


def d_now(pl):
    return float(pl.d_now.time) if getattr(pl, "d_now", None) is not None else 0.0


def search_target(q):
    """search2：探す時の行き先。最後に見たボールの所を、板とキーパーエリアから SEARCH_IN 離した点。"""
    w = np.clip(np.asarray(q, float), -np.array([scene.FIELD_X, scene.FIELD_Y]) + SEARCH_IN, np.array([scene.FIELD_X, scene.FIELD_Y]) - SEARCH_IN)
    for gx, ax in AREAS:
        dw, nw = area_out(w, gx, ax)
        if dw < SEARCH_IN:
            w = w + nw * (SEARCH_IN - dw)
    return w


def lost(pl, d):
    """両目でボールの位置を SEARCH_T より長く測れていない。"""
    kf = pl.kf
    return kf.x is None or kf.t_obs is None or d.time - kf.t_obs > SEARCH_T


def to_own(b, a, gx, ax, m):
    """b から向き a へ蹴ると、自分のゴール（線の x が gx、相手のゴールの向きが ax）の口（ポストから m 外まで）へ向かうか。"""
    u = np.array([np.cos(a), np.sin(a)])
    if u[0] * ax > -0.05:
        return False
    return abs(b[1] + (gx - b[0]) / u[0] * u[1]) <= scene.GOAL_Y + m


def wall_ball(b):
    """ボールが板のそば（ゴールの口の前は除く）か。"""
    return scene.FIELD_Y - abs(b[1]) < WALL_BALL or (scene.FIELD_X - abs(b[0]) < WALL_BALL and abs(b[1]) > scene.GOAL_Y + 0.3)


def in_field(p, margin):
    return abs(p[0]) <= scene.FIELD_X - margin and abs(p[1]) <= scene.FIELD_Y - margin


def keeper_zone(b, gx, ax):
    """キーパーが蹴り出しに行くボールの範囲：ゴールの線から KEEPER_RANGE まで。板のそばは除く（キーパーが板のそばの隅のボールへ行き、
    キッカー 2 体と重なって倒れ、50 秒以上起き上がれなかった。板のそばはキッカーが止まって蹴る）。"""
    return (in_area(b, gx, ax) or -LINE_IN_GOAL <= (b[0] - gx) * ax <= 0.0 and abs(b[1]) < scene.GOAL_Y
            or area_out(b, gx, ax)[0] < BALL_NEAR + 0.1                # キッカーが取りに行かない、エリアのすぐ外も（板のそばでも。種 5 で 25 秒誰も蹴らなかった）
            or (0.0 <= (b[0] - gx) * ax <= KEEPER_RANGE and in_field(b, 0.0) and not wall_ball(b)))   # エリアの中は板のそばでも蹴り出す（種 3 で 23 秒誰も蹴らなかった）


class FieldClearer(clear.Clearer):
    """キーパーの蹴り出し（clear.Clearer）を、エリアの外でも使えるようにしたもの。
    zone(p)：蹴りに行くボールの範囲。立ち位置は競技場の中（板から WALL_IN）で、kicker なら両方のキーパーエリアの外。
    蹴る向きは、相手のゴールの向きから順に、後ろ向きまで全部を試す（隅のボールは板へ蹴って跳ね返らせる）。"""

    def __init__(self, m, eye, goal_x, attack_x, prefix, zone, kicker, kick=None, bx=None):
        super().__init__(m, eye, goal_x, attack_x, AREA_D, AREA_W, prefix, kick=kick, bx=bx)
        self.zone, self.kicker = zone, kicker
        self.diag = None                                                # diag：胴の向き（寄ってきた向き）。斜めに蹴る時だけ
        if kicker:                                                      # 寄って蹴る方策（CLEAR_APP）はキーパーだけ
            self.app = None
        if kicker and KICKER_K1 != "keeper1":                          # キッカーだけ、止まる・待つ方策を替える（キーパーは keeper1 のまま）
            self.walk = keeper.KeeperController(m, KICKER_K1, prefix)
            self.walk.engage()

    def in_area(self, p, margin=0.0):
        return self.zone(p)

    def in_goal(self, S):
        """キーパーが入ってよい、自分のゴールの中の所か（横木は 1.5 m なので頭が当たらない）。"""
        u = (S[0] - self.gx) * self.ax
        return not self.kicker and -IN_GOAL_MAX <= u < WALL_IN and abs(S[1]) <= scene.GOAL_Y - IN_GOAL_Y

    def stand_ok(self, S, wall_in=WALL_IN):
        if self.in_goal(S):
            return True
        if not in_field(S, wall_in):
            return False
        return not (self.kicker and any(in_area(S, gx, ax, AREA_KEEP) for gx, ax in AREAS))

    def clip_area(self, w):
        lim = np.array([scene.FIELD_X, scene.FIELD_Y]) - WALL_IN
        u = (w[0] - self.gx) * self.ax
        if not self.kicker and (abs(w[1]) <= scene.GOAL_Y - IN_GOAL_Y and u < WALL_IN or u < 0.0 and abs(w[1]) < scene.GOAL_Y + 1.0):
            # 自分のゴールの口の前・中：中へ IN_GOAL_MAX まで、ポストから IN_GOAL_Y 内側（ゴールの線の後ろの、口の横の点は口の中へ寄せる。
            # 前は競技場の中へ戻していて、ゴールの線の上のボールの後ろへ回れず止まった）
            yl = scene.GOAL_Y - IN_GOAL_Y if u < 0.0 else scene.FIELD_Y - WALL_IN
            return np.array([self.gx + self.ax * max(u, -IN_GOAL_MAX), float(np.clip(w[1], -yl, yl))])
        return np.clip(w, -lim, lim)

    def plan(self, b, p):
        a, s_ = self.plan_(b, p)
        self.vt = clear.VT
        e = self.eye
        if "pass" in FIX and not self.kicker and d_now(e) - e.mate_t < PASS_SEEN:            # 味方のキッカーへのパスなら、そこで止まる速さで蹴る
            m_ = e.mate_p - b
            dm = float(np.linalg.norm(m_))
            if abs(wrap(a - float(np.arctan2(m_[1], m_[0])))) < np.radians(20):
                ux = float(np.cos(a)) * self.ax                        # 転がる距離：味方の 0.5 m 先で、しかもキーパーの範囲の外まで
                need = (KEEPER_RANGE + 0.5 - (b[0] - self.gx) * self.ax) / max(ux, 0.2)   # （弱いパスがキーパーの範囲で止まり、キーパーがまた追いかけて、
                L = max(dm + 0.5, need)                                                   #  受けに来た味方とぶつかった）
                self.vt = float(np.clip(np.sqrt(2 * scene.ROLL_DECEL * L), PASS_V[0], PASS_V[1]))
        return a, s_

    def plan_(self, b, p):
        y0 = self.eye.aim_y if (self.kicker and "diagaim" in FIX) else 0.0   # diagaim：キッカーは止まって・斜めに蹴る時も、助走と同じ狙う所（ゴールの線の上の横 ±AIM_Y）へ
        a0 = float(np.arctan2(y0 - b[1], -self.gx - b[0])) + getattr(self, "shift", 0.0)   # （ゴールの真ん中を狙い、キーパーの正面へ飛んで止められた。diag4 の種 1〜48：
        e = self.eye                                                                      #  斜めの蹴りの通る横の位置は中央値 0.36 m、助走は 0.72 m）
        self.ang = 0.0
        if self.kicker and self.diag is not None:                       # diag：胴は寄ってきた向きのまま、狙いはゴールの真ん中（diagaim では狙う所）。蹴る足は、内側へ蹴れる方
            ang = wrap(a0 - self.diag)
            if abs(ang) <= DIAG_MAX and self.stand_ok(self.spot(b, self.diag, 0 if ang < 0 else 1)):
                self.ang = ang
                return a0, (0 if ang < 0 else 1)
        if "pass" in FIX and not self.kicker and d_now(e) - e.mate_t < PASS_SEEN:   # キーパー：味方のキッカーが見えていれば、そこへパスを出す（相手のゴールへ蹴って
            m_ = e.mate_p - b                                               #  外すより、味方がつないでシュートする。2026-11-25 に言われた）
            if (PASS_D[0] <= float(np.linalg.norm(m_)) <= PASS_D[1] and (e.mate_p[0] - b[0]) * self.ax > 0.5
                    and (e.mate_p[0] - self.gx) * self.ax > KEEPER_RANGE + 0.5):   # 味方がキーパーの範囲の外にいる時だけ
                a0 = float(np.arctan2(m_[1], m_[0])) + getattr(self, "shift", 0.0)
        if self.kicker and "wallnear" in FIX and getattr(e, "d_now", None) is not None:
            yaw = yaw_of(e.d_now, e.trunk)
            for wall_in in (WALL_IN, WALL_IN_MIN):                      # wallnear：立てる向きのうち、寄るのが一番短いもの（歩く距離 + 回る角度 + ゴールの向きからのずれ）
                best = None                                             # （いつもゴールの向きに一番近い向きを選び、隅のボールのまわりを keeper1 で回って寄るのに
                for da in np.radians(WIDE_AIM):                         #  中央値 4.5 秒かかっていた。v27c の種 1〜48）
                    a = a0 + da
                    if not self.aim_ok(b, a):
                        continue
                    u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
                    side = 0 if (p - b) @ n < 0 else 1
                    for s in (side, 1 - side):
                        S = self.spot(b, a, s)
                        if self.stand_ok(S, wall_in):
                            cost = (float(np.linalg.norm(S - p)) + abs(wrap(a - yaw)) + WALL_PREF * abs(da)
                                    + (WALL_ROUND if (p - b) @ u > clear.GO_ROUND[1] else 0.0))
                            if best is None or cost < best[0]:
                                best = (cost, a, s)
                            break
                if best is not None:
                    return best[1], best[2]
        order = [(w_, da) for w_ in (WALL_IN, WALL_IN_MIN) for da in np.radians(WIDE_AIM)]
        if "cfwd" in FIX and not self.kicker:                           # cfwd：キーパーは、向きを広げる前に、板から WALL_IN_MIN までの立ち位置を試す
            order = [(w_, da) for da in np.radians(WIDE_AIM) for w_ in (WALL_IN, WALL_IN_MIN)]   # （隅のボールで、前へ蹴る立ち位置が板から 0.6 m とれず、横へ蹴っていた）
        for wall_in, da in order:                                       # 板から WALL_IN の立ち位置がなければ、WALL_IN_MIN まで近づけて探す
            a = a0 + da                                                 # （板と板の隅のボールで立ち位置が見つからず、75 秒そのままだった。種 5）
            n = np.array([-np.sin(a), np.cos(a)])
            side = 0 if (p - b) @ n < 0 else 1
            if not self.aim_ok(b, a):
                continue
            for s in (side, 1 - side):
                S = self.spot(b, a, s)
                if self.stand_ok(S, wall_in) and self.gate_ok(b, S):
                    return a, s
        return a0, 0

    def kick_step(self, d, b):
        """蹴る 1 歩：蹴ったボールの速さの目標（pass12 の観測）を、パスの時は短くする。"""
        vt0, clear.VT = clear.VT, getattr(self, "vt", clear.VT)
        try:
            super().kick_step(d, b)
        finally:
            clear.VT = vt0

    def aim_ok(self, b, a):
        """キーパーは、自分のゴールの口へ向かう向きには蹴らない（後ろ向きまで試すので、自分のゴールへ蹴り込むおそれがあった）。"""
        if self.kicker:
            return "ownaim" not in FIX or not to_own(b, a, self.gx, self.ax, OWN_M)
        if "cfwd" in FIX and self.cross_own(b, a):
            return False
        return not to_own(b, a, self.gx, self.ax, 0.5)

    def cross_own(self, b, a):
        """cfwd：蹴ったボールが、自分のゴールの前（エリアの奥行き + CFWD_BOX、ポストから CFWD_BOX 外まで）を通るか。
        ボールがもうその中なら、ゴールから離れる側（ゴールへの向きから 60° より外）へ蹴る時だけ通らないとみなす
        （隅のボールを、自分のゴールの前を横切る向き（−106° など）に蹴っていた。fwd1 の種 6）。"""
        u = np.array([np.cos(a), np.sin(a)])
        inside = lambda q: 0.0 <= (q[0] - self.gx) * self.ax <= AREA_D + CFWD_BOX and abs(q[1]) <= scene.GOAL_Y + CFWD_BOX
        if inside(b):
            return u[0] * self.ax < 0.5
        return any(inside(b + t * u) for t in np.arange(0.25, 6.01, 0.25))

    def gate(self, b, S):
        """ゴールの中の立ち位置へ入る道：立ち位置の側のポストの内側の線（y = gate）。"""
        return (1.0 if S[1] >= b[1] else -1.0) * (scene.GOAL_Y - IN_GOAL_Y)

    def gate_ok(self, b, S):
        """ゴールの中の立ち位置は、入る道がボールから GATE_CLEAR 離れている時だけ（ボールのそばを通って押し込み、自分のゴールへ入れた）。"""
        return self.kicker or (S[0] - self.gx) * self.ax >= -GATE_DEPTH or abs(self.gate(b, S) - b[1]) >= GATE_CLEAR

    def step(self, d):
        """ゴールの中の立ち位置へは、ボールから離れた側のポストの内側を通って、後ろ向きに入る（ボールに触れずに後ろへ回る）。それ以外は clear.Clearer と同じ。"""
        kf = self.eye.kf
        if "clearmax" not in FIX:
            pass
        elif self.mode != "approach":
            self.t_app = None
        elif getattr(self, "t_app", None) is None:
            self.t_app = float(d.time)
        elif d.time - self.t_app > CLEAR_MAX:                           # 寄るのが終わらない：蹴る向きを 45° 替えて寄り直す
            self.shift = wrap(getattr(self, "shift", 0.0) + np.radians(45))   # （ポストに腕が当たったまま 85 秒動かなかった。種 12）
            self.plan_b, self.behind, self.t_app = None, False, float(d.time)
            self.log.setdefault("shifts", []).append(round(float(d.time), 2))
        if self.mode == "after":
            self.shift = 0.0
        if self.kicker or self.mode != "approach" or kf.x is None or d.time - self.eye.last_seen > clear.LOST:
            return super().step(d)
        b = kf.x[:2].copy()
        p, yaw = self.walk.pose(d)
        if self.app_ready(b, p):                                        # 寄って蹴る方策に替えられる（clear.Clearer.step で替える）
            return super().step(d)
        if self.plan_b is None or np.linalg.norm(b - self.plan_b) > 0.10:
            self.a, self.side = self.plan(b, p)
            self.plan_b = b.copy()
        S = self.spot(self.plan_b, self.a, self.side)
        if (S[0] - self.gx) * self.ax >= -GATE_DEPTH:                  # 立ち位置がゴールの線のすぐ後ろまで：前から寄れる（いつもの寄り方）
            return super().step(d)                                      # （ポストの内側を通る道へ行き、ポストの横で 47 秒止まった。種 8）
        yc = self.gate(self.plan_b, S)
        u = np.array([np.cos(self.a), np.sin(self.a)])
        if (p - b) @ u < -0.3 or (p[0] - self.gx) * self.ax < -0.1:      # もうボールの後ろ・ゴールの中：立ち位置へ
            w, self.behind = S, True
        else:                                                           # まだゴールの外：口の前の点 → ポストの内側を後ろへ
            if abs(p[1] - yc) > 0.25 or (p[0] - self.gx) * self.ax > 0.9:
                w = self.avoid(p, b, np.array([self.gx + self.ax * 0.7, yc]))
            else:
                w = np.array([self.gx - self.ax * (IN_GOAL_MAX - 0.05), yc])
            self.behind = False
        self.go(d, w, self.a)
        self.walk.act_step(d)
        r = self.walk.rel(d)
        if self.behind and np.linalg.norm(r[:2]) < clear.REACH_D and abs(r[2]) < clear.REACH_YAW and kf.speed() < 0.1:
            self.start_kick(d)


def body_state(pl, d):
    """胴の高さ・重力の向き（胴の座標）・胴の速さと回る速さ（胴の座標）・関節の速さ・関節の角度（立った姿勢から）・両足の高さ。"""
    R = d.xmat[pl.trunk].reshape(3, 3)
    v0, c = pl.v0, pl.ctl
    return dict(h=round(float(d.qpos[pl.q0 + 2]), 3), g=np.round(R.T @ np.array([0.0, 0.0, -1.0]), 3).tolist(),
                v=np.round(R.T @ d.qvel[v0:v0 + 3], 3).tolist(), w=np.round(d.qvel[v0 + 3:v0 + 6], 3).tolist(),
                jv=round(float(np.linalg.norm(d.qvel[c.dadr])), 2), jp=np.round(d.qpos[c.qadr] - c.ctrl0, 3).tolist(),
                fz=[round(float(d.xpos[f][2]), 3) for f in pl.feet])


class Kicker(match.Player):
    """キッカー：match.Player に、キーパーエリアに入らない決まり（A5）を足したもの。"""

    ko_wait = False                                                     # 相手のキックオフを待っている

    leave_t = None                                                      # keeper1 で待つのをやめて、止まるのを待っている
    mate_p, mate_t = np.zeros(2), -9.0                                  # 目で見た味方のロボット（最後に見えた所と時刻）
    opp_z = 0.7                                                         # 目で見た相手の体（チームの色の塊）の高さ。低ければ倒れている
    held = False                                                        # keeper1 で立って待っている（待つ・キックオフを待つ）
    wait_ok = True                                                      # held が、待つ所の近くで keeper1 に替えたもの（search3 で止まったままなら False）
    far_t = None                                                        # leave2：待つ所が遠い。keeper1 でその場に止まってから助走の方策へ戻している（始めた時刻）
    t_stood, stand_k1 = None, False                                     # 起き上がり：立てた時刻・keeper1 で立っている
    getup_alt = None                                                    # 起き上がれない時に替える、もう 1 つの起き上がりの方策（キーパーの方策。v26 からはキッカーと同じ getup_k3 で、始めからやり直す）
    t_switch = -9.0
    a_lock = None                                                       # cone：回り込みで最後に決めた蹴る向き（走り出したらこのまま）
    d_now = None
    t_brake = None                                                     # brake：勢いを落としている（落とし始めた時刻）
    sw_open = None                                                      # 記録中の替えた瞬間（M1_SWLOG）
    fwd_a, fwd_kind = 0.0, None                                         # fwd：決めた蹴る向きと、その種類（前・戻す）。fwd で決めていなければ None
    glance_t0 = -9.0                                                    # fwd：キーパーをちらっと見始めた時刻
    bend_full = 0.0                                                     # bend：全部曲げた時の蹴る向き（遠い時に歩く線）
    yield_t0 = None                                                     # yield：相手に譲って待ち始めた時刻

    def calm(self, d, t0):
        """keeper1 から助走の方策へ戻してよいか（calm）：両足が着いて横に傾いていない。t0 から CALM_MAX 秒たったら待たない。"""
        if "calm" not in FIX or d.time - t0 > CALM_MAX:
            return True
        roll = -float(d.xmat[self.trunk][7])                            # 重力の向き（胴の座標）の横の成分
        return max(float(d.xpos[f][2]) for f in self.feet) < CALM_FZ and abs(roll) < CALM_ROLL

    def sw(self, d, kind):
        """方策を替えた瞬間を記録する（M1_SWLOG）。"""
        if not SWLOG:
            return
        if not hasattr(self, "qidx"):                                    # このロボットの関節（自由関節を含む）の qpos・qvel の番地
            m = self.m
            js = [j for j in range(m.njnt) if m.body_rootid[m.jnt_bodyid[j]] == m.body_rootid[self.trunk]]
            self.qidx = np.concatenate([np.arange(m.jnt_qposadr[j], m.jnt_qposadr[j] + (7 if m.jnt_type[j] == 0 else 1)) for j in js])
            self.vidx = np.concatenate([np.arange(m.jnt_dofadr[j], m.jnt_dofadr[j] + (6 if m.jnt_type[j] == 0 else 1)) for j in js])
        w = self.cl.walk
        self.sw_open = dict(t=round(float(d.time), 2), kind=kind, mode=self.mode, s=body_state(self, d), after=[],
                            qpos=np.round(d.qpos[self.qidx], 5).tolist(), qvel=np.round(d.qvel[self.vidx], 5).tolist(),
                            cmd=np.round(self.ctl.cmd, 3).tolist(),
                            shoot=dict(last_act=np.round(self.ctl.last_act, 5).tolist(), phase=round(float(self.ctl.phase), 5)),   # 助走の方策の前の出力・位相
                            k1=dict(last_act=np.round(w.last_act, 5).tolist(), phase=round(float(w.phase), 5), gait=float(w.gait),  # keeper1 の前の出力・位相・足踏み・目標
                                    rel=np.round(w.rel(d), 4).tolist() if w.target is not None else None))
        self.log.setdefault("sw", []).append(self.sw_open)

    def think(self, d):
        self.d_now = d
        if self.rise(d):
            return
        before = self.mode
        self.unhold_if(d)
        self.think_(d)
        self.unhold_if(d)
        if before == "stand" and self.mode not in ("stand", "getup", "down") and not self.held:
            self.vxy_prev = np.array([SEARCH_VX, 0.0])                  # 立ち直った後も、前 0.6 m/s から（遅い指令から上げていかない）

    def rise(self, d):
        """起き上がりから立つまで（keeper_brain と同じ渡し方）：立てた後も起き上がりの方策を GETUP_HOLD 秒、胴が遅くなるまで（長くて HAND_MAX 秒）続け、
        keeper1 でその場に RISE_STAND 秒立ってから、助走の方策へ前 0.6 m/s で戻す。扱ったら True。
        （立てた瞬間に助走の方策の指令 0 へ替えると、まだ勢いが残っていて倒れ直した。getup_k3 に替えた後に、起きる・倒れるを 8 回くり返した。種 6）"""
        if self.mode == "getup":
            self.see(d)
            if self.kf.x is not None:
                self.look_around(d)
            up = d.qpos[self.q0 + 2] > 0.58 and float(d.xmat[self.trunk][8]) > 0.9 and np.linalg.norm(d.qvel[self.v0:self.v0 + 3]) < 1.2
            if self.t_stood is None and up:
                self.t_stood = float(d.time)
                self.log["getups"].append(round(float(d.time - self.t_getup), 2))
            if self.t_stood is not None:
                slow = np.linalg.norm(d.qvel[self.v0:self.v0 + 2]) < kb.HAND_V
                if d.time - self.t_stood >= kb.GETUP_HOLD and (slow or d.time - self.t_stood >= kb.HAND_MAX):
                    w = self.cl.walk
                    w.reset()
                    p, yaw = w.pose(d)
                    w.set_target(p[0], p[1], yaw)
                    self.mode, self.t_up, self.t_stood, self.stand_k1 = "stand", float(d.time), None, True
                    self.sw(d, "getup>k1")
            return True
        if self.mode == "stand" and self.stand_k1:
            self.see(d)
            if self.kf.x is not None:
                self.look_around(d)
            w = self.cl.walk
            p, yaw = w.pose(d)
            for gx, ax in (AREAS if "risepush" in FIX else ()):        # キーパーエリアのそばなら、まず外へ（起き上がる間に 2 m 動いてエリアの角で立ち、
                dist, n_out = area_out(p, gx, ax)                       #  そのまま歩き出して入った。種 7）
                if dist < AREA_KEEP + 0.3:
                    q = p + n_out * min(AREA_KEEP + 0.5 - dist, 0.5)
                    w.set_target(q[0], q[1], yaw)
            if self.is_down(d):                                         # 立っている間に倒れた：起き上がり直す
                self.stand_k1, self.t_stood = False, None
                self.fall_from, self.mode, self.t_getup = "stand", "getup", float(d.time)
                self.get_act = np.zeros_like(self.get_act)
            elif d.time - self.t_up >= RISE_STAND and ("rise15" not in FIX or np.linalg.norm(d.qvel[self.v0:self.v0 + 2]) < LEAVE_V
                                                       or d.time - self.t_up >= RISE_STAND + 1.0) and self.calm(d, self.t_up + RISE_STAND):
                self.stand_k1 = False
                self.mode, self.t_mid_plan = "around", None
                self.to_shoot()
                self.sw(d, "k1>shoot:rise")
            return True
        return False

    def search_k1(self, d):
        """search3：見失ったら、keeper1 でその場に止まり、最後に見たボールの向き（なければ真ん中の向き）から半周回る（首は左右に振る）。
        見つからなければ、助走の方策で競技場の真ん中へ歩き、そこでまた半周回る。
        （前は助走の方策で前へ歩きながら回って探し、板に沿って隅へ入り、真後ろの向きへ回れずに 20 秒以上隅に立っていた。種 3・11）"""
        p = self.pos(d)
        if self.s_phase == "turn":
            if not self.held:
                self.to_walk(d)
                self.held, self.wait_ok = True, False
            if "searchout" in FIX:                                      # searchout：エリアの線のそばなら、先に線から離れてから回る
                for gx, ax in AREAS:                                    # （線の 0.1 m 外に止まり、その場で回る間に線の中へずれた。種 10・28・36・38）
                    dist, n_out = area_out(self.s_p, gx, ax)
                    if dist < AREA_KEEP + 0.3:
                        self.s_p = self.s_p + n_out * (AREA_KEEP + 0.4 - dist)
                if np.linalg.norm(p - self.s_p) > 0.15 and d.time - self.s_tin < SEARCH_OUT_MAX:   # 着くまでは回り始めない（長くてこれだけ）
                    self.s_t0 = max(self.s_t0, float(d.time) - SEARCH_SETTLE)
            dt = float(d.time) - self.s_t0
            turned = SEARCH_WZ * max(dt - SEARCH_SETTLE, 0.0)
            centre = np.linalg.norm(self.s_p) <= SEARCH_NEAR                # 真ん中では回り続ける
            face = self.s_face0 + self.s_dir * (turned if centre else min(turned, np.pi))
            self.hold_at(d, self.s_p, face)
            if dt > SEARCH_SETTLE + np.pi / SEARCH_WZ + 1.0 and not centre:   # 半周回っても見つからない：真ん中へ
                self.s_phase = "go"
            return
        if self.held:                                                   # 「go」：unhold_if が助走の方策へ戻すのを待つ
            return
        if np.linalg.norm(p) < SEARCH_NEAR:                            # 真ん中に着いた：また止まって回る
            self.s_phase, self.s_t0, self.s_p = "turn", float(d.time), p.copy()
            self.s_tin = self.s_t0
            self.s_face0 = float(yaw_of(d, self.trunk))
            return
        self.ctl.cmd = self.to_point(d, np.zeros(2))
        self.ctl.cmd[0] = min(self.ctl.cmd[0], SEARCH_GO_V)
        self.keep_off_walls(d)
        self.smooth_cmd()
        self.safe_cmd()

    def unhold_if(self, d):
        """keeper1 で待っていたのに待つのをやめた：助走の方策へ戻す（keeper1 で立った所から前 0.6 m/s で戻して 0/8 回倒れた）。"""
        if self.mode != "wait":
            self.far_t = None
        if not self.held or self.mode in ("wait", "ko_wait") or (self.mode == "search" and "search3" in FIX and getattr(self, "s_phase", None) == "turn"):
            self.leave_t = None
            return
        if self.mode in ("getup", "down", "wall"):                      # 倒れた・止まって蹴るへ替えた（keeper1 のまま）
            self.held, self.leave_t = False, None
            return
        w = self.cl.walk                                                # keeper1 でいったん止まってから戻す（歩いている途中で戻すと、
        if self.leave_t is None:                                        #  待つのをやめた直後に倒れた。種 1〜8 で 12 回）
            self.leave_t = float(d.time)
            p, yaw = w.pose(d)
            w.set_target(p[0], p[1], yaw)
            self.leave_p = p.copy()
        face = None
        if "leave3" in FIX and self.kf.x is not None:                   # leave3：ボールの方へ向き直ってから戻す
            b = self.kf.x[:2] - self.leave_p
            face = float(np.arctan2(b[1], b[0]))
            if d.time - self.t_switch >= SETTLE:
                self.cl.go(d, self.leave_p, face)
        if self.leave_ok(d, self.leave_t, face):
            self.held, self.leave_t = False, None
            self.to_shoot()
            self.sw(d, "k1>shoot:wait")

    def leave_ok(self, d, t0, face=None):
        """keeper1 から助走の方策へ戻してよいか：胴が遅く足踏みも止まった（leave3 で face があれば、その向きへ向き直った）。
        t0 から LEAVE_MAX（向き直る時は LEAVE_TURN）秒たったら待たない。どちらも calm を待つ。
        （助走の方策は前へ 0.6 m/s 以上でないと回れず、真横・後ろのボールへ回りながら速くなって倒れた。探すから戻した後に 6 回）"""
        stopped = np.linalg.norm(d.qvel[self.v0:self.v0 + 2]) < LEAVE_V and self.cl.walk.gait == 0.0
        if face is None:
            return (stopped or d.time - t0 > LEAVE_MAX) and self.calm(d, t0 + LEAVE_MAX)
        facing = abs(wrap(face - yaw_of(d, self.trunk))) < LEAVE_YAW
        return ((stopped and facing) or d.time - t0 > LEAVE_TURN) and self.calm(d, t0 + LEAVE_TURN)

    def to_walk(self, d):
        """助走の方策から keeper1 へ替える。brake なら、先に助走の方策のまま勢いを落とし、遅くなってから替える（act の中で）。"""
        if "brake" in FIX and (self.t_brake is not None or self.speed(d) > BRAKE_V):
            if self.t_brake is None:
                self.t_brake, self.brake_v0 = float(d.time), self.ctl.cmd.copy()
                self.sw(d, "shoot>brake")
            return
        self.switch_k1(d)

    def switch_k1(self, d):
        """助走の方策から keeper1 へ替える：前の出力と足踏みの位相を渡し、止まる所を胴の前に置く。"""
        w = self.cl.walk
        last, ph = self.ctl.last_act.copy(), self.ctl.phase
        w.reset()
        w.last_act, w.phase, w.gait = last, ph, 1.0
        p, yaw = w.pose(d)
        q = p + SWITCH_AHEAD * np.array([np.cos(yaw), np.sin(yaw)])
        w.set_target(q[0], q[1], yaw)
        self.t_switch = float(d.time)
        self.sw(d, "shoot>k1")

    def to_shoot(self):
        c = self.ctl
        self.t_brake = None
        c.phase, c.last_act, c.cmd = 0.0, np.zeros_like(c.last_act), np.zeros(3)
        c.kobs = np.zeros(c.n_extra, np.float32)
        self.vxy_prev, self.wz_prev = np.array([SEARCH_VX, 0.0]), 0.0  # 戻した直後から前 0.6 m/s（試しで 0/8 回倒れた形）
        self.t_up = float(self.d_now.time)

    def slow_to(self, d, w):
        """点 w へ、前 0.6 m/s・回る ±SLOW_WZ で歩く（keeper1 へ替える前）。"""
        p, yaw = self.pos(d), yaw_of(d, self.trunk)
        err = wrap(float(np.arctan2(*(w - p)[::-1])) - yaw)
        self.ctl.cmd = np.array([SEARCH_VX, 0.0, float(np.clip(2.5 * err, -SLOW_WZ, SLOW_WZ))])

    def hold_at(self, d, w, face):
        """keeper1 で点 w へ動いて、向き face で立つ（替えた直後の SETTLE 秒は、替えた時の止まる所のまま）。キーパーエリアのそばなら外へ。"""
        if d.time - self.t_switch < SETTLE or self.t_brake is not None:
            return
        p = self.cl.walk.pose(d)[0]
        for gx, ax in AREAS:
            dist, n_out = area_out(p, gx, ax)
            if dist < AREA_KEEP:
                w = p + n_out * (AREA_KEEP + 0.3 - dist)
        self.cl.go(d, self.cl.clip_area(w), face)

    def think_(self, d):
        kf = self.kf
        self.d_now = d
        forget_stale(self, d)
        if self.ko_wait and self.mode not in ("getup", "stand", "down") and kf.x is not None:
            if d.time > KO_MAX or (kf.speed() > 0.3 and kf.hits > 0):  # 相手が蹴った（自分の目で、ボールが動き出したのを見た）
                self.ko_wait = False
                self.mode, self.t_mid_plan, self.t_stuck = "around", None, None
            else:                                                       # 置かれた所（ボールから 2.2 m 以上）で、ボールの方を向いて待つ
                self.see(d)
                self.mode = "ko_wait"
                if not self.held:                                       # 置かれた所で keeper1 に替えて立つ（止まったまま助走の方策で回ると倒れた）
                    if self.speed(d) > 0.3:
                        self.to_walk(d)
                    else:
                        self.cl.walk.reset()
                        p, yaw = self.cl.walk.pose(d)
                        self.cl.walk.set_target(p[0], p[1], yaw)
                        self.t_switch = float(d.time) - SETTLE
                    self.held, self.ko_p, self.wait_ok = True, self.pos(d).copy(), True
                b = kf.x[:2] - self.pos(d)
                self.hold_at(d, self.ko_p, float(np.arctan2(b[1], b[0])))
                self.look_around(d)
                return
        if self.mode == "wall":                                         # 止まって蹴る（keeper1 で寄り、pass12 で蹴る）
            self.see(d)
            self.look_around(d)
            cl = self.cl
            done = cl.mode == "after" and cl.t_done is not None and d.time - cl.t_done > 0.6
            lost = kf.x is None or (cl.mode == "approach" and (kf.speed() > 1.0 or (not wall_ball(kf.x[:2]) and cl.diag is None)))
            stuck = cl.mode == "approach" and d.time - self.t_wall > WALL_MAX
            if done or lost or stuck:                                            # 蹴った・ボールが板から離れた：その場で立ってから、助走の方策へ戻る
                self.wall_why = dict(why="蹴った" if done else "見失った" if kf.x is None else "止まらず" if cl.mode != "approach" else
                                     "速い" if kf.speed() > 1.0 else "板から離れた" if lost else "長い",
                                     cl=cl.mode, v=round(float(kf.speed()), 2) if kf.x is not None else None, diag=cl.diag is not None,
                                     dt=round(float(d.time - self.t_wall), 2))   # 記録：止まって蹴るをやめた理由（動きは変わらない）
                self.leave_wall(d)
            return
        if self.mode in ("around", "wait", "wall_go", "diag_go", "look", "search") and d.time > 1.0 and self.lost(d):   # 見失った：歩きながら回って探す
            self.see(d)
            if self.mode != "search":
                q = kf.x[:2] if kf.x is not None else np.zeros(2)     # 回る向きは、古い位置があればその向き、なければ競技場の真ん中の向き
                self.s_dir = 1.0 if wrap(float(np.arctan2(*(q - self.pos(d))[::-1])) - yaw_of(d, self.trunk)) >= 0 else -1.0
                self.mode, self.t_mid_plan, self.t_stuck = "search", None, None
                self.ctl.kobs = np.zeros(self.ctl.n_extra, np.float32)
                self.log.setdefault("searches", []).append(round(float(d.time), 2))
                self.s_tgt, self.s_circle = search_target(q), None
                self.s_phase, self.s_t0, self.s_p = "turn", float(d.time), self.pos(d).copy()
                self.s_tin = self.s_t0
                self.s_face0 = float(np.arctan2(*(q - self.pos(d))[::-1]))
            if "search3" in FIX:
                self.search_k1(d)
                self.look_around(d)
                return
            if "search2" in FIX:                                        # 最後に見たボールの所へ歩き、着いたら歩きながら回る。見つからなければ真ん中へ行って回る
                p = self.pos(d)
                if self.s_circle is None and np.linalg.norm(self.s_tgt - p) < SEARCH_NEAR:
                    self.s_circle = float(d.time)
                if self.s_circle is not None and d.time - self.s_circle > SEARCH_TURN and np.linalg.norm(self.s_tgt) > 0.5:
                    self.s_tgt, self.s_circle = np.zeros(2), None
                if self.s_circle is None:
                    self.ctl.cmd = self.to_point(d, self.s_tgt)
                    self.ctl.cmd[0] = min(self.ctl.cmd[0], SEARCH_GO_V)
                else:
                    self.ctl.cmd = np.array([SEARCH_VX, 0.0, self.s_dir * SLOW_WZ])
            else:
                self.ctl.cmd = np.array([SEARCH_VX, 0.0, self.s_dir * SLOW_WZ])
            self.keep_off_walls(d)
            self.smooth_cmd()
            self.safe_cmd()
            self.look_around(d)
            return
        if self.mode == "search":
            self.mode = "around"
        if self.mode in ("getup", "stand", "down") or kf.x is None or self.mode in ("kick", "after"):
            if self.mode in ("wait", "wall_go", "diag_go"):
                self.mode = "around"
            super().think(d)
            self.safe_cmd()                                             # 見失って探す時も、ゆっくり歩きながら強く回らない
            return
        b = kf.x[:2]
        near = [(area_out(b, gx, ax), gx, ax) for gx, ax in AREAS]
        (dist, n_out), _, _ = min(near, key=lambda z: z[0][0])
        gx_own = -self.attack_x * scene.FIELD_X
        v = kf.x[3:5]
        stop = b + v * float(np.linalg.norm(v)) / (2 * scene.ROLL_DECEL)   # 転がって止まる所
        mine = kf.speed() < MINE_V and keeper_zone(b, gx_own, self.attack_x) and keeper_zone(stop, gx_own, self.attack_x)
        # 味方のキーパーが蹴り出しに行くボール：任せて、外で待つ（転がっていても、止まる所がキーパーの範囲なら。
        # 止まったボールだけ任せていて、転がるボールへ青のキッカーと青のキーパーが両方行き、4 回ぶつかって倒れた。種 6）
        if mine:
            dist, n_out = area_out(b, gx_own, self.attack_x)
        if "theirs2" in FIX:
            opp_near = (d.time - self.opp_t < THEIRS_SEEN and self.opp_z > OPP_UP
                        and float(np.linalg.norm(self.opp_p - b)) < min(THEIRS_D, float(np.linalg.norm(self.pos(d) - b)) + 0.5))
        else:
            opp_near = d.time - self.opp_t < THEIRS_SEEN and float(np.linalg.norm(self.opp_p - b)) < THEIRS_D
        # 相手が立っていて（目で見た体の高さ）、自分よりボールに近い時だけ任せる（そばにいるだけで両方が隅のボールへ行き、ぶつかって 2 体とも倒れた。種 4）
        theirs = kf.speed() < 0.3 and wall_ball(b) and b[0] * self.attack_x > THEIRS_X and opp_near   # 相手の陣地の板のそばのボール：相手のキッカーに任せ、自分のゴールの側で待つ
        # （相手がボールのそばにいるのを目で見た時だけ。相手が倒れて離れたのに 30 秒待ち続けた。種 5）
        yld = False
        if "yield" in FIX and not theirs and not mine:                  # yield：相手のキッカーがボールのすぐそばに立っていて、自分より近い：ぶつかりに行かずに、
            my_d = float(np.linalg.norm(self.pos(d) - b))                #  ボールと自分のゴールの間で待つ（2 体が同じボールへ寄って押し合い、倒れた。fwd1 の種 1・2）
            op_d = float(np.linalg.norm(self.opp_p - b))
            yld = (kf.speed() < YIELD_V and d.time - self.opp_t < 1.0 and self.opp_z > OPP_UP and op_d < YIELD_NEAR and op_d < my_d - YIELD_GAP
                   and (self.yield_t0 is None or d.time - self.yield_t0 < YIELD_MAX))
            if yld and self.yield_t0 is None:
                self.yield_t0 = float(d.time)
                self.ev_new = getattr(self, "ev_new", []) + ["yield"]
            if not yld and (kf.speed() >= YIELD_V or op_d > YIELD_NEAR + 0.3):
                self.yield_t0 = None
        if theirs or yld:                                               # （両方のキッカーが板のそばのボールへ寄り、ぶつかって倒れ続けた。種 2）
            g = np.array([gx_own, 0.0]) - b
            dist, n_out = 0.0, g / max(np.linalg.norm(g), 1e-9)
        theirs = theirs or yld
        if dist < BALL_NEAR or mine or theirs:                          # ボールがエリアの中（か味方のキーパーの範囲・相手の板のそば）：取りに行かずに待つ
            self.see(d)
            if self.mode != "wait":
                self.mode, self.t_mid_plan, self.t_stuck = "wait", None, None
                self.ctl.kobs = np.zeros(self.ctl.n_extra, np.float32)
            w = b + n_out * ((YIELD_WAIT if yld else YIELD_D) if theirs else max(WAIT_OUT - dist, 1.0))
            if not theirs and (mine or area_out(b, gx_own, self.attack_x)[0] <= dist + 1e-9):   # 自分のゴールの側：味方のキーパーが蹴り出す範囲の外で待つ
                w = np.array([gx_own + self.attack_x * DEF_WAIT, float(np.clip(0.5 * b[1], -2.0, 2.0))])   # （両方のキッカーが同じ所で待ってぶつかり、
                                                                                                          #  倒れてエリアへ転がり込んだ。種 1・2・4）
            elif not theirs and "wait2" in FIX:                         # 相手のエリアの中のボール：エリアの前（真ん中の側）で、ボールの方を向いて待つ
                w = np.array([-gx_own - self.attack_x * OPP_WAIT, float(np.clip(0.5 * b[1], -1.5, 1.5))])   # （横の線の外の隅で 8 秒立っていた。種 4）
            w = np.clip(w, -np.array([scene.FIELD_X, scene.FIELD_Y]) + 0.8, np.array([scene.FIELD_X, scene.FIELD_Y]) - 0.8)
            for gx, ax in AREAS:                                        # 待つ所は、どのエリアの線からも WAIT_MARGIN 外（線のすぐそばで待って、入った）
                dw, nw = area_out(w, gx, ax)
                if dw < WAIT_MARGIN:
                    w = w + nw * (WAIT_MARGIN - dw)
            face = float(np.arctan2(b[1] - w[1], b[0] - w[0]))
            p = self.pos(d)
            far = np.linalg.norm(w - p) > 2.5 or ("leave2" in FIX and not self.wait_ok and np.linalg.norm(w - p) > SWITCH_D)
            if self.held and far and "leave2" in FIX:                   # leave2：待つ所が遠い（探して止まった所から待つに替えた時も）。keeper1 でその場に
                if self.far_t is None:                                  #  止まってから助走の方策へ戻す（歩いている途中で戻して、0.7〜1.2 秒後に倒れた。種 5・9）
                    self.far_t = float(d.time)
                    q, yaw = self.cl.walk.pose(d)
                    self.cl.walk.set_target(q[0], q[1], yaw)
                    self.leave_p = q.copy()
                face_w = None
                if "leave3" in FIX:                                     # leave3：待つ所の方へ向き直ってから戻す
                    face_w = float(np.arctan2(w[1] - self.leave_p[1], w[0] - self.leave_p[0]))
                    if d.time - self.t_switch >= SETTLE:
                        self.cl.go(d, self.leave_p, face_w)
                if self.leave_ok(d, self.far_t, face_w):
                    self.held, self.far_t = False, None
                    self.to_shoot()
                    self.sw(d, "k1>shoot:far")
                else:
                    self.look_around(d)
                    return
            elif self.held and far:                                     # 待つ所が遠くへ移った：助走の方策で走る
                self.held = False
                self.to_shoot()
                self.sw(d, "k1>shoot:far")
            self.far_t = None
            if self.held:                                               # keeper1 で待つ所に立つ
                self.hold_at(d, w, face)
                self.look_around(d)
                return
            if np.linalg.norm(w - p) < SWITCH_D:                       # 待つ所の近く：0.6 m/s に落としてから keeper1 へ
                self.slow_to(d, w)
                if self.speed(d) < SWITCH_V:
                    self.to_walk(d)
                    self.held, self.wait_ok = True, True
                    self.look_around(d)
                    return
            else:
                self.ctl.cmd = self.to_point(d, w, face)
            self.keep_off_walls(d)
            self.smooth_cmd()
            self.safe_cmd()
            self.look_around(d)
            return
        if self.mode == "wait":
            self.mode, self.t_mid_plan, self.t_stuck = "around", None, None
        if kf.speed() < 0.3 and wall_ball(b) and self.mode in ("around", "wall_go") and "fwd" not in FIX:   # 板のそばの遅いボール：内側の所へ歩き、遅くなったら止まって蹴るに替える
            self.see(d)
            self.mode = "wall_go"
            inward = -np.sign(b) * np.array([scene.FIELD_X - abs(b[0]) < WALL_BALL, scene.FIELD_Y - abs(b[1]) < WALL_BALL], float)
            w = b + WALL_STAGE * inward / max(np.linalg.norm(inward), 1e-9)
            w = np.clip(w, -np.array([scene.FIELD_X, scene.FIELD_Y]) + 0.7, np.array([scene.FIELD_X, scene.FIELD_Y]) - 0.7)
            p = self.pos(d)
            face = float(np.arctan2(b[1] - p[1], b[0] - p[0]))
            if np.linalg.norm(w - p) < SWITCH_D:                       # 内側の所の近く：0.6 m/s に落としてから止まって蹴るへ
                self.slow_to(d, w)                                      # （前は 0.4 m 以内で遅くなるまで待ち、隅のボールでは板の柵と回り合って、50 秒着かなかった。種 6）
                if self.speed(d) < SWITCH_V:
                    self.enter_wall(d)
                    return
            else:
                self.ctl.cmd = self.to_point(d, w, face)
            self.keep_off_walls(d)
            self.smooth_cmd()
            self.safe_cmd()
            self.look_around(d)
            return
        if self.mode == "wall_go":
            self.mode, self.t_stuck = "around", None
        if "diag" in FIX and self.mode in ("around", "diag_go") and kf.speed() < 0.3:   # diag：寄ってきた向きのまま斜めに蹴れるなら、回り込まずに止まって蹴る
            t_in = self.diag_plan(d, b, DIAG_KEEP if self.mode == "diag_go" else DIAG_NEAR)
            if t_in is not None:
                self.see(d)
                self.mode = "diag_go"
                self.slow_to(d, b)                                      # 0.6 m/s に落としてから止まって蹴るへ（板のそばのボールと同じ替え方）
                if self.speed(d) < SWITCH_V:
                    self.enter_wall(d, diag=t_in)
                    return
                self.keep_off_walls(d)
                self.smooth_cmd()
                self.safe_cmd()
                self.look_around(d)
                return
        if self.mode == "diag_go":
            self.mode, self.t_stuck = "around", None
        super().think(d)
        self.safe_cmd()

    def around(self, d):
        """face：遅いボール（fwd で前に蹴る）は、ボールの後ろの点へ回り込まずに、ボールの方を向いて寄り、向きが合ったら助走で蹴る。
        ボールが近すぎて短い助走でも蹴れなければ、そのまま歩いてボールを前へ押し出す。"""
        kf = self.kf
        if "face" not in FIX or "fwd" not in FIX or kf.speed() >= FACE_V:
            return super().around(d)
        p, yaw = self.pos(d), yaw_of(d, self.trunk)
        b = self.ball_at(1.5)
        self.t_stuck = None
        self.a = self.aim(b)
        u, n_ = np.array([np.cos(self.a), np.sin(self.a)]), np.array([-np.sin(self.a), np.cos(self.a)])
        D, lat = float((b - p) @ u), float((p - b) @ n_)
        err = wrap(self.a - yaw)
        S = match.SHOOT
        short = self.pol_short is not None and match.SHORT["d"][0] <= D < S["run_d"] and abs(lat) <= 0.25 and abs(err) <= 0.3
        full = S["run_d"] <= D <= match.RUN_D[1] and abs(lat) <= S["run_lat"] and abs(err) <= match.RUN_YAW
        if (short or full) and not kf.sliding:
            self.mode, self.t_run = "run", d.time
            self.set_side(0 if lat < 0 else 1)
            return
        r = b - p
        dist = float(np.linalg.norm(r))
        e_b = wrap(float(np.arctan2(r[1], r[0])) - yaw)                 # 胴の正面からボールへの向き
        if self.fwd_kind == "前" and "bend" in FIX and dist > BEND_FAR:   # 遠い：全部曲げた線の上の点へ歩く
            self.ctl.cmd = self.to_point(d, b - BEND_BACK * np.array([np.cos(self.bend_full), np.sin(self.bend_full)]))
        elif dist >= PUSH_D or abs(e_b) > PUSH_YAW:                     # ボールの方へ歩きながら向き直る（その場で回らない）
            self.ctl.cmd = self.to_point(d, b)
            if abs(e_b) > 0.4:
                self.ctl.cmd[0] = max(float(self.ctl.cmd[0]), FACE_VX)
            if dist < 1.6:
                self.ctl.cmd[0] = min(float(self.ctl.cmd[0]), FACE_NEAR_V)
        else:                                                           # 近すぎて蹴れない：そのまま歩いて前へ押し出す（後ろへは歩けない）
            self.ctl.cmd = np.array([FACE_VX, 0.0, float(np.clip(2.5 * e_b, -match.WZ_MAX, match.WZ_MAX))])
            if d.time - getattr(self, "t_push", -9.0) > 1.0:
                self.ev_new = getattr(self, "ev_new", []) + ["push"]
            self.t_push = float(d.time)

    def diag_plan(self, d, b, near):
        """diag：寄ってきた向き（今いる所からボールへ）のまま、ゴールの真ん中へ斜めに蹴れるなら、その胴の向きを返す。"""
        p = self.pos(d)
        r = b - p
        if not near <= float(np.linalg.norm(r)) <= DIAG_R:
            return None
        t = float(np.arctan2(r[1], r[0]))
        ang = wrap(float(np.arctan2((self.aim_y if "diagaim" in FIX else 0.0) - b[1], self.attack_x * scene.FIELD_X - b[0])) - t)
        if not DIAG_MIN <= abs(ang) <= DIAG_ANG or not self.cl.stand_ok(self.cl.spot(b, t, 0 if ang < 0 else 1)):
            return None
        return t

    def avoid_opp(self, d):
        """相手のロボット（自分の目で見たもの。0.5 秒以内）が胴のすぐ前にいれば、前へ進まずに横へよける。助走の途中なら、近ければ蹴るのをやめる。"""
        if self.mode in ("kick", "getup", "stand", "down", "wall"):
            return
        near = []                                                       # 胴から見た相手・味方（前・左）。味方のキーパーにもぶつかって倒れた（種 6）
        for q, tq in ((self.opp_p, self.opp_t), (self.mate_p, self.mate_t)):
            r_ = rot(-yaw_of(d, self.trunk), q - self.pos(d))
            if d.time - tq <= 0.5 and r_[0] >= -0.2 and abs(r_[1]) <= OPP_SIDE and np.hypot(*r_) <= OPP_NEAR:
                near.append(r_)
        if not near:
            return
        r = min(near, key=lambda z: np.hypot(*z))
        if self.mode == "run":
            if r[0] > OPP_RUN:
                return
            self.mode, self.t_mid_plan, self.t_abort = "around", None, d.time
            self.ctl.kobs = np.zeros(self.ctl.n_extra, np.float32)
        c = self.ctl.cmd
        c[0] = min(c[0], 0.2)
        c[1] = -0.3 if r[1] >= 0 else 0.3
        self.vxy_prev = c[:2].copy()
        self.log["avoid"] = self.log.get("avoid", 0) + 1

    def safe_cmd(self):
        """走りながら強く回らない（助走・蹴る間は変えない）。相手のすぐ前へは進まない。"""
        if self.mode in ("run", "kick", "getup", "stand", "down", "wall"):
            self.avoid_opp(self.d_now)
            self.area_fence(self.d_now)
            return
        c = self.ctl.cmd
        if c[0] > 1.0:                                                  # 速く走る時は横歩きを小さく（1.4 m/s で横 0.3 m/s を重ねて倒れた）
            c[1] = float(np.clip(c[1], -0.15, 0.15))
            self.vxy_prev = c[:2].copy()
        if c[0] < SLOW_VX:                                              # ゆっくり歩きながら強く回らない・横へ速く歩かない（0.3 m/s で 1.2 rad/s 回る、
            c[1] = float(np.clip(c[1], -SLOW_VY, SLOW_VY))              #  0.3〜0.5 m/s で横 0.3 m/s 歩くと、くり返し倒れた）
            c[2] = float(np.clip(c[2], -SLOW_WZ, SLOW_WZ))
            self.wz_prev = float(c[2])
        if self.d_now.time - self.t_up < RISE_T:                       # 起き上がって立ち直った直後・keeper1 から戻した直後は、前 SEARCH_VX〜RISE_VX でまっすぐに近く
            lo = SEARCH_VX if in_field(self.pos(self.d_now), 1.6) else 0.0  # （すぐに速く動いて、また倒れた。遅い指令から上げていく間に、ゆっくり歩きながら回って
            c[0], c[1] = float(np.clip(c[0], lo, RISE_VX)), 0.0          #  倒れた：keeper1 で待った後に戻して 1 秒ほどで倒れた。種 8。板のそばは板の柵のまま）
            c[2] = float(np.clip(c[2], -RISE_WZ, RISE_WZ))
            self.wz_prev = float(c[2])
        if abs(c[2]) > TURN_SAFE:
            c[0] = min(c[0], max(0.5, VX_TURN - abs(c[2])))
            c[1] = float(np.clip(c[1], -0.1, 0.1))
            self.vxy_prev = c[:2].copy()
        self.avoid_opp(self.d_now)                                      # 相手をよける・キーパーエリアの柵は最後に（上の下限より優先）
        self.area_fence(self.d_now)

    def look_around(self, d):
        if self.glance(d):
            return
        if not ray_neck(self, d):
            scan_neck(self, d)

    def see(self, d):
        """ボールと相手に加えて、味方のロボット（自分のチームの色）も目で探す。相手の体の高さ（倒れているか）も覚える。"""
        super().see(d)
        see_mate(self, d)
        s_ = self.seen
        if s_ is not None and s_.get("opp") is not None:
            self.opp_z = self.opp_height(d.time, float(s_["opp"][2])) if "eye2" in FIX else float(s_["opp"][2])

    def pick_eye2(self, cands):
        """eye2：目で見たロボットの候補から相手のキッカーを選ぶ（pick_opp）。返す位置の高さは、塊の上の縁の高さ（分からなければ EYE2_NO_TOP）。"""
        t = float(self.d_now.time) if getattr(self, "d_now", None) is not None else 0.0
        q = pick_opp(cands, self.attack_x * scene.FIELD_X, -self.attack_x, self.opp_p if t - self.opp_t < 1.0 else None)
        if q is None:
            return None
        return np.array([q[0][0], q[0][1], EYE2_NO_TOP if q[1] is None else q[1]])

    def opp_height(self, t, top):
        """eye2：目で見た相手が倒れているか。EYE2_LOW_T 秒の間に上の縁が EYE2_LOW_N 回以上見えて、すべて EYE2_UP より低ければ倒れている（0.0）。
        そうでなければ立っている（1.0）。前の見方では、1 枚ごとの塊の真ん中の高さを使っていて、立っている相手の 43 %（2 m より近い）が倒れて見えた（issue #7）。"""
        h = [x for x in getattr(self, "opp_tops", []) if t - x[0] < EYE2_LOW_T]
        if top < EYE2_NO_TOP:
            h.append((t, top))
        self.opp_tops = h
        return 0.0 if len(h) >= EYE2_LOW_N and all(x[1] < EYE2_UP for x in h) else 1.0

    def enter_wall(self, d, diag=None):
        cl = self.cl
        self.to_walk(d)
        cl.mode, cl.plan_b, cl.behind, cl.search, cl.t_done = "approach", None, False, None, None
        cl.diag, cl.ang = diag, 0.0
        self.mode, self.t_wall = "wall", float(d.time)
        self.log.setdefault("walls" if diag is None else "diags", []).append(round(float(d.time), 2))

    def lost(self, d):
        """探すのは、位置がない時と、動いていたボールを見失った時だけ。止まったボールは、位置を捨てる（FORGET 秒）までその位置を使う
        （回り込みの途中でボールが一時的に見えないだけで探し始め、回り込みが終わらなかった。種 4）。"""
        if "static" not in FIX:
            return lost(self, d)
        return self.kf.x is None or (lost(self, d) and self.kf.speed() > 0.5)

    def aim(self, b, wide=False):
        """蹴る向き（match.Player.aim）に、助走の点（ボールの後ろ）がキーパーエリアから AIM_AREA 以上離れていることを足す
        （助走の点が自分のエリアのすぐそばになり、エリアの柵で足踏みしたまま、相手に先に蹴られた。種 3）。"""
        if "cone" in FIX and self.mode in ("run", "kick") and self.a_lock is not None:
            return self.a_lock                                          # cone：走り出したら、走り出した時の向きのまま（今いる所から決め直すと、横へ寄るたびに向きが動く）
        if "fwd" in FIX:
            if self.mode in ("run", "kick") and self.fwd_kind is not None:
                if self.mode == "run" and self.fwd_kind == "戻す":        # キーパーへ：蹴ると決めるまでは、新しく見えたキーパーの所へ向け直す
                    self.fwd_a = self.keeper_dir(b)
                return self.fwd_a                                       # fwd：走り出したら、走り出した時の向きのまま
            self.fwd_kind = None
            if self.d_now is not None and self.kf.x is not None and self.kf.speed() < (FACE_V if "face" in FIX else FWD_V):
                return self.fwd_aim(b)
        a_ = super().aim(b, wide)
        gx_own = -self.attack_x * scene.FIELD_X
        if "ownaim" in FIX and to_own(b, a_, gx_own, self.attack_x, OWN_M):   # ownaim：自分のゴールの口へ向かう向きは除いて、match.Player.aim と同じ順に試す
            a0_ = float(np.arctan2(self.aim_y - b[1], self.attack_x * (scene.FIELD_X + 0.2) - b[0]))
            room = match.SHOOT["room"] if self.shoot else match.RUN_ROOM
            lim_ = np.array([scene.FIELD_X, scene.FIELD_Y]) - (match.SHOOT_MARGIN if self.shoot else match.WALL_ROOM)
            for da in np.radians(np.array(match.te.AIM_TRY + (110, -110, 130, -130, 150, -150, 180), float)):
                u = np.array([np.cos(a0_ + da), np.sin(a0_ + da)])
                if not to_own(b, a0_ + da, gx_own, self.attack_x, OWN_M) and (np.abs(b - room * u) <= lim_).all():
                    a_ = a0_ + float(da)
                    break
        if "aim" not in FIX and "cone" not in FIX:
            return a_
        v = np.array([self.attack_x * (scene.FIELD_X + 0.2), self.aim_y]) - b
        a0 = float(np.arctan2(v[1], v[0]))
        lim = np.array([scene.FIELD_X, scene.FIELD_Y]) - match.SHOOT_MARGIN

        def ok(a):
            u = np.array([np.cos(a), np.sin(a)])
            pts = [b - match.SHOOT["behind"] * u, b - match.SHOOT["room"] * u]
            return all((np.abs(q) <= lim).all() for q in pts) and all(area_out(q, gx, ax)[0] >= AIM_AREA for q in pts for gx, ax in AREAS)
        if "cone" in FIX and self.d_now is not None:                    # cone：今いる側から、ゴールへの向きに近い向きで蹴る
            p = self.pos(self.d_now)
            a_me = float(np.arctan2(b[1] - p[1], b[0] - p[0]))
            a_c = a0 + float(np.clip(wrap(a_me - a0), -CONE, CONE))
            if ok(a_c):
                self.a_lock = a_c
                return a_c
        if "aim" not in FIX:
            self.a_lock = a_
            return a_
        tries = match.te.AIM_TRY if not wide else match.te.AIM_TRY + (110, -110, 130, -130, 150, -150, 180)
        for da in np.radians(np.array((np.degrees(wrap(a_ - a0)),) + tuple(tries), float)):
            if ok(a0 + da):
                self.a_lock = a0 + float(da)
                return a0 + float(da)
        self.a_lock = a_
        return a_

    def fwd_aim(self, b):
        """fwd：今いる所からボールへの向き（前）。自分のゴールの口へ向かう時は、味方のキーパーへの向き。"""
        p = self.pos(self.d_now)
        a, kind = float(np.arctan2(b[1] - p[1], b[0] - p[0])), "前"
        self.bend_full = a
        if "bend" in FIX:                                               # bend：ゴールの狙う所の側へ BEND まで曲げる。今は横のずれが BEND_LAT 以内になるだけ
            g = float(np.arctan2(self.aim_y - b[1], self.attack_x * (scene.FIELD_X + 0.2) - b[0]))
            dist = max(float(np.linalg.norm(b - p)), 1e-6)
            self.bend_full = a + float(np.clip(wrap(g - a), -BEND, BEND))
            lim = min(BEND, float(np.arcsin(min(1.0, BEND_LAT / dist))))
            a = a + float(np.clip(wrap(g - a), -lim, lim))
        if to_own(b, a, -self.attack_x * scene.FIELD_X, self.attack_x, OWN_M):
            now = d_now(self)
            if now - self.mate_t > FWD_SEEN and now - self.glance_t0 > FWD_REGLANCE:   # しばらく見ていない：ちらっと見る（glance）
                self.glance_t0 = now
                self.glance_new = True                                  # 記録だけ（Match.step で写す）
            a, kind = self.keeper_dir(b), "戻す"
        self.fwd_a, self.fwd_kind = a, kind
        return a

    def keeper_pt(self):
        """味方のキーパーのいる所：目で最後に見た所。見たことがなければ、自分のゴールの前。"""
        return self.mate_p if self.mate_t > 0 else np.array([-self.attack_x * (scene.FIELD_X - FWD_KEEP), 0.0])

    def keeper_dir(self, b):
        m_ = self.keeper_pt() - b
        return float(np.arctan2(m_[1], m_[0]))

    def glance(self, d):
        """fwd：キーパーへ蹴る前に、首をキーパーのいる所へ向けて見る。見えたか FWD_GLANCE 秒たったらやめる。首を動かしたら True。"""
        if not 0.0 <= d.time - self.glance_t0 < FWD_GLANCE or self.mate_t > self.glance_t0:
            return False
        q = self.keeper_pt()
        need = np.array(neck_ik(d, self.m, np.array([q[0], q[1], 0.5]), self.prefix))
        goal = np.array([np.clip(need[0], *scene.NECK_YAW_RANGE), np.clip(need[1], *scene.NECK_PITCH_RANGE)])
        self.neck = self.neck + np.clip(goal - self.neck, -NECK_SPEED / FPS, NECK_SPEED / FPS)
        d.ctrl[self.a_yaw], d.ctrl[self.a_pitch] = self.neck
        return True

    def leave_wall(self, d):
        self.cl.diag, self.cl.ang = None, 0.0
        self.mode, self.t_up = "stand", float(d.time)                  # 起き上がった後と同じ：その場で 0.5 秒立ってから回り込みへ
        self.ctl.phase, self.ctl.last_act, self.ctl.cmd = 0.0, np.zeros_like(self.ctl.last_act), np.zeros(3)
        self.ctl.kobs = np.zeros(self.ctl.n_extra, np.float32)
        self.sw(d, "wall>shoot")

    def act(self, d):
        """0.02 秒ごと。"""
        if self.sw_open is not None:                                    # 替えた後 2.5 秒の体の状態（0.1 秒ごと）
            dt = float(d.time) - self.sw_open["t"]
            if dt > 2.5:
                self.sw_open = None
            elif len(self.sw_open["after"]) < dt * 10 + 0.5:
                s_ = body_state(self, d)
                pol = ("getup" if self.mode == "getup" else "brake" if self.t_brake is not None else "k1" if (self.mode == "stand" and self.stand_k1) or self.mode == "wall" or self.held
                       else "down" if self.mode == "down" else "shoot")
                self.sw_open["after"].append([round(dt, 2), self.mode, pol, s_["h"], *s_["g"][:2], *s_["w"], *s_["v"][:2],
                                              *np.round(self.ctl.cmd, 2).tolist(), s_["jv"],
                                              np.round(d.qpos[self.qidx], 4).tolist(), np.round(d.qvel[self.vidx], 4).tolist(),
                                              np.round(self.cl.walk.rel(d), 3).tolist() if self.cl.walk.target is not None else None,
                                              float(self.cl.walk.gait)])
        if self.t_brake is not None:                                    # brake：助走の方策のまま勢いを落とし、遅くなったら keeper1 へ
            c = self.ctl
            if self.mode in ("getup", "down", "stand"):
                self.t_brake = None
            elif (self.speed(d) < BRAKE_V and d.time - self.t_brake >= BRAKE_RAMP) or d.time - self.t_brake > BRAKE_MAX:
                bk = [round(float(d.time - self.t_brake), 2), round(self.speed(d), 2)]   # 勢いを落とした時間・替えた時の速さ
                self.t_brake = None
                self.switch_k1(d)
                if self.sw_open is not None:
                    self.sw_open["brake"] = bk
            else:
                r = min((d.time - self.t_brake) / BRAKE_RAMP, 1.0)
                c.cmd = self.brake_v0 * (1.0 - r)
                c.act_step(d)
                return
        if self.mode == "getup":
            if d.time - self.t_getup > match.GETUP_MAX and self.getup_alt is not None:   # 1 回分で起き上がれない：もう 1 つの起き上がりの方策に替える
                self.getup, self.getup_alt = self.getup_alt, self.getup               # （板に頭が当たって半分座ったまま、getup7_1 で 40 秒起き上がれなかった。
                self.t_getup, self.get_act = float(d.time), np.zeros_like(self.get_act)   #  同じ姿勢から getup_k3 では 8.6 秒で起きた。種 3）
                self.log.setdefault("getup_swaps", []).append(round(float(d.time), 2))
            self.getup_step(d)
        elif self.mode == "stand" and self.stand_k1:
            self.cl.walk.act_step(d)
        elif self.mode == "wall" and d.time - self.t_switch < SETTLE:   # 替えた直後は、替えた時の止まる所のまま
            self.cl.walk.act_step(d)
        elif self.mode == "wall":
            self.cl.step(d)
            if WALLLOG and int(round(d.time / 0.02)) % 5 == 0:
                cl = self.cl
                print(f"[壁] {self.prefix} {float(d.time):.2f} {cl.mode} 足 {cl.side} 斜め {np.degrees(cl.ang):.1f} 高さ {d.xpos[self.trunk][2]:.3f} 速さ {self.speed(d):.2f}"
                      f" 蹴る1歩から {None if cl.k_start is None else round(float(d.time - cl.k_start), 2)}", flush=True)
        elif self.held:
            self.cl.walk.act_step(d)
        elif self.mode != "down":
            self.ctl.act_step(d)

    def keep_off_walls(self, d):
        """板の柵に、キーパーエリアの柵を足す。"""
        super().keep_off_walls(d)
        self.area_fence(d)

    def area_fence(self, d):
        """キーパーエリアの柵：エリアへ向かう動き（前と横の指令を合わせた向き）を、線までの距離に応じて削る。近すぎれば外へ歩く。
        指令をなめらかにした後にもかける（前は、なめらかにする処理で速さの落とし方が遅れ、線を越えた）。"""
        if self.mode in ("getup", "stand", "down", "wall"):
            return
        p, yaw = self.pos(d), yaw_of(d, self.trunk)
        for gx, ax in AREAS:
            dist, n_out = area_out(p, gx, ax)
            if dist > AREA_FENCE:
                continue
            if dist < AREA_KEEP:
                if self.mode in ("run", "kick") and self.t_contact is None:
                    self.mode, self.t_mid_plan, self.t_abort = "around", None, d.time
                    self.ctl.kobs = np.zeros(self.ctl.n_extra, np.float32)
                if self.mode == "kick":
                    continue                                            # 当たった後の蹴る 1 歩は止めない（蹴った後に走り続ける分は after で削る）
                err = wrap(float(np.arctan2(n_out[1], n_out[0])) - yaw)    # 外の向きとの差
                if np.cos(err) < 0.5:                                   # エリアの方を向いている：前へは進まず、その場で外を向く
                    c = np.array([0.0, 0.0, SLOW_WZ if err >= 0 else -SLOW_WZ])   # （向きを変えながら前へ歩くと、向き直る間に入った）
                else:
                    c = self.to_point(d, p + n_out * (AREA_KEEP + 0.5 - dist))
                    c[2] = float(np.clip(c[2], -SLOW_WZ, SLOW_WZ)) if c[0] < SLOW_VX else c[2]
                self.ctl.cmd = c
                self.wz_prev = float(c[2])
                self.log["area_fence"] = self.log.get("area_fence", 0) + 1
                continue
            c = self.ctl.cmd
            v = rot(yaw, c[:2])                                         # 指令の動き（部屋の座標）
            toward = -float(v @ n_out)
            allow = max(dist - AREA_KEEP, 0.0) * FENCE_K
            if toward > allow:
                v = v + n_out * (toward - allow)
                b_ = rot(-yaw, v)
                c[0], c[1] = max(float(b_[0]), 0.0), float(np.clip(b_[1], -0.3, 0.3))
        self.vxy_prev = self.ctl.cmd[:2].copy()


STR_POL = os.environ.get("M1_STR", "kick_str1")   # str：キッカーの歩いて蹴る方策（README 1.5 の S1）
STR_VT = 8.0                    # str：ゴールへ蹴る時の、蹴った直後のボールの速さの目標（m/s）
STR_SET = float(os.environ.get("M1_STR_SET", 2.0))   # str：ゴールも味方のキーパーも ±60° の外の時に、±60° の端へ弱く蹴る速さ（m/s。約 3 m 転がる。
                                                     # 追いかけて、次はゴールが ±60° に入る向きから蹴る。2026-12-09 に聞いて決めた。学習は 1.5〜10）
STR_OBS_D = 4.0                 # str：方策に渡すボールまでの距離の上限（学習は 4 m まで。遠い時は向きはそのままで 4 m にする）
STR_SLOW = 0.3                  # str：目で見たボールがこれより遅ければ、止まったとして寄って蹴る。速ければ止まる所へ寄る
STR_REPLAN = 0.5                # str：決めた時からボールがこれだけ動いたら、蹴る向きを決め直す
STR_LOST = 2.0                  # str：これだけボールが見えなければ、その場で回って探す
STR_AREA = 1.2                  # str：ボールがキーパーエリアからこれより近ければ蹴りに行かず、エリアからこれだけ外で待つ
STR_DET_MAX = 8.0               # detour：回り道がこれだけで終わらなければ、前の決め方（±60° の端へ弱く蹴る）に戻す
STR_WP_REACH = 0.35             # detour：回り道の点に着いたとする近さ
YIELD2_MAX = 6.0                # yield2：守るのはこれだけまで（相手が蹴らなければ取りに行く）
DET2_MAX = 5.0                  # detour2：回り道がこれだけで終わらなければ、前の決め方に戻す（detour の 8 秒を短くした）
DET2_OPP = 2.0                  # detour2：目で見た相手のキッカー（立っている）がボールからこれより近ければ、回り込まずに前の決め方ですぐ蹴る
PAIR_D = 1.5                    # pair：自分も相手のキッカーもボールからこれより近い時は、ゴールが ±60° の中にあるほうが蹴り、もう片方が守る
YIELD_GAP_OFF = 0.2             # pair：守りをやめるのは、相手のほうが近い差がこれより小さくなった時（始める時は YIELD_GAP。切り替わりのくり返しを防ぐ）
YIELD_SEEN = 1.5                # pair：守っている間は、相手をこれだけ見ていなくても守り続ける（始める時は 1 秒以内に見た相手）
YIELD_OFF_T = 1.0               # pair2：守っている間は、やめる決まりがこれだけ続いてからやめる（目で見た相手の体の高さが −0.7〜0.6 m にゆれて
                                # 「倒れた」と「立っている」が入れ替わり、守りがやめては始まっていた。種 5 の 40 秒の試験で、やめた 16 回のうち 12 回）
FRONT_B = np.pi / 2             # front：方策に渡すボールがこれより横・後ろなら、行きたい向きのボールに置き換える（kick_str2 はボールが胴の ±90° の中だけで学習した）
FRONT_MAX = np.radians(80)      # front：置き換えたボールの向きは、これより横にしない（学習の範囲の中）
FRONT_D = (1.0, STR_OBS_D)      # front：置き換えたボールまでの距離（本当のボールまでの距離を、この間に収める）
STR_BACK = 1.0                  # str：戻すパスの狙い：自分のゴールの線からこれだけ前の、真ん中（味方のキーパーの立つ辺り）


def front_ball(rel, cmd, go=None):
    """front：胴から見たボール rel が ±FRONT_B の外の時、方策に渡すボールを、行きたい向きの「止まったボール」に置き換える（胴から見た位置）。
    行きたい向き：行く点 go（胴から見た位置）があればその向き、なければ歩く指令の向き（その場で回るなら回る側の FRONT_MAX、止まっているなら正面）。
    ボールが後ろのまま回ると倒れた（1 体の試験：ボールが前なら 0/48、後ろなら 25/48。試合で倒れた 37 回のうち 29 回は 1 秒前にボールが後ろ。issue #7）。
    置き換えない時は None。"""
    if abs(float(np.arctan2(rel[1], rel[0]))) <= FRONT_B:
        return None
    if go is not None and np.hypot(*go) > 1e-6:
        a = float(np.arctan2(go[1], go[0]))
    elif abs(cmd[0]) + abs(cmd[1]) > 0.05:
        a = float(np.arctan2(cmd[1], cmd[0]))
    elif abs(cmd[2]) > 0.05:
        a = float(np.sign(cmd[2])) * FRONT_MAX
    else:
        a = 0.0
    a = float(np.clip(a, -FRONT_MAX, FRONT_MAX))
    return float(np.clip(np.hypot(*rel), *FRONT_D)) * np.array([np.cos(a), np.sin(a)])


class StrKicker(Kicker):
    """str：キッカーは寄って蹴る方策 kick_str1 だけで歩き・蹴る（README 1.5 の①〜④。起き上がりだけ別の方策）。
    蹴る向き：今いる所からボールへの向き（寄る向き）から ±60° の中に相手のゴールの狙う所があれば、そこへ蹴る（STR_VT）。
    なければ（④）味方のキーパーの辺りへ戻すパス（止まる辺りまでの速さ）。それも ±60° の外なら、±60° の端のうちゴールに近いほうへ
    弱く蹴って（STR_SET）向きを作り、追いかけて次にゴールへ蹴る。
    寄り方・蹴る 1 歩の決め方は学習（straight_env）と同じ式（straight_cmd）。ボールは自分の目とカルマンフィルタで測る。"""

    def setup_str(self, m, pre):
        self.sk = clear.AppKickController(m, pre, STR_POL)
        self.plan_s, self.wait_s = None, False
        self.st = dict(ks=None, ke=None, vx=0.0, hit=None, t_stop=None, b0=None)
        self.mode, self.held = "str", False
        self.str_start()

    def str_start(self):
        """寄って蹴る方策を始める（立った姿勢から。学習の始めと同じ）。"""
        k = self.sk
        k.phase, k.last_act, k.cmd, k.duty = 0.0, self.cl.walk.last_act.copy(), np.zeros(3), match.SHOOT["duty"]
        k.kobs, k.dbobs = np.zeros(10, np.float32), np.zeros(match.dc.N_DB, np.float32)
        self.plan_s, self.det_t0, self.det_over = None, None, False
        self.st.update(ks=None, ke=None, hit=None, t_stop=None)

    def to_shoot(self):                                                 # 起き上がった後（rise）：寄って蹴る方策へ
        super().to_shoot()
        self.str_start()

    def str_plan(self, b, p):
        """蹴る向き・足・速さを決める（①〜④）。"""
        ax = self.attack_x
        a_b = float(np.arctan2(*(b - p)[::-1]))
        g = np.array([ax * scene.FIELD_X, self.aim_y])
        a_g = float(np.arctan2(*(g - b)[::-1]))
        k_ = np.array([-ax * (scene.FIELD_X - STR_BACK), 0.0])
        a_k = float(np.arctan2(*(k_ - b)[::-1]))
        if abs(wrap(a_g - a_b)) <= sc.AIM_MAX:
            aim, vt, kind = a_g, STR_VT, "前"
            self.det_t0, self.det_over = None, False
        elif abs(wrap(a_k - a_b)) <= sc.AIM_MAX:                        # ④ 味方のキーパーへ戻す：止まる辺りまでの速さ（蹴った直後に約 4 割落ちてから転がる）
            s_ = max(float(np.linalg.norm(k_ - b)) - 1.0, 1.0)
            aim, vt, kind = a_k, float(np.clip(np.sqrt(2 * scene.ROLL_DECEL * s_) / 0.6, 2.0, 6.0)), "戻す"
            self.det_t0, self.det_over = None, False
        elif "detour" in FIX and not getattr(self, "det_over", False) and not self.det_opp(b):   # detour：ボールの後ろ（ゴールの反対へ WP_BACK）へ回ってから、まっすぐ寄ってゴールへ蹴る
            S, W, via = sc.detour_points(p, b, a_g)                     # （±60° の端へ弱く蹴る「横」は 243 回のうち、次に味方がゴールへ蹴ったのは 58 回。
            wp = [self.det_clip(S), self.det_clip(W)] if via else [self.det_clip(W)]   #  種 1〜48。2026-12-10 に聞いて決めた。README 1.5 の③）
            return dict(b=b.copy(), aim=float(wrap(a_g)), vt=STR_VT, kind="回る", wp=wp, side=0)
        else:
            aim, vt, kind = a_b + np.sign(wrap(a_g - a_b)) * sc.AIM_MAX, STR_SET, "横"   # 弱く蹴って向きを作る
        aim = float(wrap(aim))
        return dict(b=b.copy(), aim=aim, vt=vt, kind=kind, side=int(sc.kick_side(wrap(aim - a_b))))

    def think_(self, d):
        kf, t = self.kf, float(d.time)
        self.d_now = d
        forget_stale(self, d)
        self.see(d)
        self.look_around(d)
        p, yaw = self.pos(d), yaw_of(d, self.trunk)
        k, st = self.sk, self.st
        if self.ko_wait:                                                # 相手のキックオフ：置かれた所で足踏みして待つ
            if kf.x is not None and (t > KO_MAX or (kf.speed() > 0.3 and kf.hits > 0)):
                self.ko_wait = False
            else:
                self.mode = "ko_wait"
                k.cmd, k.kobs = np.zeros(3), np.zeros(10, np.float32)
                self.str_obs(d, p, yaw, kf.x[:2] if kf.x is not None else p, np.zeros(2), 0.0)
                return
        if getattr(self, "keep_wait", False):                          # 相手のキーパーのキープ・8 秒を超えた後の再開（A8。審判の合図）：ボールから離れて待つ
            self.mode, self.plan_s = "keep_wait", None
            st.update(ks=None, ke=None, hit=None, t_stop=None)
            if kf.x is not None:
                b = kf.x[:2].copy()
                w = self.keep_spot(d, p, b)
                if w is not None:                                       # ボールに近い・相手の寄る線の上：離れた点の方を向いてから歩く
                    cmd = sc.point_command(rot(-yaw, w - p))            # （寄る式 approach_command は前にボールがある前提で、遠ざかる向きへは回りきれなかった）
                    k.cmd = np.array([cmd[0], cmd[1], np.clip(cmd[2], -0.5, 0.5)])   # 回る速さは学習の範囲（±0.5）
                    k.kobs = np.zeros(10, np.float32)
                    self.str_obs(d, p, yaw, b, np.zeros(2), float(np.arctan2(*(b - p)[::-1])), go=w)
                    return
            k.cmd, k.kobs = np.zeros(3), np.zeros(10, np.float32)
            self.str_obs(d, p, yaw, kf.x[:2] if kf.x is not None else p, np.zeros(2), yaw)
            return
        if st["hit"] is not None:                                       # 蹴った後：同じ指令を HOLD 秒、RAMP 秒かけて止まる（学習と同じ）
            self.mode = "after"
            b, bw = self.roll_obs(t, kf)
            if t <= st["ke"] + STR_HOLD:
                k.cmd = np.array([st["vx"], 0.0, 0.0])
                k.kobs = np.zeros(10, np.float32)
            else:
                if st["t_stop"] is None:
                    st["t_stop"], st["cmd0"] = t, k.cmd.copy()
                r_ = min((t - st["t_stop"]) / STR_RAMP, 1.0)
                k.cmd, k.kobs = st["cmd0"] * (1.0 - r_), np.zeros(10, np.float32)
                if r_ >= 1.0:
                    self.mode = "str"
                    self.plan_s = None
                    st.update(ks=None, ke=None, hit=None, t_stop=None)
            self.str_obs(d, p, yaw, b, bw, self.plan_s["aim"] if self.plan_s else yaw)
            return
        if kf.x is None or t - self.last_seen > STR_LOST:               # 見失った：その場で回って探す（首も振る）
            self.mode, self.plan_s = "search", None
            st.update(ks=None, ke=None)
            q = kf.x[:2] if kf.x is not None else np.zeros(2)
            s_dir = 1.0 if wrap(float(np.arctan2(*(q - p)[::-1])) - yaw) >= 0 else -1.0
            k.cmd, k.kobs = np.array([0.0, 0.0, 0.4 * s_dir]), np.zeros(10, np.float32)
            self.str_obs(d, p, yaw, q, np.zeros(2), yaw)
            return
        b, bw = kf.x[:2].copy(), kf.x[3:5].copy()
        sp = float(np.hypot(*bw))
        for gx, ax_ in AREAS:                                           # ボールがキーパーエリアのそば：入らずに、エリアから STR_AREA 外で待つ
            dist, n_out = area_out(b, gx, ax_)
            if dist < STR_AREA and st["ks"] is None:
                self.mode, self.plan_s = "wait", None
                w = b + n_out * (STR_AREA + 0.4 - dist)
                self.str_go(d, p, yaw, w, b, bw)
                return
        if "yield2" in FIX and st["ks"] is None:                        # yield2：相手のキッカーのほうがボールに近い：取りに行かずに、ボールと自分のゴールの間で守る
            w = self.yield_spot(d, p, b, bw, sp)                         # （2 体が同じボールへまっすぐ寄り、相手のキッカーとぶつかって倒れた 317 回。種 1〜48。2026-12-10 に聞いて決めた）
            if w is not None:
                self.mode, self.plan_s = "yield", None
                self.str_go(d, p, yaw, w, b, bw)
                return
        if sp > STR_SLOW and st["ks"] is None:                          # 転がっている：止まる所へ寄る（蹴らない）
            self.mode, self.plan_s = "str", None
            stop = b + bw / sp * sp ** 2 / (2 * scene.ROLL_DECEL)
            stop = np.clip(stop, [-scene.FIELD_X + 0.3, -scene.FIELD_Y + 0.3], [scene.FIELD_X - 0.3, scene.FIELD_Y - 0.3])
            self.str_go(d, p, yaw, stop, stop, np.zeros(2))
            return
        if self.plan_s is None or (st["ks"] is None and np.linalg.norm(b - self.plan_s["b"]) > STR_REPLAN):
            self.plan_s = self.str_plan(b, p)
        ps = self.plan_s
        if ps["kind"] == "回る":                                        # detour：点の方を向いてから歩く（回る速さは学習の範囲 ±0.5。keep_wait と同じ式）
            if getattr(self, "det_t0", None) is None:
                self.det_t0 = t
                self.log.setdefault("detours", []).append(dict(t=round(t, 2), ball=np.round(b, 2).tolist()))
            while ps["wp"] and np.linalg.norm(ps["wp"][0] - p) < STR_WP_REACH:
                ps["wp"].pop(0)
            if t - self.det_t0 > (DET2_MAX if "detour2" in FIX else STR_DET_MAX) or self.det_opp(b):   # 回り終わらない・相手が寄ってきた：前の決め方（±60° の端へ弱く蹴る）に戻す
                self.det_over = True
                self.log["detours"][-1]["over"] = round(t, 2)
                if self.det_opp(b):
                    self.log["detours"][-1]["opp"] = True
            if self.det_over or not ps["wp"]:                           # 着いた：ここから決め直す（ゴールが ±60° の中なら、まっすぐ寄って蹴る）
                self.plan_s = ps = self.str_plan(b, p)
            if ps["kind"] == "回る":
                self.mode = "detour"
                cmd = sc.point_command(rot(-yaw, ps["wp"][0] - p))
                k.cmd, k.kobs = np.array([cmd[0], cmd[1], np.clip(cmd[2], -0.5, 0.5)]), np.zeros(10, np.float32)
                self.str_obs(d, p, yaw, b, bw, ps["aim"], go=ps["wp"][0])
                return
        rel, bvel = rot(-yaw, b - p), rot(-yaw, bw)
        e = float(wrap(ps["aim"] - yaw))
        side = ps["side"]
        cmd = sc.approach_command(rel, side)
        f, du = k.freq, match.SHOOT["duty"]
        if st["ks"] is None:                                            # 蹴る 1 歩を決めてよいか（学習と同じ）
            ph = (k.phase + (0.0 if side == 0 else 0.5)) % 1.0
            delta = (du - ph) % 1.0
            t_start = t + (delta + np.ceil(max(STR_LEAD * f - delta, 0.0))) / f
            if sc.kick_ok(e, rel, side, cmd[0], t_start - t + (1 - du) / (2 * f)):
                st.update(ks=t_start, ke=t_start + (1 - du) / f, vx=float(cmd[0]))
                self.t_contact, self.side, self.a, self.fwd_kind = None, side, ps["aim"], ps["kind"]
        if st["ks"] is not None and t >= st["ks"] - 0.3 and kf.speed() > clear.APP_KICKED_V:   # 当てた（目で見たボールが速くなった）
            st["hit"] = t
        if st["ks"] is not None and st["hit"] is None and t > st["ke"] + 0.3:   # 当たらないまま蹴る 1 歩を過ぎた：寄り直す
            st.update(ks=None, ke=None)
        if st["ks"] is None:
            self.mode = "str"
            k.cmd, k.kobs = cmd, np.zeros(10, np.float32)
        else:
            self.mode = "kick" if t >= st["ks"] - 0.3 else "str"         # 審判の「蹴る動きの中の蹴る足」（1.2）は、蹴る 1 歩の 0.3 秒前から
            k.cmd = np.array([st["vx"], np.clip(cmd[1], -0.1, 0.1), np.clip(cmd[2], -0.3, 0.3)])
            k.kobs = np.hstack([1.0, side == 0, side == 1, np.clip(st["ks"] - t, 0.0, 1.5), st["ks"] <= t <= st["ke"], rel, bvel, ps["vt"]]).astype(np.float32)
        self.str_obs(d, p, yaw, b, bw, ps["aim"])

    def det_opp(self, b):
        """detour2：目で見た相手のキッカー（1 秒以内に見た・立っている）がボールから DET2_OPP より近い。
        （回り込みの間に相手に先に蹴られる。ボールが止まってから蹴るまでの間、回り込みが 357 秒。種 1〜48。2026-12-10 に聞いて決めた）"""
        d = self.d_now
        return ("detour2" in FIX and d.time - self.opp_t < 1.0 and self.opp_z > OPP_UP
                and float(np.linalg.norm(self.opp_p - b)) < DET2_OPP)

    def det_clip(self, w):
        """detour：回り道の点は、板から 0.5 m 内側・どのエリアの線からも AREA_KEEP 外。"""
        lim = np.array([scene.FIELD_X, scene.FIELD_Y]) - 0.5
        w = np.clip(np.asarray(w, float), -lim, lim)
        for gx, ax_ in AREAS:
            dist_a, n_out = area_out(w, gx, ax_)
            if dist_a < AREA_KEEP:
                w = w + n_out * (AREA_KEEP - dist_a)
        return w

    def yield_spot(self, d, p, b, bw, sp):
        """yield2：目で見た相手（立っている）が、ボール（転がっていれば止まる所）に自分より YIELD_GAP 以上近ければ、守る所
        （そこから自分のゴールの真ん中の向きへ YIELD_WAIT）。でなければ None。YIELD2_MAX 秒守っても相手が蹴らなければ取りに行く。"""
        t = float(d.time)
        q = b if sp <= STR_SLOW else b + bw / sp * sp ** 2 / (2 * scene.ROLL_DECEL)
        t0 = getattr(self, "yield_t0", None)
        if "pair" in FIX:
            ok = self.pair_yield(p, q, t, t0 is not None)
        else:
            ok = (t - self.opp_t < 1.0 and self.opp_z > OPP_UP
                  and float(np.linalg.norm(self.opp_p - q)) < float(np.linalg.norm(p - q)) - YIELD_GAP)
        if not ok or (t0 is not None and t - t0 > YIELD2_MAX):
            if not ok:
                self.yield_t0 = None
            return None
        if t0 is None:
            self.yield_t0 = t
            self.log.setdefault("yields", []).append(round(t, 2))
        g = np.array([-self.attack_x * scene.FIELD_X, 0.0]) - q
        w = q + g / max(float(np.linalg.norm(g)), 1e-9) * YIELD_WAIT
        lim = np.array([scene.FIELD_X, scene.FIELD_Y]) - 0.5
        w = np.clip(w, -lim, lim)
        for gx, ax_ in AREAS:                                           # キーパーエリアには入らない
            dist_a, n_out = area_out(w, gx, ax_)
            if dist_a < AREA_KEEP:
                w = w + n_out * (AREA_KEEP - dist_a)
        return w

    def pair_yield(self, p, q, t, now):
        """pair：守るか。now は今守っているか。
        - 2 体ともボール（止まる所 q）から PAIR_D より近い：ゴールが ±60° の中にあるのが自分だけなら蹴りに行く、相手だけなら守る
          （相手から見たゴールは、自分のゴール。相手の寄る向きは、目で見た相手からボールへの向き）
        - ほか（どちらも・どちらでもない・離れている）：近いほうが行く。始めるのは相手が YIELD_GAP 以上近い時、
          やめるのは差が YIELD_GAP_OFF より小さくなった時（切り替わりのくり返しを防ぐ）
        （喧嘩 149 秒のうち 4 割がゴールのそばの隅。守りの始まりの間は中央値 0.34 秒。種 1〜48。2026-12-10 に聞いて決めた）"""
        if "pair2" in FIX and now:
            if self.pair_yield_(p, q, t, True):
                self.yield_off = None
                return True
            if getattr(self, "yield_off", None) is None:
                self.yield_off = t
            return t - self.yield_off < YIELD_OFF_T
        self.yield_off = None
        return self.pair_yield_(p, q, t, now)

    def pair_yield_(self, p, q, t, now):
        if not (t - self.opp_t < (YIELD_SEEN if now else 1.0) and self.opp_z > OPP_UP):
            return False
        o = self.opp_p
        my_d, op_d = float(np.linalg.norm(p - q)), float(np.linalg.norm(o - q))
        if my_d < PAIR_D and op_d < PAIR_D:
            ax = self.attack_x
            a_me, a_op = float(np.arctan2(*(q - p)[::-1])), float(np.arctan2(*(q - o)[::-1]))
            g_me, g_op = np.array([ax * scene.FIELD_X, 0.0]) - q, np.array([-ax * scene.FIELD_X, 0.0]) - q
            me_ok = abs(wrap(float(np.arctan2(g_me[1], g_me[0])) - a_me)) <= sc.AIM_MAX
            op_ok = abs(wrap(float(np.arctan2(g_op[1], g_op[0])) - a_op)) <= sc.AIM_MAX
            if me_ok != op_ok:
                return op_ok
        return op_d < my_d - (YIELD_GAP_OFF if now else YIELD_GAP)

    def keep_spot(self, d, p, b):
        """待つ所（A8）：ボールから KEEP_D + KEEP_MARGIN より遠く、相手からボールへの線から KEEP_LANE より遠く。今の所でよければ None。"""
        w, moved = p.copy(), False
        if d.time - self.opp_t <= KEEP_SEEN:                            # 相手の寄る線（相手 → ボール）から横へよける
            o = self.opp_p
            seg = b - o
            L2 = float(seg @ seg)
            if L2 > 1e-6:
                s_ = float(np.clip((w - o) @ seg / L2, 0.0, 1.0))
                off = w - (o + s_ * seg)
                lat = float(np.linalg.norm(off))
                if lat < KEEP_LANE:
                    nrm = off / lat if lat > 1e-6 else np.array([-seg[1], seg[0]]) / np.sqrt(L2)
                    w, moved = w + nrm * (KEEP_LANE + 0.5 - lat), True
        v = w - b
        dist = float(np.linalg.norm(v))
        if dist < KEEP_D + KEEP_MARGIN:                                 # ボールから遠ざかる
            w, moved = b + v / max(dist, 1e-6) * (KEEP_D + KEEP_MARGIN + 0.3), True
        if not moved:
            return None
        lim = np.array([scene.FIELD_X, scene.FIELD_Y]) - 0.5
        w = np.clip(w, -lim, lim)
        for gx, ax_ in AREAS:                                           # キーパーエリアには入らない（A5）
            dist_a, n_out = area_out(w, gx, ax_)
            if dist_a < AREA_KEEP:
                w = w + n_out * (AREA_KEEP - dist_a)
        return w

    def str_go(self, d, p, yaw, w, b, bw):
        """点 w の手前へ寄る（蹴らない）。観測のボールは b（止まる所へ寄る時は、その所を止まったボールとして見せる）。"""
        self.st.update(ks=None, ke=None)
        rel_w = rot(-yaw, w - p)
        side = int(sc.kick_side(0.0)) if self.plan_s is None else self.plan_s["side"]
        self.sk.cmd, self.sk.kobs = sc.approach_command(rel_w, side), np.zeros(10, np.float32)
        a_ = float(np.arctan2(*(b - p)[::-1]))
        self.str_obs(d, p, yaw, b, bw, a_, go=w)

    def roll_obs(self, t, kf):
        """当てた 0.1 秒後からは、ボールがまっすぐ転がり続けたとして観測を作る（学習の場には板もほかのロボットもない。clear.py の app_step と同じ）。"""
        st = self.st
        b, bw = kf.x[:2].copy(), kf.x[3:5].copy()
        if t < st["hit"] + 0.1 or st["b0"] is None:
            st["b0"] = (b.copy(), bw.copy(), t)
            return b, bw
        b0, w0, t0 = st["b0"]
        sp = float(np.hypot(*w0))
        s_ = max(sp - scene.ROLL_DECEL * (t - t0), 0.0)
        u = w0 / max(sp, 1e-9)
        return b0 + u * (sp ** 2 - s_ ** 2) / (2 * scene.ROLL_DECEL), u * s_

    def str_obs(self, d, p, yaw, b, bw, aim, go=None):
        """方策に足して渡す 7 つ（ボールの位置・速さ（胴から）・蹴る向きとのずれ・0）。遠いボールは向きはそのままで STR_OBS_D m にする。
        front：蹴る 1 歩を決めていない時に、ボールが横・後ろなら、行きたい向き（行く点 go・歩く指令）のボールに置き換える（front_ball）。"""
        rel, bvel = rot(-yaw, b - p), rot(-yaw, bw)
        n = float(np.linalg.norm(rel))
        if n > STR_OBS_D:
            rel = rel * STR_OBS_D / n
        e = float(wrap(aim - yaw))
        if "front" in FIX and self.sk.kobs[0] == 0:
            fb = front_ball(rel, self.sk.cmd, None if go is None else rot(-yaw, go - p))
            if fb is not None:
                rel, bvel, e = fb, np.zeros(2), float(np.arctan2(fb[1], fb[0]))
        self.sk.dbobs = np.array([rel[0], rel[1], bvel[0], bvel[1], np.cos(e), np.sin(e), 0.0], np.float32)

    def act(self, d):
        if self.mode in ("getup", "down") or (self.mode == "stand" and self.stand_k1):
            super().act(d)
            if self.mode == "stand" and self.stand_k1:
                self.sk.last_act = self.cl.walk.last_act.copy()
            return
        self.sk.act_step(d)
        self.cl.walk.last_act = self.sk.last_act.copy()

    def keep_off_walls(self, d):                                        # 板とエリアの柵は使わない（指令は寄って蹴る式だけ）
        return


STR_LEAD, STR_HOLD, STR_RAMP = 0.5, 0.6, 1.0   # str：蹴る 1 歩の始まりまでの最短・蹴る 1 歩の後に同じ指令を続ける・止まるまで（学習の範囲の中。measure_straight と同じ）


class Keeper(KeeperBrain):
    """キーパー：K4 の頭脳に、見失ったらその場で回って探すのを足したもの（ゴールの線の上のボールは真後ろにあり、首を振っても見えなかった）。
    8 秒を超えた後の相手の再開を待つ間（A8。審判の合図 keep_wait）は、蹴り出しに行かず位置取りのまま。"""

    def think(self, d):
        if getattr(self, "keep_wait", False):
            self.cl.in_area = lambda p, margin=0.0: False               # 蹴り出すボールの所を、ないことにする
            try:
                super().think(d)
            finally:
                del self.cl.in_area
            return
        super().think(d)

    def act(self, d):
        if self.mode == "pos" and lost(self.eye, d):
            p, yaw = self.walk.pose(d)
            t = self.walk.target
            if t is None or abs(wrap(t[2] - yaw)) < 0.1 or np.linalg.norm(t[:2] - p) > 0.3:
                self.walk.set_target(p[0], p[1], yaw + clear.YAW_STEP)
            self.walk.act_step(d)
            return
        super().act(d)


GUARD_POL = os.environ.get("M1_GUARD", "")      # guard：キーパーは学習した方策（guard2 など。README 1.5 の⑤〜⑨、段階 S3）だけで歩き・守り・蹴り出す。空なら K4 の頭脳
GUARD_DEPTH = 1.0               # guard：位置取りの点の、ゴールの真ん中からの距離（学習は 0.5〜1.2 m。K4 の DEPTH と同じ）
GUARD_OBS_D = 8.0               # guard：方策に渡すボールまでの距離の上限（学習のシュートは 7 m まで）
GUARD_SHOT_V = 1.0              # guard：ボールがこれより速く自分のゴールの枠へ向かったら「セーブ」（倒れてよい間。指令の式は同じ）
GUARD_SHOT_X = 7.0              # guard：ボールがゴールの線からこれだけ以内の時だけ「セーブ」にする（K4 の SAVE_X と同じ）
GUARD_SEEN = 3.0                # guard：味方のキッカーをこれだけ以内に見ていれば、パスの相手にする
GUARD_HOLD = 3.0                # guard：味方のキッカーが ±60° の中に入るのを待つ長さ（⑨。学習は 0.5〜3 秒）
GUARD_QUICK = 6.0               # guard：蹴り出しを始めてからこれだけたったら、向きを変えずに相手のゴールの方（±60° の端まで）へ蹴る（A8 は 8 秒）
GUARD_NEAR = STR_AREA + 0.15    # gnear：キーパーは、エリアの外のこれだけまでのボールも蹴り出す（キッカーが待つ STR_AREA より少し広く。目のずれで隙間を作らない）


class GuardController(clear.AppKickController):
    """キーパーの方策（guard_env）：寄って蹴る方策の観測に、5 つ（ゴールの真ん中（胴から、前・横）・ゴールの正面の向き（胴の座標、cos・sin）・
    位置取りか（1）／蹴り出しか（0））を足したもの。"""
    def __init__(self, m, prefix, name):
        self.ang_obs, self.n_extra = False, 10
        match.ShootController.__init__(self, m, match.load_mean_policy(name, obs=(86 + match.dc.N_DB + 5, 123 + match.dc.N_DB + 8)), prefix)
        self.kobs = np.zeros(self.n_extra, np.float32)
        self.s_perm, self.s_sign = np.r_[self.s_perm, len(self.s_perm)], np.r_[self.s_sign, 1.0]
        n = len(self.s_perm)
        self.s_perm_db = np.r_[self.s_perm, n + np.arange(match.dc.N_DB), n + match.dc.N_DB + np.arange(5)]
        self.s_sign_db = np.r_[self.s_sign, match.dc.DB_SIGN, [1.0, -1.0, 1.0, -1.0, 1.0]]   # 左右反転：ゴールの横・向きの sin の符号が変わる（guard_env と同じ）
        self.db_policy, self.db_on = self.policy, True
        self.duty = match.SHOOT["duty"]
        self.gobs = np.zeros(5, np.float32)

    def obs(self, d):
        return np.hstack([super().obs(d), self.gobs]).astype(np.float32)


class GuardKeeper(Keeper):
    """guard：キーパーは方策 guard2 だけで、位置取り・セーブ・蹴り出しをする（起き上がりと、起きた後に立て直すのだけ別の方策。K4 と同じ）。
    指令は学習と同じ式：位置取りは guard_cmd（ボールがゴールへ転がる間は通る線への垂線の足）、蹴り出しは straight_cmd（キッカーと同じ）。
    蹴る向き（⑨）：寄る向きの ±60° の中に味方のキッカーがいればパス。いなければ GUARD_HOLD 秒まで待ち、それでもだめなら向きを変えて
    （回り道）キッカーへ、キッカーが見えなければ相手のゴールへ。GUARD_QUICK 秒たったら、そのまま相手のゴールの方（±60° の端まで）へ。
    ボールと味方は自分の目で測る。"""

    def __init__(self, m, d, renderer, getup, prefix, goal_x, attack):
        super().__init__(m, d, renderer, getup, prefix, goal_x, attack)
        self.gk = GuardController(m, prefix, GUARD_POL)
        self.n = np.array([float(attack), 0.0])                         # ゴールの正面の向き
        self.gst = dict(ks=None, ke=None, vx=0.0, hit=None, t_stop=None)
        self.plan_g, self.c_t0 = None, None
        self.g_start()

    def g_start(self):
        """方策を始める（立った姿勢から。前の出力は keeper1 のもの）。"""
        g = self.gk
        g.phase, g.last_act, g.cmd = 0.0, self.walk.last_act.copy(), np.zeros(3)
        g.kobs, g.dbobs = np.zeros(10, np.float32), np.zeros(match.dc.N_DB, np.float32)

    def g_obs(self, p, yaw, b, bw, aim, guard):
        """方策に足して渡すもの：ボールの 7 つ（キッカーと同じ並び。遠いボールは向きはそのままで GUARD_OBS_D m にする）と、ゴールの 5 つ。"""
        rel, bvel = rot(-yaw, b - p), rot(-yaw, bw)
        r = float(np.linalg.norm(rel))
        if r > GUARD_OBS_D:
            rel = rel * GUARD_OBS_D / r
        e = float(wrap(aim - yaw))
        self.gk.dbobs = np.array([rel[0], rel[1], bvel[0], bvel[1], np.cos(e), np.sin(e), 0.0], np.float32)
        a = float(np.arctan2(self.n[1], self.n[0])) - yaw
        self.gk.gobs = np.array([*rot(-yaw, self.G - p), np.cos(a), np.sin(a), float(guard)], np.float32)

    def shot(self):
        """目で見たボールが、自分のゴールの枠へ向かって GUARD_SHOT_V より速く転がっている。"""
        kf = self.eye.kf
        if kf.x is None or kf.speed() < GUARD_SHOT_V:
            return False
        b, v = kf.x[:2], kf.x[3:5]
        if v[0] * self.ax >= 0 or (b[0] - self.gx) * self.ax > GUARD_SHOT_X:
            return False
        t = (self.gx - b[0]) / v[0]
        return t > 0 and abs(b[1] + v[1] * t) < scene.GOAL_Y + 0.3

    def pass_vt(self, q, b):
        """味方の所 q の辺りで止まる速さ（蹴った直後に約 4 割落ちてから転がる。キッカーの戻すパスと同じ）。"""
        s_ = max(float(np.linalg.norm(q - b)) - 1.0, 1.0)
        return float(np.clip(np.sqrt(2 * scene.ROLL_DECEL * s_) / 0.6, 2.0, 6.0))

    def g_plan(self, d, b, p):
        """蹴る向き（⑨）・速さ・足・回り道の点。"""
        eye, t = self.eye, float(d.time)
        a_b = float(np.arctan2(*(b - p)[::-1]))
        O = np.array([-self.gx, 0.0])                                    # 相手のゴールの真ん中
        a_o = float(np.arctan2(*(O - b)[::-1]))
        held = t - self.c_t0
        mate = eye.mate_p.copy() if t - eye.mate_t <= GUARD_SEEN else None
        a_k = float(np.arctan2(*(mate - b)[::-1])) if mate is not None else None
        if a_k is not None and abs(wrap(a_k - a_b)) <= sc.AIM_MAX:
            aim, vt, kind = a_k, self.pass_vt(mate, b), "パス"
        elif held < GUARD_HOLD:
            return dict(b=b.copy(), kind="待つ")
        elif held < GUARD_QUICK:
            aim, vt, kind = (a_k, self.pass_vt(mate, b), "向きを変えてパス") if a_k is not None else (a_o, STR_VT, "向きを変えてゴールへ")
        else:
            aim, vt, kind = a_b + float(np.clip(wrap(a_o - a_b), -sc.AIM_MAX + 1e-3, sc.AIM_MAX - 1e-3)), STR_VT, "ゴールの方"
        aim = float(wrap(aim))
        wp = []
        if sc.need_detour(aim - a_b):
            S, W, via = sc.detour_points(p, b, aim)
            wp = [S, W] if via else [W]
        return dict(b=b.copy(), aim=aim, vt=vt, kind=kind, wp=wp, side=int(sc.kick_side(wrap(aim - a_b))))

    def g_zone(self, b):
        """蹴り出しに行くボール：エリアの中。gnear：エリアの外 GUARD_NEAR まで（キッカーはエリアから STR_AREA より近いボールへ行かずに待つので、
        エリアの中だけでは、すぐ外で止まったボールにだれも行かなかった。種 1〜48 で 438 秒・種 21 は 13.5〜119.5 秒。K4 の keeper_zone と同じ考え）"""
        if self.cl.in_area(b):
            return True
        return "gnear" in FIX and area_out(b, self.gx, self.ax)[0] < GUARD_NEAR and in_field(b, 0.0)

    def g_mode(self, d, mode):
        self.set_mode(d, mode)
        if mode == "clear":
            self.c_t0, self.plan_g = float(d.time), None
        self.gst.update(ks=None, ke=None, hit=None, t_stop=None)
        self.cl.k_start = self.cl.k_end = None

    def think(self, d):
        eye, kf, t = self.eye, self.eye.kf, float(d.time)
        if self.mode in ("getup", "stand"):                             # 起き上がり・立て直す：K4 と同じ（getup_k3・keeper1）
            before = self.mode
            KeeperBrain.think(self, d)
            if before == "stand" and self.mode == "pos":
                self.g_start()
            return
        eye.see(d)
        eye.look_around(d)
        down = eye.is_down(d)
        p, yaw = self.walk.pose(d)
        g, st = self.gk, self.gst
        aim_n = float(np.arctan2(self.n[1], self.n[0]))
        if self.mode == "save":                                         # セーブ：倒れてよい。終わった時に倒れていれば起き上がる
            dt = t - self.t_mode
            over = (dt > kb.SAVE_MAX or kf.x is None or kf.speed() < kb.SLOW or kf.x[3] * self.ax > 0.2
                    or (kf.x[0] - self.gx) * self.ax < -scene.BALL_R)
            if dt > kb.SAVE_MIN and over:
                self.log["saves"][-1]["t_end"] = round(t, 2)
                self.g_mode(d, "getup" if down else "pos")
                if down:
                    return
        elif down:
            self.g_mode(d, "getup")
            return
        if self.mode != "save" and self.shot():
            self.log["saves"].append(dict(t=round(t, 2), ball=np.round(kf.x[:2], 2).tolist(), v=np.round(kf.x[3:5], 2).tolist()))
            self.g_mode(d, "save")
        if kf.x is None or lost(eye, d):                                # 見失った：その場で回って探す（首も振る）
            if self.mode == "clear" and st["hit"] is None:
                self.g_mode(d, "pos")
            q = kf.x[:2] if kf.x is not None else self.G + self.n
            s_dir = 1.0 if wrap(float(np.arctan2(*(q - p)[::-1])) - yaw) >= 0 else -1.0
            g.cmd, g.kobs = np.array([0.0, 0.0, 0.4 * s_dir]), np.zeros(10, np.float32)
            self.g_obs(p, yaw, q, np.zeros(2), aim_n, self.mode != "clear")
            return
        b, bw = kf.x[:2].copy(), kf.x[3:5].copy()
        if self.mode == "clear" and st["hit"] is not None:              # 蹴った後：同じ指令を HOLD 秒、RAMP 秒かけて止まる（キッカーと同じ）
            self.cl.mode = "after"
            if t <= st["ke"] + STR_HOLD:
                g.cmd = np.array([st["vx"], 0.0, 0.0])
            else:
                if st["t_stop"] is None:
                    st["t_stop"], st["cmd0"] = t, g.cmd.copy()
                r_ = min((t - st["t_stop"]) / STR_RAMP, 1.0)
                g.cmd = st["cmd0"] * (1.0 - r_)
                if r_ >= 1.0:
                    self.g_mode(d, "pos")
            g.kobs = np.zeros(10, np.float32)
            self.g_obs(p, yaw, b, bw, self.plan_g["aim"], False)
            return
        clear_ok = (not getattr(self, "keep_wait", False) and self.mode != "save" and self.g_zone(b)
                    and (kf.speed() < kb.SLOW or (self.mode == "clear" and st["ks"] is not None)))
        if clear_ok and self.mode != "clear":
            self.g_mode(d, "clear")
        elif not clear_ok and self.mode == "clear":
            self.g_mode(d, "pos")
        if self.mode != "clear":                                        # 位置取り・セーブ：ボールの方を向き、目標の点へ前後・横に歩く（guard_cmd）
            tgt = gc.guard_target(self.G, self.n, p, b, bw, GUARD_DEPTH, True)
            g.cmd = gc.guard_command(rot(-yaw, tgt - p), wrap(float(np.arctan2(*(b - p)[::-1])) - yaw))
            g.kobs = np.zeros(10, np.float32)
            self.g_obs(p, yaw, b, bw, aim_n, True)
            return
        quick = "gquick" in FIX and t - self.c_t0 >= GUARD_QUICK and self.plan_g is not None and self.plan_g["kind"] != "ゴールの方"
        # gquick：GUARD_QUICK 秒たっても回り道が終わらなければ、決め直して相手のゴールの方へ（決め直しはボールが動いた時だけで、種 46 では回り道に 10 秒かかった）
        if self.plan_g is None or (st["ks"] is None and (np.linalg.norm(b - self.plan_g["b"]) > STR_REPLAN or self.plan_g["kind"] == "待つ" or quick)):
            self.plan_g = self.g_plan(d, b, p)
        ps = self.plan_g
        if ps["kind"] == "待つ":                                        # 味方のキッカーが ±60° の中に入るのを、その場で立って待つ
            self.cl.mode = "wait"
            g.cmd, g.kobs = np.zeros(3), np.zeros(10, np.float32)
            self.g_obs(p, yaw, b, bw, float(np.arctan2(*(b - p)[::-1])), False)
            return
        if ps["wp"]:                                                    # 回り道：点の方を向いてから歩く。最後の点に着いたら、そこからボールへまっすぐ寄る
            if np.linalg.norm(ps["wp"][0] - p) < sc.WP_REACH:
                ps["wp"].pop(0)
                if not ps["wp"]:
                    ps["side"] = int(sc.kick_side(wrap(ps["aim"] - float(np.arctan2(*(b - p)[::-1])))))
            if ps["wp"]:
                self.cl.mode = "detour"
                g.cmd, g.kobs = sc.point_command(rot(-yaw, ps["wp"][0] - p)), np.zeros(10, np.float32)
                self.g_obs(p, yaw, b, bw, ps["aim"], False)
                return
        rel, bvel = rot(-yaw, b - p), rot(-yaw, bw)
        e = float(wrap(ps["aim"] - yaw))
        side = ps["side"]
        cmd = sc.approach_command(rel, side)
        f, du = g.freq, match.SHOOT["duty"]
        if st["ks"] is None:                                            # 蹴る 1 歩を決めてよいか（学習と同じ）
            ph = (g.phase + (0.0 if side == 0 else 0.5)) % 1.0
            delta = (du - ph) % 1.0
            t_start = t + (delta + np.ceil(max(STR_LEAD * f - delta, 0.0))) / f
            if sc.kick_ok(e, rel, side, cmd[0], t_start - t + (1 - du) / (2 * f)):
                st.update(ks=t_start, ke=t_start + (1 - du) / f, vx=float(cmd[0]))
                self.log.setdefault("clears", []).append(dict(t=round(t, 2), kind=ps["kind"], aim=round(float(np.degrees(ps["aim"])), 1),
                                                               vt=round(ps["vt"], 2), held=round(t - self.c_t0, 2)))
                self.cl.side, self.cl.k_start, self.cl.k_end = side, st["ks"], st["ke"]   # 審判の記録（蹴り出しの足・蹴る 1 歩から何秒）のため
                self.cl.log["kicks"].append(dict(t=round(t, 2), side="左右"[side], aim=round(float(np.degrees(ps["aim"])), 1), start=round(st["ks"], 2)))
        if st["ks"] is not None and t >= st["ks"] - 0.3 and kf.speed() > clear.APP_KICKED_V:   # 当てた（目で見たボールが速くなった）
            st["hit"] = t
            self.cl.k_end = st["ke"]
        if st["ks"] is not None and st["hit"] is None and t > st["ke"] + 0.3:   # 当たらないまま蹴る 1 歩を過ぎた：寄り直す
            st.update(ks=None, ke=None)
            self.cl.k_start = self.cl.k_end = None
        if st["ks"] is None:
            self.cl.mode = "approach"
            g.cmd, g.kobs = cmd, np.zeros(10, np.float32)
        else:
            self.cl.mode = "kick" if t >= st["ks"] - 0.3 else "approach"   # 審判の記録の「蹴り出し」は、蹴る 1 歩の 0.3 秒前から（キッカーと同じ）
            g.cmd = np.array([st["vx"], np.clip(cmd[1], -0.1, 0.1), np.clip(cmd[2], -0.3, 0.3)])
            g.kobs = np.hstack([1.0, side == 0, side == 1, np.clip(st["ks"] - t, 0.0, 1.5), st["ks"] <= t <= st["ke"], rel, bvel, ps["vt"]]).astype(np.float32)
        self.g_obs(p, yaw, b, bw, ps["aim"], False)

    def act(self, d):
        if self.mode in ("getup", "stand"):
            KeeperBrain.act(self, d)
            return
        self.gk.act_step(d)
        self.walk.last_act = self.gk.last_act.copy()


def place(rng):
    """試合の始めの置き方（1.1）：ボールは真ん中の近く。キッカーは自分の側の 4〜6 m・横 ±2 m、キーパーは自分のゴールの前（エリアの中）でボールの方を向く。"""
    ball = np.array([rng.uniform(-0.8, 0.8), rng.uniform(-1.0, 1.0)])
    pl = {KICKER_B: (-float(rng.uniform(4.0, 6.0)), float(rng.uniform(-2.0, 2.0)), 0.0),
          KICKER_R: (float(rng.uniform(4.0, 6.0)), float(rng.uniform(-2.0, 2.0)), np.pi)}
    for pre, gx in ((KEEPER_B, -scene.FIELD_X), (KEEPER_R, scene.FIELD_X)):
        G = np.array([gx, 0.0])
        phi = float(np.arctan2(*(ball - G)[::-1]))
        P = G + 1.0 * np.array([np.cos(phi), np.sin(phi)])
        pl[pre] = (float(P[0]), float(P[1]), phi)
    return ball, pl


class Match:
    def __init__(self, seed, video=None):
        self.rng = np.random.default_rng(seed)
        self.spec, self.m = scene.build(ball_pos=(0.0, 0.0), field=True, n_robots=4, wall_h=WALL_H, goal_h=GOAL_H)
        m = self.m
        for pre in scene.PREFIXES:
            match.paint(m, pre, match.TEAM[pre][1])
        self.d = mujoco.MjData(m)
        self.q, self.c = scene.stand_state(m, scene.PREFIXES)
        J = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.bq, self.bv = m.jnt_qposadr[J("ball_free")], m.jnt_dofadr[J("ball_free")]
        self.ball_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
        self.floor_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.shared = mujoco.Renderer(m, scene.EYE_H, scene.EYE_W)
        self.root = m.body_rootid
        self.root_of = {pre: self.root[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pre + scene.TORSO)] for pre in scene.PREFIXES}
        self.video = Video(m) if video else None
        self.video_path = video
        self.rec = dict(seed=seed, score=dict(青=0, 赤=0), goals=[], kicks=[], restarts=[], keeper_out=[], kicker_in_area=[], falls=dict(), touches=0, ko_near=[])
        self.ko_team = "青" if self.rng.random() < 0.5 else "赤"       # 始めのキックオフ（その後は交互）
        self.t0 = 0.0                                                   # 今の区切り（始め・再開）の始まりの、試合の時刻
        self.sw_all = {}                                                # 記録（M1_SWLOG）：前の区切りまでの切り替え
        self.ev_all = {}                                                # 記録：前の区切りまでの回り込み（detours）・守り（yields）

    # -------------------------------------------------------------- 置く・頭脳を作る
    def keep_events(self):
        """記録：キッカーを作り直す前に、回り込み・守りの記録を試合の時刻で残す（同じ区切りで 2 度呼ばれても重ならないよう、残したら消す）"""
        for pre, kk in getattr(self, "kickers", {}).items():
            for key in ("detours", "yields"):
                ev = kk.log.pop(key, [])
                self.ev_all.setdefault((pre, key), []).extend(
                    dict(e, t=round(e["t"] + self.seg_t0, 2), **({"over": round(e["over"] + self.seg_t0, 2)} if "over" in e else {}))
                    if isinstance(e, dict) else round(e + self.seg_t0, 2) for e in ev)

    def start(self):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        ball, pl = place(self.rng)
        d.qpos[:], d.ctrl[:] = self.q, self.c
        d.qpos[self.bq:self.bq + 3] = [ball[0], ball[1], scene.BALL_R]
        for pre, (x, y, yaw) in pl.items():
            t = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pre + scene.TORSO)
            a_ = m.jnt_qposadr[m.body_jntadr[t]]
            d.qpos[a_:a_ + 2] = x, y
            d.qpos[a_ + 3:a_ + 7] = np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)
        mujoco.mj_forward(m, d)
        self.rec["restarts"].append(dict(t=round(self.t0, 2), kickoff=self.ko_team, ball=np.round(ball, 2).tolist(), places={f"{ROLE[k][0]}の{ROLE[k][1]}": np.round(v, 2).tolist() for k, v in pl.items()}))
        shoot = match.load_mean_policy(SHOOT, obs=(85, 122))
        short = match.load_mean_policy("shoot3", obs=(85, 122))
        kget = cp.load_policy(KICKER_GETUP, obs=(match.GETUP_N, match.GETUP_N + 27))
        self.kget = cp.load_policy(KEEPER_GETUP, obs=(match.GETUP_N, match.GETUP_N + 27))
        bias = tuple(np.radians(float(x)) for x in "4,-6".split(","))   # match.py の既定と同じ
        if SWLOG and getattr(self, "kickers", None):                    # 記録：再開で作り直す前に、前の区切りの切り替えを試合の時刻で残す
            for pre, kk in self.kickers.items():
                self.sw_all.setdefault(pre, []).extend(dict(e, t=round(e["t"] + self.seg_t0, 2)) for e in kk.log.get("sw", []))
        self.keep_events()
        self.seg_t0 = self.t0
        self.kickers = {}
        for pre, ax in ((KICKER_B, +1), (KICKER_R, -1)):
            k = (StrKicker if "str" in FIX else Kicker)(m, d, shoot, pre, ax, self.shared, None, kget, True, bias)
            k.pol_main, k.pol_short = k.ctl.policy, short
            k.getup_alt = self.kget
            k.aim_y = float(self.rng.uniform(-AIM_Y, AIM_Y))
            k.ko_wait = ROLE[pre][0] != self.ko_team
            k.cl = FieldClearer(m, k, -ax * scene.FIELD_X, ax, pre, wall_ball, kicker=True,
                                **(dict(kick=DIAG_KICK, bx=DIAG_BX) if "diag" in FIX else {}))
            if "diagslow" in FIX:
                k.cl.start_v = DIAG_START_V
            if "diaglim" in FIX:
                k.cl.app_lim = DIAG_LIM
            if "diagstop" in FIX:                                       # diagstop：キッカーは立ち位置で止まってから蹴る（歩く勢いのまま蹴ると、蹴る 1 歩の前にボールまで歩いてしまい、
                k.cl.walk_start = False                                 #   すねで当たって倒れた。寄ってから斜めに蹴る一体の試験で 9/48 → 止まってから 0/48。app_d3・app_d3_nowalk）
            k.eyes.opp_hue = match.OPP_HUE[pre]                         # 相手のロボットも目で探す（ぶつからないため）
            if "eye2" in FIX:                                           # eye2：左右の目で塊を組にして、相手のキーパーを除いて選ぶ
                k.eyes.pick = k.pick_eye2
            if "str" in FIX:                                            # str：寄って蹴る方策 kick_str1 だけで歩き・蹴る（README 1.5）
                k.setup_str(m, pre)
            self.kickers[pre] = k
        self.ko_done = False                                            # 審判：キックオフのボールに、蹴る側が触れたか
        self.keep = {KEEPER_B: None, KEEPER_R: None}                    # 審判：キーパーのキープ（A8）。数えている間は dict
        self.setp = None                                                # 審判：8 秒を超えた後の再開（待つチーム・始めた時刻）
        self.banner_new = None                                          # 動画の字（8 秒を超えた）
        KP = GuardKeeper if GUARD_POL else Keeper                       # guard：キーパーは学習した方策 M1_GUARD だけで動く
        self.keepers = {KEEPER_B: KP(m, d, self.shared, self.kget, KEEPER_B, -scene.FIELD_X, +1),
                        KEEPER_R: KP(m, d, self.shared, self.kget, KEEPER_R, scene.FIELD_X, -1)}
        for kp in self.keepers.values():                                # キーパーは、ゴールの線から KEEPER_RANGE までの遅いボールなら、エリアの外でも蹴り出す
            zone = (lambda gx, ax: (lambda p: keeper_zone(p, gx, ax)))(kp.gx, kp.ax)
            kp.cl = FieldClearer(m, kp.eye, kp.gx, kp.ax, kp.eye.prefix, zone, kicker=False)
            kp.walk = kp.cl.walk
            kp.eye.look_around = types.MethodType(lambda self, d: ray_neck(self, d) or scan_neck(self, d), kp.eye)
            kp.eye.mate_p, kp.eye.mate_t = np.zeros(2), -9.0
            if "pass" in FIX:
                kp.eye.see = types.MethodType(lambda self, d: (setattr(self, "d_now", d), match.Player.see(self, d), see_mate(self, d)), kp.eye)   # 味方のキッカーを目で探す（パスを出す）
        self.last_touch = None                                          # 審判の記録：ボールに触れた順（ゴールの入り方を決める）
        self.touch_seq = []
        self.out_now = {pre: False for pre in scene.PREFIXES}
        self.fall_now = {pre: False for pre in scene.PREFIXES}
        self.save_now = {pre: None for pre in self.keepers}             # 記録：今のセーブ（始めた時のボールと体。調べるためだけ）
        self.t_ctl = 0.0
        self.bump = {pre: {} for pre in scene.PREFIXES}                 # 記録：最後に板・ほかのロボットに触れた時刻（倒れた・エリアに入った原因を見るため）

    # -------------------------------------------------------------- 1 枚（1/50 秒）
    def frame(self, t_seg):
        m, d = self.m, self.d
        goal = None
        while d.time < t_seg - 1e-9 and goal is None:
            if d.time >= self.t_ctl - 1e-9:
                self.t_ctl = d.time + 0.02
                for k in self.kickers.values():
                    k.act(d)
                for kp in self.keepers.values():
                    kp.act(d)
            scene.step(m, d)
            self.contacts()
            bp = d.qpos[self.bq:self.bq + 2]
            if abs(bp[0]) > scene.FIELD_X + scene.BALL_R and abs(bp[1]) < scene.GOAL_Y:   # ボール全体がゴールの線を越えた
                goal = self.judge_goal(1.0 if bp[0] > 0 else -1.0)
        for k in self.kickers.values():
            if k.mode not in ("down", "getup", "stand") and k.is_down(d):
                k.fall_from = k.mode                                    # 記録：倒れる直前の動き
                k.mode, k.t_getup = "getup", float(d.time)
                k.get_act = np.zeros_like(k.get_act)
            before = k.mode
            k.think(d)
            if before == "wall" and k.mode != "wall" and "diagaim" in FIX and getattr(k, "wall_why", {}).get("why") == "蹴った":
                k.aim_y = float(self.rng.uniform(-AIM_Y, AIM_Y))        # diagaim：止まって・斜めに蹴った後も、次の狙う所を選び直す
            if before == "wall" and k.mode != "wall":                   # 記録：止まって蹴るをやめた時刻・理由・ボール（本当の位置）
                self.rec.setdefault("wall_end", []).append(dict(t=round(self.t0 + float(d.time), 2), team=ROLE[k.prefix][0],
                                                                ball=np.round(d.qpos[self.bq:self.bq + 2], 2).tolist(), **getattr(k, "wall_why", {})))
                k.wall_why = {}
            for ev in getattr(k, "ev_new", []):                         # 記録：譲って待ち始めた（yield）・押し出し始めた（push）
                self.rec.setdefault("events", []).append(dict(t=round(self.t0 + float(d.time), 2), team=ROLE[k.prefix][0], kind=ev))
            k.ev_new = []
            if getattr(k, "glance_new", False):                         # 記録：キッカーがキーパーをちらっと見た
                self.rec.setdefault("glances", []).append(dict(t=round(self.t0 + float(d.time), 2), team=ROLE[k.prefix][0]))
                k.glance_new = False
            if before == "kick" and k.mode == "after":                  # 蹴った：次に蹴る時の狙う所を選び直す
                k.aim_y = float(self.rng.uniform(-AIM_Y, AIM_Y))
        for kp in self.keepers.values():
            if kp.mode != "save" and not (kp.mode == "clear" and kp.cl.mode == "kick"):   # セーブ・蹴る 1 歩の間はボールの位置を使い続ける（keeper2・pass12 の観測）
                forget_stale(kp.eye, d)                                 # （蹴り出しに寄る間も古い位置を捨てないと、3 m ずれた所で 46 秒止まった。種 7）
            kp.think(d)
        self.referee()
        return goal

    def contacts(self):
        """ボールに触れたロボットと所を記録する。キッカーの蹴る足の当たりは、頭脳にも渡す（match.run と同じ）。"""
        m, d = self.m, self.d
        bp = d.qpos[self.bq:self.bq + 2]
        for cc in d.contact[:d.ncon]:
            if self.ball_geom not in (cc.geom1, cc.geom2):
                continue
            ob = m.geom_bodyid[cc.geom2 if cc.geom1 == self.ball_geom else cc.geom1]
            pre = next((p for p, r in self.root_of.items() if self.root[ob] == r), None)
            if pre is None:
                continue
            k = self.kickers.get(pre)
            if k is not None:
                part = "蹴り" if (k.mode == "kick" and ob == k.feet[k.side]) else ("足" if ob in k.feet else "体")
                cl = k.cl
                if ("standaim" in FIX and k.mode == "wall" and cl.mode == "kick" and ob == cl.kick.feet[cl.side]
                        and cl.k_start - 0.1 <= d.time <= cl.k_end + 0.1):   # standaim：止まって蹴る時の、蹴る 1 歩の蹴る足も「蹴る動きの中の蹴る足」（1.2）
                    part = "蹴り"
                    if getattr(cl, "k_rec", None) != cl.k_start:
                        cl.k_rec = cl.k_start
                        self.rec["kicks"].append(dict(t=round(self.t0 + float(d.time), 2), team=ROLE[pre][0], ball=np.round(bp, 2).tolist(),
                                                      kind="斜め" if cl.diag is not None else "止まって", ang=round(float(np.degrees(cl.ang)), 1)))
                if k.t_contact is None and k.mode == "kick" and ob in k.feet:
                    k.t_contact = float(d.time)
                    k.b_touch = k.kf.x[:2].copy() if k.kf.x is not None else bp.copy()
                    self.rec["kicks"].append(dict(t=round(self.t0 + float(d.time), 2), team=ROLE[pre][0], ball=np.round(bp, 2).tolist(), aim_y=round(k.aim_y, 2),
                                                  **(dict(kind=k.fwd_kind, a=round(float(np.degrees(k.a)), 1)) if k.fwd_kind else {})))
            else:
                part = "キーパー"
                kp = self.keepers[pre]                                  # 審判の記録：キーパーがボールに触れた時の動き（1.3 の 5：蹴り出しの後に倒れたか）
                kind = "蹴り出し" if (kp.mode == "clear" and kp.cl.mode in ("kick", "app") and ob in kp.cl.kick.feet) else kp.mode
                kt = self.rec.setdefault("keeper_touches", [])
                tt = round(self.t0 + float(d.time), 2)
                if not kt or kt[-1]["team"] != ROLE[pre][0] or kt[-1]["kind"] != kind or tt - kt[-1]["t"] > 0.5:
                    kt.append(dict(t=tt, team=ROLE[pre][0], kind=kind, ball=np.round(bp, 2).tolist()))
                    if kind == "蹴り出し":                              # 記録：どちらの足で、蹴る 1 歩の始めから何秒で触れたか・胴の速さ（調べるためだけ）
                        cl = kp.cl
                        kt[-1].update(foot="蹴る足" if ob == cl.kick.feet[cl.side] else "逆の足", dk=None if cl.k_start is None else round(float(d.time) - cl.k_start, 2),
                                      v=round(float(np.linalg.norm(d.qvel[cl.walk.base_v:cl.walk.base_v + 2])), 2), kick=cl.log["kicks"][-1] if cl.log["kicks"] else None)
            t = self.t0 + float(d.time)
            if self.last_touch is None or self.last_touch[1] != pre or self.last_touch[2] != part or t - self.last_touch[0] > 0.1:
                self.touch_seq.append((t, pre, part))
                self.rec["touches"] += 1
            self.last_touch = (t, pre, part)
        if int(round(d.time / m.opt.timestep)) % 10:
            return
        pre_of = {r: p for p, r in self.root_of.items()}
        for cc in d.contact[:d.ncon]:
            if self.ball_geom in (cc.geom1, cc.geom2) or self.floor_geom in (cc.geom1, cc.geom2):
                continue
            r1, r2 = self.root[m.geom_bodyid[cc.geom1]], self.root[m.geom_bodyid[cc.geom2]]
            p1, p2 = pre_of.get(r1), pre_of.get(r2)
            if p1 is not None and p1 == p2:
                continue
            for a, b in ((p1, p2), (p2, p1)):
                if a is not None:
                    self.bump[a]["板" if b is None else "".join(ROLE[b])] = float(d.time)

    def judge_goal(self, sign):
        """ゴールの入り方（README 1.2）。sign：入ったゴールの側（+1 は赤のゴール＝青の得点）。"""
        team = "青" if sign > 0 else "赤"
        seq = self.touch_seq
        if not seq:
            kind = "誰も触れず"
        else:
            last_att = next((s for s in reversed(seq) if ROLE[s[1]][0] == team), None)
            after = [s for s in seq if last_att is None or s[0] > last_att[0]]
            if ROLE[seq[-1][1]][0] == team:
                kind = "狙った蹴り" if (seq[-1][2] == "蹴り" and ROLE[seq[-1][1]][1] == "キッカー") else "体・足が当たった"
            elif last_att is not None and last_att[2] == "蹴り" and all(ROLE[s[1]][1] == "キーパー" and ROLE[s[1]][0] != team for s in after):
                kind = "狙った蹴り（キーパーに触れた）"
            else:
                kind = "自分のゴールへ"
        t = round(self.t0 + float(self.d.time), 2)
        self.rec["score"][team] += 1
        self.rec["goals"].append(dict(t=t, team=team, kind=kind, last=[(round(s[0], 2), f"{ROLE[s[1]][0]}の{ROLE[s[1]][1]}", s[2]) for s in seq[-4:]]))
        kp = next(k for q, k in self.keepers.items() if ROLE[q][0] != team)   # 記録：入れられた側のキーパーが倒れていたか・その時の動き
        self.rec["goals"][-1].update(keeper_down=bool(kp.eye.is_down(self.d)), keeper_mode=kp.mode)
        return team, kind

    def referee(self):
        """審判：キーパーがエリアの外へ出た・キッカーがキーパーエリアに入った・倒れた（出た・入った・倒れた瞬間を数える）。"""
        d, t = self.d, round(self.t0 + float(self.d.time), 2)
        if not self.ko_done:                                            # キックオフ：蹴る側が触れるまで、蹴らない側のキッカーがボールから KO_D 以上離れているか
            self.ko_done = d.time > KO_MAX or any(ROLE[s_[1]][0] == self.ko_team for s_ in self.touch_seq)
            pre = KICKER_R if self.ko_team == "青" else KICKER_B
            gap = float(np.linalg.norm(self.kickers[pre].pos(d) - d.qpos[self.bq:self.bq + 2]))
            if not self.ko_done and gap < KO_D and not (self.rec["ko_near"] and self.rec["ko_near"][-1]["t0"] == self.t0):
                self.rec["ko_near"].append(dict(t0=self.t0, t=t, team=ROLE[pre][0], gap=round(gap, 2)))
        self.keep_referee()
        for pre, kp in self.keepers.items():
            p, _ = kp.walk.pose(d)
            out = not in_area(p, kp.gx, kp.ax)
            if out and not self.out_now[pre]:
                self.rec["keeper_out"].append(dict(t=t, team=ROLE[pre][0], pos=np.round(p, 2).tolist(), mode=kp.mode))
            self.out_now[pre] = out
            self.count_fall(pre, kp.eye.is_down(d))
            self.log_save(pre, kp, p)
        for pre, k in self.kickers.items():
            p = k.pos(d)
            inn = any(in_area(p, gx, ax) for gx, ax in AREAS)
            if inn and not self.out_now[pre]:
                self.rec["kicker_in_area"].append(dict(t=t, team=ROLE[pre][0], pos=np.round(p, 2).tolist(), mode=k.mode, bump=self.bumped(pre, 2.0),
                                                       fall_t=round(self.t0 + k.t_getup, 2) if k.mode in ("getup", "stand") else None))
            self.out_now[pre] = inn
            self.count_fall(pre, k.is_down(d))

    def pos_of(self, pre):
        d = self.d
        return self.kickers[pre].pos(d) if pre in self.kickers else self.keepers[pre].walk.pose(d)[0]

    def keep_referee(self):
        """審判：キーパーのキープ（A8）。数え始め・終わり・敵が 2 m 以内（数え直す）・8 秒を超えた（相手のキッカーのボールで再開）。
        頭脳には審判の合図だけを渡す：キッカーに「離れて待つ」、キーパーに「キープの残りの秒数」。"""
        d, t = self.d, round(self.t0 + float(self.d.time), 2)
        bp, bv = d.qpos[self.bq:self.bq + 2].copy(), d.qvel[self.bv:self.bv + 2]
        sp = float(np.linalg.norm(bv))
        for pre, kp in self.keepers.items():
            team = ROLE[pre][0]
            dk = float(np.linalg.norm(self.pos_of(pre) - bp))
            opp = {q: float(np.linalg.norm(self.pos_of(q) - bp)) for q in scene.PREFIXES if ROLE[q][0] != team}
            do = min(opp.values())
            ks, inside = self.keep[pre], in_area(bp, kp.gx, kp.ax)
            if ks is None:
                if inside and sp < KEEP_V and dk < KEEP_R and dk < do:
                    self.keep[pre] = dict(t=t, c_start=float(d.time), c0=float(d.time), near=False)
                continue
            why = "エリアの外へ出た" if not inside else ("蹴り出した" if sp > KEEP_V_END else ("離れた" if dk > KEEP_R_END else None))
            if why is not None:
                self.rec.setdefault("keeps", []).append(dict(t=ks["t"], team=team, dur=round(float(d.time) - ks["c_start"], 2), end=why))
                self.keep[pre] = None
                continue
            if do < KEEP_D:                                             # 敵が入って邪魔をした：キーパーの側のボールのまま、数え直す
                if not ks["near"]:
                    q = min(opp, key=opp.get)
                    self.rec.setdefault("keep_near", []).append(dict(t=t, team=ROLE[q][0], who=ROLE[q][1], gap=round(do, 2)))
                ks["near"], ks["c0"] = True, float(d.time)
            else:
                ks["near"] = False
            if float(d.time) - ks["c0"] > KEEP_MAX:                    # 8 秒を超えた：相手のキッカーのボールで再開
                self.keep_over(pre, bp)
        if self.setp is not None:                                       # 再開：相手が触れたか、KO_MAX 秒たったら終わり
            bp = d.qpos[self.bq:self.bq + 2].copy()                     # 今のボール（この枚で置き直したかもしれない）
            if float(d.time) - self.setp["c0"] > KO_MAX or any(s_[0] >= self.setp["t"] and ROLE[s_[1]][0] != self.setp["wait"] for s_ in self.touch_seq):
                self.setp = None
            else:
                for pre in (q for q in scene.PREFIXES if ROLE[q][0] == self.setp["wait"]):
                    gap = float(np.linalg.norm(self.pos_of(pre) - bp))
                    if gap < KEEP_D and pre not in self.setp["near"]:
                        self.setp["near"].add(pre)
                        self.rec.setdefault("keep_restart_near", []).append(dict(t=t, team=self.setp["wait"], who=ROLE[pre][1], gap=round(gap, 2)))
        for pre, k in self.kickers.items():                             # 審判の合図
            team = ROLE[pre][0]
            k.keep_wait = (any(v is not None and ROLE[q][0] != team for q, v in self.keep.items())
                           or (self.setp is not None and self.setp["wait"] == team))
        for pre, kp in self.keepers.items():
            ks = self.keep[pre]
            kp.keep_left = None if ks is None else KEEP_MAX - (float(d.time) - ks["c0"])
            kp.keep_wait = self.setp is not None and self.setp["wait"] == ROLE[pre][0]

    def keep_over(self, pre, bp):
        """8 秒を超えた：審判がボールをゴールの線から 1 m 前・横 ±4 m に置き、キーパーの側（キッカー・キーパー）は相手が触れるまで 2 m 以上離れて待つ。"""
        d, kp, team = self.d, self.keepers[pre], ROLE[pre][0]
        t = round(self.t0 + float(d.time), 2)
        side = 1.0 if bp[1] >= 0 else -1.0
        for s_ in (side, -side):
            S = np.array([kp.gx + kp.ax * KEEP_SPOT[0], s_ * KEEP_SPOT[1]])
            if all(np.linalg.norm(self.pos_of(q) - S) > 0.8 for q in scene.PREFIXES):
                break
        d.qpos[self.bq:self.bq + 3] = [S[0], S[1], scene.BALL_R]
        d.qvel[self.bv:self.bv + 6] = 0.0
        mujoco.mj_forward(self.m, d)
        ks = self.keep[pre]
        self.rec.setdefault("keeps", []).append(dict(t=ks["t"], team=team, dur=round(float(d.time) - ks["c_start"], 2), end="8 秒を超えた"))
        self.rec.setdefault("keep_over", []).append(dict(t=t, team=team, ball=np.round(S, 2).tolist()))
        self.keep[pre] = None
        self.setp = dict(wait=team, t=t, c0=float(d.time), near=set())
        self.banner_new = f"{team}のキーパーが 8 秒を超えた（相手のボールで再開）"

    def log_save(self, pre, kp, p):
        """記録：セーブ（keeper2）の始めのボール（本当の位置・速さ）と体、セーブの間に倒れたか・ボールにいちばん近づいた距離。調べるためだけ。"""
        d, sv = self.d, self.save_now[pre]
        bp, bv = d.qpos[self.bq:self.bq + 2].copy(), d.qvel[self.bv:self.bv + 2].copy()
        if kp.mode == "save" and sv is None:
            tc = (kp.gx - bp[0]) / bv[0] if abs(bv[0]) > 1e-3 else None   # ボールがゴールの線に着くまで（本当の速さのまま）
            yc = float(bp[1] + bv[1] * tc) if tc is not None and tc > 0 else None
            sv = dict(t=round(self.t0 + float(d.time), 2), team=ROLE[pre][0], ball=np.round(bp, 2).tolist(), v=np.round(bv, 2).tolist(),
                      speed=round(float(np.linalg.norm(bv)), 2), dist=round(float(np.linalg.norm(bp - p)), 2),
                      t_line=None if tc is None else round(float(tc), 2), y_line=None if yc is None else round(yc, 2),
                      keeper=np.round(p, 2).tolist(), dy=None if yc is None else round(yc - float(p[1]), 2),
                      fell=None, near=9.9)
            self.save_now[pre] = sv
            self.rec.setdefault("saves", []).append(sv)
        if sv is not None:
            sv["near"] = round(min(sv["near"], float(np.linalg.norm(bp - p))), 2)
            if kp.eye.is_down(d) and sv["fell"] is None:
                sv["fell"] = round(self.t0 + float(d.time) - sv["t"], 2)
            if kp.mode != "save":
                sv["dur"], sv["after"] = round(self.t0 + float(d.time) - sv["t"], 2), kp.mode
                self.save_now[pre] = None

    def count_fall(self, pre, down):
        if down and not self.fall_now[pre]:
            key = f"{ROLE[pre][0]}の{ROLE[pre][1]}"
            self.rec["falls"][key] = self.rec["falls"].get(key, 0) + 1
            d = self.d                                                  # 記録：倒れた所・その時の動き・直前 1 秒の動きと指令（キッカー）、ほかのロボット・板までの距離
            who = self.kickers.get(pre) or self.keepers[pre].eye
            p = who.pos(d)
            others = [float(np.linalg.norm(p - (o.pos(d) if hasattr(o, "pos") else o.eye.pos(d)))) for q, o in {**self.kickers, **self.keepers}.items() if q != pre]
            info = dict(t=round(self.t0 + float(d.time), 2), who=key, pos=np.round(p, 2).tolist(), near_robot=round(min(others), 2),
                        wall=round(float(min(scene.FIELD_X - abs(p[0]), scene.FIELD_Y - abs(p[1]))), 2),
                        ball=round(float(np.linalg.norm(p - d.qpos[self.bq:self.bq + 2])), 2))
            if pre in self.kickers:
                info.update(self.kickers[pre].fall_info(d))
                info["from"] = getattr(self.kickers[pre], "fall_from", None)
                info["t"] = round(self.t0 + float(d.time), 2)
            else:
                kp = self.keepers[pre]
                info["mode"] = kp.mode
                info["modes"] = kp.log["modes"][-3:]                    # 記録：直前の動きの切り替え（時刻は区切りの中の時刻）
                info["cl"] = dict(mode=kp.cl.mode, after_kend=round(float(d.time) - kp.cl.k_end, 2) if getattr(kp.cl, "k_end", None) is not None else None)
            info["bump"] = self.bumped(pre, 1.0)
            if FALLLOG:
                m, tr = self.m, who.trunk
                js = [j for j in range(m.njnt) if m.body_rootid[m.jnt_bodyid[j]] == m.body_rootid[tr]]
                qi = np.concatenate([np.arange(m.jnt_qposadr[j], m.jnt_qposadr[j] + (7 if m.jnt_type[j] == 0 else 1)) for j in js])
                vi = np.concatenate([np.arange(m.jnt_dofadr[j], m.jnt_dofadr[j] + (6 if m.jnt_type[j] == 0 else 1)) for j in js])
                info["qpos"], info["qvel"] = np.round(d.qpos[qi], 5).tolist(), np.round(d.qvel[vi], 5).tolist()
            self.rec.setdefault("fall_detail", []).append(info)
        self.fall_now[pre] = down

    def kf_row(self, pl):
        """記録：最後にボールを見てからの秒と、カルマンフィルタの位置と本当の位置の差（位置がなければ None）。"""
        d = self.d
        age = round(float(d.time - pl.last_seen), 1)
        err = None if pl.kf.x is None else round(float(np.linalg.norm(pl.kf.x[:2] - d.qpos[self.bq:self.bq + 2])), 2)
        return age, err

    def bumped(self, pre, dt):
        """直前 dt 秒に触れた板・ロボットと、何秒前か。"""
        now = float(self.d.time)
        return {k: round(now - v, 2) for k, v in self.bump[pre].items() if now - v < dt}

    def log_around(self, t):
        """記録（M1_AROUNDLOG）：ボールの近く（2.5 m 以内）で回り込むキッカーが、何をしているか。キッカー自身の目で見たボールの位置で求める。"""
        d = self.d
        for pre, kk in self.kickers.items():
            if kk.mode != "around" or kk.kf.x is None or getattr(kk, "a", None) is None:
                continue
            p, yaw, b = kk.pos(d), yaw_of(d, kk.trunk), np.array(kk.kf.x[:2])
            if np.linalg.norm(b - p) > 2.5:
                continue
            u, n_ = np.array([np.cos(kk.a), np.sin(kk.a)]), np.array([-np.sin(kk.a), np.cos(kk.a)])
            D, lat = float(-(p - b) @ u), float((p - b) @ n_)
            sub = "sidestep" if kk.sidestep else "lined" if (kk.lined and D >= 1.0) else "goto" if D >= 1.2 else "side_out"
            self.rec.setdefault("around_log", []).append([ROLE[pre][0], t, sub, round(D, 2), round(lat, 2), round(float(np.degrees(wrap(kk.a - yaw))), 1),
                                                          round(float(kk.ctl.cmd[0]), 2), round(float(kk.speed(d)), 2),
                                                          round(float(kk.kf.speed()), 2), kk.fwd_kind, round(float(np.degrees(kk.a)), 1)])

    # -------------------------------------------------------------- 試合
    def run(self, seconds=MATCH_SECONDS):
        wall0 = time.time()
        self.start()
        k_seg, shown = 0, None
        for k in range(int(seconds * FPS)):
            t_match = k / FPS
            k_seg += 1
            goal = self.frame(k_seg / FPS)
            if k % (FPS // 2) == 0:                                     # 記録：0.5 秒ごとの 4 体の動きとボール（試合の流れを見るため）
                d = self.d
                row = dict(t=round(t_match, 1), ball=np.round(d.qpos[self.bq:self.bq + 2], 2).tolist())
                for pre, kk in self.kickers.items():
                    row[f"{ROLE[pre][0]}K"] = [kk.mode, *np.round(kk.pos(d), 2).tolist(), *self.kf_row(kk)]
                for pre, kp in self.keepers.items():
                    row[f"{ROLE[pre][0]}G"] = [kp.mode, *np.round(kp.walk.pose(d)[0], 2).tolist(), *self.kf_row(kp.eye)]
                self.rec.setdefault("trace", []).append(row)
            if AROUNDLOG and k % (FPS // 10) == 0:
                self.log_around(round(t_match, 1))
            if self.banner_new is not None:
                shown, self.banner_new = (t_match, self.banner_new), None
            if self.video is not None:
                self.video.frame(self, t_match, shown if shown and t_match - shown[0] < 2.0 else None)
            if goal is not None:
                shown = (t_match, f"{goal[0]}のゴール！（{goal[1]}）")
                self.t0 = (k + 1) / FPS
                self.ko_team = "赤" if self.ko_team == "青" else "青"   # キックオフは交互
                self.start()                                            # 点が入った：始めと同じ置き方で再開（A6）
                k_seg = 0
        if self.video is not None:
            self.video.close()
        r = self.rec
        self.keep_events()
        for key in ("detours", "yields"):
            r[key] = {f"{ROLE[pre][0]}のキッカー": v for (pre, k), v in self.ev_all.items() if k == key}
        if SWLOG:
            r["sw"] = {f"{ROLE[pre][0]}のキッカー": self.sw_all.get(pre, []) + [dict(e, t=round(e["t"] + self.seg_t0, 2)) for e in kk.log.get("sw", [])]
                       for pre, kk in self.kickers.items()}
        s = r["score"]
        r.update(winner="引き分け" if s["青"] == s["赤"] else ("青" if s["青"] > s["赤"] else "赤"), seconds=seconds,
                 wall_minutes=round((time.time() - wall0) / 60, 1),
                 aimed=sum(g["kind"].startswith("狙った蹴り") for g in r["goals"]))
        return r


class Video:
    """真上の斜めから競技場の全体を見る動画（1600×900：右は 4 体の左目）。"""

    def __init__(self, m):
        self.view = mujoco.Renderer(m, 720, 1280)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = [0.0, 0.0, 0.0]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 15.5, 90.0, -50.0
        self.f_big, self.f_small = ImageFont.truetype(FONT, 28, index=0), ImageFont.truetype(FONT, 20, index=0)
        self.ff = None

    def open(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.ff = subprocess.Popen([shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1600x900", "-r", str(FPS),
                                    "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)

    def frame(self, mt, t_match, banner):
        if self.ff is None:
            self.open(mt.video_path)
        d = mt.d
        self.view.update_scene(d, camera=self.cam)
        img = Image.new("RGB", (1600, 900), (0, 0, 0))
        img.paste(Image.fromarray(self.view.render()), (0, 0))
        dr = ImageDraw.Draw(img)
        order = [KICKER_B, KEEPER_B, KICKER_R, KEEPER_R]
        for i, pre in enumerate(order):
            eye = mt.kickers[pre] if pre in mt.kickers else mt.keepers[pre].eye
            if eye.seen is not None:
                im = overlay_eye(eye.seen["imgs"]["left_eye"], eye.seen["det"]["left_eye"], f"{ROLE[pre][0]}の{ROLE[pre][1]}の左目", self.f_small).resize((320, 180))
                img.paste(im, (1280, 180 * i))
        s = mt.rec["score"]
        ko = "" if mt.ko_done else f"　キックオフ：{mt.ko_team}"
        dr.text((20, 728), f"{t_match:5.1f} 秒　2 対 2（M1）　青 {s['青']} − {s['赤']} 赤{ko}", fill=(255, 255, 255), font=self.f_big)
        for i, pre in enumerate(order):
            if pre in mt.kickers:
                k = mt.kickers[pre]
                txt = f"{ROLE[pre][0]}のキッカー：{KICKER_MODE.get(k.mode, k.mode)}" + (f"（{STR_POL}）" if k.mode == "str" else "")
            else:
                kp = mt.keepers[pre]
                txt = f"{ROLE[pre][0]}のキーパー：{KEEPER_MODE.get(kp.mode, kp.mode)}"
                if isinstance(kp, GuardKeeper) and kp.mode in ("pos", "save", "clear"):   # 学習した方策で動いている時は、その名前と、蹴り出しの決め方（⑨）
                    plan = kp.plan_g["kind"] if kp.mode == "clear" and kp.plan_g is not None else None
                    txt += f"（{GUARD_POL}{'・' + plan if plan else ''}）"
            dr.text((20 + 700 * (i // 2), 772 + 34 * (i % 2)), txt, fill=match.TEAM[pre][2], font=self.f_small)
        bv = d.qvel[mt.bv:mt.bv + 2]
        dr.text((20, 840), f"ボールの速さ {np.hypot(*bv):4.2f} m/s", fill=(255, 255, 255), font=self.f_small)
        if banner:
            dr.text((820, 728), banner[1], fill=(255, 220, 80), font=self.f_big)
        self.ff.stdin.write(np.asarray(img).tobytes())

    def close(self):
        if self.ff is not None:
            self.ff.stdin.close()
            self.ff.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=MATCH_SECONDS)
    ap.add_argument("--video", default=None)
    ap.add_argument("--out", default=None, help="結果の JSON を書くファイル")
    args = ap.parse_args()
    r = Match(args.seed, args.video).run(args.seconds)
    txt = json.dumps(r, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(txt)
    print(f"青 {r['score']['青']} − {r['score']['赤']} 赤（{r['winner']}）・狙った蹴り {r['aimed']}/{len(r['goals'])}・キーパーが出た {len(r['keeper_out'])}・"
          f"キッカーがエリアに入った {len(r['kicker_in_area'])}・キックオフで近づいた {len(r['ko_near'])}・倒れた {r['falls']}・かかった {r['wall_minutes']} 分")


if __name__ == "__main__":
    main()
