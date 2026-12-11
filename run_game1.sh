#!/bin/bash
# YouTube に挙げた試合（2by2 soccer game1）を再現する：種 8・120 秒の 4 体の試合（頭脳の設定 g6）
#   bash run_game1.sh            結果だけ（out/game1.json）
#   bash run_game1.sh --video    動画も作る（out/game1.mp4）
cd "$(dirname "$0")"
PY=${PY:-python}
# 頭脳の設定 g6（2-by-2-soccer の issue #8）
export M1_FIX="pass,goal45,clearmax,calm,brake,search3,wait2,leave2,ownaim,fwd,str,gnear,gquick,yield2,detour,detour2,pair,front,eye2"
# キーパーの蹴り出し・セーブの設定
export KEEPER_KICK_HAND=1 CLEAR_KICK=kick_walk1 CLEAR_VT=8 CLEAR_LEAD=0.5 CLEAR_MIRROR=1 CLEAR_SHOW=2.5 CLEAR_WALK=1 CLEAR_WALK_POST=0 CLEAR_HAND=ahead KEEPER_CLEAR_CALM=0.5,2.0 M1_FALLLOG=1 KEEPER_SAVE_T=1.2 KEEPER_SAVE_Y=0.1 KEEPER_SAVE_POL=keeper3
# 方策：キッカー kick_str2・キーパー guard2
export M1_STR=kick_str2 M1_GUARD=guard2
# CPU で動かす（GPU は要らない）。スレッドの数で結果が変わらないように 2 にそろえる
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 MUJOCO_GL=${MUJOCO_GL:-egl}
mkdir -p out
VIDEO=()
[ "$1" = "--video" ] && VIDEO=(--video out/game1.mp4)
$PY scripts/match2v2.py --seed 8 --seconds 120 "${VIDEO[@]}" --out out/game1.json
$PY scripts/check_game1.py out/game1.json
