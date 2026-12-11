#!/bin/bash
# ほかの種（乱数の始まり）で、同じ頭脳の設定 g6 の試合を動かす。種が変わると、始めの置き方とキックオフのチームが変わる
#   bash run_match.sh <種> [秒数] [--video]
#   例：bash run_match.sh 12            種 12 を 120 秒（out/seed_12.json）
#       bash run_match.sh 12 60 --video  種 12 を 60 秒、動画も（out/seed_12.mp4）
cd "$(dirname "$0")"
SEED=${1:?種を渡してください（例：bash run_match.sh 12）}
SECONDS_=${2:-120}
PY=${PY:-python}
source <(grep '^export' run_game1.sh)
mkdir -p out
VIDEO=()
[ "$3" = "--video" ] && VIDEO=(--video out/seed_$SEED.mp4)
$PY scripts/match2v2.py --seed "$SEED" --seconds "$SECONDS_" "${VIDEO[@]}" --out out/seed_$SEED.json
$PY - "$SEED" <<'P'
import json, sys
a = json.load(open(f"out/seed_{sys.argv[1]}.json"))
print(f"種 {sys.argv[1]}：青 {a['score']['青']}−{a['score']['赤']} 赤")
for g in a["goals"]:
    print(f"  {g['t']:6.2f} 秒  {g['team']}  {g['kind']}")
P
