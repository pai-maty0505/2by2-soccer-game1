#!/usr/bin/env python3
"""動かした試合が、YouTube に挙げた試合（expected_game1.json）と同じかを確かめる。得点と、点が入った時刻・チーム・入り方を比べる。
    python scripts/check_game1.py out/game1.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
got = json.load(open(sys.argv[1] if len(sys.argv) > 1 else ROOT / "out" / "game1.json"))
exp = json.load(open(ROOT / "expected_game1.json"))
print(f"得点：青 {got['score']['青']}−{got['score']['赤']} 赤（YouTube の試合：青 {exp['score']['青']}−{exp['score']['赤']} 赤）")
for g in got["goals"]:
    print(f"  {g['t']:6.2f} 秒  {g['team']}  {g['kind']}")
same = got["score"] == exp["score"] and [(g["t"], g["team"], g["kind"]) for g in got["goals"]] == \
    [(g["t"], g["team"], g["kind"]) for g in exp["goals"]]
print("YouTube の試合と同じ" if same else "YouTube の試合と違う（得点か、点の時刻・入り方が違う）")
sys.exit(0 if same else 1)
