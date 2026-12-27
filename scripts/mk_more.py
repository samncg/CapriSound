"""Jobs for more readings, set up like the ones already made. usage: mk_more.py outdir --langs ja,zh --takes 4 --first 20   (use a new --first every time: it numbers the readings)"""
import argparse, json, os, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from ja_open import opening
a = argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("--langs", default="ja,zh"); a.add_argument("--takes", type=int, default=4); a.add_argument("--first", type=int, default=20); a = a.parse_args()
subprocess.run([sys.executable, os.path.join(H, "mk_jobs.py"), a.out, "--takes", str(a.takes), "--first", str(a.first), "--ref", "1.0", "--cfg", "2.0", "--drop", "gossip,scheme,menace,puzzled", "--shards", "1", "--langs", a.langs], check=True, stdout=subprocess.DEVNULL)
J = [json.loads(l) for l in open(os.path.join(a.out, "s0", "jobs.jsonl"), encoding="utf-8")]
for j in J:
    if j["lang"] == "ja" and opening(j["text"]) != j["text"]: j["say"] = opening(j["text"])
with open(os.path.join(a.out, "jobs.jsonl"), "w", encoding="utf-8") as f: f.writelines(json.dumps(j, ensure_ascii=False) + "\n" for j in J)
print(len(J), "readings planned in", a.out)
