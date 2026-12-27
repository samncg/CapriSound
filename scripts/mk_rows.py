"""Choose clips for a blind listening page: the same six test lines from each finished test folder. usage: mk_rows.py rows.json work/eval/c2_plain work/eval/c3_plain ... [--seed 1]"""
import argparse, json, os, random
a = argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("dirs", nargs="+"); a.add_argument("--seed", type=int, default=1); a = a.parse_args()
R = {d: {(r["lang"], r["style"], r["text"]): r for r in map(json.loads, open(os.path.join(d, "scored.jsonl"), encoding="utf-8")) if r["id"].startswith("e0_") and r["err"] <= .1} for d in a.dirs}
K = sorted(set.intersection(*(set(v) for v in R.values()))); g = random.Random(a.seed); pick = []
for L in ("en", "ja", "zh"):
    for calm in (True, False): pick.append(g.choice([k for k in K if k[0] == L and (k[1] == "neutral") == calm]))           # chosen at random, never by score
json.dump({os.path.basename(os.path.normpath(d)): [[k[0], os.path.join(d, R[d][k]["file"])] for k in pick] for d in a.dirs}, open(a.out, "w", encoding="utf-8")); print(len(pick), "lines from", len(a.dirs), "folders")
