"""Job list for the long generation run: every practice line, several takes, with a reference passage that suits the mood.
usage: mk_jobs.py outdir --takes 2 [--first 0] [--ref .7] [--cfg 2.0,2.6] [--shards 4]
Each take of a line uses a different reference. Takes are written shard by shard, so any finished part is a balanced data set."""
import argparse, collections, glob, hashlib, json, os, random, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from heldout import near
H = os.path.dirname(os.path.abspath(__file__))
FIT = dict(neutral="story casual think calm gossip amused fun tenderfun", happy="fun lively casual tenderfun amused excited", excited="excited fun lively scold casual", sad="tender calm think secret story", angry="scold excited cruel menace",
  surprised="excited puzzled lively scold casual", scared="puzzled secret excited tender", tender="tender tenderfun calm secret", teasing="tease amused scheme gossip fun cruel", whisper="secret calm tender", sleepy="calm think secret tender", serious="menace story calm think scheme")
FIT = {k: v.split() for k, v in FIT.items()}
def lines():
    T = {l.strip().split("|")[2] for l in open(os.path.join(H, "text", "test.txt"), encoding="utf-8") if "|" in l}; out = []; seen = set()
    for L in ("en", "ja", "zh"):
        for f in [os.path.join(H, "text", f"seed_{L}.txt")] + sorted(glob.glob(os.path.join(H, "text", f"more_{L}_*.txt"))):
            for l in open(f, encoding="utf-8"):
                p = l.strip().split("|")
                if len(p) != 2 or p[0] not in FIT: continue
                k = (L, re.sub(r"[\W_]", "", p[1]).lower())
                if p[1] in T or k in seen or len(k[1]) < 2 or near(L, p[1]): continue
                seen.add(k); out.append((L, p[0], p[1]))
    return out
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("--takes", type=int, default=2); a.add_argument("--first", type=int, default=0); a.add_argument("--ref", type=float, default=.7); a.add_argument("--cfg", default="2.0,2.6"); a.add_argument("--drop", default=""); a.add_argument("--shards", type=int, default=4); a.add_argument("--langs", default="en,ja,zh"); a = a.parse_args()
    S = [s for s in lines() if s[0] in a.langs.split(",")]; os.makedirs(a.out, exist_ok=True); cf = [float(c) for c in a.cfg.split(",")]; bad = set(a.drop.split(",")); J = []
    for k, (L, st, t) in enumerate(S):
        h = hashlib.md5((L + t).encode()).hexdigest(); r = random.Random(f"{L}{t}"); R = [x for x in FIT[st] if x not in bad]; r.shuffle(R)
        for v in range(a.first, a.first + a.takes): J.append(dict(id=f"b{v}_{L}_{h[:10]}", lang=L, style=st, text=t, ref=R[v % len(R)], mode="ref" if r.random() < a.ref else "cont", cfg=r.choice(cf), seed=v, shard=(int(h[:8], 16) + v) % a.shards))
    for s in range(a.shards):
        d = os.path.join(a.out, f"s{s}"); os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "jobs.jsonl"), "w", encoding="utf-8") as f:
            for j in J:
                if j["shard"] == s: f.write(json.dumps({x: y for x, y in j.items() if x != "shard"}, ensure_ascii=False) + "\n")
    print(len(S), "lines,", len(J), "takes in", a.shards, "parts", dict(collections.Counter(j["lang"] for j in J)), dict(collections.Counter(j["style"] for j in J)))
