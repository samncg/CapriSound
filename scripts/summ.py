"""Summaries of scored lines. usage: summ.py dir [group keys...]"""
import json,sys,numpy as np,collections,os
R=[json.loads(l) for l in open(os.path.join(sys.argv[1],"scored.jsonl"),encoding="utf-8")]; keys=sys.argv[2:] or ["lang"]; G=collections.defaultdict(list)
for r in R: G[tuple(str(r.get(k)) for k in keys)].append(r)
m=lambda rs,k: np.nanmean([r[k] if r.get(k) is not None else np.nan for r in rs]) if any(r.get(k) is not None for r in rs) else float("nan")
for g in sorted(G): rs=G[g]; print(f"{'/'.join(g):26s} n{len(rs):4d} sim {m(rs,'sim'):.3f} err {m(rs,'err'):.3f} ok {np.mean([r['err']<=.1 for r in rs]):.2f} mos {m(rs,'mos'):.2f} f0 {m(rs,'f0'):.0f} sd {m(rs,'sd'):.1f} rng {m(rs,'rng'):.1f} rate {m(rs,'rate'):.1f} pause {m(rs,'pause'):.2f}")
