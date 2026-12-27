"""How steady is the voice in finished test folders? Run voices.py on them first. usage: steady.py dir..."""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spk import ROOT
C = np.load(ROOT + "/her_centroid.npy"); H = np.load(ROOT + "/voices_real.npz"); sd = np.concatenate([np.load(f"{ROOT}/{d}/voices.npz")["t"] for d in ("take0", "take2ja", "take2")]).std(0); h = H["t"] / sd; HT = h.mean(0)
def two(e, t): I = np.triu_indices(len(e), 1); return (e @ e.T)[I].mean(), np.sqrt(((t[:, None] - t[None]) ** 2).mean(-1))[I].mean()
a, b = two(H["e"], h); print(f"her real clips        like each other {a:.3f} colour distance {b:.2f} like her {(H['e'] @ C).mean():.3f} pitch {np.nanmedian(H['f0']):.0f} spread {np.nanstd(12 * np.log2(H['f0'])):.1f}")
for d in sys.argv[1:]:
    z = np.load(d + "/voices.npz"); ix = {k: i for i, k in enumerate(z["id"])}; R = [r for r in map(json.loads, open(d + "/scored.jsonl", encoding="utf-8")) if r["id"] in ix]
    for l in ("en", "ja", "zh"):
        S = [r for r in R if r["lang"] == l]; i = [ix[r["id"]] for r in S]; e, t = z["e"][i], z["t"][i] / sd; a, b = two(e, t); f = np.array([r["f0"] or np.nan for r in S], float); print(f"{os.path.basename(d):16s} {l} n {len(S):3d} like each other {a:.3f} colour distance {b:.2f} like her {(e @ C).mean():.3f} colour to hers {np.sqrt(((t.mean(0) - HT) ** 2).mean()):.2f} pitch {np.nanmedian(f):.0f} spread {np.nanstd(12 * np.log2(f)):.1f} | wrong {np.mean([r['err'] for r in S]):.3f} pitch range inside a line {np.nanmean([r['rng'] or np.nan for r in S]):.1f}")
