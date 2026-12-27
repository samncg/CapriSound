"""Keep the readings that sound like ONE person, hers: voice print, tone colour and pitch together, not the voice print alone.
usage: pick.py out.txt dir... [--share .3] [--rounds 4]   writes the ids to keep. The share is taken inside every language and mood, so the moods stay."""
import argparse, collections, json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spk import ROOT; from evalkit import onset; from heldout import near
a = argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("dirs", nargs="+"); a.add_argument("--share", type=float, default=.3); a.add_argument("--rounds", type=int, default=4); a.add_argument("--perline", type=int, default=2); a = a.parse_args()
C = np.load(ROOT + "/her_centroid.npy"); H = np.load(ROOT + "/voices_real.npz"); R, E, T = [], [], []; lim = dict(en=.05, zh=.05, ja=.085)
for d in a.dirs:
    z = np.load(os.path.join(d, "voices.npz")); ix = {k: i for i, k in enumerate(z["id"])}; ze, zt = z["e"], z["t"]
    for r in map(json.loads, open(os.path.join(d, "scored.jsonl"), encoding="utf-8")):
        if r["id"] in ix and r["err"] <= lim[r["lang"]] and r.get("mos") is not None and r.get("rate") and r.get("f0") and 1 <= r["dur"] <= 20 and onset(r["text"], r["hyp"], r["lang"]) == 0 and not near(r["lang"], r["text"]): R.append(r); E.append(ze[ix[r["id"]]]); T.append(zt[ix[r["id"]]])
E, T = np.stack(E), np.stack(T); sd = T.std(0); T = T / sd; HT = H["t"].mean(0) / sd; L = np.array([r["lang"] for r in R]); M = np.array([r["style"] for r in R]); f = 12 * np.log2(np.array([r["f0"] for r in R]) / np.nanmedian(H["f0"])); mos = np.array([r["mos"] for r in R]); rate = np.log([r["rate"] for r in R]); txt = np.array([r["text"] for r in R])
shift = {m: float(np.clip(np.median(f[M == m]) - np.median(f[M == "neutral"]), -3, 4)) for m in set(M)}                                    # a mood may sit higher or lower than her calm voice
z = lambda x: (x - x.mean()) / (x.std() + 1e-9); ve, vt = C.copy(), HT.copy(); fp = 0.0; keep = np.ones(len(R), bool); G = collections.defaultdict(list)
for i in range(len(R)): G[L[i], M[i]].append(i)
for it in range(a.rounds):
    keep[:] = False
    for (l, m), ix in G.items():
        ix = np.array(ix); b = L == l; tn = np.sqrt(((T[ix] - vt - (T[M == m].mean(0) - T.mean(0)) * .7) ** 2).mean(1)); q = z(E[ix] @ C) + z(E[ix] @ ve) - 1.2 * z(tn) - .8 * z(np.abs(f[ix] - fp - shift[m])) + .2 * z(mos[ix]) - .3 * z(np.abs(rate[ix] - np.median(rate[b])))
        c = collections.Counter(); n = 0
        for j in np.argsort(-q):
            if n >= a.share * len(ix): break
            if c[txt[ix[j]]] < a.perline: c[txt[ix[j]]] += 1; keep[ix[j]] = True; n += 1
    v = E[keep].mean(0); v /= np.linalg.norm(v); ve = v + C; ve /= np.linalg.norm(ve); vt = .5 * HT + .5 * T[keep].mean(0); fp = float(np.clip(np.median(f[keep] - np.array([shift[m] for m in M[keep]])), 0, 1.5))      # move the target to what the kept readings share, half anchored to her real voice
rs = np.random.default_rng(0)
def show(n, m):
    i = np.where(m)[0]; i = rs.permutation(i)[:400]; I = np.triu_indices(len(i), 1); S = (E[i] @ E[i].T)[I]; D = np.sqrt(((T[i][:, None] - T[i][None]) ** 2).mean(-1))[I]; g = f[i] - np.array([shift[x] for x in M[i]]); print(f"{n:18s} {m.sum():5d} {sum(R[k]['dur'] for k in np.where(m)[0]) / 3600:5.2f} h | like each other {S.mean():.3f} colour distance {D.mean():.2f} | like her {(E[i] @ C).mean():.3f} colour to hers {np.sqrt(((T[i].mean(0) - HT) ** 2).mean()):.2f} | pitch {np.nanmedian(H['f0']) * 2 ** (np.median(f[i]) / 12):.0f} Hz, spread without mood {g.std():.1f} | pitch range inside a line {np.mean([R[k]['rng'] for k in i]):.1f}")
h = H["t"] / sd; I = np.triu_indices(len(h), 1); print(f"her real clips: like each other {(H['e'] @ H['e'].T)[I].mean():.3f} colour distance {np.sqrt(((h[:, None] - h[None]) ** 2).mean(-1))[I].mean():.2f} like her {(H['e'] @ C).mean():.3f} pitch {np.nanmedian(H['f0']):.0f} Hz")
for l in ("en", "ja", "zh"): show(l + " all correct", L == l); show(l + " kept", keep & (L == l))
show("everything kept", keep); print("moods kept", dict(collections.Counter(M[keep]))); print("references kept", {k: f"{v / max(1, sum(r['ref'] == k for r in R)):.0%}" for k, v in collections.Counter(R[i]["ref"] for i in np.where(keep)[0]).most_common()})
open(a.out, "w").write("\n".join(R[i]["id"] for i in np.where(keep)[0])); print("PICK DONE", keep.sum())
