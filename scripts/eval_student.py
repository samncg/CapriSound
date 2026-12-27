"""Let the small model read the held-out lines and score it. usage: eval_student.py ckpt|base outdir [--takes 2] [--temp .8 --top_p .9 --top_k 50 --fine .8,50,.9] [--ref] [--codec tuned.pt] [--noscore]"""
import argparse, json, os, sys, time, numpy as np, torch, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from net import *; from normalize import normalize
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("ckpt"); a.add_argument("out"); a.add_argument("--takes", type=int, default=2); a.add_argument("--temp", type=float, default=.8); a.add_argument("--top_k", type=int, default=50); a.add_argument("--top_p", type=float, default=.9)
    a.add_argument("--fine", default=""); a.add_argument("--ttemp", type=float, default=1.0); a.add_argument("--rep", type=float, default=1.0); a.add_argument("--ref", action="store_true"); a.add_argument("--nostyle", action="store_true"); a.add_argument("--codec", default=""); a.add_argument("--lines", default="test"); a.add_argument("--ja", default="plain"); a = a.parse_args()
    H = os.path.dirname(os.path.abspath(__file__)); S = [l.strip().split("|") for l in open(os.path.join(H, "text", a.lines + ".txt"), encoding="utf-8") if "|" in l]; os.makedirs(a.out, exist_ok=True)
    m = load_net(BASE if a.ckpt == "base" else a.ckpt).eval(); K = Tok(); fine = None
    if a.fine: x = a.fine.split(","); fine = (float(x[0]), int(x[1]), float(x[2]))
    def form(t, L):
        if L != "ja" or a.ja == "plain": return t
        from ja_open import reading; return reading(t, a.ja == "kata")
    refs = torch.load(os.path.join(ROOT, "ref_codes.pt"), weights_only=False) if a.ref else None; R = list(refs.values()) if isinstance(refs, dict) else refs; J = []; t0 = time.time(); au = 0
    for v in range(a.takes):
        for i in range(0, len(S), 36):
            b = S[i:i + 36]; P = [K.rows(form(normalize(t, L), L), L, None if a.nostyle else s, None if not a.ref else np.asarray(R[(i + k + v) % len(R)])) for k, (L, s, t) in enumerate(b)]
            for k, ((L, s, t), c) in enumerate(zip(b, generate(m, P, temp=a.temp, top_k=a.top_k, top_p=a.top_p, ttemp=a.ttemp, rep=a.rep, seed=v * 1000 + i, fine=fine))): J.append((dict(id=f"e{v}_{L}_{i + k:03d}", lang=L, style=s, text=t, ref="-", mode="student", take=v), c))
    gen = time.time() - t0; del m; torch.cuda.empty_cache()
    if a.codec: from tuned_dec import load_dec; dec = load_dec(a.codec)
    else: C = Codec(); dec = C.dec
    W = dec([c for _, c in J])
    for f in ("made.jsonl", "scored.jsonl", "emo.jsonl"):
        p = os.path.join(a.out, f)
        if os.path.exists(p): os.remove(p)
    with open(os.path.join(a.out, "made.jsonl"), "w", encoding="utf-8") as f:
        for (j, c), w in zip(J, W):
            j["frames"] = len(c); j["file"] = None
            if len(c) >= 4: j["file"] = j["id"] + ".flac"; j["dur"] = round(len(w) / 48000, 2); sf.write(os.path.join(a.out, j["file"]), np.clip(w, -1, 1), 48000, subtype="PCM_16"); au += len(w) / 48000
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    print(f"{len(J)} lines, {au / 60:.1f} min of speech, {au / gen:.0f}x real time, empty {sum(j['file'] is None for j, _ in J)}, hit the length limit {sum(len(c) >= 260 for _, c in J)}", flush=True)
