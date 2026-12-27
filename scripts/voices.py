"""Voice print and tone colour of every reading, for pick.py. Resumable. usage: voices.py work/take0 work/take2ja ...   (writes voices.npz into each folder; 'real' measures her own clips)"""
import json, os, sys, time, numpy as np, torch, soundfile as sf, scipy.fft as sfft, librosa
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spk import Ecapa, resample, ROOT, go_first; import refs as RF, evalkit as K
MB = librosa.filters.mel(sr=16000, n_fft=1024, n_mels=40, fmin=80).T; HN = np.hanning(1024)
def tone(w):
    """average spectrum shape of the loud moments with the volume removed: the colour a throat and mouth give to a voice"""
    if len(w) < 2048: w = np.pad(w, (0, 2048 - len(w)))
    f = np.lib.stride_tricks.sliding_window_view(w, 1024)[::256] * HN; S = np.abs(np.fft.rfft(f)) ** 2; e = S.sum(1); S = S[e > e.max() * .01]; return sfft.dct(np.log(S @ MB + 1e-9).mean(0), norm="ortho")[1:14].astype(np.float32)
def load(p): x, s = sf.read(p, dtype="float32"); w = resample((x if x.ndim == 1 else x.mean(1)), s, 16000)[:16000 * 12]; return w, tone(w)
if __name__ == "__main__":
    go_first(); E = Ecapa("cuda"); pool = ThreadPoolExecutor(5); t0 = time.time(); n = 0
    for d in sys.argv[1:]:
        if d == "real": R = [dict(id=f"real_{k}", p=c["path"]) for k, c in RF.clips().items() if c["dur"] >= 1.5]; o = os.path.join(ROOT, "voices_real.npz")
        else: R = [dict(id=r["id"], p=os.path.join(d, r["file"])) for r in map(json.loads, open(os.path.join(d, "scored.jsonl"), encoding="utf-8"))]; o = os.path.join(d, "voices.npz")
        old = np.load(o) if os.path.exists(o) else None; have = set(old["id"]) if old is not None else set(); R = [r for r in R if r["id"] not in have]; e, t, f = [], [], []
        for i in range(0, len(R), 512):
            x = list(pool.map(lambda r: load(r["p"]), R[i:i + 512])); e.append(E([w for w, _ in x])); t += [q for _, q in x]; n += len(x)
            if d == "real": f += [float(np.nanmedian(K.pitch(w))) for w, _ in x]
            print(f"{d} {i + len(x)}/{len(R)} {n / (time.time() - t0):.0f}/s", flush=True)
        if R:
            q = dict(id=np.array([r["id"] for r in R]), e=np.concatenate(e), t=np.stack(t)); q.update(dict(f0=np.array(f)) if d == "real" else {})
            if old is not None: q = {k: np.concatenate([old[k], q[k]]) for k in q}
            np.savez(o, **q)
    print("VOICES DONE", flush=True)
