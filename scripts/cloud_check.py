"""Quick check after setup: every file is there, every model loads, one line is spoken and scored."""
import os, sys, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); W = os.path.join(H, "..", "work"); bad = [f for f in ("her.json", "her_centroid.npy", "voices_real.npz", "real.pt", "ref_codes.pt", "kana.txt", "lora1.pt", "data/pool0.pt", "data/take0.pt", "data/take2ja.pt", "data/take2.pt", "data/pick2.pt", "data/strict.pt", "data/calib.pt", "data/check.pt", "take0/voices.npz", "take2ja/voices.npz", "take2/voices.npz", "take0/scored.jsonl", "take2ja/scored.jsonl", "take2/scored.jsonl") if not os.path.exists(os.path.join(W, f))]
print("missing files:", bad or "none"); g = torch.cuda.is_available(); print("graphics card:", torch.cuda.get_device_name(0) if g else "NONE. Choose Runtime > Change runtime type > GPU")
import ja_open, evalkit as K; print("Japanese reader:", ja_open.reading("今日は雨だ"), "| compare (all should be 0):", K.err("今日は雨だ", "きょうは雨だ。", "ja"), K.err("It costs five dollars", "it costs $5", "en"), K.err("三点半见", "3:30见", "zh"))
if g and not bad:
    from net import *; from spk import resample; m = load_net().eval(); T = Tok(); c = generate(m, [T.rows("Hello, it is nice to see you again.", "en", "happy", None)], seed=1); w = np.asarray(Codec().dec(c)[0], np.float32); w = w.mean(0) if w.ndim == 2 and w.shape[0] == 2 else w.mean(1) if w.ndim == 2 else w; J = K.Judge(); x = resample(w, 48000, 16000)
    print(f"the untrained small model speaks {len(w) / 48000:.1f} s, heard as {J.asr([x], 'en')[0]!r}, like her {float(J.sim([x])[0]):.2f}, naturalness {float(J.mos([x])[0]):.2f}"); print("CHECK DONE")
sys.exit(1 if bad or not g else 0)
