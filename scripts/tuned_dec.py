"""Sound decoder tuned on her voice, for evaluation: load_dec(path) -> function(list of [frames,16]) -> list of 48 kHz mono arrays (same look-back as on the phone)."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from net import Codec; from codec_ft import decode
def load_dec(path, dev="cuda"):
    C = Codec(dev).m; C.float()
    if path and path != "base": r = C.load_state_dict(torch.load(path, map_location=dev, weights_only=True), strict=False); assert not r.unexpected_keys
    @torch.inference_mode()
    def dec(codes, bs=12):
        o = [np.zeros(480, np.float32)] * len(codes); ix = sorted((i for i in range(len(codes)) if len(codes[i])), key=lambda i: len(codes[i]))
        for a in range(0, len(ix), bs):
            b = ix[a:a + bs]; L = max(len(codes[i]) for i in b); q = np.zeros((len(b), L, 16), np.int64)
            for k, i in enumerate(b): q[k, :len(codes[i])] = np.asarray(codes[i])
            z = C.quantizer.decode_codes(torch.from_numpy(q).to(dev).permute(2, 0, 1)).float()              # causal, so padding at the end changes nothing before it
            y = decode(C, z)
            for k, i in enumerate(b): o[i] = y[k].mean(0)[:len(codes[i]) * 3840].float().cpu().numpy()
        return o
    return dec
