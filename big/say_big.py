"""CapriSound Big Model (VoxCPM2 + lora_v3_150 at 0.5x in continuation mode).
Maximum naturalness & expressiveness across English, Japanese, and Chinese (requires a GPU).

Usage:
    python big/say_big.py "Hey, sleeping beauty, you missed the best part!" --mood teasing -o out.wav
    python big/say_big.py "あらら、また傘忘れたの？私がいないとダメなんだから。" --mood teasing -o ja.wav
    python big/say_big.py "快看，旭日从海面上跳出来了！太绚丽了！" --mood excited -o zh.wav
"""
import argparse
import os
import sys
import numpy as np
import scipy.signal as sps
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REFS_DIR = os.path.join(HERE, "refs")

# Clean voices3 reference passages (6 moods, all from the same clean recording)
CLIP_TEXT = {
    1: "Who said you're allowed to scroll the net up this late?",
    2: "Ugh, come on! We got so many things to do!",
    3: "You promised you'd let me take over for our big play day tomorrow, remember?",
    6: "I'm surprised your brain hasn't turned into a puddle of goo at this point.",
    7: "Hmm, it's kinda my fault, isn't it?",
    9: "But don't worry. The pain will go away. I'll take good care of you.",
    10: "Ugh, we're going to have so much fun. Anyway, did you have fun doomscrolling at least?",
}
REF_MAP = {
    "scold":     [1, 2],
    "excited":   [2, 3],
    "tender":    [9],
    "tenderfun": [9, 10],
    "fun":       [10],
    "tease":     [6, 7],
}
MOOD_TO_REF = {
    "neutral":   "tenderfun",
    "happy":     "fun",
    "excited":   "excited",
    "sad":       "tender",
    "angry":     "scold",
    "surprised": "excited",
    "scared":    "tender",
    "tender":    "tender",
    "teasing":   "tease",
    "whisper":   "tender",
    "sleepy":    "tenderfun",
    "serious":   "scold",
}


def resample(x, src_sr, dst_sr):
    if src_sr == dst_sr:
        return x.astype(np.float32)
    g = int(np.gcd(int(src_sr), int(dst_sr)))
    return sps.resample_poly(x, dst_sr // g, src_sr // g).astype(np.float32)


def load_ref_audio(ref_name, sr=16000, gap=0.22):
    parts, texts = [], []
    for k in REF_MAP[ref_name]:
        p = os.path.join(REFS_DIR, f"her_{k:03d}.wav")
        x, s = sf.read(p, dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        parts.append(resample(x, s, sr))
        parts.append(np.zeros(int(sr * gap), np.float32))
        texts.append(CLIP_TEXT[k])
    return np.concatenate(parts[:-1]).astype(np.float32), " ".join(texts)


def merge_lora(model, path, scale=0.5):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    params = dict(model.named_parameters())
    factor = (ck["alpha"] / ck["r"]) * scale
    n = 0
    with torch.no_grad():
        for k, A in ck["sd"].items():
            if not k.endswith("lora_A"):
                continue
            B = ck["sd"][k[:-1] + "B"]
            w = params[k[:-6] + "weight"]
            w.copy_((w.float() + factor * (B.to(w.device).float() @ A.to(w.device).float())).to(w.dtype))
            n += 1
    print(f"Merged {n} LoRA layers from {os.path.basename(path)} at scale {scale}", file=sys.stderr)


def trim_audio(w, sr=48000, head=0.06, tail=0.22, floor=-48):
    """Trim outer silence while keeping subtle reverb/echo tails intact."""
    h = int(sr * 0.01)
    n = len(w) // h
    if n < 5:
        return w
    e = 10 * np.log10((w[: n * h].reshape(n, h) ** 2).mean(1) + 1e-12)
    k = np.flatnonzero(e > max(floor, e.max() - 48))
    if not len(k):
        return w
    w = w[max(0, k[0] * h - int(head * sr)) : min(len(w), (k[-1] + 1) * h + int(tail * sr))].copy()
    fade = int(0.008 * sr)
    if len(w) > 2 * fade:
        w[:fade] *= np.linspace(0, 1, fade)
        w[-fade:] *= np.linspace(1, 0, fade)
    return w


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text", help="Text to speak (English, Japanese, or Chinese)")
    p.add_argument("-o", "--out", default="big_out.wav", help="Output 48 kHz WAV path")
    p.add_argument("--mood", default="neutral", choices=sorted(MOOD_TO_REF.keys()), help="Voice mood")
    p.add_argument("--ref", choices=sorted(REF_MAP.keys()), help="Override specific voices3 reference passage")
    p.add_argument("--lora", default=os.path.join(HERE, "lora_v3_150.pt"), help="Path to lora_v3_150.pt")
    p.add_argument("--scale", type=float, default=0.5, help="LoRA strength (0.5 recommended)")
    p.add_argument("--steps", type=int, default=10, help="Diffusion steps (10 recommended)")
    p.add_argument("--cfg", type=float, default=2.0, help="Guidance scale (2.0 recommended)")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--model-dir", default="", help="Local VoxCPM2 folder (downloads openbmb/VoxCPM2 if omitted)")
    a = p.parse_args()

    from huggingface_hub import snapshot_download
    from voxcpm.model.voxcpm2 import VoxCPM2Model

    model_dir = a.model_dir or snapshot_download("openbmb/VoxCPM2", ignore_patterns=["*.png", "*.jpg", "*.mp4", "*.gif"])
    m = VoxCPM2Model.from_local(model_dir, optimize=False)
    m.eval()

    if a.lora and os.path.exists(a.lora):
        merge_lora(m, a.lora, a.scale)
    else:
        print(f"Warning: {a.lora} not found; running base VoxCPM2 in continuation mode.", file=sys.stderr)

    ref_name = a.ref or MOOD_TO_REF[a.mood]
    ref_wav, ref_text = load_ref_audio(ref_name, sr=16000)

    # Encode reference for continuation mode (ref + prompt)
    dev, dt = m.device, m._dtype()
    P, D = m.patch_size, m.audio_vae.latent_dim
    patch_len = P * m.chunk_size

    @torch.inference_mode()
    def encode_feat(w16, left=False):
        k = -len(w16) % patch_len
        x = np.pad(w16, (k, 0) if left else (0, k))
        f = m.audio_vae.encode(torch.from_numpy(x)[None].to(dev), 16000).cpu()
        return f.view(D, -1, P).permute(1, 2, 0)

    ref_r = encode_feat(ref_wav, left=False)
    ref_l = encode_feat(ref_wav, left=True)

    # Build prefix: [ref_start ref ref_end] (ref_text + " " + text) audio_start [prompt audio]
    torch.manual_seed(a.seed)
    T_ids, F_list, tm, am = [], [], [], []
    def add_tok(ids):
        T_ids.extend(ids); F_list.append(torch.zeros(len(ids), P, D)); tm.extend([1] * len(ids)); am.extend([0] * len(ids))
    def add_aud(f):
        T_ids.extend([0] * len(f)); F_list.append(f); tm.extend([0] * len(f)); am.extend([1] * len(f))

    add_tok([m.ref_audio_start_token]); add_aud(ref_r); add_tok([m.ref_audio_end_token])
    add_tok(list(m.text_tokenizer(ref_text + " " + a.text)) + [m.audio_start_token])
    add_aud(ref_l)

    text_t = torch.tensor(T_ids)[None].to(dev)
    feat_t = torch.cat(F_list)[None].to(dev, dt)
    tm_t = torch.tensor(tm)[None, :, None].to(dev)
    am_t = torch.tensor(am)[None, :, None].to(dev)
    cap = int(min(260, max(16, len(m.text_tokenizer(a.text)) * 6.0 + 12)))

    with torch.inference_mode():
        for lm in (m.base_lm, m.residual_lm):
            lm.kv_cache = None
            lm.setup_cache(1, text_t.shape[1] + cap + 64, dev, dt)
        fe = m.enc_to_lm_proj(getattr(m, "_feat_encoder_raw", m.feat_encoder)(feat_t))
        te = m.base_lm.embed_tokens(text_t) * (m.config.lm_config.scale_emb if m.config.lm_config.use_mup else 1.0)
        x = (tm_t * te + am_t * fe).to(dt)
        cond = feat_t[:, -1]
        h, kv = m.base_lm(inputs_embeds=x, is_causal=True); m.base_lm.kv_cache.fill_caches(kv)
        h = (m.fsq_layer(h) * am_t + h * tm_t).to(dt); lmh = h[:, -1]
        r, kv = m.residual_lm(inputs_embeds=m.fusion_concat_proj(torch.cat((h, am_t * fe), -1).to(dt)), is_causal=True)
        m.residual_lm.kv_cache.fill_caches(kv); rh = r[:, -1]

        seq = []
        for i in range(cap):
            mu = torch.cat((m.lm_to_dit_proj(lmh), m.res_to_dit_proj(rh)), -1)
            p_out = m.feat_decoder(mu=mu, patch_size=P, cond=cond.transpose(1, 2).contiguous(),
                                   n_timesteps=a.steps, cfg_value=a.cfg, temperature=1.0).transpose(1, 2)
            seq.append(p_out); cond = p_out
            if i > 2 and int(m.stop_head(m.stop_actn(m.stop_proj(lmh))).argmax(-1)[0]) == 1:
                break
            e = m.enc_to_lm_proj(m.feat_encoder(p_out[:, None]))[:, 0]
            lmh = m.fsq_layer(m.base_lm.forward_step(e, torch.tensor([m.base_lm.kv_cache.step()], device=dev)).clone())
            rh = m.residual_lm.forward_step(m.fusion_concat_proj(torch.cat((lmh, e), -1)),
                                            torch.tensor([m.residual_lm.kv_cache.step()], device=dev)).clone()

        lat = torch.cat((ref_l[-3:].to(dev).float(), torch.stack(seq, 1).float()[0]))
        wav = m.audio_vae.decode(lat.reshape(-1, D).T[None]).reshape(-1)
        wav = wav[3 * P * m._decode_chunk_size :].float().cpu().numpy()

    wav = trim_audio(wav, sr=48000)
    peak = max(float(np.abs(wav).max()), 1e-6)
    sf.write(a.out, wav * min(1.0, 0.97 / peak), 48000, subtype="PCM_16")
    print(f"Saved {a.out} ({len(wav)/48000:.2f}s, 48 kHz, ref={ref_name})", file=sys.stderr)


if __name__ == "__main__":
    main()
