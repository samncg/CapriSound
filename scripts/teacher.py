"""Batched VoxCPM2 voice cloning.

Follows VoxCPM2Model._generate/_inference step by step, but runs many lines at once. Lines in a batch must have the same
prefix length, so lines of similar length are grouped and the reference is padded with a few 160 ms patches of silence.
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spk import ROOT, read, resample, go_first

OUT_SR = 48000


class Teacher:
    def __init__(self, path=None, lora=None):
        from voxcpm.model.voxcpm2 import VoxCPM2Model
        go_first(); path = path or os.path.join(ROOT, "models", "voxcpm2")
        self.m = VoxCPM2Model.from_local(path, optimize=False)
        self.m.eval(); self.dev = self.m.device; self.dt = self.m._dtype(); self.P = self.m.patch_size; self.D = self.m.audio_vae.latent_dim
        self.patch_len = self.P * self.m.chunk_size          # samples at 16 kHz per LM step
        self._refs = {}

    # ---- inputs
    @torch.inference_mode()
    def feat(self, wav16, left=False):
        n = self.patch_len; k = -len(wav16) % n
        x = np.pad(np.asarray(wav16, np.float32), (k, 0) if left else (0, k))
        f = self.m.audio_vae.encode(torch.from_numpy(x)[None].to(self.dev), 16000).cpu()
        return f.view(self.D, -1, self.P).permute(1, 2, 0)

    def ref(self, path, left=False):
        key = (path, left)
        if key not in self._refs:
            x, _ = read(path, 16000); self._refs[key] = self.feat(x, left)
        return self._refs[key]

    def silence(self, n):
        key = ("sil", n)
        if key not in self._refs: self._refs[key] = self.feat(np.zeros(self.patch_len * n, np.float32))
        return self._refs[key]

    def toks(self, text): return list(self.m.text_tokenizer(text))

    def _prefix(self, text, ref, prompt, pad):
        """[ref_start ref ref_end] text audio_start [prompt audio]"""
        tk = self.toks((prompt[0] if prompt else "") + text) + [self.m.audio_start_token]; z = torch.zeros
        T, F, tm, am = [], [], [], []
        def tok(ids): T.extend(ids); F.append(z(len(ids), self.P, self.D)); tm.extend([1] * len(ids)); am.extend([0] * len(ids))
        def aud(f): T.extend([0] * len(f)); F.append(f); tm.extend([0] * len(f)); am.extend([1] * len(f))
        if ref is not None:
            tok([self.m.ref_audio_start_token]); aud(ref)
            if pad: aud(self.silence(pad))
            tok([self.m.ref_audio_end_token])
        tok(tk)
        if prompt: aud(prompt[1])
        return torch.tensor(T), torch.cat(F), torch.tensor(tm), torch.tensor(am)

    # ---- generation
    @torch.inference_mode()
    def batch(self, items, cfg=2.0, steps=10, seed=None, temperature=1.0, ratio=6.0, max_new=260):
        """items: list of dict(text, ref=feat|None, prompt=(text, feat)|None). Returns list of 48 kHz arrays (None if it never stopped)."""
        m = self.m
        if seed is not None: torch.manual_seed(seed)
        ln = [len(self._prefix(i["text"], i.get("ref"), i.get("prompt"), 0)[0]) for i in items]; L = max(ln)
        pre = [self._prefix(i["text"], i.get("ref"), i.get("prompt"), L - n) for i, n in zip(items, ln)]
        assert len({len(p[0]) for p in pre}) == 1, "prefix lengths differ (no reference to pad?)"
        text, feat, tm, am = (torch.stack([p[k] for p in pre]).to(self.dev) for k in range(4)); feat = feat.to(self.dt); B = len(items)
        lim = [int(min(max_new, max(12, len(self.toks(i["text"])) * ratio + 10))) for i in items]; cap = max(lim)
        for lm in (m.base_lm, m.residual_lm):
            c = getattr(lm, "kv_cache", None); need = L + cap + 2
            if c is None or c.kv_cache.shape[2] != B or c.max_length < need or c.max_length > need + 400:
                lm.kv_cache = None; lm.setup_cache(B, need + 64, self.dev, self.dt)
        fe = m.enc_to_lm_proj(getattr(m, "_feat_encoder_raw", m.feat_encoder)(feat))
        te = m.base_lm.embed_tokens(text) * (m.config.lm_config.scale_emb if m.config.lm_config.use_mup else 1.0)
        tm, am = tm[..., None], am[..., None]; x = (tm * te + am * fe).to(self.dt); cond = feat[:, -1]
        h, kv = m.base_lm(inputs_embeds=x, is_causal=True); m.base_lm.kv_cache.fill_caches(kv)
        h = (m.fsq_layer(h) * am + h * tm).to(self.dt); lmh = h[:, -1]
        r, kv = m.residual_lm(inputs_embeds=m.fusion_concat_proj(torch.cat((h, am * fe), -1).to(self.dt)), is_causal=True); m.residual_lm.kv_cache.fill_caches(kv); rh = r[:, -1]
        seq, end = [], [None] * B
        for i in range(cap):
            mu = torch.cat((m.lm_to_dit_proj(lmh), m.res_to_dit_proj(rh)), -1)
            p = m.feat_decoder(mu=mu, patch_size=self.P, cond=cond.transpose(1, 2).contiguous(), n_timesteps=steps, cfg_value=cfg, temperature=temperature).transpose(1, 2)
            seq.append(p); cond = p
            stop = m.stop_head(m.stop_actn(m.stop_proj(lmh))).argmax(-1).tolist()
            for b in range(B):
                if end[b] is None and i > 2 and stop[b] == 1: end[b] = i + 1
            if all(e is not None or i + 1 >= lim[b] for b, e in enumerate(end)): break
            e = m.enc_to_lm_proj(m.feat_encoder(p[:, None]))[:, 0]
            lmh = m.fsq_layer(m.base_lm.forward_step(e, torch.tensor([m.base_lm.kv_cache.step()], device=self.dev)).clone())
            rh = m.residual_lm.forward_step(m.fusion_concat_proj(torch.cat((lmh, e), -1)), torch.tensor([m.residual_lm.kv_cache.step()], device=self.dev)).clone()
        S = torch.stack(seq, 1).float(); out = []
        for b in range(B):
            if end[b] is None: out.append(None); continue
            lat, ctx = S[b, :end[b]], 0
            if items[b].get("prompt"):                         # give the decoder a little of the prompt for a smooth start
                pf = items[b]["prompt"][1][-3:].to(self.dev).float(); lat = torch.cat((pf, lat)); ctx = len(pf)
            w = m.audio_vae.decode(lat.reshape(-1, self.D).T[None]).reshape(-1)
            out.append(w[ctx * self.P * m._decode_chunk_size:].float().cpu().numpy())
        return out

    def many(self, items, bs=12, log=None, **kw):
        """Group by prefix length, run in batches, return outputs in input order."""
        n = [len(self.toks((i["prompt"][0] if i.get("prompt") else "") + i["text"])) + (len(i["ref"]) if i.get("ref") is not None else 0) + (len(i["prompt"][1]) if i.get("prompt") else 0) for i in items]
        order = sorted(range(len(items)), key=lambda k: n[k]); out = [None] * len(items)
        for a in range(0, len(order), bs):
            ix = order[a:a + bs]
            for k, w in zip(ix, self.batch([items[k] for k in ix], **kw)): out[k] = w
            if log: log(a + len(ix), len(order))
        return out


def trim(w, sr=OUT_SR, head=0.06, tail=0.14, floor=-46):
    """Cut leading/trailing silence, leaving a natural margin."""
    h = int(sr * 0.01); n = len(w) // h
    if n < 5: return w
    e = 10 * np.log10((w[:n * h].reshape(n, h) ** 2).mean(1) + 1e-12); k = np.flatnonzero(e > max(floor, e.max() - 45))
    if not len(k): return w
    w = w[max(0, k[0] * h - int(head * sr)):min(len(w), (k[-1] + 1) * h + int(tail * sr))].copy(); f = int(0.008 * sr)
    w[:f] *= np.linspace(0, 1, f); w[-f:] *= np.linspace(1, 0, f); return w
