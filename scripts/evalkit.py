"""Scoring kit: intelligibility (Whisper), likeness (ECAPA vs her centroid), naturalness (UTMOSv2), prosody (pitch movement, pace)."""
import os, re, sys, unicodedata, warnings
warnings.filterwarnings("ignore")
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spk import ROOT, Ecapa, read, resample, db, go_first

M = os.path.join(ROOT, "models")
_PUNC = re.compile(r"[\s\W_]+", re.UNICODE)


# ---------- text comparison -------------------------------------------------------------------------
def _lev(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1): q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]


_LOW = {"万": "千", "千": "百", "百": "十"}
def _zh_num(t, digits):
    """Same reading for different ways of writing a number: digits=True reads long digit strings one by one (codes, phone numbers)."""
    t = re.sub(r"(\d{1,2})[::]30(?!\d)", r"\1点半", t); t = re.sub(r"点(三十|30)分?", "点半", t)
    if digits: t = re.sub(r"\d{3,}", lambda m: "".join("零一二三四五六七八九"[int(c)] for c in m.group()), t).replace("幺", "一")
    import wetext_cache
    return re.sub(r"(?<=[一二两三四五六七八九十])([万千百])([一二三四五六七八九])(?![十百千万亿点零一二三四五六七八九])", lambda m: m.group(1) + m.group(2) + _LOW[m.group(1)], wetext_cache.zh(t))


_en = None
def units(text, lang, digits=False):
    """Turn text into comparable sound units: words (en), toned-less pinyin syllables (zh), kana (ja)."""
    global _en
    text = unicodedata.normalize("NFKC", text)
    if lang == "en":
        if _en is None:
            import json
            from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
            _en = EnglishTextNormalizer(json.load(open(os.path.join(M, "whisper-turbo", "normalizer.json"), encoding="utf-8")))
        return re.sub(r"[^a-z0-9$% ]", "", _en(re.sub(r"\bSt\.", "Street", re.sub(r"\bSt\. (?=[A-Z])", "Saint ", text)))).split()
    if lang == "zh":
        from pypinyin import Style, lazy_pinyin
        return [u for s in lazy_pinyin(_PUNC.sub("", _zh_num(text, digits)), style=Style.NORMAL) for u in ([s.lower()] if s.isascii() else list(s))]
    import pyopenjtalk
    k = pyopenjtalk.g2p(_PUNC.sub("", text.replace("%", "パーセント")), kana=True)
    k = _PUNC.sub("", k.replace("ー", "")).translate(str.maketrans("ヲヅヂッ", "オズジ\0")).replace("\0", "")
    return list(re.sub(r"([エケセテネヘメレゲゼデベペ])イ", r"\1エ", re.sub(r"([オコソトノホモヨロゴゾドボポョ])ウ", r"\1オ", k)))


def err(ref, hyp, lang):
    r, h = units(ref, lang), units(hyp, lang)
    if lang == "en":      # compare on letters as well so "okay/ok", "gonna/going to" style splits are not over-punished
        a, b = "".join(r), "".join(h)
        return min(_lev(r, h) / max(1, len(r)), 1.5 * _lev(a, b) / max(1, len(a)))
    e = _lev(r, h) / max(1, len(r))
    if lang == "zh" and e > 0 and re.search(r"\d{3}|[零幺]|[一二三四五六七八九]{3}", ref + hyp): r, h = units(ref, lang, True), units(hyp, lang, True); e = min(e, _lev(r, h) / max(1, len(r)))
    return e


# ---------- models ----------------------------------------------------------------------------------
def onset(ref, hyp, lang):
    """edits in the opening of a line: words (en), syllables (zh), kana (ja). 0 = the first sounds are right"""
    r = units(ref, lang)[:{"en": 3, "zh": 4, "ja": 6}[lang]]; h = units(hyp, lang)[:len(r) + 4]; D = list(range(len(h) + 1))
    for i, a in enumerate(r, 1):
        p, D[0] = D[0], i
        for j, b in enumerate(h, 1): p, D[j] = D[j], min(D[j] + 1, D[j - 1] + 1, p + (a != b))
    return min(D)

class Judge:
    def __init__(self, asr=True, sim=True, mos=True, device="cuda"):
        self.dev = device
        if device == "cuda" and torch.cuda.is_available(): go_first()
        if asr:
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
            p = os.path.join(M, "whisper-turbo")
            self.wp = WhisperProcessor.from_pretrained(p)
            self.wm = WhisperForConditionalGeneration.from_pretrained(p, torch_dtype=torch.float16, attn_implementation="sdpa").to(device).eval()
        if sim:
            self.ec = Ecapa(device); self.C = np.load(os.path.join(ROOT, "her_centroid.npy"))
        if mos: self.um = _utmos(device)

    @torch.inference_mode()
    def asr(self, w16, lang, bs=24):
        out = [None] * len(w16); order = sorted(range(len(w16)), key=lambda i: len(w16[i]))
        for i in range(0, len(order), bs):
            ix = order[i:i + bs]
            f = self.wp([w16[j] for j in ix], sampling_rate=16000, return_tensors="pt").input_features.to(self.dev).half()
            g = self.wm.generate(f, language=lang, task="transcribe", max_new_tokens=160, num_beams=1, do_sample=False)
            for j, t in zip(ix, self.wp.batch_decode(g, skip_special_tokens=True)): out[j] = t.strip()
        return out

    def emb(self, w16): return self.ec([w[:16000 * 20] for w in w16])

    def sim(self, w16): return self.emb(w16) @ self.C

    @torch.inference_mode()
    def mos(self, w16, bs=8, reps=3):
        """UTMOSv2 with its input pictures made on the GPU. Windows are spread evenly over the speech, so the score is repeatable."""
        jobs = []
        for w in w16:
            w = np.asarray(w, np.float32); k = np.flatnonzero(np.abs(w) > 0.004 * max(1e-4, np.abs(w).max())); w = w[k[0]:k[-1] + 1] if len(k) > 1600 else w
            w = w * (0.5 / max(1e-4, np.abs(w).max())); jobs.append(np.tile(w, 48000 // len(w) + 2) if len(w) <= 48000 else w)
        out = []
        for i in range(0, len(jobs), bs):
            b = jobs[i:i + bs]; at = lambda w, n, f: w[int((len(w) - n) * f):][:n]
            x1 = np.stack([at(w, 48000, (r + .5) / reps) for w in b for r in range(reps)]); fr = np.stack([at(w, 22400, (2 * r + j + .5) / (2 * reps)) for w in b for r in range(reps) for j in (0, 1)])
            x1 = torch.from_numpy(x1).to(self.dev); sp = self._spec(torch.from_numpy(fr).to(self.dev)); sp = sp.view(len(x1), 8, 1, 512, 512).expand(-1, -1, 3, -1, -1)
            d = torch.zeros(len(x1), 10, device=self.dev); d[:, 1] = 1
            with torch.autocast("cuda", torch.float16): o = torch.cat([self.um._model(x1[q:q + 12], sp[q:q + 12], d[q:q + 12]) for q in range(0, len(x1), 12)])
            out.append(o.float().view(len(b), reps).mean(1).cpu().numpy())
        return np.concatenate(out)

    def _spec(self, y):
        """[N, 22400] -> [N, 4 window lengths, 512, 512], same recipe as the library (log mel, 4096-point, 2 ms hop)"""
        if not hasattr(self, "_mel"):
            import librosa
            self._mel = torch.from_numpy(librosa.filters.mel(sr=16000, n_fft=4096, n_mels=512)).float().to(self.dev)
        o = []
        for wl in (4096, 2048, 1024, 512):
            S = torch.stft(y, 4096, 32, wl, torch.hann_window(wl, device=y.device), center=True, pad_mode="constant", return_complex=True).abs() ** 2; m = 10 * torch.log10((self._mel @ S).clamp_min(1e-10)); m = m - m.amax((1, 2), keepdim=True)
            o.append(torch.nn.functional.interpolate(((m.clamp_min(-80) + 80) / 80)[:, None], (512, 512), mode="bilinear", antialias=True, align_corners=False)[:, 0])
        return torch.stack(o, 1)


def _utmos(device):
    """All weights come from the UTMOSv2 checkpoint itself; build the empty backbones locally instead of fetching them."""
    import timm, transformers
    from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model
    import utmosv2, utmosv2.model.ssl as S
    class _F:
        @staticmethod
        def from_pretrained(n): return Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True, return_attention_mask=False)
    class _A:
        @staticmethod
        def from_pretrained(n): return Wav2Vec2Model(Wav2Vec2Config())
    S.AutoFeatureExtractor, S.AutoModel = _F, _A
    orig = timm.create_model
    timm.create_model = lambda *a, **k: orig(*a, **{**k, "pretrained": False})
    try: m = utmosv2.create_model(pretrained=True, fold=0, seed=42, checkpoint_path=os.path.join(M, "utmosv2", "fold0_s42_best_model.pth"), device=device)
    finally: timm.create_model = orig
    e = m._model.ssl.encoder                                   # same input scaling as the library, without the trip through the CPU
    e.forward = lambda x: e.model(input_values=(x - x.mean(1, keepdim=True)) / torch.sqrt(x.var(1, unbiased=False, keepdim=True) + 1e-7), output_hidden_states=True).hidden_states
    m._model.eval().to(device); return m


# ---------- prosody ---------------------------------------------------------------------------------
@torch.inference_mode()
def pitch(w16, fmin=110, fmax=800, dev="cuda"):
    """Normalised-autocorrelation pitch track, 10 ms hop. Returns Hz with NaN where unvoiced."""
    x = torch.from_numpy(np.asarray(w16, np.float32)).to(dev); n, h = 640, 160
    if len(x) < 3 * n: return np.full(1, np.nan)
    f = x.unfold(0, 2 * n, h); f = f - f.mean(1, keepdim=True); a = f[:, :n]
    F = torch.fft.rfft(f, 4 * n); A = torch.fft.rfft(a, 4 * n); c = torch.fft.irfft(F * A.conj(), 4 * n)[:, :n]
    e = torch.cumsum(torch.nn.functional.pad(f ** 2, (1, 0)), 1); en = (e[:, n:2 * n] - e[:, :n]).clamp_min(1e-9)
    r = c / (en * en[:, :1]).sqrt(); lo, hi = int(16000 / fmax), int(16000 / fmin); q = r[:, lo:hi]
    top = q.max(1).values; first = (q > (0.88 * top)[:, None]).float().argmax(1)          # earliest strong peak avoids octave drops
    idx = first
    for _ in range(12):
        nx = (idx + 1).clamp_max(q.shape[1] - 1); idx = torch.where(q.gather(1, nx[:, None])[:, 0] > q.gather(1, idx[:, None])[:, 0], nx, idx)
    hz = 16000 / (idx + lo).float(); loud = 10 * torch.log10((a ** 2).mean(1) + 1e-10)
    ok = (top > 0.62) & (loud > loud.max() - 32)
    return torch.where(ok, hz, torch.nan).cpu().numpy()


def prosody(w16, text=None, lang=None):
    p = pitch(w16); v = p[~np.isnan(p)]
    if len(v) < 8: return dict(f0=np.nan, sd=np.nan, rng=np.nan, move=np.nan, rate=np.nan, pause=np.nan)
    st = 12 * np.log2(v / np.median(v)); s = 12 * np.log2(p); d = np.abs(np.diff(s)); d = d[~np.isnan(d)]; d = d[d < 4]
    e = np.array([db(w16[i:i + 320]) for i in range(0, len(w16) - 320, 160)]); act = e > e.max() - 35; k = np.flatnonzero(act)
    span = (k[-1] - k[0] + 1) * 0.01 if len(k) else np.nan
    return dict(f0=float(np.median(v)), sd=float(np.std(st)), rng=float(np.percentile(st, 95) - np.percentile(st, 5)), move=float(d.mean() * 100) if len(d) else np.nan,
                rate=(len(units(text, lang)) / span if text else np.nan), pause=float(1 - act[k[0]:k[-1] + 1].mean()) if len(k) else np.nan)
