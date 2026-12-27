"""Speaker embeddings (ECAPA, VoxCeleb) and small audio helpers shared by the pipeline."""
import os
import numpy as np, scipy.io.wavfile as wavfile, scipy.signal as sps, torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "work"))


def go_first():
    """Graphics card jobs go ahead of other work on this PC: a waiting processor leaves the card idle."""
    if os.name == "nt":
        import ctypes; k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x8000)


def resample(x, a, b):
    if a == b: return x
    g = int(np.gcd(int(a), int(b)))
    return sps.resample_poly(x, b // g, a // g, axis=-1).astype(np.float32)


def read(path, sr=None):
    """Mono float32."""
    if path.endswith(".wav"):
        try:
            s, x = wavfile.read(path)
            if x.dtype == np.int16: x = x / 32768.0
            elif x.dtype == np.int32: x = x / 2147483648.0
            x = x.astype(np.float32)
        except ValueError:
            import soundfile as sf; x, s = sf.read(path, dtype="float32")
    else:
        import soundfile as sf; x, s = sf.read(path, dtype="float32")
    if x.ndim == 2: x = x.mean(1)
    return (resample(x, s, sr), sr) if sr else (x, s)


class Ecapa:
    def __init__(self, device="cuda"):
        from speechbrain.lobes.features import Fbank
        from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
        self.dev = device
        self.fb = Fbank(n_mels=80).to(device)
        self.net = ECAPA_TDNN(80, channels=[1024, 1024, 1024, 1024, 3072], kernel_sizes=[5, 3, 3, 3, 1], dilations=[1, 2, 3, 4, 1],
                              attention_channels=128, lin_neurons=192)
        self.net.load_state_dict(torch.load(os.path.join(ROOT, "models", "ecapa", "embedding_model.ckpt"), map_location="cpu", weights_only=True))
        self.net = self.net.to(device).eval()

    @torch.inference_mode()
    def __call__(self, wavs, bs=1):
        """wavs: list of 16 kHz mono arrays -> (N, 192) unit vectors, same order.
        One clip at a time: padding inside a batch shifts the score of short clips by up to 0.1."""
        order = sorted(range(len(wavs)), key=lambda i: len(wavs[i])); out = [None] * len(wavs)
        for i in range(0, len(order), bs):
            ix = order[i:i + bs]; L = max(max(len(wavs[j]) for j in ix), 4000)
            b = torch.zeros(len(ix), L); n = torch.zeros(len(ix))
            for r, j in enumerate(ix): b[r, :len(wavs[j])] = torch.from_numpy(np.asarray(wavs[j], np.float32)); n[r] = max(len(wavs[j]), 1600) / L
            b, n = b.to(self.dev), n.to(self.dev); f = self.fb(b); T = f.shape[1]
            m = (torch.arange(T, device=self.dev)[None] < (n * T).round()[:, None]).float()[..., None]
            f = f - (f * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1)
            e = torch.nn.functional.normalize(self.net(f, n)[:, 0], dim=-1).cpu().numpy()
            for r, j in enumerate(ix): out[j] = e[r]
        return np.stack(out)


def db(x): return 10 * np.log10(float(np.mean(np.square(x))) + 1e-12)
