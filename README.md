<p align="center">
  <img src="assets/icon.png" alt="CapriSound" width="260" />
</p>

<h1 align="center">CapriSound</h1>

<p align="center">
  <strong>Expressive 48 kHz multilingual voice synthesis in ~138 MB of ONNX — real-time on CPU.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Audio-48%20kHz%20Mono-00f06e?style=flat-square" alt="48 kHz Audio" />
  <img src="https://img.shields.io/badge/Languages-EN%20%7C%20JA%20%7C%20ZH-3b82f6?style=flat-square" alt="Languages EN JA ZH" />
  <img src="https://img.shields.io/badge/Runtime-ONNX%20CPU%20Only-8b5cf6?style=flat-square" alt="ONNX CPU" />
  <img src="https://img.shields.io/badge/Footprint-125%20MB%20%2B%2013%20MB-111827?style=flat-square" alt="Model Footprint" />
</p>

---

**CapriSound** is a compact, real-time, expressive text-to-speech engine and training pipeline built around a single distinctive voice that speaks **English**, **Japanese**, and **Chinese** with natural emotion, rhythm, and subtle atmospheric acoustics — running entirely offline on a laptop CPU with just three Python dependencies (`numpy`, `onnxruntime`, `sentencepiece`).

## Audio Samples

Listen directly to the exported compact ONNX model and full-precision showcase:

| Sample | Source | Languages & Moods |
|---|---|---|
| [`examples/samples/big_model_demo.mp3`](examples/samples/big_model_demo.mp3) | **Big Model (GPU)** (`VoxCPM2` + `lora_v3_150.pt` 0.5×, `cont` mode) | 8 ultra-natural EN / JA / ZH lines (zero roboticness, `cdist 0.64`) |
| [`examples/samples/onnx_demo.mp3`](examples/samples/onnx_demo.mp3) | **Compact ONNX (CPU)** (`voice.onnx` 125 MB + `sound.onnx` 13.3 MB) | EN (*teasing*, *tender*), JA (*teasing*), ZH (*excited*) |
| [`examples/samples/showcase_en_ja_zh.mp3`](examples/samples/showcase_en_ja_zh.mp3) | **Small PyTorch** (`v3s3` + `codec_v3_plus`, 48 kHz) | 9 expressive lines across EN, JA, and ZH |

<details>
<summary>Transcripts of <code>onnx_demo.mp3</code></summary>

1. **EN (teasing):** *"Hey, sleeping beauty, the movie ended an hour ago. You missed the twist and the part where I drew whiskers on you."*
2. **EN (tender):** *"But don't worry. The pain will go away. I'll take good care of you."*
3. **JA (teasing):** *"あらら、また傘忘れたの？私がいないとダメなんだから。"*
4. **ZH (excited):** *"快看，旭日从海面上跳出来了！整片云都变成了橘红色，太绚丽了！"*

</details>

---

## Highlights & Verified Benchmarks

Evaluated standalone (no reference prompt required at inference) on **72 unseen held-out lines × 2 takes (144 clips)** with the tuned 48 kHz decoder (`codec_v3_plus`):

| Metric | English | Japanese | Chinese | Notes |
|---|---:|---:|---:|---|
| **Accuracy (lines spoken cleanly)** | **100%** | **94%** | **98%** | 0 empty, 0 length-limit hits |
| **Voice Consistency (like each other)** | **0.663** | **0.657** | **0.643** | Sounds like one consistent person |
| **Colour Distance (lower = steadier)** | **0.75** | **0.79** | **0.81** | Real reference clips baseline: `0.74` |
| **Voice Likeness (ECAPA cosine)** | **0.680** | **0.604** | **0.646** | Anchored strictly to clean reference |
| **Expressiveness (pitch range)** | **13.4** | **12.4** | **14.1** | Lively intonation across 12 moods |

### Compact ONNX Export

| File | Size | Quality vs. Full Precision | Measured CPU Speed |
|---|---:|---|---|
| `voice.onnx` (`--mix best`) | **125.3 MB** | KL `0.0012` nats · 96% exact top-1 | **13.8 ms** / 80 ms frame (2 threads) |
| `voice_phone.onnx` (`--mix mid`) | **101.4 MB** | KL `0.0071` nats · 89% exact top-1 | 12.6 ms / frame on x86 CPU *(phone speed unmeasured)* |
| `sound.onnx` (48 kHz decoder) | **13.3 MB** | **42.8 dB** avg match (`39.4 dB` worst) | **2.8–5.4 ms** / 80 ms frame (4 threads) |

---

## Quick Start

### 1. Install inference dependencies (CPU only — no PyTorch required)

```bash
pip install -r requirements.txt
```

### 2. Add the model weights

Download `voice.onnx` and `sound.onnx` from the [GitHub Releases](../../releases) page and place them in `app/model/` alongside the included `settings.json` and `tokenizer.model`:

```text
app/model/
├── voice.onnx         # 125 MB (or rename voice_phone.onnx -> voice.onnx)
├── sound.onnx         # 13.3 MB tuned 48 kHz neural sound decoder
├── settings.json      # Pre-tuned sampling defaults (temp 0.85, fine 0.72)
└── tokenizer.model    # SentencePiece tokenizer
```

### 3. Launch the local Web UI

On **Windows**, double-click `app/start.bat`, or run from any OS:

```bash
python app/server.py --open
```

The player opens at `http://127.0.0.1:8765/`, streams 48 kHz audio chunk-by-chunk as it generates, supports all **12 moods** (`neutral`, `happy`, `excited`, `sad`, `angry`, `surprised`, `scared`, `tender`, `teasing`, `whisper`, `sleepy`, `serious`), and auto-detects English, Japanese, and Chinese.

---

## Usage Examples

### Command Line (`app/say.py`)

```bash
# Speak directly through speakers (Windows)
python app/say.py "Hey, sleeping beauty! You missed the best part of the movie." --mood teasing

# Save 48 kHz WAV files in English, Japanese, or Chinese
python app/say.py "Good morning! Ready to get started?" --mood happy -o morning.wav
python app/say.py "あらら、また傘忘れたの？私がいないとダメなんだから。" --mood teasing -o umbrella.wav
python app/say.py "快看，旭日从海面上跳出来了！太绚丽了！" --mood excited -o sunrise.wav

# Synthesize a full UTF-8 script with a reproducible seed
python app/say.py --file script.txt -o narration.wav --seed 7
```

### Python Streaming API (`app/engine.py`)

See [`examples/quick_speak.py`](examples/quick_speak.py) for a complete runnable script:

```python
import sys
sys.path.insert(0, "app")
from engine import Engine, save_wav

tts = Engine("app/model", threads=4)

# One-shot synthesis -> 48 kHz mono float32 numpy array
audio, info = tts.say(
    "But don't worry. The pain will go away. I'll take good care of you.",
    mood="tender",
    seed=7,
)
save_wav("tender.wav", audio)
print(f"Generated {info['seconds']:.1f}s in {info['work']:.1f}s")

# Real-time low-latency chunk streaming
for kind, payload in tts.stream("おはよう！今日はいい天気だね。", lang="ja", mood="happy", seed=7):
    if kind == "audio":
        # payload is a float32 numpy array at 48 kHz — send straight to your audio device
        pass
```

### Local HTTP Streaming API (`app/server.py`)

Start the server (`python app/server.py --port 8765`), then stream raw 16-bit 48 kHz PCM + JSON events from `POST /speak` (see [`examples/http_client.py`](examples/http_client.py)):

```python
import json, struct, urllib.request

req = urllib.request.Request(
    "http://127.0.0.1:8765/speak",
    data=json.dumps({"text": "Hello from CapriSound!", "mood": "excited", "seed": 7}).encode(),
    headers={"Content-Type": "application/json", "Origin": "http://127.0.0.1:8765"},
)
with urllib.request.urlopen(req) as resp:
    while header := resp.read(5):
        kind = chr(header[0])
        size = struct.unpack("<I", header[1:5])[0]
        body = resp.read(size)
        if kind == "j":
            print("event:", json.loads(body))
        elif kind == "a":
            # raw int16 little-endian 48 kHz mono PCM frame
            pass
```

### CPU Benchmark (`app/bench.py`)

```bash
python app/bench.py --threads-list 1,2,4
```

---

## Big Model (Maximum Naturalness — GPU)

If you have a GPU (or Google Colab) and want **maximum studio-grade naturalness with zero small-codec artifacts**, use the **Big Model** (`VoxCPM2` + our 36 MB `lora_v3_150.pt` at `0.5×` strength in prompt-continuation mode):

- **Likeness to reference:** EN **0.727** · JA **0.544** · ZH **0.749** (colour distance **0.64** — tighter than real recordings)
- **Listen first:** [`examples/samples/big_model_demo.mp3`](examples/samples/big_model_demo.mp3)

```bash
# 1. Install GPU dependencies
pip install -r big/requirements_big.txt

# 2. Download lora_v3_150.pt from GitHub Releases into big/
#    (the public openbmb/VoxCPM2 base model downloads automatically on first run)

# 3. Synthesize 48 kHz WAVs
python big/say_big.py "Hey, sleeping beauty, the movie ended an hour ago." --mood teasing -o big_en.wav
python big/say_big.py "あらら、また傘忘れたの？私がいないとダメなんだから。" --mood teasing -o big_ja.wav
python big/say_big.py "快看，旭日从海面上跳出来了！整片云都变成了橘红色，太绚丽了！" --mood excited -o big_zh.wav
```

---

## How CapriSound Was Built

CapriSound solves two common failure modes of distilled neural TTS models: **voice drift across sentences/languages** (a teacher model sounding like slightly different people on every take) and **metallic/robotic small-codec artifacts**.

```mermaid
flowchart LR
    A["~40s Clean Reference<br/>(voices3, 12 clips)"] --> B["VoxCPM2 Teacher<br/>+ 0.5x LoRA (cont mode)"]
    B --> C["6,000 EN / JA / ZH Clips<br/>12 Moods, 48 kHz"]
    C --> D["Multi-Feature Picking<br/>ECAPA + Timbre + Pitch"]
    D --> E["MOSS-TTS-Nano (100M)<br/>c1 → v3s2 → v3s3 Polish"]
    D --> F["48 kHz GAN Decoder FT<br/>Mel Error 0.43 → 0.306"]
    E --> G["voice.onnx (125 MB)<br/>KL 0.0012 nats"]
    F --> H["sound.onnx (13.3 MB)<br/>42.8 dB Match"]
    G --> I["CapriSound Offline Player<br/>48 kHz Real-Time CPU"]
    H --> I
```

Key pipeline takeaways (all training & export scripts live in `scripts/`):
1. **Continuation-mode teacher (`cont` + 0.5× LoRA):** Switching VoxCPM2 from reference-only mode (`cdist 1.13`) to prompt continuation (`cont`) dropped cross-lingual timbre drift to **`0.64`** while preserving natural prosody and subtle room acoustics.
2. **Joint voice-print + timbre + pitch picking (`scripts/pick.py`):** Filtering on ECAPA similarity alone misses voice drift; jointly matching voice print, spectral colour, and pitch (within every language and mood) keeps expressiveness high (`pitch range ~16.8`) while locking onto one person.
3. **Non-overfit student polish (`scripts/train.py`):** Stopping Stage 2 before held-out overfitting and polishing gently on the cleanest 40% (`3.59 h`) + real clips preserves emotion instead of flattening intonation.
4. **48 kHz GAN sound decoder fine-tuning (`scripts/codec_ft.py`):** Tuning the small neural audio decoder directly on real reference audio + clean teacher clips (18.5k steps, Mel error `0.43 → 0.3057`) eliminates metallic artifacts and retains subtle reverb tails.
5. **Split-stream sampling (`settings.json`):** Sampling the semantic/prosody stream at `temperature=0.85` while tightening fine acoustic streams (`fine_temperature=0.72, fine_top_k=40, fine_top_p=0.85`) boosts both naturalness and multilingual accuracy (EN 100%, JA 94%, ZH 98%).

---

## Project Layout

```text
CapriSound/
├── app/                   # Self-contained offline ONNX engine, CLI, web player & unit tests
│   ├── engine.py          # Streaming 48 kHz ONNX TTS engine
│   ├── say.py             # CLI speech synthesizer
│   ├── server.py          # Zero-dependency local HTTP streaming server + Web UI (page.html)
│   ├── normalize.py       # Multilingual number/symbol text normalizer
│   ├── bench.py           # CPU latency & real-time factor benchmark
│   ├── model/             # Drop voice.onnx + sound.onnx here (settings.json + tokenizer included)
│   └── tests/             # Engine, text normalization, and server unit tests
├── examples/              # Python API examples + verified audio samples
├── scripts/               # Full Colab/GPU training, picking, evaluation, codec FT & ONNX export pipeline
└── assets/                # Project icon
```

## Voice Consent & Ethics

The released voice model was trained with the explicit permission of the voice contributor for publication. Please respect the contributor's rights and do not use this voice for impersonation, fraud, or harmful content.
