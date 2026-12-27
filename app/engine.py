"""The voice engine: text in, 48 kHz mono sound out, piece by piece while it is being made.
Needs only numpy, onnxruntime and sentencepiece, and runs on the processor.

    from engine import Engine
    e = Engine()                                              # reads the files in model\
    sound, info = e.say("Hello there!", mood="happy")         # all at once
    for kind, x in e.stream("Hello there!", mood="happy"):    # as it is made
        if kind == "audio": play(x)                           # float32 numpy array

What stream() yields, in order:
    ("start", dict)   seed, mood and the planned chunks
    ("chunk", dict)   a chunk begins (index, take, text, lang, seconds)
    ("audio", array)  sound that belongs to the current chunk
    ("drop",  dict)   the current chunk came out broken: throw its sound away, a new take follows
    ("end",   dict)   totals and warnings
One line at a time: finish a stream, or close() it, before starting the next on the same thread.
The same text, settings and seed always give exactly the same sound, whatever the number of threads."""
import collections, concurrent.futures, importlib.util, json, os, re, secrets, sys, threading, time, unicodedata, wave
try: import numpy as np, onnxruntime as ort, sentencepiece as spm
except ImportError as e: raise SystemExit(f"The Python package '{e.name}' is missing. To install what is needed:\n  \"{sys.executable}\" -m pip install numpy onnxruntime sentencepiece")

HERE = os.path.dirname(os.path.abspath(__file__))
RATE, FRAME = 48000, 3840                                                  # one step of the model is 80 ms
MOODS = ["auto", "neutral", "happy", "excited", "sad", "angry", "surprised", "scared", "tender", "teasing", "whisper", "sleepy", "serious"]
SLOT, USER_SLOT, SOUND_START, SOUND_END, TURN_START, TURN_END, NO_CODE, STREAMS = 9, 8, 6, 7, 4, 5, 1024, 16

DEFAULTS = dict(
    mood="neutral", threads=0,                                             # 0 = up to 4, never more than the real cores
    temperature=.9, top_p=.9, top_k=30,                                    # first of the 16 code streams (top_k at most 50)
    fine_temperature=None, fine_top_p=None, fine_top_k=None,               # the other 15; None = same as above
    stop_temperature=1.0,                                                  # how "end now?" is sampled; 0 = simply the higher score
    first_chunk_seconds=6.0, chunk_seconds=12.0, longest_chunk_seconds=18.0,
    pause_sentence=.32, pause_comma=.14, pause_paragraph=.65,
    retries=2, too_short=.4, too_long=2.2, too_long_extra=1.5,             # against the expected length of the chunk
    hold_frames=2,                                                         # sound held back at the start of a chunk, to catch false starts
    loudness=.09, even_loudness=True,                                      # .09 is what the training lines were set to
    silence_level=.004, longest_silence=.9, give_up_silence=2.0,           # seconds
    reference="",                                                          # file with the codes of a reference passage, in the model folder; "" = none
    by_mood={"whisper": {"loudness": .05}}, by_language={})


# ================================================================ text

LANGS = {"en": "English", "ja": "Japanese", "zh": "Chinese"}
KANA, HAN = "\u3041-\u3096\u309d\u309e\u30a1-\u30fa\u30fc-\u30fe", "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff々〆"
_kana, _han, _cjk = re.compile(f"[{KANA}]"), re.compile(f"[{HAN}]"), re.compile(f"[{KANA}{HAN}]")
_word = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
_little = set("the a an is are was were be to of and or in on at it i you he she we they my your that this for with not do does did".split())
_zh_only_use = set("我你他她它您们這们們個嗎吗说說麼么還还沒没很呢吧哪都就是也的")   # everyday Chinese words; only consulted when nothing else decides
CLOSERS = "”\"'’」』）)】》\\]"


# ---------------------------------------------------------------- language

def _fits(ch, codec):
    try: ch.encode(codec); return True
    except UnicodeEncodeError: return False

def guess(s):
    """Language of one sentence: 'en', 'ja', 'zh'; 'han' = Chinese characters that could be either; None = no words at all."""
    kana, han, words = _kana.findall(s), _han.findall(s), [w for w in _word.findall(_cjk.sub(" ", s))]
    n = len(kana) + len(han)
    if not n: return "en" if words else None
    if words and len(words) * 1.5 > n and any(w.lower() in _little for w in words): return "en"      # English quoting a foreign word
    # the old national character sets tell the scripts apart: simplified-only signs are missing from the Japanese one, and the other way round
    simplified = sum(_fits(c, "gb2312") and not _fits(c, "shift_jis") for c in han)
    if kana: return "zh" if simplified and len(kana) <= 1 else "ja"
    if simplified: return "zh"
    if any(_fits(c, "shift_jis") and not _fits(c, "gb2312") and not _fits(c, "big5") for c in han): return "ja"
    return "han"

def _alone(s):
    """A sentence of only Chinese characters with no Japanese or Chinese neighbour."""
    han = _han.findall(s)
    return "ja" if any(not _fits(c, "gb2312") for c in han) and not _zh_only_use & set(han) else "zh"

def languages(sentences):
    g = [guess(s) for s in sentences]; out = []
    for i, x in enumerate(g):
        if x in LANGS: out.append(x); continue
        want = ("ja", "zh") if x == "han" else tuple(LANGS); near = None
        for d in range(1, len(g)):                                              # nearest neighbour that is sure, the earlier one first
            near = next((g[j] for j in (i - d, i + d) if 0 <= j < len(g) and g[j] in want), None)
            if near: break
        out.append(near or (_alone(sentences[i]) if x == "han" else "en"))
    return out


# ---------------------------------------------------------------- cleaning (same signs as in the training lines)

def _load_normalize():
    """normalize(text, lang) from a normalize.py next to this file, if there is one: it writes out numbers, dates, prices and so on."""
    p = os.path.join(HERE, "normalize.py")
    if not os.path.isfile(p): return None
    spec = importlib.util.spec_from_file_location("capricorn_normalize", p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m.normalize
normalize = _load_normalize()

def spoken(sentence, lang):
    """One sentence as the model should read it."""
    if normalize:
        try: sentence = normalize(sentence, lang)
        except Exception as e: print(f"The text clean-up failed on one sentence, which is now read as typed: {e!r}", file=sys.stderr, flush=True)
    return tidy(sentence, lang)

_SAY = {"en": {"+": " plus ", "=": " equals ", "@": " at ", "°": " degrees "}, "ja": {"+": "プラス", "=": "イコール", "@": "アット", "°": "度"}, "zh": {"+": "加", "=": "等于", "@": "at", "°": "度"}}

def tidy_all(t):
    """What finding sentences needs: plain line ends, full-width letters, digits and marks in their usual width."""
    t = unicodedata.normalize("NFC", t.replace("\r\n", "\n").replace("\r", "\n").replace("\u2028", "\n").replace("\u2029", "\n").replace("\t", " "))
    return "".join(chr(ord(c) - 0xFEE0) if "！" <= c <= "～" else c for c in t).replace("\u3000", " ").replace("〜", "~")

def tidy(t, lang):
    """Leave only signs the model was trained with."""
    t = re.sub(r"℃|℉|°\s?[CF]\b", "°", t)
    t = "".join(c for c in t if c == "°" or unicodedata.category(c)[0] not in "C" and unicodedata.category(c) not in ("So", "Sk", "Me") and not "\ufe00" <= c <= "\ufe0f")      # emoji and invisible signs
    for a, b in _SAY[lang].items(): t = t.replace(a, b)
    t = re.sub(r"[‘’`´]", "'", t); t = re.sub(r"[“”\"«»<>「」『』【】《》〈〉]", "", re.sub(r"[*_#|\\^{}]+", " ", t))
    if lang == "en":
        t = re.sub(r"\s*[()\[\]]\s*", ", ", t); t = re.sub(r"\s*[—–―]+\s*", " - ", t)
        for a, b in {"…": "...", "、": ", ", "。": ". ", "・": " ", "~": "", "/": " ", "¥": " yen "}.items(): t = t.replace(a, b)
        t = re.sub(r"\s+([,.!?;:])", r"\1", re.sub(r"\s+", " ", t)); t = re.sub(r",(\s*,)+", ",", t); t = re.sub(r",\s*([.!?])", r"\1", t)
    else:
        mark = "、" if lang == "ja" else ","
        t = re.sub(r"(?<=\d),(?=\d{3})", "", t); t = re.sub(r"[()\[\]—–―/]+", mark, t); t = re.sub(r"\.{2,}", "…", t).replace("''", "")
        if lang == "ja": t = t.replace(",", "、")                                   # Chinese uses both: "," between clauses, "、" in lists
        if lang == "ja": t = re.sub(r"[;:](?!\d)", "、", t)
        t = re.sub(r"(?<!\d)\.(?!\d)", "。", t); t = re.sub(rf"(?<=[{KANA}{HAN}、。,!?…])\s+|\s+(?=[{KANA}{HAN}、。,!?…])", "", re.sub(r"\s+", " ", t))
        t = re.sub(r"([,、])[,、]+", r"\1", t); t = re.sub(r"[,、](?=[。!?…])", "", t)
    return t.strip().lstrip(",、。.;: ").strip()

def speakable(t): return any(c.isalnum() for c in t)


# ---------------------------------------------------------------- length

def seconds(t, lang):
    """How long the line should take. Fitted on 1,100 of the cloned lines; nearly all of those are between 0.6 and 1.7 times this."""
    kana, han, digits = len(_kana.findall(t)), len(_han.findall(t)), len(re.findall(r"\d", t)); marks = len(re.findall(r"[,.!?;:、。…]+(?!\d)", t))
    words = _word.findall(_cjk.sub(" ", t)); letters = sum(map(len, words))
    if lang == "en": return .14 + .042 * letters + .044 * len(words) + .414 * marks + .30 * digits + .15 * (kana + han)
    if lang == "ja": return .34 + .087 * kana + .198 * han + .527 * marks + .28 * digits + .07 * letters
    return .33 + .135 * (han + kana) + .414 * marks + .20 * digits + .07 * letters


# ---------------------------------------------------------------- cutting

_ends = re.compile(rf"(?:[。!?…]*[。…]|[!?]+(?![A-Za-z0-9=&/_!?])|\.+(?=[\s{CLOSERS}]|$|[{KANA}{HAN}]))[。!?….]*[{CLOSERS}]*\s*")
_abbr = re.compile(r"(?:^|[\s(])(?:mr|mrs|ms|dr|st|prof|jr|sr|vs|no|approx|e\.g|i\.e|[a-z]|(?:[a-z]\.)+[a-z])\.$", re.I)

def sentences(line):
    out, a = [], 0                                                                                        # empty for a line without words
    for m in _ends.finditer(line):
        head, tail = line[a:m.end()], line[m.end():]
        if m.group().strip() == "." and _abbr.search(line[a:m.start() + 1]) and tail: continue            # Dr. Smith, e.g. this
        if tail and re.search(rf"[{CLOSERS}]$", m.group()) and "\u3041" <= tail[0] <= "\u3096": continue  # 「行こう!」と言った
        out.append(head); a = m.end()
    if line[a:].strip(): out.append(line[a:])
    joined = []                                                                                           # a stray mark belongs to the sentence before it
    for s in out:
        if joined and not speakable(s): joined[-1] += s
        else: joined.append(s)
    return joined

def _pieces(t, pattern):
    out, a = [], 0
    for m in re.finditer(pattern, t):
        if 0 < m.end() < len(t): out.append(t[a:m.end()]); a = m.end()
    return out + [t[a:]]

COMMAS = r"[,，;；:、](?!\d)\s*|\s[-—–]+\s|[—–]+"

def _by_language(s):
    """'今日は楽しかった, see you tomorrow!' is cut at the comma when both sides are clearly different languages."""
    out = []
    for p in _pieces(s, COMMAS):
        g = guess(p); size = len(_cjk.findall(p)) if g != "en" else 2 * len(_word.findall(p)); g = g if size >= 4 else None
        if out and (g is None or out[-1][1] is None or (g == "en") == (out[-1][1] == "en")): out[-1] = (out[-1][0] + p, out[-1][1] or g)
        else: out.append((p, g))
    return [p for p, _ in out]

def cut(t, size, limit):
    """Cut a sentence that is too long into even parts: at commas if that is enough, else between words, else anywhere."""
    if size(t) <= limit: return [t]
    for pattern in (COMMAS, COMMAS + rf"|\s+(?=(?:and|but|because|so|that|which|when|while|if|or)\b)|(?<=[はがをにでとも])(?=[{HAN}\u30a1-\u30fa])", rf"\s+|(?<=[はがをにでとも])(?=[{HAN}\u30a1-\u30fa])", r"(?s)."):
        parts = _pieces(t, pattern)
        if max(map(size, parts)) <= limit * .75: break
    w = [size(p) for p in parts]; n = int(-(-sum(w) // (limit * .75))); out, k = [], 0
    for left in range(n, 0, -1):                                                # each piece aims for an even share of what is left
        goal = sum(w[k:]) / left; a, got = k, 0
        while k < len(parts) and (k == a or left == 1 or got + w[k] - goal <= goal - got): got += w[k]; k += 1
        if k > a: out.append("".join(parts[a:k]))
    return out

def plan(text, lang="auto", size=None, first=6.0, usual=12.0, longest=18.0):
    """-> list of dict(text, lang, seconds, gap): what to say in one go, and the kind of pause after it ('sentence', 'comma', 'paragraph', '')."""
    measure = size or seconds; S = []                                            # S: [sentence as typed, end of paragraph?]
    for line in tidy_all(text).split("\n"):
        L = [p for s in sentences(line) for p in ([s] if lang in LANGS else _by_language(s)) if speakable(p)]; S += [[s, i == len(L) - 1] for i, s in enumerate(L)]
    G = [lang] * len(S) if lang in LANGS else languages([s for s, _ in S]); out = []
    for (s, para), g in zip(S, G):
        s = spoken(s, g); space = " " if g == "en" else ""
        if not speakable(s):
            if para and out: out[-1]["gap"] = "paragraph"
            continue
        parts = [p.strip() for p in cut(s, lambda t: measure(t, g), longest)]
        for k, p in enumerate(parts):
            last = k == len(parts) - 1; q = out[-1] if out else None; room = first if len(out) == 1 else usual; both = q and q["text"] + space + p
            if q and k == 0 and q["lang"] == g and q["gap"] != "paragraph" and measure(both, g) <= room * (1.25 if min(measure(p, g), measure(q["text"], g)) < 1.5 else 1): q["text"] = both
            else: out.append(q := dict(text=p, lang=g))
            q["gap"] = "comma" if not last or not re.search(r"[。.!?…~]$", p) else "sentence"
            if last and para: q["gap"] = "paragraph"
    for i, c in enumerate(out):
        t, g = c["text"], c["lang"]
        if c["gap"] == "comma" and i < len(out) - 1: t = t if t[-1] in ",、!?…" else t.rstrip(";:- ") + ("、" if g == "ja" else ",")
        elif not re.search(r"[.!?。…~]$", t): t = t.rstrip(",、;:- ") + ("." if g == "en" else "。")            # every training line ends with a mark
        c["text"], c["seconds"] = t, round(measure(t, g), 3)
    if out: out[-1]["gap"] = ""
    return out


# ================================================================ sound shaping

class Level:
    """Even loudness: follows the loudness of the last few seconds of speech and moves the volume slowly, by at most a factor of two."""
    def __init__(s, target, on=True): s.target, s.on, s.gain, s.weight, s.energy = target, on, 1.0, .3, .3 * target ** 2
    def __call__(s, x):
        if not s.on: return x
        loud = x[np.abs(x) > .01]
        if loud.size: t = loud.size / RATE; k = .5 ** (t / 2.0); s.weight = s.weight * k + t; s.energy = s.energy * k + float(np.dot(loud, loud)) / RATE
        g = float(np.clip(s.target / max(1e-6, (s.energy / s.weight) ** .5), .5, 2.0)); y = x * np.linspace(s.gain, g, len(x), dtype=np.float32); s.gain = g
        a = np.abs(y); return np.where(a > .85, np.sign(y) * (.85 + .13 * np.tanh((a - .85) / .13)), y).astype(np.float32)     # soft ceiling
    def copy(s): c = Level(s.target, s.on); c.__dict__.update(s.__dict__); return c

class Shape:
    """Cuts silence at both ends of a chunk, shortens long gaps inside it and fades the edges. Works in 10 ms blocks."""
    B = 480
    def __init__(s, level, floor, longest, give_up):
        s.level, s.floor, s.longest, s.give_up = level, floor, int(longest * 100), int(give_up * 100); s.wait = []; s.quiet = s.blocks = s.spoken = 0; s.begun = s.over = False
    def push(s, x):
        """-> sound that is ready to be played (maybe empty)"""
        out = []
        for b in s.level(x).reshape(-1, s.B) if not s.over else ():
            s.wait.append(b); active = float(np.dot(b, b)) / s.B > s.floor ** 2; s.quiet = 0 if active else s.quiet + 1
            if not s.begun:
                s.wait = s.wait[-5:]                                       # keep 40 ms of what comes before the first sound
                if active: s.begun = True; s.wait[0] = s.wait[0] * np.sin(np.linspace(0, np.pi / 2, s.B, dtype=np.float32)) ** 2
            if s.begun:
                s.blocks += 1
                if active: s.spoken = s.blocks; out += s.wait[:-2]; s.wait = s.wait[-2:]
                elif len(s.wait) > s.longest: s.wait.pop(-3)               # silence is kept back until speech follows, so a chunk never ends in a long gap
            if s.quiet >= s.give_up: s.over = True; break
        return np.concatenate(out) if out else np.zeros(0, np.float32)
    def finish(s):
        if not s.begun: return np.zeros(0, np.float32)
        y = np.concatenate(s.wait[:8]); return y * np.cos(np.linspace(0, np.pi / 2, len(y), dtype=np.float32)) ** 2


# ================================================================ the two graphs

def _session(path, threads):
    o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.inter_op_num_threads = 1; o.log_severity_level = 3
    o.add_session_config_entry("session.force_spinning_stop", "1")         # without this the threads of the two graphs fight over the cores
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])

class VoiceGraph:
    """Previous rows in, next 80 ms of sound codes out. Its memory of the prompt is kept between calls."""
    def __init__(s, path, threads, keep_mb=64):
        s.run = _session(path, threads); meta = s.run.get_modelmeta().custom_metadata_map; s.layers, s.rows, s.top = (int(meta[k]) for k in ("layers", "maxlen", "topk"))
        s.memory = [np.zeros((1, 12, s.rows, 64), np.float32) for _ in range(2 * s.layers)]; s.codes, s.stop = np.zeros(STREAMS, np.int64), np.zeros(2, np.float32)
        s.bind = s.run.io_binding(); own = ort.OrtValue.ortvalue_from_numpy; s.alive = [own(m) for m in s.memory + [s.codes, s.stop]]      # these share the numpy memory
        for j in range(s.layers):
            for z, c in enumerate("kv"): s.bind.bind_ortvalue_input(f"p{c}{j}", s.alive[2 * j + z]); s.bind.bind_ortvalue_output(f"n{c}{j}", s.alive[2 * j + z])
        s.bind.bind_ortvalue_output("codes", s.alive[-2]); s.bind.bind_ortvalue_output("stop_logits", s.alive[-1])
        s.held = np.zeros((0, STREAMS + 1), np.int64); s.n = 0; s.saved = collections.OrderedDict(); s.keep = keep_mb * 1e6; s.flat = np.ones(STREAMS, np.float32); s.none = np.zeros((STREAMS, s.top), np.float32)
    def feed(s, rows, noise, temps, top_ps):
        s.n += len(rows); x = dict(rows=np.ascontiguousarray(rows)[None], last_index=np.array([s.n - 1], np.int32), total_len=np.array(s.n, np.int32), noise=noise, temps=temps, top_ps=top_ps)
        for k, v in x.items(): s.bind.bind_cpu_input(k, v)
        s.run.run_with_iobinding(s.bind); return s.codes.copy(), s.stop.copy()
    def begin(s, rows, fixed, *draw):
        """Read a prompt. rows[:fixed] depends only on mood, language and reference, so the memory after it is reused: from the buffers
        if it is still there, else from a saved copy. The graph gives bit-identical results either way."""
        head = rows[:fixed]; m = min(len(head), len(s.held)); same = int((np.r_[(head[:m] == s.held[:m]).all(1), False]).argmin())
        if same < fixed:
            key = head.tobytes(); old = s.saved.get(key)
            if old: [np.copyto(m_[:, :, :fixed], o) for m_, o in zip(s.memory, old)]; s.saved.move_to_end(key)
            else:
                s.n = same; s.feed(rows[same:fixed], s.none, s.flat, s.flat); s.saved[key] = [m_[:, :, :fixed].copy() for m_ in s.memory]
                while len(s.saved) > 1 and sum(a.nbytes for v in s.saved.values() for a in v) > s.keep: s.saved.popitem(last=False)
            s.held = head.copy()
        s.n = fixed; return s.feed(rows[fixed:], *draw)

class SoundGraph:
    """Sound codes in, 3840 samples per frame out."""
    def __init__(s, path, threads): s.run = _session(path, threads); s.inputs = [(i.name, i.shape) for i in s.run.get_inputs()[2:]]
    def fresh(s):
        """A decoder with empty memory, for one chunk."""
        state = {n: np.zeros(d, np.float32) for n, d in s.inputs}; at = 0
        def decode(codes):
            nonlocal state, at
            r = s.run.run(None, dict(codes=codes, pos=np.array(at, np.int64), **state)); at += len(codes); state = {n: v for (n, _), v in zip(s.inputs, r[1:])}; return r[0]
        return decode

class _Now:
    """Stands in for the helper thread when only one thread may be used."""
    def submit(s, f, *a): r = concurrent.futures.Future(); r.set_result(f(*a)); return r


# ================================================================ the engine

class Engine:
    def __init__(s, folder=None, voice=None, sound=None, tokenizer=None, reference=None, settings=None, threads=None):
        """Files default to those in app\\model. settings: a dict or the path of a json file, laid over DEFAULTS."""
        folder = folder or os.path.join(HERE, "model"); find = lambda given, name: given or os.path.join(folder, name)
        paths = [find(voice, "voice.onnx"), find(sound, "sound.onnx"), find(tokenizer, "tokenizer.model")]; lost = [p for p in paths if not os.path.isfile(p)]
        if lost: raise FileNotFoundError("Missing model file" + "s" * (len(lost) > 1) + ": " + ", ".join(lost))
        if not isinstance(settings, dict):
            p = find(settings, "settings.json"); settings = {}
            if os.path.isfile(p):
                try: settings = {k: v for k, v in json.load(open(p, encoding="utf-8-sig")).items() if not k.startswith("_")}
                except ValueError as e: raise ValueError(f"{p} is not valid JSON: {e}")
        s.settings = s._merge(DEFAULTS, settings); cores = max(1, (os.cpu_count() or 2) // 2); s.threads = max(1, int(threads or s.settings["threads"] or min(4, cores)))
        s.sound = SoundGraph(paths[1], 1); s.voice = VoiceGraph(paths[0], max(1, s.threads - 1))         # the sound graph gains little from more threads, so it runs beside the voice graph on its own
        s.helper = concurrent.futures.ThreadPoolExecutor(1) if s.threads > 1 else _Now(); s.words = spm.SentencePieceProcessor(model_file=paths[2]); s.lock = threading.Lock(); s.ids = {}
        s.reference = None; p = reference or s.settings["reference"]
        if p:
            p = p if reference or os.path.isabs(p) else os.path.join(folder, p)
            if not os.path.isfile(p): raise FileNotFoundError(f"Missing reference file: {p}")
            r = np.load(p, allow_pickle=False)
            if r.ndim != 2 or r.shape[1] != STREAMS or not 0 < len(r) <= 250 or r.min() < 0 or r.max() > 1023: raise ValueError(f"{p} must hold 1-250 rows of 16 codes between 0 and 1023, not {r.shape}")
            s.reference = r.astype(np.int64)
        for _ in s.stream("Hi.", "en", s.settings["mood"], 0, too_long=0, too_long_extra=.3, retries=0): pass   # wakes everything up, so the first real line is as quick as the next

    @staticmethod
    def _merge(base, extra):
        odd = [k for k in extra if k not in DEFAULTS] + [f"{g}.{n}.{k}" for g in ("by_mood", "by_language") for n, d in (extra.get(g) or {}).items() for k in d if k not in DEFAULTS]
        if odd: raise ValueError("Unknown setting: " + ", ".join(odd))
        return {**base, **{k: v for k, v in extra.items() if v is not None or DEFAULTS[k] is None}}

    # ---------------------------------------------------------------- prompt

    def _ids(s, t):
        if t not in s.ids: s.ids[t] = s.words.encode(t)
        return s.ids[t]
    def prompt(s, text, lang, mood):
        """-> rows [T,17], and how many of them do not depend on the text"""
        style = "None" if mood == "auto" else mood
        a = [TURN_START] + s._ids("user\n") + s._ids("<user_inst>\n- Reference(s):\n")
        f = s._ids(f"\n- Instruction:\n{style}\n- Tokens:\nNone\n- Quality:\nNone\n- Sound Event:\nNone\n- Ambient Sound:\nNone\n- Language:\n{LANGS[lang]}\n- Text:\n")
        z = s.words.encode(text) + s._ids("\n</user_inst>") + [TURN_END] + s._ids("\n") + [TURN_START] + s._ids("assistant\n") + [SOUND_START]
        def words(ids): r = np.full((len(ids), STREAMS + 1), NO_CODE, np.int64); r[:, 0] = ids; return r
        if s.reference is None: head = words(a + s._ids("None") + f)
        else: head = np.concatenate([words(a + [SOUND_START]), np.c_[np.full(len(s.reference), USER_SLOT), s.reference], words([SOUND_END] + f)])
        return np.concatenate([head, words(z)]), len(head)
    def plan(s, text, lang="auto", **over):
        c = s._merge(s.settings, over); room = 300 / c["longest_chunk_seconds"]                              # also keep the text part of a prompt under 300 rows
        return plan(text, lang, lambda t, g: max(seconds(t, g), len(s.words.encode(t)) / room), c["first_chunk_seconds"], c["chunk_seconds"], c["longest_chunk_seconds"])

    # ---------------------------------------------------------------- speaking

    def stream(s, text, lang="auto", mood=None, seed=None, **over):
        """Start speaking. lang: auto, en, ja or zh. seed: a whole number, or None for a new one. over: any setting, for this call only."""
        lang, mood = lang or "auto", mood or s.settings["mood"]
        if lang != "auto" and lang not in LANGS: raise ValueError(f"Unknown language {lang!r}: use auto, en, ja or zh")
        if mood not in MOODS: raise ValueError(f"Unknown mood {mood!r}: use one of " + ", ".join(MOODS))
        seed = secrets.randbelow(2 ** 31) if seed is None else int(seed)
        if seed < 0: raise ValueError("The seed must not be negative")
        chunks = s.plan(text, lang, **over)
        if not chunks: raise ValueError("There is nothing to read aloud in that text")
        return s._stream(chunks, mood, seed, over)

    def _stream(s, chunks, mood, seed, over):
        with s.lock:
            t0 = time.perf_counter(); total = 0; first = None; notes = []; takes = 0; base = s._merge(s.settings, s.settings["by_mood"].get(mood, {})); level = None
            yield "start", dict(seed=seed, mood=mood, chunks=[dict(c) for c in chunks])
            for i, c in enumerate(chunks):
                o = s._merge(s._merge(base, s.settings["by_language"].get(c["lang"], {})), over); level = level or Level(o["loudness"], o["even_loudness"]); rows, fixed = s.prompt(c["text"], c["lang"], mood)
                for take in range(int(o["retries"]) + 1):
                    before, size = level.copy(), 0; takes += 1; yield "chunk", dict(index=i, take=take, **c)
                    work = s._take(rows, fixed, c["seconds"], np.random.default_rng([seed, i, take]), o, level)
                    while True:
                        try: x = next(work)
                        except StopIteration as e: broken = e.value; break
                        first = first or time.perf_counter() - t0; size += len(x); yield "audio", x
                    if not broken: break
                    if take < int(o["retries"]): level = before; yield "drop", dict(index=i, take=take, reason=broken)
                    else: notes.append(f"Chunk {i + 1} still {broken} after {take + 1} takes: {c['text'][:40]}")
                gap = np.zeros(int(RATE * o["pause_" + c["gap"]]) if c["gap"] else RATE // 20, np.float32); total += size + len(gap); yield "audio", gap
            work = time.perf_counter() - t0; yield "end", dict(seconds=round(total / RATE, 3), work=round(work, 3), first=round(first or work, 3), takes=takes, seed=seed, warnings=notes)

    def _take(s, rows, fixed, expect, rng, o, level):
        """One attempt at one chunk: yields sound, returns what is wrong with it, or None."""
        fine = lambda k: o[k] if o["fine_" + k] is None else o["fine_" + k]; two = lambda k: np.array([o[k]] + [fine(k)] * 15, np.float32)
        temps, top_ps = np.maximum(two("temperature"), 1e-3), np.maximum(two("top_p"), 1e-6); drop = np.arange(s.voice.top)[None] >= np.maximum(two("top_k"), 1)[:, None]
        def draw(): z = -np.log(-np.log(rng.random((STREAMS, s.voice.top), dtype=np.float32) * .999998 + 1e-6)); z[drop] = -1e9; return z, temps, top_ps
        def enough(score):
            d = float(score[1]) - float(score[0]); t = o["stop_temperature"]; u = rng.random(); return d > 0 if t <= 0 else u < 1 / (1 + np.exp(-np.clip(d / t, -50, 50)))
        least = o["too_short"] * expect; cap = max(3, int((o["too_long"] * expect + o["too_long_extra"]) * RATE / FRAME)); cap = min(cap, s.voice.rows - len(rows) - 1)
        shape = Shape(level, o["silence_level"], o["longest_silence"], o["give_up_silence"]); decode = s.sound.fresh(); waiting = collections.deque(); held = []; n = done = 0
        def ready(all_=False):
            nonlocal done
            while waiting and (all_ or waiting[0].done() or len(waiting) > 8):
                held.append(shape.push(waiting.popleft().result())); done += 1
            if done < o["hold_frames"] or not any(map(len, held)): return None
            x = np.concatenate(held); held.clear(); return x
        codes, score = s.voice.begin(rows, fixed, *draw()); ended = False
        while n < cap and not shape.over:
            if (ended := enough(score)): break
            waiting.append(s.helper.submit(decode, codes[None])); n += 1; codes, score = s.voice.feed(np.r_[SLOT, codes][None], *draw())      # both graphs work at the same time
            if (x := ready()) is not None: yield x
        if (x := ready(True)) is not None: yield x
        broken = "too short" if shape.spoken / 100 < least else None if ended or shape.over else "running on"
        held.append(shape.finish()); x = np.concatenate(held)
        if len(x): yield x
        return broken

    def say(s, text, lang="auto", mood=None, seed=None, **over):
        """-> the whole sound as one float32 array, and a dict about how it went"""
        parts, now, info = [], [], {}
        for kind, x in s.stream(text, lang, mood, seed, **over):
            if kind == "audio": now.append(x)
            elif kind == "drop": now = []
            elif kind == "chunk": parts += now; now = []
            elif kind == "start": info["chunks"] = x["chunks"]
            else: info.update(x)
        return np.concatenate(parts + now), info


def pcm16(x): return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()

def save_wav(target, x):
    """target: a path or an open binary file"""
    with wave.open(target, "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE); w.writeframes(pcm16(x))


# ================================================================ shared by say.py, server.py and bench.py

def add_options(parser):
    g = parser.add_argument_group("model files (default: the ones in the model folder)")
    for name, text in dict(model="folder with voice.onnx, sound.onnx, tokenizer.model, settings.json", voice="voice graph", sound="sound graph", tokenizer="tokenizer file", reference="reference codes (.npy, rows of 16), instead of the file named in the settings", settings="settings file").items(): g.add_argument("--" + name, metavar="PATH", help=text)
    g.add_argument("--threads", type=int, help="processor threads (default: up to 4)")

def from_options(a): return Engine(a.model, a.voice, a.sound, a.tokenizer, a.reference, a.settings, a.threads)
