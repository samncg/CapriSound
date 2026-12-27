"""near(lang, text): is this line a held-out test line, or worded almost like one? Such lines must never be used for training."""
import os, re, unicodedata
_T = None
def grams(t, L): t = re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", t)).lower(); n = 4 if L == "en" else 2; return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}
def near(L, text, lim=.4):
    global _T
    if _T is None: _T = [(l.split("|")[0], grams(l.strip().split("|")[2], l.split("|")[0])) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "text", "test.txt"), encoding="utf-8") if "|" in l]
    q = grams(text, L); return any(k == L and len(q & g) / max(1, len(q | g)) >= lim for k, g in _T)
