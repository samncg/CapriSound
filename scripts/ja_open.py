"""The big model misreads the first word of a Japanese line when it starts with kanji (38% wrong against 9-17% with kana). opening(text) writes that first word in hiragana.
Only the big model sees this spelling; the small model is trained on the normal text."""
import re, pyopenjtalk
K = re.compile(r"[\u4e00-\u9fff々〆0-9０-９]")
hira = lambda s: "".join(chr(ord(c) - 96) if "ァ" <= c <= "ヶ" else c for c in s)
def opening(t):
    m = re.match(r"[「『（(\s…、]*", t); a = m.end(); r = t[a:]
    if not r or not K.match(r[0]): return t
    o = ""; n = 0
    for w in pyopenjtalk.run_frontend(r):                                   # whole words from the start as long as they contain kanji: 今日 は -> きょう は
        s, p = w["string"], w["read"]
        if not r.startswith(s, n) or not K.search(s) or not re.fullmatch(r"[ァ-ヶー]+", p or ""): break
        o += hira(p); n += len(s)
        if n >= 6: break
    return t[:a] + o + r[n:] if n else t
def reading(t, kata=True):
    """every word that contains kanji -> its reading (katakana, so that it stands apart from particles); kana, marks and other letters stay"""
    o = ""; n = 0
    for w in pyopenjtalk.run_frontend(t):
        z, p = w["string"], w["read"]; i = t.find(z, n)
        if i < 0: continue                                                  # the analyser normalised something (half-width signs): keep the original
        o += t[n:i]; n = i + len(z); o += (p if kata else hira(p)) if K.search(z) and re.fullmatch(r"[ァ-ヶー]+", p or "") else z
    return o + t[n:]
if __name__ == "__main__":
    import sys, random
    L = [l.strip().split("|")[1] for f in sys.argv[1:] for l in open(f, encoding="utf-8") if "|" in l]; X = [(t, opening(t)) for t in L]; Y = [x for x in X if x[0] != x[1]]; left = [t for t, u in X if t == u and K.match(t[0])]
    print(len(L), "lines", len(Y), "changed, starting with kanji but unchanged", len(left), left[:5]); random.seed(3)
    for a, b in random.sample(Y, 24): print(a[:26], "->", b[:30])
