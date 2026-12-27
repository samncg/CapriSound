"""Chinese number/date reading via wetext, created once."""
_n = None
def zh(t):
    global _n
    if _n is None:
        try:
            from wetext import Normalizer; _n = Normalizer(lang="zh", operator="tn")
        except Exception as e: print("wetext unavailable:", e); _n = False
    return _n.normalize(t) if _n else t
