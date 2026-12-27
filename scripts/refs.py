"""Her reference passages: neighbouring clean clips joined with a short pause, plus corrected words and a mood note for each clip."""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spk import ROOT, read
HD = os.path.join(ROOT, "her")
FIX = {2: "Ugh, come on! We got so many things to do!", 26: "I'll let you handle the missus.", 51: "Yep, half of me is still swimming around in that other numbskull."}
DROP = {5, 36, 41, 48, 64, 66}          # unclear words, or somebody else audible at the edge
MOOD = {0: "gentle, soothing", 1: "playful scolding", 2: "exasperated, playful", 3: "excited, pleading", 4: "disappointed", 6: "teasing", 7: "soft, a little guilty", 8: "soft, apologetic",
 9: "tender, soothing", 10: "excited, delighted", 11: "sweet, praising", 12: "gentle, caring", 13: "curious, amazed", 14: "curious", 15: "annoyed", 16: "bored, impatient", 17: "playful, defiant",
 18: "mischievous", 19: "proud", 20: "gleeful", 21: "sweet, praising", 22: "matter-of-fact", 23: "curious", 24: "startled, playful", 25: "playful, hurried", 26: "teasing", 27: "calm, mysterious",
 28: "proud, dreamy", 29: "casual, storytelling", 30: "playful refusal", 31: "matter-of-fact", 32: "casual, a little disappointed", 33: "thoughtful", 34: "triumphant", 35: "mischievous",
 37: "teasing, lively", 38: "worried, lively", 39: "nervous, playful", 40: "startled, playful", 42: "triumphant", 43: "thoughtful", 44: "apologetic, casual", 45: "teasing", 46: "teasing, lively",
 47: "proud, lively", 49: "casual, explaining", 50: "cheerful, puzzled", 51: "casual, cheerful", 52: "gossiping, playful", 53: "hopeful", 54: "scheming, playful", 55: "casual, confident",
 56: "casual, teasing", 57: "concerned", 58: "sweet but menacing", 59: "thoughtful, casual", 60: "disappointed, amused", 61: "cheerful", 62: "sweet but menacing, playful", 63: "bored, teasing", 65: "casual, proud"}
REFS = {"scold": [1, 2], "excited": [2, 3], "tender": [9], "tenderfun": [9, 10], "fun": [10], "tease": [6, 7], "secret": [27, 28], "story": [28, 29], "calm": [27, 32], "think": [32, 33],
        "lively": [46, 47], "puzzled": [49, 50], "gossip": [52, 53], "scheme": [54, 55], "casual": [55, 56], "menace": [58, 59], "amused": [60], "cruel": [62, 63]}
def clips():
    R = json.load(open(os.path.join(ROOT, "her.json"), encoding="utf-8")); out = {}
    for k, r in enumerate(R):
        if k in DROP: continue
        r = dict(r); r["text"] = FIX.get(k, r["text"]); r["mood"] = MOOD.get(k, ""); r["path"] = os.path.join(HD, r["file"]); out[k] = r
    return out
_C = None
def ref(name, sr=16000, gap=0.22):
    global _C
    _C = _C or clips(); x = []
    for k in REFS[name]: x += [read(_C[k]["path"], sr)[0], np.zeros(int(sr * gap), np.float32)]
    return np.concatenate(x[:-1]).astype(np.float32), " ".join(_C[k]["text"] for k in REFS[name])
