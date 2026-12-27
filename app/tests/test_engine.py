"""The engine against the original code, and its own promises. Uses the real model files if present, else the stand-ins."""
import os, sys, tempfile, unittest, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from standin import APP, FILES, THREADS
import engine as E


def tone(sec, level=.1): return (np.sin(np.arange(int(sec * E.RATE)) * .05) * level * 2 ** .5).astype(np.float32)
def through(shape, x): return np.concatenate([shape.push(x[i:i + E.FRAME]) for i in range(0, len(x), E.FRAME)] + [shape.finish()])

class Shaping(unittest.TestCase):
    def shape(s, **k): return E.Shape(E.Level(.1, False), **{**dict(floor=.004, longest=.9, give_up=2.0), **k})
    def test_ends_are_trimmed_and_faded(s):
        x = np.concatenate([np.zeros(E.FRAME * 6, np.float32), tone(.8), np.zeros(E.FRAME * 9, np.float32)]); y = through(s.shape(), x)
        s.assertAlmostEqual(len(y) / E.RATE, .8 + .04 + .06, delta=.031); s.assertLess(abs(y[0]), 1e-4); s.assertLess(abs(y[-1]), 1e-4)
    def test_abrupt_end_is_faded(s): y = through(s.shape(), tone(.8)); s.assertLess(np.abs(y[-24:]).max(), .01); s.assertLess(np.abs(y[:24]).max(), .01)
    def test_long_gap_is_shortened(s):
        x = np.concatenate([tone(.8), np.zeros(int(1.6 * E.RATE), np.float32), tone(.8)]); s.assertAlmostEqual(len(through(s.shape(), x)) / E.RATE, .8 + .9 + .8, delta=.05)
        x = np.concatenate([tone(.8), np.zeros(int(.4 * E.RATE), np.float32), tone(.8)]); s.assertAlmostEqual(len(through(s.shape(), x)) / E.RATE, 2.0, delta=.02)
    def test_gives_up_on_silence(s): h = s.shape(); through(h, np.concatenate([tone(.8), np.zeros(int(2.4 * E.RATE), np.float32)])); s.assertTrue(h.over)
    def test_loudness(s):
        for given in (.045, .09, .17):
            l = E.Level(.09); x = tone(4, given); y = np.concatenate([l(x[i:i + E.FRAME]) for i in range(0, len(x), E.FRAME)]); r = lambda v: np.sqrt(np.mean(v[np.abs(v) > .01] ** 2)); s.assertAlmostEqual(r(y[-E.RATE:]), .09, delta=.012)
        s.assertLess(np.abs(E.Level(.09)(tone(.08, 1.0))).max(), .99)

@unittest.skipUnless(FILES, "no model files")
class Speaking(unittest.TestCase):
    @classmethod
    def setUpClass(c): c.e = E.Engine(**FILES, threads=THREADS)
    T = "I left the charger in the living room. 充電器なら青いランプの横だよ。充电器在蓝色的台灯旁边。"
    def test_same_prompt_as_training(s):
        try: sys.path.insert(0, os.path.join(APP, "..", "scripts")); from net import Tok
        except Exception as x: s.skipTest(f"training code not usable here: {x}")
        t = Tok(); ref = np.random.default_rng(0).integers(0, 1024, (40, 16))
        for r in (None, ref):
            s.e.reference = r
            for m in E.MOODS:
                for l, x in (("en", "Hello there, how are you?"), ("ja", "ねえ、元気?"), ("zh", "你好,我们走吧。")):
                    rows, fixed = s.e.prompt(x, l, m); s.assertTrue(np.array_equal(rows, t.rows(x, l, None if m == "auto" else m, r))); other, f2 = s.e.prompt("Something else.", l, m); s.assertEqual(fixed, f2); s.assertTrue(np.array_equal(rows[:fixed], other[:fixed]))
        s.e.reference = None
    def test_same_codes_as_original_runner(s):
        try: sys.path.insert(0, os.path.join(APP, "..", "scripts")); from onnx_build import Run
        except Exception as x: s.skipTest(f"training code not usable here: {x}")
        rows, fixed = s.e.prompt("Hello there, how are you today?", "en", "happy"); R = Run(FILES["voice"], 2); t = np.full(16, .9, np.float32); rng = np.random.default_rng([5, 0, 0]); want = []; c, st = R.step(rows[None], t, t, rng)
        for _ in range(60):
            if rng.random() < 1 / (1 + np.exp(float(st[0]) - float(st[1]))): break
            want.append(c); c, st = R.step(np.r_[9, c][None, None].astype(np.int64), t, t, rng)
        got = []; fresh = s.e.sound.fresh
        def spy(): d = fresh(); return lambda c: (got.append(c[0]), d(c))[1]
        s.e.sound.fresh = spy
        try: list(s.e._take(rows, fixed, 60, np.random.default_rng([5, 0, 0]), {**s.e.settings, "top_k": 50, "give_up_silence": 99}, E.Level(.09)))
        finally: s.e.sound.fresh = fresh
        s.assertGreater(len(want), 3); n = min(len(want), len(got)); s.assertTrue(np.array_equal(np.array(want[:n]), np.array(got[:n]))); s.assertTrue(len(want) == len(got) or len(want) == 60)
    def test_same_seed_same_sound(s):
        a, i = s.e.say(s.T, mood="happy", seed=7, retries=1); s.e.voice.saved.clear(); s.e.voice.held = s.e.voice.held[:0]; b, _ = s.e.say(s.T, mood="happy", seed=7, retries=1); s.assertTrue(np.array_equal(a, b)); s.assertEqual([c["lang"] for c in i["chunks"]], ["en", "ja", "zh"])
        one = E.Engine(**FILES, threads=1); c, _ = one.say(s.T, mood="happy", seed=7, retries=1); s.assertTrue(np.array_equal(a, c)); d, _ = s.e.say(s.T, mood="happy", seed=8, retries=1); s.assertFalse(np.array_equal(a, d))
    def test_stream_is_the_same_sound_in_pieces(s):
        a, _ = s.e.say(s.T, seed=3); parts = []; pieces = 0
        for k, x in s.e.stream(s.T, seed=3):
            if k == "chunk": at = len(parts)
            elif k == "audio": parts.append(x); pieces += 1
            elif k == "drop": del parts[at:]
        s.assertTrue(np.array_equal(a, np.concatenate(parts))); s.assertGreater(pieces, 10)
    def test_broken_takes(s):
        a, i = s.e.say("Hello there, how are you?", seed=1, too_short=50); s.assertEqual(i["takes"], 3); s.assertIn("too short", i["warnings"][0]); s.assertGreater(len(a), 0)
        a, i = s.e.say("Hello there, how are you?", seed=1, too_short=0, too_long=0, too_long_extra=.5, retries=1); s.assertEqual(i["takes"], 2); s.assertIn("running on", i["warnings"][0]); s.assertLess(len(a) / E.RATE, .7)
        k = [k for k, _ in s.e.stream("Hello there, how are you?", seed=1, too_short=50) if k != "audio"]; s.assertEqual(k, ["start", "chunk", "drop", "chunk", "drop", "chunk", "end"])
    def test_stop_half_way(s):
        g = s.e.stream(s.T, seed=3); [next(g) for _ in range(6)]; g.close(); a, _ = s.e.say("Hi there.", seed=2); b, _ = s.e.say("Hi there.", seed=2); s.assertTrue(np.array_equal(a, b))
    def test_longest_text_fits(s):
        for t in ("When the rain finally stopped, " * 40, "鬱" * 400, "a1!" * 300):
            for c in s.e.plan(t): rows, _ = s.e.prompt(c["text"], c["lang"], "serious"); s.assertLess(len(rows) + 250, s.e.voice.rows, c["text"][:30])
    def test_reference_file(s):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "ref.npy"); np.save(p, np.random.default_rng(0).integers(0, 1024, (30, 16)).astype(np.int16)); base, _ = s.e.prompt("Hi.", "en", "neutral")
            s.assertIsNone(s.e.reference); e = E.Engine(**FILES, threads=1, settings=dict(reference=p)); rows, _ = e.prompt("Hi.", "en", "neutral"); s.assertEqual(len(rows), len(base) - len(e._ids("None")) + 32); x, i = e.say("Hello there.", seed=1); s.assertGreater(len(x), 0)
            np.save(p, np.full((30, 16), 1024)); s.assertRaises(ValueError, E.Engine, **FILES, threads=1, settings=dict(reference=p)); s.assertRaises(FileNotFoundError, E.Engine, **FILES, threads=1, settings=dict(reference="not there.npy"))
    def test_wrong_input(s):
        for a in (dict(text=""), dict(text="Hi", lang="fr"), dict(text="Hi", mood="grumpy"), dict(text="Hi", seed=-1), dict(text="Hi", loudnes=1)):
            with s.assertRaises(ValueError): s.e.stream(**a)

if __name__ == "__main__": unittest.main()
