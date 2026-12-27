"""Language detection, cleaning and cutting. No model files needed.  Run: python -m unittest discover -s tests   (from the app folder)"""
import importlib.util, os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import engine as E

def langs(t, **k): return [(c["lang"], c["text"]) for c in E.plan(t, **k)]

def setUpModule(): global kept; kept, E.normalize = E.normalize, None           # these tests are about the engine's own rules
def tearDownModule(): E.normalize = kept

class WithCleanUp(unittest.TestCase):
    """The same with normalize.py: the copy next to engine.py, else the one in textnorm."""
    @classmethod
    def setUpClass(c):
        p = next((p for p in (os.path.join(E.HERE, "normalize.py"), os.path.join(E.HERE, "..", "textnorm", "normalize.py")) if os.path.isfile(p)), None)
        if not p: raise unittest.SkipTest("no normalize.py")
        spec = importlib.util.spec_from_file_location("n", p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); c.n = staticmethod(m.normalize); E.normalize = m.normalize
    @classmethod
    def tearDownClass(c): E.normalize = None
    def test_called_with_the_language_of_each_sentence(s):
        got = []; E.normalize = lambda t, g: (got.append((t.strip(), g)), t)[1]
        try: E.plan("It is 7:45. 了解。7時45分だよ。我们8点走吧。")
        finally: E.normalize = s.n
        s.assertEqual(got, [("It is 7:45.", "en"), ("了解。", "ja"), ("7時45分だよ。", "ja"), ("我们8点走吧。", "zh")])
    def test_no_digits_are_left(s):
        for t in ("The bus leaves at 7:45 and costs $12.50, it is 25°C.", "次の電車は7時45分発、1,200円だよ。", "明天早上8点20分,一共36.5元,气温25℃。"): out = "".join(c["text"] for c in E.plan(t)); s.assertFalse(any(c.isdigit() for c in out), out)
    def test_a_failure_is_not_the_end(s):
        def bad(t, g): raise RuntimeError("test")
        E.normalize = bad; err, sys.stderr = sys.stderr, open(os.devnull, "w")
        try: s.assertEqual(langs("Hello there.")[0][1], "Hello there.")
        finally: sys.stderr.close(); sys.stderr = err; E.normalize = s.n
    def test_nothing_changes_after_the_clean_up(s):
        """Every practice line reaches the model exactly as normalize() leaves it, so app and training agree."""
        d = os.path.join(E.HERE, "..", "scripts", "text"); n = 0; odd = []
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            g = "en" if "_en" in f else "ja" if "_ja" in f else "zh" if "_zh" in f else None
            for l in open(os.path.join(d, f), encoding="utf-8").read().splitlines():
                p = l.strip().split("|")
                if len(p) < 2: continue
                lang = g or p[0]; want = s.n(p[-1], lang); have = (" " if lang == "en" else "").join(c["text"] for c in E.plan(p[-1], lang, first=99, usual=99, longest=99)); n += 1
                if want != have: odd.append((want, have))
        if not n: s.skipTest("no practice lines here")
        s.assertEqual(len(odd), 0, f"{len(odd)} of {n}: {odd[:5]}")

class Language(unittest.TestCase):
    def one(s, text, want): s.assertEqual([c["lang"] for c in E.plan(text)], [want] if isinstance(want, str) else want, text)
    def test_plain(s): s.one("How are you?", "en"); s.one("今日は元気?", "ja"); s.one("你今天怎么样?", "zh"); s.one("カラオケ!", "ja")
    def test_kanji_follow_neighbours(s):
        s.one("了解。今日は行くね。", "ja"); s.one("今日は行くね。了解。", "ja"); s.one("了解。我们走吧。", "zh"); s.one("我们走吧。了解。", "zh")
        s.one("Sure thing, see you at the station then.\n了解。\n明日ね。", ["en", "ja", "ja"]); s.one("了解。\nSure thing.\n明日ね。", ["ja", "en", "ja"])
    def test_kanji_alone(s): s.one("東京駅", "ja"); s.one("気分最高", "ja"); s.one("电话", "zh"); s.one("你好", "zh"); s.one("今天天气很好", "zh"); s.one("電話中", "ja"); s.one("這個很好", "zh")
    def test_sure_chinese_does_not_follow(s): s.one("你好!こんにちは!", ["zh", "ja"])
    def test_words_from_another_language(s):
        s.one("新しいiPhoneを買った。", "ja"); s.one("我的iPhone坏了。", "zh"); s.one("The word こんにちは means hello in Japanese.", "en"); s.one("The New York Timesの記事を読んだよ。", "ja"); s.one("私は「你好」と言った。", "ja")
    def test_two_languages_in_one_sentence(s): s.one("今日は楽しかった, see you tomorrow!", ["ja", "en"]); s.one("See you tomorrow, 明天见我们一起去!", ["en", "zh"])
    def test_three_sentences(s): s.one("Good morning. おはよう! 早上好,你睡得好吗?", ["en", "ja", "zh"])
    def test_numbers_follow(s): s.one("7:45. 半には出るよ。", "ja"); s.one("42", "en")
    def test_override(s): s.assertEqual(langs("東京駅。今日は行く。", lang="zh")[0][0], "zh"); s.assertEqual({c["lang"] for c in E.plan("Hello. 你好。", "ja")}, {"ja"})

class Cleaning(unittest.TestCase):
    def test_nothing_to_say(s):
        for t in ("", "   \n ", "...!?", "🙂🙂", "——", "\u200b"): s.assertEqual(E.plan(t), [], repr(t))
    def test_signs(s):
        s.assertEqual(E.tidy(E.tidy_all("“Hi” — it’s me… 🙂"), "en"), "Hi - it's me...")
        s.assertEqual(E.tidy(E.tidy_all("「見て見て！」扉が　開いた？"), "ja"), "見て見て!扉が開いた?")
        s.assertEqual(E.tidy(E.tidy_all("米饭好了，等下（马上）来！"), "zh"), "米饭好了,等下,马上,来!"); s.assertEqual(E.tidy(E.tidy_all("１２：３０ＡＭ"), "en"), "12:30AM")
        s.assertEqual(E.tidy("一共1,200円。", "ja"), "一共1200円。"); s.assertEqual(E.tidy(E.tidy_all("It's 25°C, café (nice)."), "en"), "It's 25 degrees, café, nice.")
    def test_end_mark_is_added(s): s.assertEqual(langs("see you")[0][1], "see you."); s.assertEqual(langs("またね")[0][1], "またね。"); s.assertEqual(langs("Well,")[0][1], "Well.")
    def test_same_as_test_lines(s):
        p = os.path.join(E.HERE, "..", "scripts", "text", "test.txt")
        if not os.path.exists(p): s.skipTest("test.txt not here")
        n = 0
        for l in open(p, encoding="utf-8").read().splitlines():
            if l.count("|") == 2: g, _, t = l.strip().split("|"); out = E.plan(t); s.assertEqual("".join(c["text"] for c in out).replace(" ", ""), t.replace(" ", "")); s.assertEqual({c["lang"] for c in out}, {g}, t); n += 1
        s.assertGreater(n, 50)

class Cutting(unittest.TestCase):
    def check(s, text, **k):
        out = E.plan(text, **k); keep = lambda t: "".join(c for c in t if c.isalnum()); s.assertEqual(keep("".join(c["text"] for c in out)), keep(text)); s.assertLessEqual(max(c["seconds"] for c in out), 18.5); s.assertEqual(out[-1]["gap"], ""); return out
    def test_abbreviations(s): s.assertEqual(len(E.sentences("Dr. Smith met J. R. Jones at 3.30 p.m. today, e.g. here. Then he left.")), 2)
    def test_link_is_not_cut(s): s.assertEqual(len(E.sentences("Look at https://example.com/a?x=1&y=2 now. Nice!")), 2); s.assertEqual(len(E.sentences("え!?本当?…うん。")), 3)
    def test_quote_then_particle(s): s.assertEqual(len(E.sentences("「行こう!」と言った。それから帰った。")), 2)
    def test_long_with_commas(s):
        for t in ("When the rain finally stopped, " * 14 + "we went home.", "雨がやっと止んで、" * 22 + "家に帰った。", "雨终于停了以后," * 25 + "我们回家了。"):
            out = s.check(t); s.assertGreater(len(out), 1); s.assertTrue(all(c["gap"] == "comma" for c in out[:-1])); s.assertGreater(min(c["seconds"] for c in out), 4)
    def test_long_without_commas(s):
        s.assertTrue(all(" " not in c["text"][-1:] for c in s.check("we walked along the river and talked about nothing " * 12))); s.check("雨がやっと止んで家に帰った" * 15); s.check("我们走在河边聊天" * 30); s.check("a" * 3000)
    def test_paragraphs(s): out = s.check("One line here.\n\nAnother line here.\nLast."); s.assertEqual([c["gap"] for c in out], ["paragraph", "paragraph", ""])
    def test_first_chunk_is_short(s): out = s.check("I left the charger in the living room, right next to the lamp. " * 8); s.assertLess(out[0]["seconds"], 7.6); s.assertGreater(out[1]["seconds"], 7)
    def test_number_with_comma_is_not_cut(s): s.assertEqual(len(E._pieces("It cost 1,200 dollars", E.COMMAS)), 1)

if __name__ == "__main__": unittest.main()
