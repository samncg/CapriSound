"""Starts the real server on a free port and talks to it like the page does."""
import http.client, json, os, re, struct, subprocess, sys, time, unittest, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from standin import APP, FILES, THREADS, options
import engine as E
SYS32 = os.path.join(os.environ.get("SystemRoot", ""), "System32", "")

class Names(unittest.TestCase):
    """Which host names are answered, without opening anything to the network."""
    def test_names(s):
        import server
        x = server.Server.__new__(server.Server); ok = lambda *h: [x.known_name(n) for n in h]
        x.lan = False; s.assertEqual(ok("127.0.0.1:8765", "localhost", "[::1]:8765", "192.168.1.20:8765", "evil.example:8765", None), [True, True, True, False, False, False])
        x.lan = True; s.assertEqual(ok("127.0.0.1:8765", "192.168.1.20:8765", server.socket.gethostname() + ":8765", "evil.example:8765"), [True, True, True, False])

@unittest.skipUnless(FILES, "no model files")
class Page(unittest.TestCase):
    @classmethod
    def setUpClass(c):
        c.p = subprocess.Popen([sys.executable, "-u", os.path.join(APP, "server.py"), "--port", "0", *options()], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
        for line in c.p.stdout:
            if line.startswith("Ready"): c.port = int(re.search(r":(\d+)/", line).group(1)); return
        raise RuntimeError("server did not start")
    @classmethod
    def tearDownClass(c):
        subprocess.run([SYS32 + "taskkill.exe", "/F", "/T", "/PID", str(c.p.pid)], capture_output=True) if os.name == "nt" else c.p.terminate()      # only the server started above
        c.p.wait(10); c.p.stdout.close()
    def ask(s, body, **h):
        c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=30); c.request("POST", "/speak", json.dumps(body) if isinstance(body, dict) else body, {"Content-Type": "application/json", **h}); return c, c.getresponse()
    def messages(s, r):
        while (h := r.read(5)): n = struct.unpack("<I", h[1:])[0]; d = r.read(n); yield h[:1], d if h[:1] == b"a" else json.loads(d), time.perf_counter()
    T = "I left the charger in the living room, right next to the blue lamp. 今日は駅前で待ってるね!"
    def test_streams_the_same_sound_in_pieces(s):
        t0 = time.perf_counter(); c, r = s.ask(dict(text=s.T, mood="happy", seed=11)); s.assertEqual(r.status, 200); parts, times, kinds = [], [], []
        for k, d, t in s.messages(r):
            if k == b"a": parts.append(np.frombuffer(d, "<i2")); times.append(t - t0)
            else:
                kinds.append(d["event"])
                if d["event"] == "chunk": at = len(parts)
                if d["event"] == "drop": del parts[at:]
        c.close(); s.assertEqual((kinds[0], kinds[-1]), ("start", "end")); s.assertGreater(len(times), 10); s.assertLess(times[0], times[-1] / 3)
        x, _ = E.Engine(**FILES, threads=THREADS).say(s.T, mood="happy", seed=11); s.assertTrue(np.array_equal(np.concatenate(parts), np.frombuffer(E.pcm16(x), "<i2")))
        print(f"\n  streamed: {len(times)} pieces, first after {times[0] * 1000:.0f} ms, last after {times[-1] * 1000:.0f} ms, {sum(map(len, parts)) / 48000:.1f} s of sound")
    def test_newest_request_wins(s):
        c, r = s.ask(dict(text=s.T * 6, seed=1)); m = s.messages(r); [next(m) for _ in range(4)]; c2, r2 = s.ask(dict(text="Hello there.", seed=2)); s.assertEqual(list(s.messages(r2))[-1][1]["event"], "end"); s.assertEqual(list(m)[-1][1], dict(event="replaced")); c.close(); c2.close()
    def test_closing_frees_the_voice(s):
        c, r = s.ask(dict(text=s.T * 6, seed=1)); r.read(2000); r.close(); c.close(); t = time.perf_counter(); c, r = s.ask(dict(text="Hello there.", seed=2)); s.assertEqual(list(s.messages(r))[-1][1]["event"], "end"); s.assertLess(time.perf_counter() - t, 8); c.close()
    def test_wrong_requests(s):
        for body, code, h in ((dict(text=" "), 400, {}), (dict(text="Hi", mood="grumpy"), 400, {}), (dict(text="Hi", seed="x"), 400, {}), (dict(text="Hi", retries=9), 400, {}), ("{", 400, {}), ("[]", 400, {}), (dict(text="Hi"), 403, dict(Host="evil.example")), (dict(text="Hi"), 403, dict(Origin="http://evil.example")), (dict(text="Hi"), 403, {"Sec-Fetch-Site": "cross-site"}), (dict(text="Hi"), 415, {"Content-Type": "text/plain"}), (dict(text="a" * 300000), 413, {})):
            c, r = s.ask(body, **h); s.assertEqual(r.status, code, (str(body)[:40], h)); s.assertIn("error", json.loads(r.read())); c.close()
    def test_page(s):
        c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=9); c.request("GET", "/"); r = c.getresponse(); t = r.read().decode(); s.assertEqual(r.status, 200); s.assertIn("default-src 'none'", r.headers["Content-Security-Policy"])
        s.assertEqual(set(re.findall(r'name="mood" value="(\w+)"', t)), set(E.MOODS)); s.assertEqual(re.findall(r"https?://[^'\" ]+", t), ["http://www.w3.org/2000/svg"]); c.close()
        c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=9); c.request("GET", "/../engine.py"); s.assertEqual(c.getresponse().status, 404); c.close()
    def test_only_this_computer(s):
        n = subprocess.run([SYS32 + "netstat.exe", "-ano", "-p", "TCP"], capture_output=True, text=True).stdout; mine = [l.split()[1] for l in n.splitlines() if "LISTENING" in l and l.split()[1].endswith(f":{s.port}")]; s.assertEqual(mine, [f"127.0.0.1:{s.port}"])

if __name__ == "__main__": unittest.main()
