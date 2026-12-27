"""How fast is it here?   bench.py [--runs 5] [--threads-list 1,2,4] [--voice PATH ...]
Best of several runs, because other programs on the computer disturb the timing. Silence is not trimmed and nothing is retried
here, so every 80 ms frame counts and all thread counts make exactly the same sound."""
import argparse, ctypes, os, sys, time
import engine

SHORT = "Hello there, how are you today?"
LONG = "I left the charger in the living room, right next to the blue lamp. If it's too spicy, just stir in a little yogurt and it'll calm right down. The bus leaves at seven forty-five, so we should be out the door by half past. There's no shame in starting over. What matters is that you don't give up on yourself. Come here, you don't have to say anything, just breathe with me for a minute."
PLAIN = dict(silence_level=0, retries=0, give_up_silence=999, longest_silence=999, even_loudness=False)

def peak_mb():
    if os.name != "nt": return 0
    class M(ctypes.Structure): _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [(f"s{i}", ctypes.c_size_t) for i in range(8)]
    m = M(); m.cb = ctypes.sizeof(M); k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = ctypes.c_void_p; k.K32GetProcessMemoryInfo(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.byref(m), m.cb); return m.s0 / 1e6

def once(e, text, mood, new_mood):
    if new_mood: e.voice.held = e.voice.held[:0]; e.voice.saved.clear()     # as if this mood and language had not been used yet
    t = time.perf_counter(); first = None; n = 0
    for kind, x in e.stream(text, "en", mood, 1, **PLAIN):
        if kind == "audio": first = first or time.perf_counter() - t; n += len(x)
    return first * 1000, (time.perf_counter() - t) / (n / engine.RATE), n / engine.RATE

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("--runs", type=int, default=5); p.add_argument("--threads-list", default="1,2,4"); engine.add_options(p); a = p.parse_args()
    print("first = milliseconds from the request to the first sound; new mood = the same when this mood and language were not used before\nshare = time needed per second of sound (below 1 is faster than real time)\n\nthreads  text   sound   first  new mood   share  = times real time")
    for n in [int(x) for x in a.threads_list.split(",")]:
        a.threads = n; e = engine.from_options(a)
        for name, text, runs in (("short", SHORT, a.runs), ("long", LONG, max(2, a.runs // 2))):
            R = [once(e, text, "neutral", False) for _ in range(runs)]; C = [once(e, text, "neutral", True) for _ in range(runs)] if name == "short" else []
            s = min(r[1] for r in R + C); print(f"{n:7}  {name:5} {R[0][2]:5.1f} s {min(r[0] for r in R):5.0f}  {'%8.0f' % min(r[0] for r in C) if C else ' ' * 8} {s:7.2f}  = {1 / s:.1f}", flush=True)
        del e
    print(f"\nmost memory used: {peak_mb():.0f} MB")

if __name__ == "__main__":
    try: main()
    except (ValueError, OSError) as x: sys.exit(str(x))
