"""Speak a line, or save it.
    say.py "Good morning!" --mood happy
    say.py "おはよう。今日は早いね。" -o morning.wav
    say.py --file story.txt -o story.wav --seed 7"""
import argparse, io, queue, sys, threading
import engine

def wav(x): b = io.BytesIO(); engine.save_wav(b, x); return b.getvalue()

class Player(threading.Thread):
    """Plays finished chunks one after the other through winsound, while later ones are still being made."""
    def __init__(s): super().__init__(daemon=True); s.q = queue.Queue(); s.error = None
    def run(s):
        import winsound
        while (x := s.q.get()) is not None:
            try: winsound.PlaySound(wav(x), winsound.SND_MEMORY)
            except RuntimeError as e: s.error = e; return

def main():
    for f in (sys.stdout, sys.stderr): f.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text", nargs="?", help="what to say"); p.add_argument("--file", metavar="PATH", help="read the text from a UTF-8 file instead"); p.add_argument("-o", "--out", metavar="WAV", help="save here instead of playing"); p.add_argument("--play", action="store_true", help="with -o: play it as well")
    p.add_argument("--lang", default="auto", choices=["auto", *engine.LANGS]); p.add_argument("--mood", choices=engine.MOODS, help="default: the one in settings.json"); p.add_argument("--seed", type=int, help="same text, settings and seed = same sound"); p.add_argument("--temperature", type=float); p.add_argument("--top-p", type=float); p.add_argument("--top-k", type=int); p.add_argument("--quiet", action="store_true", help="print only problems")
    engine.add_options(p); a = p.parse_args(); text = open(a.file, encoding="utf-8-sig").read() if a.file else a.text
    if text is None: p.error("give some text, or --file")
    play = a.play or not a.out
    if play and sys.platform != "win32": p.error("playing works on Windows only; use -o to save a WAV")
    note = (lambda *x: None) if a.quiet else (lambda *x: print(*x, file=sys.stderr, flush=True))
    e = engine.from_options(a); events = e.stream(text, a.lang, a.mood, a.seed, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k)
    done, now = [], []; player = Player() if play else None
    if player: player.start()
    def finish():                                                          # a chunk is final once the next one begins
        if now: x = engine.np.concatenate(now); done.append(x); now.clear(); player and player.q.put(x)
    for kind, x in events:
        if kind == "start": note(f"seed {x['seed']}, mood {x['mood']}")
        elif kind == "chunk": finish(); note(f"{x['lang']}: {x['text']}" if not x["take"] else f"  again (take {x['take'] + 1})")
        elif kind == "audio": now.append(x)
        elif kind == "drop": now.clear(); note(f"  {x['reason']}")
        else: finish(); end = x
    if a.out: engine.save_wav(a.out, engine.np.concatenate(done)); note(f"saved {a.out}")
    note(f"{end['seconds']:.1f} s of sound made in {end['work']:.1f} s"); [print("Warning:", w, file=sys.stderr) for w in end["warnings"]]
    if player:
        player.q.put(None)
        while player.is_alive(): player.join(.2)                           # short waits, so Ctrl+C works
        if player.error: sys.exit(f"Could not play the sound ({player.error}). Is a speaker connected? Use -o name.wav to save it instead.")

if __name__ == "__main__":
    try: main()
    except KeyboardInterrupt: sys.exit(130)
    except (ValueError, OSError) as e: sys.exit(str(e))
