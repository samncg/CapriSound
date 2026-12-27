"""A small page on this computer for typing text and hearing it.   server.py [--open] [--port 8765] [--lan]
It answers only this computer unless --lan is given. Nothing is stored and nothing is fetched from anywhere.

POST /speak {text, lang, mood, seed, temperature, top_p, top_k} answers with a stream of messages, sent as they are made:
one letter, the length as 4 bytes (little endian), then the content. 'j' = JSON with the events of engine.py, 'a' = raw 16-bit 48 kHz mono sound."""
import argparse, base64, hashlib, http.client, ipaddress, json, os, re, socket, struct, sys, threading, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import engine

PAGE = open(os.path.join(engine.HERE, "page.html"), encoding="utf-8").read()
def _hashes(tag): return " ".join("'sha256-" + base64.b64encode(hashlib.sha256(x.encode()).digest()).decode() + "'" for x in re.findall(rf"<{tag}>(.*?)</{tag}>", PAGE, re.S))
POLICY = f"default-src 'none'; script-src {_hashes('script')}; style-src {_hashes('style')}; connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"      # the page itself can load nothing from outside
FIELDS = dict(text=str, lang=str, mood=str, seed=int, temperature=(int, float), top_p=(int, float), top_k=int)

class Job:
    def __init__(s, connection): s.connection = connection; s.cancel = threading.Event(); s.done = threading.Event()

class Server(ThreadingHTTPServer):
    daemon_threads = True; allow_reuse_address = os.name != "nt"           # on Windows "reuse" would let two copies share one port
    voice = None; job = None; lan = False
    def __init__(s, *a): super().__init__(*a); s.turn = threading.Lock()
    def next_job(s, job):
        """The newest request wins: the one before it is told to stop."""
        with s.turn: old, s.job = s.job, job
        if old and not old.done.is_set():
            old.cancel.set()
            if not old.done.wait(1.5):
                try: old.connection.shutdown(socket.SHUT_RDWR)             # its listener has stopped reading
                except OSError: pass
    def known_name(s, host):
        """Only answer to this computer's own names, so a web page elsewhere cannot reach the voice through a borrowed name."""
        name = re.sub(r":\d+$", "", host or "").strip("[]").lower()
        if name in ("localhost", "127.0.0.1", "::1"): return True
        if not s.lan: return False
        try: ipaddress.ip_address(name); return True
        except ValueError: me = socket.gethostname().lower(); return name in (me, me + ".local")

class Handler(BaseHTTPRequestHandler):
    server_version, sys_version, disable_nagle_algorithm, timeout = "Capricorn", "", True, 30
    def log_message(s, *a): pass
    def reply(s, code, body=b"", kind="application/json", length=True):
        s.send_response(code)
        for k, v in {"Content-Type": kind, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Content-Security-Policy": POLICY, "Cross-Origin-Resource-Policy": "same-origin"}.items(): s.send_header(k, v)
        if length: s.send_header("Content-Length", str(len(body)))
        s.end_headers(); s.wfile.write(body)
    def refuse(s, code, why): s.close_connection = True; s.reply(code, json.dumps(dict(error=why)).encode())
    def do_GET(s):
        if not s.server.known_name(s.headers.get("Host")): return s.refuse(403, "Unknown host name")
        if s.path == "/": return s.reply(200, PAGE.encode(), "text/html; charset=utf-8")
        if s.path == "/info": return s.reply(200, json.dumps(dict(app="capricorn", moods=engine.MOODS, mood=s.server.voice.settings["mood"], temperature=s.server.voice.settings["temperature"], top_p=s.server.voice.settings["top_p"])).encode())
        s.refuse(404, "Not found")
    def do_POST(s):
        host, origin = s.headers.get("Host"), s.headers.get("Origin")
        if not s.server.known_name(host) or (origin and origin != "http://" + host) or s.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"): return s.refuse(403, "Only this program's own page may use the voice")
        if s.path != "/speak": return s.refuse(404, "Not found")
        if (s.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json": return s.refuse(415, "Send JSON")
        try: size = int(s.headers.get("Content-Length") or 0)
        except ValueError: size = -1
        if not 0 < size <= 200_000: return s.refuse(413, "The text is too long")
        try:
            q = json.loads(s.rfile.read(size))
            if not isinstance(q, dict): raise ValueError("Send a JSON object")
            q = {k: v for k, v in q.items() if v is not None}; odd = [k for k in q if k not in FIELDS or not isinstance(q[k], FIELDS[k]) or isinstance(q[k], bool)]
            if odd: raise ValueError("Cannot use this field: " + ", ".join(odd))
            events = s.server.voice.stream(**{"text": "", **q})
        except ValueError as e: return s.refuse(400, str(e))               # also covers broken JSON and broken UTF-8
        s.close_connection = True; job = Job(s.connection); s.server.next_job(job); send = lambda letter, data: s.wfile.write(letter + struct.pack("<I", len(data)) + data)
        try:
            s.reply(200, kind="application/octet-stream", length=False)
            for kind, x in events:
                if job.cancel.is_set(): send(b"j", b'{"event":"replaced"}'); break
                if kind == "audio": send(b"a", engine.pcm16(x))
                else: send(b"j", json.dumps(dict(event=kind, **x), ensure_ascii=False).encode())
        except OSError: pass                                               # the page was closed, or Stop was pressed
        except Exception as e:
            print("Problem while speaking:", repr(e), file=sys.stderr, flush=True)
            try: send(b"j", json.dumps(dict(event="error", error=str(e))).encode())
            except OSError: pass
        finally: events.close(); job.done.set()

def running(port):
    """Is this program already answering on that port?"""
    try: c = http.client.HTTPConnection("127.0.0.1", port, timeout=2); c.request("GET", "/info"); return json.loads(c.getresponse().read()).get("app") == "capricorn"
    except (OSError, ValueError, http.client.HTTPException, AttributeError): return False

def main():
    for f in (sys.stdout, sys.stderr): f.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("--port", type=int, default=8765); p.add_argument("--open", action="store_true", help="open the page in the browser"); p.add_argument("--lan", action="store_true", help="also answer other devices on this network (anyone on it can then use the voice)"); engine.add_options(p); a = p.parse_args()
    server = None
    for port in range(a.port, a.port + 10) if a.port else (0,):
        try: server = Server(("0.0.0.0" if a.lan else "127.0.0.1", port), Handler); break
        except OSError:
            if running(port):
                print(f"Already running: http://127.0.0.1:{port}/" + ("   Close that window first if you want to change its options." if a.lan else "")); a.open and webbrowser.open(f"http://127.0.0.1:{port}/"); return
    if not server: sys.exit(f"No free port between {a.port} and {a.port + 9}. Try --port with another number.")
    port = server.server_address[1]; url = f"http://127.0.0.1:{port}/"; server.lan = a.lan; print("Loading the voice ...", flush=True); server.voice = engine.from_options(a)
    if a.lan:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as u:
            try: u.connect(("10.255.255.255", 1)); mine = u.getsockname()[0]   # asks Windows for this computer's address; sends nothing
            except OSError: mine = "this computer's address"
        print(f"\n  WARNING: this private voice is now open to the whole network.\n  Anyone connected to it can open http://{mine}:{port}/ and make the voice say anything.\n  There is no password and the sound is not encrypted. Use it only at home, and close this window when done.\n")
    print(f"Ready: {url}\nKeep this window open while you use the page. Close it, or press Ctrl+C, to stop.", flush=True)
    if a.open: webbrowser.open(url)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()

if __name__ == "__main__":
    try: main()
    except (ValueError, OSError) as e: sys.exit(str(e))
