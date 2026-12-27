"""Stream 48 kHz audio from a running CapriSound server (python app/server.py)."""
import json
import struct
import urllib.request
import wave


def speak_to_wav(text, out_wav="streamed.wav", mood="happy", lang="auto", seed=7, port=8765):
    payload = json.dumps(
        {"text": text, "lang": lang, "mood": mood, "seed": seed}
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/speak",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Origin": f"http://127.0.0.1:{port}",
        },
    )

    pcm_chunks = []
    with urllib.request.urlopen(req) as resp:
        while True:
            header = resp.read(5)
            if not header:
                break
            kind = chr(header[0])
            length = struct.unpack("<I", header[1:5])[0]
            data = resp.read(length)
            if kind == "j":
                evt = json.loads(data.decode("utf-8"))
                print("event:", evt)
                if evt.get("event") == "drop":
                    pcm_chunks.clear()
            elif kind == "a":
                pcm_chunks.append(data)

    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(b"".join(pcm_chunks))
    print(f"Saved 48 kHz WAV -> {out_wav}")


if __name__ == "__main__":
    speak_to_wav("Good morning! CapriSound is streaming live at 48 kilohertz.", mood="happy")
