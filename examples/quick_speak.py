"""Minimal CapriSound Python example: one-shot WAV generation & real-time streaming."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))

from engine import Engine, save_wav  # noqa: E402


def main():
    tts = Engine(os.path.join(ROOT, "app", "model"), threads=4)
    os.makedirs("outputs", exist_ok=True)

    demos = [
        ("en", "teasing", "Hey, sleeping beauty, the movie ended an hour ago. You missed the best part!"),
        ("en", "tender",  "But don't worry. The pain will go away. I'll take good care of you."),
        ("ja", "teasing", "あらら、また傘忘れたの？私がいないとダメなんだから。"),
        ("zh", "excited", "快看，旭日从海面上跳出来了！整片云都变成了橘红色，太绚丽了！"),
    ]

    for idx, (lang, mood, text) in enumerate(demos, 1):
        audio, info = tts.say(text, lang=lang, mood=mood, seed=7)
        out_path = os.path.join("outputs", f"demo_{idx}_{lang}_{mood}.wav")
        save_wav(out_path, audio)
        print(f"[{lang}/{mood}] {info['seconds']:.1f}s audio in {info['work']:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
