"""Finds model files for the tests: the real ones in app/model if they are there, else the untrained stand-ins in work/."""
import os, sys
sys.dont_write_bytecode = True                                              # leave no cache files behind in scripts or textnorm
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, APP); WORK = os.path.join(APP, "..", "work")
real = {k: os.path.join(APP, "model", f) for k, f in dict(voice="voice.onnx", sound="sound.onnx", tokenizer="tokenizer.model").items()}
stand = dict(voice=os.path.join(WORK, "onnx", "base_88.onnx"), sound=os.path.join(WORK, "onnx", "codec_8.onnx"), tokenizer=os.path.join(WORK, "models", "moss-tts-nano", "tokenizer.model"))
FILES = next((d for d in (real, stand) if all(map(os.path.isfile, d.values()))), None)
THREADS = 2                                                                 # keep the tests light; the sound is the same with any number
def options(): return ["--threads", str(THREADS)] + [x for k, v in FILES.items() for x in ("--" + k, v)]
