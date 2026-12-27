"""Download the public models the training needs, at the versions it was built with, into work/models."""
import os
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import snapshot_download
M = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "work", "models")
J = [("OpenMOSS-Team/MOSS-TTS-Nano", "moss-tts-nano", "06763950eac213fec40672af7aed85b025716a59", None), ("OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano", "moss-codec-nano", "6aa02b01e445cc585582cf0ba480bc3ea6c8dd68", None),
     ("speechbrain/spkrec-ecapa-voxceleb", "ecapa", "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286", ["embedding_model.ckpt"]), ("openai/whisper-large-v3-turbo", "whisper-turbo", "41f01f3fe87f28c78e2fbf8b568835947dd65ed9", ["*.json", "*.txt", "model.safetensors"]),
     ("sarulab-speech/UTMOSv2", "utmosv2", None, ["fold0*"]), ("openbmb/VoxCPM2", "voxcpm2", "7936080b41163874f38610f46f438e2c0757f9fd", None)]
def get(j): snapshot_download(j[0], local_dir=os.path.join(M, j[1]), revision=j[2], allow_patterns=j[3], ignore_patterns=["*.png", "*.jpg", "*.mp4", "*.gif"]); print("ready:", j[1], flush=True)
with ThreadPoolExecutor(3) as e: list(e.map(get, J))
