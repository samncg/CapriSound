"""Bring the zip files from colab/results into work/takeC, one at a time. Safe to run again. usage: colab_in.py [--name takeC] [--rm]   (--rm: delete each zip once its files are safely in place)"""
import argparse, glob, json, os, re, shutil, sys, zipfile
H = os.path.dirname(os.path.abspath(__file__)); a = argparse.ArgumentParser(); a.add_argument("--name", default="takeC"); a.add_argument("--src", default=os.path.join(H, "..", "colab", "results")); a.add_argument("--out"); a.add_argument("--rm", action="store_true"); a = a.parse_args()
D = a.out or os.path.join(H, "..", "work", a.name); os.makedirs(D, exist_ok=True); mf = os.path.join(D, "made.jsonl"); have = {json.loads(l)["id"] for l in open(mf, encoding="utf-8")} if os.path.exists(mf) else set(); bad = 0
for z in sorted(glob.glob(os.path.join(a.src, a.name + "_*.zip"))):
    try:
        with zipfile.ZipFile(z) as f:
            if f.testzip(): raise zipfile.BadZipFile("damaged file inside")
            rows = [json.loads(l) for l in f.read("made.jsonl").decode("utf-8").splitlines()]; new = [r for r in rows if r["id"] not in have]
            assert all(re.fullmatch(r"b\d+_(en|ja|zh)_[0-9a-f]{10}\.flac", r["file"]) for r in rows), "unexpected file name"
            if shutil.disk_usage(D).free < 8e9 + sum(f.getinfo(r["file"]).file_size for r in new): print("Stopping: less than 8 GB would stay free on the disk"); bad = 1; break
            for r in new: f.extract(r["file"], D)
        with open(mf, "a", encoding="utf-8") as g: g.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in new)
        have |= {r["id"] for r in new}; print(os.path.basename(z), len(new), "new of", len(rows))
        if a.rm: os.remove(z)
    except (zipfile.BadZipFile, KeyError, AssertionError) as e: print(os.path.basename(z), "skipped:", e); bad = 1
print("IN DONE" if not bad else "IN PARTLY DONE", len(have), "readings in", os.path.abspath(D))
