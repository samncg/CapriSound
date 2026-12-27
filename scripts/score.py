"""Score generated lines: likeness, pronunciation, pitch movement and pace; naturalness for the ones that pass. Resumable.
usage: score.py dir [--mos] [--maxerr .12]"""
import argparse, json, os, sys, time, numpy as np, torch, soundfile as sf
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit as K
from spk import resample
def load(p): x,sr=sf.read(p,dtype="float32"); x=x if x.ndim==1 else x.mean(1); return resample(x,sr,16000)
if __name__=="__main__":
    a=argparse.ArgumentParser(); a.add_argument("dir"); a.add_argument("--mos",action="store_true"); a.add_argument("--maxerr",type=float,default=.12); a.add_argument("--minsim",type=float,default=.4); a.add_argument("--follow",action="store_true"); a=a.parse_args()
    mf,sfn=os.path.join(a.dir,"made.jsonl"),os.path.join(a.dir,"scored.jsonl"); J=K.Judge(mos=a.mos); t0=time.time(); n=0; pool=ThreadPoolExecutor(3)
    while True:
        done={json.loads(l)["id"] for l in open(sfn,encoding="utf-8")} if os.path.exists(sfn) else set()
        made=[json.loads(l) for l in open(mf,encoding="utf-8") if l.endswith("\n")] if os.path.exists(mf) else []; todo=[r for r in made if r["id"] not in done and r.get("file")]
        todo.sort(key=lambda r:(r["lang"],r["dur"]))
        for i in range(0,len(todo),96):
            for L in ("en","ja","zh"):
                b=[r for r in todo[i:i+96] if r["lang"]==L]
                if not b: continue
                w=list(pool.map(lambda r:load(os.path.join(a.dir,r["file"])),b)); h=J.asr(w,L); s=J.sim(w)
                for r,x,hy,si in zip(b,w,h,s): r.update(hyp=hy,sim=round(float(si),3),err=round(K.err(r["text"],hy,L),3),**{k:(None if v!=v else round(v,3)) for k,v in K.prosody(x,r["text"],L).items()})
                if a.mos:
                    ix=[k for k,r in enumerate(b) if r["err"]<=a.maxerr and r["sim"]>=a.minsim]
                    if ix:
                        for k,m in zip(ix,J.mos([w[k] for k in ix],reps=2)): b[k]["mos"]=round(float(m),3)
                with open(sfn,"a",encoding="utf-8") as f:
                    for r in b: f.write(json.dumps(r,ensure_ascii=False)+"\n")
                n+=len(b)
            print(f"scored {n} ({n/(time.time()-t0):.1f}/s)",flush=True)
        if not a.follow or (os.path.exists(os.path.join(a.dir,"FINISHED")) and not todo): break
        if not todo: time.sleep(10)
    print("SCORE DONE",flush=True)
