"""Generate speech for a job list with the big model. Resumable: finished ids are skipped.
usage: gen.py jobs.jsonl outdir [--lora file] [--scale 1.0] [--bs 32]"""
import argparse, json, math, os, sys, time, random, numpy as np, torch, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from teacher import *; import refs as RF; from normalize import normalize
STYLE={"neutral":"","happy":"cheerful, bright, smiling","excited":"excited, energetic, lively","sad":"sad, soft and slow, close to tears","angry":"angry, sharp, raised voice","surprised":"surprised, astonished",
 "scared":"scared, trembling voice","tender":"tender, gentle, warm","teasing":"playful, teasing, mischievous","whisper":"whispering very softly","sleepy":"sleepy, slow, drowsy","serious":"serious, calm, firm"}

class Refs:
    def __init__(s,T): s.T=T; s.c={}
    def __call__(s,n):
        if n not in s.c: w,t=RF.ref(n); s.c[n]=(s.T.feat(w),s.T.feat(w,left=True),t)
        return s.c[n]

def item(j,F):
    r,rl,rt=F(j["ref"]); st=STYLE.get(j.get("style","neutral"),j.get("style","")) if j["mode"]=="ref" and not j.get("nostyle") else ""; sp=j.get("say") or (j["text"] if j["lang"]=="ja" else normalize(j["text"],j["lang"])); st=", ".join(x for x in (j.get("tag",""),st) if x); tx=(f"({st})" if st else "")+sp      # numbers as words; Japanese keeps its kanji, which carry the word accents
    return dict(text=tx,ref=None if j["mode"]=="none" else r,prompt=(rt+" ",rl) if j["mode"]=="cont" else None)

def plan(J,T,F,bs,pad=6):
    """Batches of lines that take about equally long to speak and whose prompts differ by at most `pad` steps (160 ms each); references may differ."""
    X=[]
    for j in J:
        i=item(j,F); n=len(T.toks(j["text"])); p=len(T.toks((i["prompt"][0] if i["prompt"] else "")+i["text"]))+(len(i["ref"]) if i["ref"] is not None else 0)+(len(i["prompt"][1]) if i["prompt"] else 0); X.append(((j["mode"],j.get("cfg",2.0)),int(math.log(max(n,3))/math.log(1.35)),p,j,i))
    X.sort(key=lambda x:x[:3]); B=[]
    for x in X:
        if B and B[-1][0][:2]==x[:2] and len(B[-1])<bs and x[2]-B[-1][0][2]<=(pad if x[4]["ref"] is not None else 0): B[-1].append(x)
        else: B.append([x])
    return B

def speak(T,B,steps=10):
    """Generate batch by batch: yields [(job, 48 kHz array or None), ...]"""
    for bi,b in enumerate(B):
        it=[x[4] for x in b]; sd=b[0][3].get("seed",0)*1000003+bi*17+len(b)
        try: W=T.batch(it,cfg=b[0][0][1],steps=steps,seed=sd)
        except torch.cuda.OutOfMemoryError:
            T.m.base_lm.kv_cache=T.m.residual_lm.kv_cache=None; torch.cuda.empty_cache(); W=[]; h=max(1,len(it)//2)
            for c in range(0,len(it),h): W+=T.batch(it[c:c+h],cfg=b[0][0][1],steps=steps,seed=sd+c)
        yield [(dict(x[3]),None if w is None or len(w)<4800 else trim(w)) for x,w in zip(b,W)]

def save(out,j,w):
    """Writes the sound file, completes the job entry; returns seconds of speech"""
    if w is None: j["file"]=None; return 0
    j["file"]=j["id"]+".flac"; j["dur"]=round(len(w)/48000,2); sf.write(os.path.join(out,j["file"]),w*min(1,0.97/max(np.abs(w).max(),1e-6)),48000,subtype="PCM_16"); return len(w)/48000

def run(T,J,out,bs=32,steps=10,maxmin=1e9,quiet=False):
    os.makedirs(out,exist_ok=True); mf=os.path.join(out,"made.jsonl"); done={json.loads(l)["id"] for l in open(mf,encoding="utf-8")} if os.path.exists(mf) else set(); J=[j for j in J if j["id"] not in done]; B=plan(J,T,Refs(T),bs); random.Random(len(J)).shuffle(B); t0=time.time(); au=n=fail=0
    if not quiet: print(f"{len(J)} lines in {len(B)} batches",flush=True)
    with open(mf,"a",encoding="utf-8") as f:
        for bi,o in enumerate(speak(T,B,steps)):
            for j,w in o: au+=save(out,j,w); fail+=w is None; f.write(json.dumps(j,ensure_ascii=False)+"\n"); n+=1
            f.flush(); el=time.time()-t0
            if not quiet and (bi%10==0 or bi==len(B)-1): print(f"{bi+1}/{len(B)} batches {n}/{len(J)} lines {au/60:.1f} min audio {au/el:.1f}x fail {fail} vram {torch.cuda.max_memory_allocated()/1e9:.1f} eta {el/n*(len(J)-n)/60:.0f}min",flush=True)
            if au/60>maxmin: break
    if not quiet: print("GEN DONE" if n==len(J) else "GEN PAUSED",flush=True)
    return au,time.time()-t0,fail

if __name__=="__main__":
    a=argparse.ArgumentParser(); a.add_argument("jobs"); a.add_argument("out"); a.add_argument("--lora"); a.add_argument("--scale",type=float,default=1.0); a.add_argument("--bs",type=int,default=32); a.add_argument("--steps",type=int,default=10); a.add_argument("--maxmin",type=float,default=1e9); a=a.parse_args()
    J=[json.loads(l) for l in open(a.jobs,encoding="utf-8")]; T=Teacher()
    if a.lora: import lora; lora.load(T.m,a.lora,a.scale)
    run(T,J,a.out,a.bs,a.steps,a.maxmin)
