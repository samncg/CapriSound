"""Pick the good generated lines and turn them into training codes. usage: prep.py out.pt dir... [--simq 25] [--mosq 15] [--err .05]"""
import argparse,json,os,sys,numpy as np,torch,soundfile as sf,collections
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
a=argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("dirs",nargs="+"); a.add_argument("--simq",type=float,default=25); a.add_argument("--mosq",type=float,default=15); a.add_argument("--err",type=float,default=.05); a.add_argument("--simmin",type=float,default=0); a.add_argument("--ids",help="list from pick.py: take exactly these"); a=a.parse_args(); os.makedirs(os.path.dirname(os.path.abspath(a.out)),exist_ok=True)
R=[]
for d in a.dirs:
    for l in open(os.path.join(d,"scored.jsonl"),encoding="utf-8"): r=json.loads(l); r["path"]=os.path.join(d,r["file"]); R.append(r)
T={(l.split("|")[0],l.strip().split("|")[2]) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"text","test.txt"),encoding="utf-8") if "|" in l}
from heldout import near; from evalkit import onset
R=[r for r in R if (r["lang"],r["text"]) not in T and not near(r["lang"],r["text"])]; keep=[]; n0=collections.Counter(r["lang"] for r in R)
if a.ids: ids=set(open(a.ids).read().split()); keep=[r for r in R if r["id"] in ids]; print("taken from the list:",{L:f"{sum(r['lang']==L for r in keep)} lines {sum(r['dur'] for r in keep if r['lang']==L)/3600:.2f} h" for L in ("en","ja","zh")},flush=True)
for L in () if a.ids else ("en","ja","zh"):
    S=[r for r in R if r["lang"]==L and r["err"]<={"en":a.err,"zh":a.err,"ja":a.err*1.7}[L] and r.get("mos") is not None and r.get("rate") and r["dur"]<=20]
    if not S: continue
    n1=len(S); S=[r for r in S if onset(r["text"],r["hyp"],L)==0]; print(f"{L}: {n1-len(S)} of {n1} dropped for a wrong first word",flush=True)      # a garbled opening hides in a long line; she would learn it
    qs=max(a.simmin,np.percentile([r["sim"] for r in S],a.simq)); qm=np.percentile([r["mos"] for r in S],a.mosq); lr=np.log([r["rate"] for r in S]); mu,sd=np.median(lr),lr.std()
    K=[r for r in S if r["sim"]>=qs and r["mos"]>=qm and abs(np.log(r["rate"])-mu)<2.6*sd]; keep+=K; print(f"{L}: {n0[L]} made, {len(S)} said correctly, {len(K)} kept ({sum(r['dur'] for r in K)/3600:.2f} h), likeness >= {qs:.2f}, naturalness >= {qm:.2f}",flush=True)
from net import Codec
from spk import resample
C=Codec(); pool=ThreadPoolExecutor(4); O=[]
def rd(r):
    x,s=sf.read(r["path"],dtype="float32"); x=resample(x,s,48000); e=np.sqrt(np.mean(x[np.abs(x)>.01]**2)) if (np.abs(x)>.01).any() else .05; g=min(.09/max(e,1e-4),.98/max(1e-4,np.abs(x).max()))      # even loudness, whisper kept a little softer
    return x*(g if r["style"]!="whisper" else min(g,.05/max(e,1e-4)))
keep.sort(key=lambda r:r["dur"])
for i in range(0,len(keep),256):
    b=keep[i:i+256]; w=list(pool.map(rd,b)); c=C.enc(w,bs=16)
    for r,x in zip(b,c): O.append(dict(id=r["id"],lang=r["lang"],style=r["style"],text=r["text"],sim=r["sim"],mos=r["mos"],path=os.path.abspath(r["path"]),codes=torch.from_numpy(x)))
torch.save(O,a.out); print("saved",len(O),"lines, %.2f h"%(sum(len(o["codes"]) for o in O)*.08/3600),flush=True)
