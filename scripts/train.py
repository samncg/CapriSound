"""Train the small model on her speech. usage: train.py outdir --data a.pt b.pt --steps 6000 [--init ckpt]"""
import argparse,math,os,random,sys,time,json,numpy as np,torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from net import *; from normalize import normalize
a=argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("--data",nargs="+"); a.add_argument("--steps",type=int,default=6000); a.add_argument("--init",default=BASE); a.add_argument("--lr",type=float,default=1e-4); a.add_argument("--frames",type=int,default=3600); a.add_argument("--ref",type=float,default=.3)
a.add_argument("--nostyle",type=float,default=.25); a.add_argument("--noise",type=float,default=.05); a.add_argument("--drop",type=float,default=.05); a.add_argument("--wd",type=float,default=.02); a.add_argument("--real",default=None); a.add_argument("--realw",type=float,default=.05); a.add_argument("--val",type=int,default=500); a.add_argument("--ema",type=float,default=.999); a.add_argument("--save",type=int,default=0); a.add_argument("--cbw",default="flat"); a.add_argument("--join",type=float,default=.12); a.add_argument("--kana",type=float,default=0); a=a.parse_args()
from ja_open import reading
_R={}
def rd(t):                                                            # the same line with its kanji words written as they sound
    if t not in _R: _R[t]=reading(t)
    return _R[t]
random.seed(0); np.random.seed(0); torch.manual_seed(0); os.makedirs(a.out,exist_ok=True); torch.backends.cuda.matmul.allow_tf32=True; T=Tok(); D=[]
for p in a.data: D+=torch.load(p,weights_only=False)
real=torch.load(a.real,weights_only=False) if a.real else []; refs=torch.load(os.path.join(ROOT,"ref_codes.pt"),weights_only=False); random.shuffle(D); txt={}
for d in D: txt.setdefault((d["lang"],d["text"]),[]).append(d)
K=list(txt); nv=min(150,len(K)//20); V=[txt[k][0] for k in K[:nv]]; D=[d for k in K[nv:] for d in txt[k]]; print(f"train {len(D)} lines {sum(len(d['codes']) for d in D)*.08/3600:.2f} h | held out {len(V)} | real {len(real)}",flush=True)
by={}
for d in D: by.setdefault((d["lang"],d["style"]),[]).append(d)
def item(rng,d,train=True):
    t,c,l,s=normalize(d["text"],d["lang"]),d["codes"].numpy(),d["lang"],d["style"]
    if train and rng.random()<a.join and len(c)<90 and not d.get("real"):                 # sometimes two lines in a row, to learn longer passages
        e=rng.choice(by[(l,s)])
        if len(e["codes"])<110: t=t+(" " if l=="en" else "")+normalize(e["text"],l); c=np.concatenate([c,e["codes"].numpy()])
    if l=="ja" and (rng.random()<a.kana if train else a.kana>=.5): t=rd(t)
    st=None if (train and rng.random()<a.nostyle) else s; r=None
    if rng.random()<a.ref: r=refs[rng.choice(list(refs))]; r=r.numpy() if torch.is_tensor(r) else r
    p=T.rows(t,l,st,r); y=np.full((len(c)+1,NQ+1),PAD,np.int64); y[:-1,0]=SLOT; y[:-1,1:]=c; y[-1,0]=AEND; return p,y
def batch(its,rng,noise):
    L=max(len(p)+len(y) for p,y in its); X=np.full((len(its),L,NQ+1),PAD,np.int64); X[:,:,0]=PADT; y0=[]
    for i,(p,y) in enumerate(its): X[i,:len(p)]=p; X[i,len(p):len(p)+len(y)]=y; y0.append(len(p))
    return torch.from_numpy(X).pin_memory().cuda(non_blocking=True),torch.tensor(y0).cuda()
def stream(seed):
    rng=random.Random(seed)
    while True:
        O=D[:]; rng.shuffle(O)
        for k in range(0,len(O),1500):
            I=[item(rng,d) for d in O[k:k+1500]]
            if real: I+=[item(rng,rng.choices(real,[d.get("w",1) for d in real])[0]) for _ in range(int(len(I)*a.realw))]
            I=[i for i in I if len(i[0])+len(i[1])<900]; I.sort(key=lambda i:len(i[0])+len(i[1])); B=[[]]; m=0
            for i in I:
                n=len(i[0])+len(i[1])
                if B[-1] and max(m,n)*(len(B[-1])+1)>a.frames: B.append([]); m=0
                B[-1].append(i); m=max(m,n)
            rng.shuffle(B)
            for b in B: yield batch(b,rng,a.noise)
import threading,queue
Q=queue.Queue(12)
def feed():
    try:
        for b in stream(1): Q.put(b)
    except BaseException as e: Q.put(e)
def nxt():
    b=Q.get()
    if isinstance(b,BaseException): raise RuntimeError("the batch maker stopped") from b
    return b
threading.Thread(target=feed,daemon=True).start()
m=load_net(a.init); m.train(); P=[p for p in m.parameters() if p.requires_grad]; dec=[p for p in P if p.ndim>1]; nod=[p for p in P if p.ndim<=1]; opt=torch.optim.AdamW([dict(params=dec,weight_decay=a.wd),dict(params=nod,weight_decay=0)],lr=a.lr,betas=(.9,.98),fused=True); ema=[p.detach().clone() for p in P]
W=torch.ones(NQ).cuda() if a.cbw=="flat" else torch.tensor([2.0,1.6,1.4,1.2]+[1.0]*12).cuda(); vr=random.Random(3); vb=[batch([item(vr,d,False) for d in V[i:i+15]],vr,0) for i in range(0,len(V),15)]
def swap():
    for p,e in zip(P,ema): t=p.data.clone(); p.data.copy_(e); e.copy_(t)
@torch.no_grad()
def val():
    m.eval(); swap(); l=[]
    with torch.autocast("cuda",torch.bfloat16):
        for x,y0 in vb: _,lt,la=loss_fn(m,x,y0); l.append(torch.cat([lt[None],la]).float())
    swap(); m.train(); l=torch.stack(l).mean(0).cpu().numpy(); return f"stop {l[0]:.4f} streams1-4 {l[1:5].mean():.3f} 5-16 {l[5:].mean():.3f} all {l[1:].mean():.4f}",float(l[1:].mean())
def save(n):
    swap(); torch.save({k:v.half().cpu().clone() for k,v in state(m).items()},os.path.join(a.out,n)); swap()
print("start",val()[0],flush=True); t0=time.time(); acc=[]; best=9
for s in range(1,a.steps+1):
    lr=a.lr*min(1,s/200)*(.05+.95*.5*(1+math.cos(math.pi*s/a.steps)))
    for g in opt.param_groups: g["lr"]=lr
    x,y0=nxt(); xi=x
    if a.noise:                                                       # wrong tokens in the history now and then, so she recovers from her own slips
        n=(torch.rand(x.shape[:2]+(1,),device=x.device)<a.noise)&(torch.rand(x.shape[:2]+(NQ,),device=x.device)<.5)&(x[...,:1]==SLOT); xi=x.clone(); xi[...,1:]=torch.where(n,torch.randint(0,1024,x[...,1:].shape,device=x.device),x[...,1:])
    with torch.autocast("cuda",torch.bfloat16): l,lt,la=(loss_fn(m,x,y0,W,a.drop) if xi is x else loss_mix(m,xi,x,y0,W,a.drop))
    l.backward(); gn=torch.nn.utils.clip_grad_norm_(P,1.0); opt.step(); opt.zero_grad(set_to_none=True); e=min(a.ema,s/(s+30)); acc.append((float(la.mean()),float(lt)))
    with torch.no_grad(): torch._foreach_lerp_(ema,[p.detach() for p in P],1-e)
    if s%100==0 and s%a.val: print(f"step {s} loss {np.mean([q[0] for q in acc]):.4f} stop {np.mean([q[1] for q in acc]):.4f} {(time.time()-t0)/s:.3f}s/step",flush=True); acc=[]
    if s%a.val==0:
        v,b=val(); print(f"step {s} loss {np.mean([q[0] for q in acc]):.4f} | held-out {v} | {(time.time()-t0)/60:.1f}min vram {torch.cuda.max_memory_allocated()/1e9:.1f}",flush=True); acc=[]
        if b<best: best=b; save("best.pt")
    if a.save and s%a.save==0: save(f"s{s}.pt")
save("last.pt"); print("TRAIN DONE",flush=True)
