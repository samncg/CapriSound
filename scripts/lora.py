"""Adapt the big model to her voice with a small add-on (LoRA).
train: lora.py out.pt --pool work/pool0 --steps 700     load(): merges the add-on into the weights at a chosen strength."""
import argparse, json, math, os, sys, time, random, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def load(model, path, scale=1.0):
    ck=torch.load(path,map_location="cpu",weights_only=True); P=dict(model.named_parameters()); n=0; s=ck["alpha"]/ck["r"]*scale
    with torch.no_grad():
        for k,A in ck["sd"].items():
            if not k.endswith("lora_A"): continue
            B=ck["sd"][k[:-1]+"B"]; w=P[k[:-6]+"weight"]; w.copy_((w.float()+s*(B.to(w.device).float()@A.to(w.device).float())).to(w.dtype)); n+=1
    print(f"merged {n} adapted layers from {os.path.basename(path)} at strength {scale}",flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("--pool",nargs="*",default=[]); a.add_argument("--steps",type=int,default=700); a.add_argument("--bs",type=int,default=6); a.add_argument("--lr",type=float,default=1e-4)
    a.add_argument("--r",type=int,default=32); a.add_argument("--alpha",type=int,default=32); a.add_argument("--real",type=float,default=.5); a.add_argument("--per",type=int,default=150); a.add_argument("--save",type=int,default=0); a.add_argument("--micro",type=int,default=2); a=a.parse_args()
    import refs as RF, soundfile as sf
    from teacher import Teacher, resample, ROOT; from gen import STYLE
    from voxcpm.model.voxcpm2 import VoxCPM2Model, LoRAConfig
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    T=Teacher.__new__(Teacher); m=VoxCPM2Model.from_local(os.path.join(ROOT,"models","voxcpm2"),optimize=False,lora_config=LoRAConfig(enable_lm=True,enable_dit=True,enable_proj=False,r=a.r,alpha=a.alpha,dropout=0.0))
    T.m=m; T.dev=m.device; T.dt=m._dtype(); T.P=m.patch_size; T.D=m.audio_vae.latent_dim; T.patch_len=T.P*m.chunk_size; T._refs={}
    for n,p in m.named_parameters(): p.requires_grad="lora_" in n
    lp=[p for n,p in m.named_parameters() if p.requires_grad]
    for p in lp: p.data=p.data.float()
    print("trainable %.1fM"%(sum(p.numel() for p in lp)/1e6),flush=True)
    # ---- data
    C=RF.clips(); sil=lambda s: np.zeros(int(16000*s),np.float32); wav={k:RF.read(r["path"],16000)[0] for k,r in C.items()}
    def var(x): return np.r_[sil(random.uniform(0,.12)),x*10**(random.uniform(-5,2)/20),sil(random.uniform(.0,.15))]
    keys=sorted(C); hold=[k for k in keys if C[k]["snr"]>=10 and C[k]["dur"]>2.2][3::7]; tr=[k for k in keys if k not in hold and C[k]["snr"]>=3]; print("real clips: train",len(tr),"held out",hold)
    real=[]
    for k in tr:                                                             # single clips plus natural neighbours joined
        w=1.0 if C[k]["snr"]>=10 else .5
        for _ in range(4): real.append((w/4,"en",C[k]["text"],C[k]["mood"],T.feat(var(wav[k]))))
        for g in (2,3):
            kk=[j for j in range(k,k+g) if j in tr and C[j]["src"]==C[k]["src"]]
            if len(kk)==g and sum(C[j]["dur"] for j in kk)<16:
                for _ in range(2): real.append((w*.35,"en"," ".join(C[j]["text"] for j in kk),"",T.feat(var(np.concatenate([np.r_[wav[j],sil(random.uniform(.12,.4))] for j in kk])))))
    names=list(RF.REFS); rf=[(n,T.feat(RF.ref(n)[0])) for n in names]; pool={L:[] for L in ("en","ja","zh")}; val=[]
    for d in a.pool:
        S=[json.loads(l) for l in open(os.path.join(d,"scored.jsonl"),encoding="utf-8")]
        for L in pool:
            s=[r for r in S if r["lang"]==L and r["err"]<=(.0 if L!="ja" else .06) and .9<r["dur"]<14 and r.get("mos",9)>=np.percentile([q["mos"] for q in S if "mos" in q] or [0],30)]; s.sort(key=lambda r:-r["sim"]); s=s[:a.per]
            print(f"pool {L}: {len(s)} lines, likeness {s[-1]['sim']:.2f}-{s[0]['sim']:.2f}, {sum(r['dur'] for r in s)/60:.1f} min",flush=True)
            for i,r in enumerate(s):
                x,sr=sf.read(os.path.join(d,r["file"]),dtype="float32"); f=T.feat(resample(x,sr,16000)); it=(1.0,L,r["text"],STYLE.get(r["style"],"") if r["mode"]=="ref" else "",f); (val if i%19==7 else pool[L]).append(it)
    vreal=[(1.,"en",C[k]["text"],"",T.feat(wav[k])) for k in hold]
    def pack(items,rng):
        S=[]
        for (_,L,tx,mood,f) in items:
            st=f"({mood})" if mood and rng.random()<.5 else ""; q=rng.random(); r=None if q<.2 else rng.choice(rf)[1]
            t,x,tm,am=T._prefix(st+tx,r,None,0); n=len(t); g=len(f); z=torch.zeros(1,T.P,T.D)
            t=torch.cat([t,torch.zeros(g,dtype=t.dtype),torch.tensor([102])]); x=torch.cat([x,f,z]); tm=torch.cat([tm,torch.zeros(g,dtype=tm.dtype),torch.ones(1,dtype=tm.dtype)]); am=torch.cat([am,torch.ones(g,dtype=am.dtype),torch.zeros(1,dtype=am.dtype)])
            lm=torch.zeros(n+g+1); lm[n:n+g]=1; lb=torch.zeros(n+g+1,dtype=torch.long); lb[n+g-1]=1; S.append((t,tm,x,am,lm,lb))
        M=max(len(s[0]) for s in S); P=lambda v: torch.stack([torch.cat([u,torch.zeros((M-len(u),)+u.shape[1:],dtype=u.dtype)]) for u in v]); return [P([s[i] for s in S]) for i in range(6)]
    def loss(b):
        with torch.autocast("cuda",torch.bfloat16): o=m(b[0],b[1],b[2],b[3],b[4],None,b[5])
        return o["loss/diff"].float(),o["loss/stop"].float()
    @torch.no_grad()
    def check():
        st=torch.get_rng_state(),torch.cuda.get_rng_state(); torch.manual_seed(5); out=[]; g=random.Random(5)
        for V in [vreal]+[[v for v in val if v[1]==L] for L in pool]:
            l=[float(loss(pack(V[i:i+3],g))[0]) for _ in range(3) for i in range(0,len(V),3)] if V else [float("nan")]; out.append(np.mean(l))
        torch.set_rng_state(st[0]); torch.cuda.set_rng_state(st[1]); return "real %.3f en %.3f ja %.3f zh %.3f"%tuple(out)
    opt=torch.optim.AdamW(lp,lr=a.lr,weight_decay=.01,betas=(.9,.99)); rng=random.Random(1); w=[r[0] for r in real]; t0=time.time(); ema=[p.detach().clone() for p in lp]; acc=[]
    print("step 0 held-out:",check(),flush=True); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); L3=[L for L in pool if pool[L]]
    def save(path):
        sd={}; i=0
        for n,p in m.named_parameters():
            if p.requires_grad: sd[n]=ema[i].cpu().half() if False else ema[i].cpu().clone(); i+=1
        torch.save(dict(r=a.r,alpha=a.alpha,sd=sd),path)
    for s in range(1,a.steps+1):
        for g in opt.param_groups: g["lr"]=a.lr*min(1,s/40)*(0.1+0.9*0.5*(1+math.cos(math.pi*s/a.steps)))
        it=[rng.choices(real,w)[0] if (rng.random()<a.real or not L3) else rng.choice(pool[rng.choice(L3)]) for _ in range(a.bs)]
        it.sort(key=lambda r:len(r[4])); mb=[it[i:i+a.micro] for i in range(0,len(it),a.micro)]; ds=ss=0.0            # small parts, summed: same step, less memory
        for b in mb: d,st=loss(pack(b,rng)); ((d+st)*len(b)/len(it)).backward(); ds+=float(d)*len(b)/len(it); ss+=float(st)*len(b)/len(it)
        torch.nn.utils.clip_grad_norm_(lp,1.0); opt.step(); opt.zero_grad(set_to_none=True); acc.append((ds,ss))
        k=min(.99,s/(s+20))
        with torch.no_grad(): torch._foreach_lerp_(ema,[p.detach() for p in lp],1-k)
        if s%50==0: print(f"step {s} diff {np.mean([x[0] for x in acc]):.3f} stop {np.mean([x[1] for x in acc]):.4f} {(time.time()-t0)/s:.2f}s/step vram {torch.cuda.max_memory_allocated()/1e9:.1f}"+(" | held-out: "+check() if s%100==0 else ""),flush=True); acc=[]
        if a.save and s%a.save==0 and s<a.steps: save(a.out.replace(".pt",f"_{s}.pt"))
    save(a.out); print("LORA DONE",flush=True)
