"""Tune the sound decoder of the small codec on her voice (the encoder and the codes stay the same).
usage: codec_ft.py out.pt --data train.pt ... --steps 12000"""
import argparse,json,math,os,random,sys,time,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spk import ROOT, resample
CTX=[100,128,128,128]                                      # how far back each stage looks (2.0 s, 1.3 s, 0.64 s, 0.32 s): short memory keeps it light on a phone

def rope(T,dim,dev,off=0):
    f=1.0/(10000.0**(torch.arange(0,dim,2,device=dev).float()/dim)); t=(torch.arange(T,device=dev).float()+off)[:,None]*f; return t.cos().repeat_interleave(2,-1),t.sin().repeat_interleave(2,-1)
def rot(x,c,s): return x*c+torch.stack((-x[...,1::2],x[...,::2]),-1).reshape_as(x)*s
def stages(codec):
    m=list(codec.decoder); return [(m[i].patch_size,m[i+1]) for i in range(0,len(m)-1,2)],m[-1].patch_size
def decode(codec,z,ctx=CTX):
    """z [B,768,T] -> mono-ready stereo [B,2,N], differentiable, with limited look-back"""
    S,last=stages(codec); x=z
    for (h,pt),cx in zip(S,ctx):
        b,dh,l=x.shape; x=x.reshape(b,dh//h,h,l).permute(0,1,3,2).reshape(b,dh//h,l*h).transpose(1,2); x=pt.input_proj(x); T=x.shape[1]; d=x.shape[-1]; ly=pt.transformer.layers; H=ly[0].self_attn.num_heads; c,s=rope(T,d//H,x.device); c,s=c.to(x.dtype),s.to(x.dtype)
        i=torch.arange(T,device=x.device); dl=i[:,None]-i[None]; mask=(dl>=0)&(dl<cx)
        for L in ly:
            y=L.norm1(x); q,k,v=L.self_attn.in_proj(y).reshape(b,T,3,H,d//H).permute(2,0,3,1,4); y=F.scaled_dot_product_attention(rot(q,c,s),rot(k,c,s),v,attn_mask=mask); x=x+L.layer_scale_1(L.self_attn.out_proj(y.transpose(1,2).reshape(b,T,d))); x=x+L.layer_scale_2(L.ffn(L.norm2(x)))
        x=pt.output_proj(x).transpose(1,2)
    b,dh,l=x.shape; x=x.transpose(1,2).reshape(b,l*dh); return x.float().reshape(b,-1,2).transpose(1,2)

def wn(m): return nn.utils.parametrizations.weight_norm(m)
class PD(nn.Module):
    def __init__(s,p,ch=(1,24,64,128,256,256)):
        super().__init__(); s.p=p; s.c=nn.ModuleList([wn(nn.Conv2d(a,b,(5,1),(3,1),(2,0))) for a,b in zip(ch[:-1],ch[1:])]); s.o=wn(nn.Conv2d(ch[-1],1,(3,1),1,(1,0)))
    def forward(s,x): f=[]; x=F.pad(x,(0,-x.shape[-1]%s.p),"reflect"); x=x.view(x.shape[0],1,-1,s.p); [f.append(x:=F.leaky_relu(c(x),.1)) for c in s.c]; return s.o(x),f
class SD(nn.Module):
    def __init__(s,n,ch=48):
        super().__init__(); s.n=n; k=[(2,ch,(1,1)),(ch,ch,(2,1)),(ch,ch,(2,2)),(ch,ch*2,(2,1)),(ch*2,ch*2,(2,2)),(ch*2,ch*2,(2,1))]; s.c=nn.ModuleList([wn(nn.Conv2d(a,b,(5,3),st,(2,1))) for a,b,st in k]); s.o=wn(nn.Conv2d(ch*2,1,3,1,1))
    def forward(s,x):
        X=torch.stft(x[:,0],s.n,s.n//4,window=torch.hann_window(s.n,device=x.device),return_complex=True); m=X.abs().clamp_min(1e-6); X=X/m*m.pow(.4); x=torch.stack((X.real,X.imag),1); f=[]; [f.append(x:=F.leaky_relu(c(x),.1)) for c in s.c]; return s.o(x),f
class Disc(nn.Module):
    def __init__(s): super().__init__(); s.d=nn.ModuleList([PD(p) for p in (2,3,5,7,11)]+[SD(n) for n in (2048,1024,512)])
    def forward(s,x): return [d(x) for d in s.d]
class Mel(nn.Module):
    def __init__(s,sr=48000):
        super().__init__(); import librosa; s.cfg=[(4096,192),(2048,128),(1024,80),(512,40),(256,20)]
        for n,k in s.cfg: s.register_buffer(f"m{n}",torch.from_numpy(librosa.filters.mel(sr=sr,n_fft=n,n_mels=k)).float()); s.register_buffer(f"w{n}",torch.hann_window(n))
    def forward(s,a,b):
        l=0
        for n,k in s.cfg: A,B=(torch.stft(x[:,0],n,n//4,window=getattr(s,f"w{n}"),return_complex=True).abs() for x in (a,b)); M=getattr(s,f"m{n}"); l=l+(torch.log(M@A+1e-5)-torch.log(M@B+1e-5)).abs().mean()
        return l/len(s.cfg)

if __name__=="__main__":
    import soundfile as sf; from net import Codec
    a=argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("--data",nargs="+"); a.add_argument("--steps",type=int,default=12000); a.add_argument("--bs",type=int,default=8); a.add_argument("--hours",type=float,default=2.5); a.add_argument("--lr",type=float,default=1e-4); a.add_argument("--warm",type=int,default=500); a.add_argument("--minutes",type=float,default=1e9); a=a.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)),exist_ok=True); random.seed(0); torch.manual_seed(0); np.random.seed(0); torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.benchmark=True; C=Codec().m; C.requires_grad_(False); C.decoder.requires_grad_(True); C.float()
    D=[]; [D.extend(torch.load(p,weights_only=False)) for p in a.data]; random.shuffle(D)
    X=[]; tot=0; t0=time.time()
    for d in D:
        if tot>a.hours*3600 or not d.get("path") or len(d["codes"])<30: continue
        p,sty=d["path"],d["style"]; x,sr=sf.read(p,dtype="float32"); x=resample(x,sr,48000); e=np.sqrt(np.mean(x[np.abs(x)>.01]**2)) if (np.abs(x)>.01).any() else .05; g=min(.09/max(e,1e-4),.98/max(1e-4,np.abs(x).max())); g=g if sty!="whisper" else min(g,.05/max(e,1e-4)); n=len(d["codes"])*3840; x=np.pad(x*g,(0,max(0,n-len(x))))[:n]; X.append(((np.clip(x,-1,1)*32767).astype(np.int16),d["codes"].long())); tot+=n/48000
    V,X=X[:24],X[24:]; print(f"{len(X)} lines {tot/3600:.2f} h loaded in {time.time()-t0:.0f}s",flush=True); w=[len(c) for _,c in X]
    dec=[p for p in C.decoder.parameters()]; Dn=Disc().cuda(); mel=Mel().cuda(); og=torch.optim.AdamW(dec,lr=a.lr,betas=(.8,.99),weight_decay=1e-3,fused=True); od=torch.optim.AdamW(Dn.parameters(),lr=2e-4,betas=(.8,.99),weight_decay=1e-3,fused=True); ema=[p.detach().clone() for p in dec]
    SEG,PRE=14,14; z_=lambda c: C.quantizer.decode_codes(c.permute(2,0,1)).float()                  # 1.1 s scored after 1.1 s of lead-in
    def get(pre):                                                                                     # pre=0: the very start of a line, with no history
        x=[];c=[]
        for i in random.choices(range(len(X)),w,k=a.bs): q,k=X[i]; s=random.randint(0,max(0,len(k)-SEG-pre)) if pre else 0; c.append(k[s:s+SEG+pre]); x.append(torch.from_numpy(q[s*3840:(s+SEG+pre)*3840]))
        return torch.stack(c).cuda(),torch.stack(x).cuda().float()[:,None]/32767
    @torch.no_grad()
    def val():
        l=[]
        for q,k in V: k=k[:125]; y=decode(C,z_(k[None].cuda())).mean(1,keepdim=True); l.append(float(mel(y,torch.from_numpy(q[:len(k)*3840]).cuda().float()[None,None]/32767)))
        return np.mean(l)
    def swap():
        for p,e in zip(dec,ema): t=p.data.clone(); p.data.copy_(e); e.copy_(t)
    X=[x for x in X if len(x[1])>=SEG+PRE]; w=[len(c) for _,c in X]; print("held-out spectrum error: original look-back %.4f"%np.mean([float(mel(C._decode_frame(k[:125].T[:,None].cuda()).audio.mean(1,keepdim=True),torch.from_numpy(q[:min(125,len(k))*3840]).cuda().float()[None,None]/32767)) for q,k in V]),"shorter look-back %.4f"%val(),flush=True); t0=time.time(); A=[]
    for s in range(1,a.steps+1):
        prog=max(s/a.steps,(time.time()-t0)/60/a.minutes); lr=a.lr*min(1,s/200)*(.1+.9*.5*(1+math.cos(math.pi*min(1,prog))))
        for g in og.param_groups: g["lr"]=lr
        for g in od.param_groups: g["lr"]=2*lr
        pre=PRE if random.random()>.15 else 0; c,x=get(pre)
        with torch.no_grad(): z=z_(c)
        y=decode(C,z)                                              # full precision: in bf16 the waveform itself gets 8-bit rounding noise
        y=y[...,pre*3840:]; x=x[...,pre*3840:]; ch=random.randrange(2); ym=y[:,ch:ch+1]; lm=(mel(y[:,:1],x)+mel(y[:,1:],x))/2; lt=(ym-x).abs().mean(); adv=fm=torch.zeros((),device="cuda")
        if s>a.warm:
            with torch.autocast("cuda",torch.bfloat16): R=Dn(x); K=Dn(ym.detach())
            ld=sum(((1-r[0].float())**2).mean()+(k[0].float()**2).mean() for r,k in zip(R,K)); od.zero_grad(set_to_none=True); ld.backward(); torch.nn.utils.clip_grad_norm_(Dn.parameters(),10.); od.step(); Dn.requires_grad_(False)
            with torch.autocast("cuda",torch.bfloat16): R=Dn(x); K=Dn(ym)
            adv=sum(((1-k[0].float())**2).mean() for k in K); fm=sum((i.float().detach()-j.float()).abs().mean() for r,k in zip(R,K) for i,j in zip(r[1],k[1])); Dn.requires_grad_(True)
        l=15*lm+adv+2*fm+1.0*lt; og.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(dec,5.0); og.step(); A.append((float(lm),float(adv),float(fm)))
        with torch.no_grad(): torch._foreach_lerp_(ema,[p.detach() for p in dec],1-min(.999,s/(s+20)))
        if s%500==0 or prog>=1: swap(); v=val(); torch.save({k:q.cpu().clone() for k,q in C.state_dict().items() if k.startswith("decoder.")},a.out); swap(); print(f"step {s} mel {np.mean([q[0] for q in A]):.4f} adv {np.mean([q[1] for q in A]):.2f} fm {np.mean([q[2] for q in A]):.2f} | held-out {v:.4f} | {(time.time()-t0)/s:.2f}s/step vram {torch.cuda.max_memory_allocated()/1e9:.1f}",flush=True); A=[]
        if prog>=1: break
    print("CODEC DONE",flush=True)
