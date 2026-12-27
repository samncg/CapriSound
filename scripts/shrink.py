"""Rounding of the weights for the compact builds (used by onnx_build.py and onnx_codec.py), made to lose as little as possible.
packed():  4 to 12 bits in the file, turned into ordinary floats once, when the file is opened. No run-time rounding at all; for the small sound decoder.
prepare(): 8 or 4 bits that stay small in memory, for the voice network. Uses real lines to choose the rounding: sizes of the input channels are
           evened out first, then every rounding error is made up for by the inputs that follow it (GPTQ), and the average output is put back."""
import numpy as np, torch, torch.nn.functional as F
from onnx import TensorProto as TP

def half(g,name,a):
    """float table stored in 16 bits"""
    if name+".f" not in g.d: g.d.add(name+".f"); g.op("Cast",[g.init(name,np.asarray(a,np.float16))],out=[name+".f"],to=TP.FLOAT)
    return name+".f"

def packed(g,name,W,bits,bs):
    """W [K,N] -> name of a float matrix that ordinary nodes unpack from `bits` per number (constant folding does it at load time); one step size per bs inputs and output"""
    out=name+".f"
    if out in g.d: return out
    g.d.add(out); K,N=W.shape; bs=bs if K%bs==0 else 64; assert K%bs==0; X=W.reshape(K//bs,bs,N); hi=2**(bits-1)-1; m=np.abs(X).max(1,keepdims=True); best=None
    for f in ((1.0,.95,.9,.85,.8,.75,.7) if bits<8 else (1.0,)):
        s=np.maximum(m*f/hi,1e-9); q=np.clip(np.round(X/s),-hi-1,hi); e=((q*s-X)**2).sum(1,keepdims=True)
        if best is None: best=[e,s,q]
        else: w=e<best[0]; best=[np.where(w,a,b) for a,b in zip((e,s,q),best)]
    u=(best[2]+hi+1).reshape(-1).astype(np.uint16); left=bits; sh=[K//bs,bs,N]; st=g.init(name+".s",best[1].astype(np.float32)); P=[g.op("Mul",[st,g.k(-hi-1,np.float32)])]
    while left:                                                               # planes of 8, 4, 2 and 1 bits, each with its own step size; few and small intermediate results, because they all exist at once while the file is opened
        w=next(b for b in (8,4,2,1) if b<=left); left-=w; v=((u>>left)&(2**w-1)).astype(np.uint8)
        if w==8: t=g.init(f"{name}.p{w}",v.reshape(sh))
        else:
            r=8//w; assert N%r==0; v=v.reshape(*sh[:2],N//r,r); c=np.zeros((*sh[:2],N//r,1),np.uint8)
            for i in range(r): c[...,0]|=(v[...,i]<<(w*i)).astype(np.uint8)
            t=g.op("Reshape",[g.op("BitwiseAnd",[g.op("BitShift",[g.init(f"{name}.p{w}",c),g.k(np.arange(r)*w,np.uint8)],direction="RIGHT"),g.k(2**w-1,np.uint8)]),g.k(sh)])
        P.append(g.op("Mul",[g.op("Cast",[t],to=TP.FLOAT),g.op("Mul",[st,g.k(2**left,np.float32)]) if left else st]))
    g.op("Reshape",[g.op("Sum",P),g.k([K,N])],out=[out]); return out

def steps(X,bits):
    """X [bs,N] -> step size per column with the lowest squared error. A negative step lets the largest value use the extra code -2^(bits-1)."""
    hi=2**(bits-1)-1; m,i=X.abs().max(0); big=torch.gather(X,0,i[None])[0]; best=None
    for s0 in ([m/hi] if bits>=8 else [m/hi,-big/(hi+1)]):
        for f in ((1.0,) if bits>=8 else (1.0,.95,.9,.85,.8,.75,.7)):
            s=s0*f; s=torch.where(s.abs()<1e-9,torch.full_like(s,1e-9),s); e=((torch.clamp(torch.round(X/s),-hi-1,hi)*s-X)**2).sum(0)
            if best is None: best=[e,s]
            else: w=e<best[0]; best=[torch.where(w,e,best[0]),torch.where(w,s,best[1])]
    return best[1]

def gptq(W,H=None,bits=8,bs=32,damp=.01):
    """W [K,N] (x @ W), H [K,K] = mean of x x^T or None for plain rounding -> whole numbers [K,N], step sizes [K/bs,N]"""
    W=W.clone(); K,N=W.shape; hi=2**(bits-1)-1; Q=torch.zeros_like(W); S=torch.zeros(-(-K//bs),N); U=None
    if H is not None: A=H.clone(); A.diagonal().add_(A.diagonal().mean()*damp+1e-8); U=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(A)),upper=True)
    for b in range(0,K,bs):
        e=min(K,b+bs); s=S[b//bs]=steps(W[b:e],bits)
        if U is None: Q[b:e]=torch.clamp(torch.round(W[b:e]/s),-hi-1,hi); continue
        E=torch.zeros(e-b,N)
        for i in range(b,e):
            q=Q[i]=torch.clamp(torch.round(W[i]/s),-hi-1,hi); r=E[i-b]=(W[i]-q*s)/U[i,i]
            if i+1<e: W[i+1:e]-=U[i,i+1:e,None]*r
        if e<K: W[e:]-=U[b:e,e:].T@E
    return Q,S

def layout(Q,S,bits,bs=32):
    """storage order of MatMulNBits: [N,blocks,bs] unsigned, two numbers per byte for 4 bits"""
    K,N=Q.shape; nb=-(-K//bs); mid=2**(bits-1); u=np.full((N,nb*bs),mid,np.uint8); u[:,:K]=(Q.T.numpy()+mid).astype(np.uint8); u=u.reshape(N,nb,bs)
    if bits==4: u=(u[...,0::2]|(u[...,1::2]<<4)).astype(np.uint8)
    return u,S.T.reshape(-1).numpy()

def sequences(path,n=100,seed=0):
    """lines to look at -> [(rows [T,17], prompt length)]. path: a file from prep.py (text, lang, style, codes)."""
    from net import Tok,PAD,SLOT,AEND
    D=torch.load(path,weights_only=False); T=Tok(); R=[]
    for i in np.random.default_rng(seed).permutation(len(D)):
        d=D[i]; c=np.asarray(d["codes"],np.int64)
        if len(R)==n: break
        if not 10<=len(c)<=150: continue
        p=d["prompt"] if "prompt" in d else T.rows(d["text"],d["lang"],d.get("style")); a=np.full((len(c)+1,17),PAD,np.int64); a[:-1,0]=SLOT; a[:-1,1:]=c; a[-1,0]=AEND; R.append((np.concatenate([p,a]),len(p)))
    return R

@torch.inference_mode()
def watch(sd,seqs):
    """run the full-precision network on real lines -> for the input of every matrix: [mean of x x^T, mean of x]"""
    f=lambda k: sd[k].float(); S={}; n=1+max(int(k.split(".")[2]) for k in sd if k.startswith("transformer.h."))
    def rec(k,x): x=x.reshape(-1,x.shape[-1]); h,u,c=S.get(k,(0,0,0)); S[k]=(h+x.T@x,u+x.sum(0),c+len(x))
    rot=lambda x,c,s: x*c+torch.stack((-x[...,1::2],x[...,::2]),-1).reshape_as(x)*s
    def block(x,p):
        B,T,D=x.shape; t=torch.arange(T).float()[:,None]/(10000.0**(torch.arange(0,64,2).float()/64)); c,s=t.cos().repeat_interleave(2,-1),t.sin().repeat_interleave(2,-1)
        def lin(x,k): rec(p+k,x); return x@f(p+k+".weight").T+f(p+k+".bias")
        q,k,v=lin(F.layer_norm(x,(D,),f(p+"ln_1.weight"),f(p+"ln_1.bias")),"attn.c_attn").view(B,T,3,12,64).permute(2,0,3,1,4); x=x+lin(F.scaled_dot_product_attention(rot(q,c,s),rot(k,c,s),v,is_causal=True).transpose(1,2).reshape(B,T,D),"attn.c_proj")
        return x+lin(F.gelu(lin(F.layer_norm(x,(D,),f(p+"ln_2.weight"),f(p+"ln_2.bias")),"mlp.fc_in"),approximate="tanh"),"mlp.fc_out")
    wte=f("transformer.wte.weight"); A=torch.cat([f(f"audio_embeddings.{q}.weight") for q in range(16)]); off=torch.arange(16)*1024
    for r,p in seqs:
        r=torch.from_numpy(r); a=r[:,1:]; ok=a.ne(1024); x=(wte[r[:,0]]+(F.embedding(a.masked_fill(~ok,0)+off,A)*ok[...,None]).sum(1))[None,:-1]
        for j in range(n): x=block(x,f"transformer.h.{j}.")
        h=F.layer_norm(x,(768,),f("transformer.ln_f.weight"),f("transformer.ln_f.bias"))[0,p-1:-1]; c=r[p:-1,1:]; block(torch.cat((h[:,None],wte[9].expand(len(h),1,-1),F.embedding(c[:,:15]+off[:15],A)),1),"local_transformer.h.0.")
    return {k:[h/c,u/c] for k,(h,u,c) in S.items()}

def prepare(sd,plan,seqs=None,bs=32):
    """plan(name)->8 or 4. Returns the weights with evened-out channels, and for every matrix (bits, numbers, step sizes, bias)."""
    sd={k:v.float() for k,v in sd.items()}; St=watch(sd,seqs) if seqs else {}; Z={}; names=[k[:-7] for k in sd if k.endswith((".attn.c_attn.weight",".attn.c_proj.weight",".mlp.fc_in.weight",".mlp.fc_out.weight"))]
    for k in names:
        ln={"attn.c_attn":"ln_1","mlp.fc_in":"ln_2"}.get(k.split(".h.")[1].split(".",1)[1]); H=m=None
        if k in St:
            H,m=St.pop(k)
            if ln:                                                            # the LayerNorm in front divides, the matrix multiplies: same result, but no channel drowns out its block
                s=H.diagonal().clamp_min(1e-8)**.25; s=s/s.log().mean().exp(); l=k.split(".h.")[0]+".h."+k.split(".h.")[1].split(".")[0]+"."+ln
                sd[l+".weight"]=sd[l+".weight"]/s; sd[l+".bias"]=sd[l+".bias"]/s; sd[k+".weight"]=sd[k+".weight"]*s; H=H/s[:,None]/s; m=m/s
            H=H-m[:,None]*m
        W=sd[k+".weight"].T; b=plan(k); Q,S=gptq(W,H,b,bs); B=sd[k+".bias"]
        if m is not None: B=B+m@(W-Q*S.repeat_interleave(bs,0)[:len(Q)])      # keep the average output right
        Z[k]=(b,*layout(Q,S,b,bs),B.numpy())
    return sd,Z
