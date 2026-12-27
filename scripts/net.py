"""Fast training/generation code for the small model. Same weights and layout as MOSS-TTS-Nano, so checkpoints stay interchangeable."""
import math, os, shutil, sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spk import ROOT, go_first
BASE=os.path.join(ROOT,"models","moss-tts-nano"); CODEC=os.path.join(ROOT,"models","moss-codec-nano")
PAD,SLOT,USLOT,ASTART,AEND,IMS,IME,PADT=1024,9,8,6,7,4,5,3; NQ=16; LANG={"en":"English","ja":"Japanese","zh":"Chinese"}

def load_net(path=BASE,dev="cuda"):
    if dev=="cuda": go_first()
    from transformers import AutoModelForCausalLM, AutoConfig
    cfg=AutoConfig.from_pretrained(BASE,trust_remote_code=True); cfg.attn_implementation="eager"; cfg.local_transformer_attn_implementation="eager"
    m=AutoModelForCausalLM.from_pretrained(BASE,config=cfg,trust_remote_code=True,torch_dtype=torch.float32)
    if path!=BASE:
        sd=torch.load(path,map_location="cpu",weights_only=True); r=m.load_state_dict({k:v.float() for k,v in sd.items()},strict=False); assert not r.unexpected_keys,r.unexpected_keys[:3]; m.tie_weights()
    return m.to(dev)
def state(m): return {k:v for k,v in m.state_dict().items() if "lm_head" not in k and "rotary" not in k}

class Tok:
    """Prompt layout used by the model, with mood in the Instruction field and the language named."""
    def __init__(s):
        import sentencepiece as spm
        s.sp=spm.SentencePieceProcessor(model_file=os.path.join(BASE,"tokenizer.model")); s.c={}
    def e(s,t):
        if t not in s.c or len(t)>60: s.c[t]=s.sp.encode(t)
        return s.c[t]
    def rows(s,text,lang=None,style=None,ref=None):
        """-> int array [T,17]"""
        a=[IMS]+s.e("user\n")+s.e("<user_inst>\n- Reference(s):\n"); f=f"\n- Instruction:\n{style or 'None'}\n- Tokens:\nNone\n- Quality:\nNone\n- Sound Event:\nNone\n- Ambient Sound:\nNone\n- Language:\n{LANG.get(lang,'None')}\n- Text:\n"
        z=s.e(f)+s.sp.encode(text)+s.e("\n</user_inst>")+[IME]+s.e("\n")+[IMS]+s.e("assistant\n")+[ASTART]
        if ref is None: ids=a+s.e("None")+z; r=np.full((len(ids),NQ+1),PAD,np.int64); r[:,0]=ids; return r
        n=len(ref); r=np.full((len(a)+2+n+len(z),NQ+1),PAD,np.int64); r[:len(a),0]=a; r[len(a),0]=ASTART; k=len(a)+1; r[k:k+n,0]=USLOT; r[k:k+n,1:]=ref; r[k+n,0]=AEND; r[k+n+1:,0]=z; return r

def embed(m,x):
    h=m.transformer.wte(x[...,0]); a=x[...,1:]; ok=a.ne(PAD); a=a.masked_fill(~ok,0)
    W=torch.stack([e.weight for e in m.audio_embeddings]); off=torch.arange(NQ,device=x.device)*1024      # one lookup for all 16 streams
    return h+(F.embedding(a+off,W.reshape(-1,W.shape[-1]))*ok[...,None]).sum(-2)
def rope(pos,dim=64,base=10000.0,dtype=torch.float32):
    f=1.0/(base**(torch.arange(0,dim,2,device=pos.device).float()/dim)); t=pos.float()[...,None]*f; return t.cos().repeat_interleave(2,-1).unsqueeze(-3).to(dtype),t.sin().repeat_interleave(2,-1).unsqueeze(-3).to(dtype)
def rot(x,c,s): return x*c+torch.stack((-x[...,1::2],x[...,::2]),-1).reshape_as(x)*s
def qkv(b,x):
    B,T,D=x.shape; q,k,v=b.attn.c_attn(b.ln_1(x)).view(B,T,3,12,D//12).permute(2,0,3,1,4); return q,k,v
def full(tr,x,drop=0.0):
    """Causal pass over right-padded sequences (padding is masked in the loss)."""
    c,s=rope(torch.arange(x.shape[1],device=x.device)[None],dtype=x.dtype if x.dtype!=torch.float32 else torch.float32)
    for b in tr.h:
        q,k,v=qkv(b,x); q,k=rot(q,c,s),rot(k,c,s); y=F.scaled_dot_product_attention(q,k,v,is_causal=True); y=b.attn.c_proj(y.transpose(1,2).reshape(x.shape)); x=x+(F.dropout(y,drop) if drop else y); y=b.mlp(b.ln_2(x)); x=x+(F.dropout(y,drop) if drop else y)
    return tr.ln_f(x)

def loss_fn(m,x,y0,w=None,drop=0.0,ls=0.0): return loss_mix(m,x,x,y0,w,drop,ls)
def loss_mix(m,xi,x,y0,w=None,drop=0.0,ls=0.0):
    """xi = model input, x = targets, both [B,T,17] right padded; y0 [B] = first target row. Returns weighted loss and per-stream losses."""
    B,T,_=x.shape; h=full(m.transformer,embed(m,xi[:,:-1]),drop); t=torch.arange(1,T,device=x.device)[None]; tgt=x[:,1:]; use=(t>=y0[:,None])&tgt[...,0].ne(PADT)
    h=h[use]; g=tgt[use]; isa=g[:,0].eq(SLOT); a=g[:,1:].masked_fill(g[:,1:].eq(PAD),0); W=torch.stack([e.weight for e in m.audio_embeddings]); off=torch.arange(NQ,device=x.device)*1024
    li=torch.cat((h[:,None],m.transformer.wte(g[:,:1]),F.embedding(a[:,:-1]+off[:-1],W.reshape(-1,W.shape[-1]))),1); o=full(m.local_transformer,li,0.0)
    lt=F.cross_entropy((o[:,0]@m.transformer.wte.weight.T).float(),g[:,0]); lo=torch.einsum("bqd,qvd->bqv",o[isa][:,1:],W.to(o.dtype)).float(); n=lo.shape[0]
    la=F.cross_entropy(lo.reshape(n*NQ,-1),g[isa][:,1:].reshape(-1),reduction="none",label_smoothing=ls).view(n,NQ).mean(0)
    w=torch.ones(NQ,device=x.device) if w is None else w; return (lt+32*(la*w).sum()/w.sum())/33*1.0,lt.detach(),la.detach()

def pick(l,temp,top_k,top_p,g=None):
    if temp<=0: return l.argmax(-1)
    l=l.float()/temp
    if top_k: l=l.masked_fill(l<l.topk(min(top_k,l.shape[-1]),-1).values[...,-1:],-1e9)
    if top_p and top_p<1:
        s,i=l.sort(-1,descending=True); p=s.softmax(-1); s=s.masked_fill(p.cumsum(-1)-p>top_p,-1e9); l=torch.full_like(l,-1e9).scatter(-1,i,s)
    return torch.multinomial(l.softmax(-1),1,generator=g)[:,0]

@torch.inference_mode()
def generate(m,prompts,maxf=260,temp=0.9,top_k=30,top_p=0.9,ttemp=1.0,rep=1.0,seed=0,fine=None,cfgs=None,dt=torch.bfloat16):
    """prompts: list of [T,17] arrays. Returns list of [frames,16] arrays. fine=(temp,top_k,top_p) for streams 2-16. Uses autocast for speed."""
    dev=m.transformer.wte.weight.device; B=len(prompts); L=max(map(len,prompts)); x=np.full((B,L,NQ+1),PAD,np.int64); x[:,:,0]=PADT; mask=torch.zeros(B,1,1,L+maxf,dtype=torch.bool,device=dev); ln=torch.tensor([len(p) for p in prompts],device=dev)
    for i,p in enumerate(prompts): x[i,L-len(p):]=p; mask[i,...,L-len(p):L]=True
    g=torch.Generator(dev).manual_seed(seed); x=torch.from_numpy(x).to(dev); ft,fk,fp=fine or (temp,top_k,top_p)
    H=len(m.transformer.h); K=torch.zeros(H,2,B,12,L+maxf,64,device=dev,dtype=dt); out=[]; end=torch.full((B,),-1,device=dev); hist=torch.zeros(B,NQ,1024,device=dev) if rep!=1 else None
    aw=torch.stack([e.weight for e in m.audio_embeddings]).to(dt)
    with torch.autocast("cuda",dt):
        h=embed(m,x).to(dt); pos=(torch.arange(L,device=dev)[None]-(L-ln)[:,None]).clamp_min(0); c,s=rope(pos,dtype=dt); cm=torch.ones(L,L,dtype=torch.bool,device=dev).tril()[None,None]&mask[...,:L]; cm=cm|torch.eye(L,dtype=torch.bool,device=dev)
        for j,b in enumerate(m.transformer.h):
            q,k,v=qkv(b,h); q,k=rot(q,c,s),rot(k,c,s); K[j,0,:,:,:L]=k; K[j,1,:,:,:L]=v; y=F.scaled_dot_product_attention(q,k,v,attn_mask=cm); h=h+b.attn.c_proj(y.transpose(1,2).reshape(h.shape)); h=h+b.mlp(b.ln_2(h))
        h=m.transformer.ln_f(h[:,-1:]); lb=m.local_transformer.h[0]; lc,ls_=rope(torch.arange(NQ+1,device=dev)[None],dtype=dt); LK=torch.zeros(2,B,12,NQ+1,64,device=dev,dtype=dt)
        def loc(e,i):                                                             # one step of the small per-frame network, with its own cache
            q,k,v=qkv(lb,e); q,k=rot(q,lc[...,i:i+1,:],ls_[...,i:i+1,:]),rot(k,lc[...,i:i+1,:],ls_[...,i:i+1,:]); LK[0,:,:,i:i+1]=k; LK[1,:,:,i:i+1]=v
            y=F.scaled_dot_product_attention(q,LK[0,:,:,:i+1],LK[1,:,:,:i+1]); e=e+lb.attn.c_proj(y.transpose(1,2).reshape(e.shape)); e=e+lb.mlp(lb.ln_2(e)); return m.local_transformer.ln_f(e)
        tw=m.transformer.wte.weight[[SLOT,AEND]].to(dt); slot=m.transformer.wte.weight[SLOT].to(dt)[None,None].expand(B,1,-1)
        for t in range(maxf):
            o=loc(h.to(dt),0)[:,0]; e=pick(o@tw.T,ttemp,0,1.0,g).eq(1); end=torch.where((end<0)&e,torch.full_like(end,t),end)
            if bool((end>=0).all()): break
            cur=slot; fr=[]
            for q_ in range(NQ):
                l=loc(cur.to(dt),q_+1)[:,0]@aw[q_].T
                if hist is not None: l=l.float(); l=torch.where(hist[:,q_]>0,torch.where(l>0,l/rep,l*rep),l)
                a=pick(l,*((temp,top_k,top_p) if q_==0 else (ft,fk,fp)),g); fr.append(a); cur=aw[q_][a][:,None]
            fr=torch.stack(fr,1); out.append(fr); 
            if hist is not None: hist=hist*0.0 if t%25==0 else hist; hist[torch.arange(B,device=dev)[:,None],torch.arange(NQ,device=dev)[None],fr]=1
            h=(slot[:,0]+aw[torch.arange(NQ,device=dev)[None],fr].sum(1))[:,None]; p=L+t; mask[...,p]=True; c,s=rope((ln+t)[:,None],dtype=dt)
            for j,b in enumerate(m.transformer.h):
                q,k,v=qkv(b,h.to(dt)); q,k=rot(q,c,s),rot(k,c,s); K[j,0,:,:,p:p+1]=k; K[j,1,:,:,p:p+1]=v; y=F.scaled_dot_product_attention(q,K[j,0,:,:,:p+1],K[j,1,:,:,:p+1],attn_mask=mask[...,:p+1]); h=h+b.attn.c_proj(y.transpose(1,2).reshape(h.shape)); h=h+b.mlp(b.ln_2(h))
            h=m.transformer.ln_f(h)
    if not out: return [np.zeros((0,NQ),np.int64)]*B
    O=torch.stack(out,1).cpu().numpy(); end=end.cpu().numpy(); return [O[i,:(end[i] if end[i]>=0 else len(out))] for i in range(B)]

class Codec:
    def __init__(s,dev="cuda",weights=None):
        from transformers import AutoModel
        s.m=AutoModel.from_pretrained(CODEC,trust_remote_code=True).to(dev).eval(); s.dev=dev
        if weights: s.m.load_state_dict(torch.load(weights,map_location=dev,weights_only=True),strict=False)
    @torch.inference_mode()
    def enc(s,wavs,bs=16):
        """list of 48 kHz mono arrays -> list of [frames,16]"""
        o=[None]*len(wavs); ix=sorted(range(len(wavs)),key=lambda i:len(wavs[i]))
        for a in range(0,len(ix),bs):
            b=ix[a:a+bs]; e=s.m.batch_encode([torch.from_numpy(np.pad(np.asarray(wavs[i],np.float32),(0,-len(wavs[i])%3840)))[None].repeat(2,1).to(s.dev) for i in b])
            for j,i in enumerate(b): o[i]=e.audio_codes[:,j,:int(e.audio_codes_lengths[j])].T.cpu().numpy().astype(np.int16)
        return o
    @torch.inference_mode()
    def dec(s,codes,bs=16):
        o=[None]*len(codes); ix=sorted(range(len(codes)),key=lambda i:len(codes[i]))
        for a in range(0,len(ix),bs):
            b=[i for i in ix[a:a+bs] if len(codes[i])]
            if not b: continue
            d=s.m.batch_decode([torch.from_numpy(np.asarray(codes[i],np.int64)).T.to(s.dev) for i in b]); ln=d.audio_lengths if getattr(d,"audio_lengths",None) is not None else None
            for j,i in enumerate(b): o[i]=d.audio[j].float().mean(0)[:(int(ln[j]) if ln is not None else len(codes[i])*3840)].cpu().numpy()
        return [w if w is not None else np.zeros(480,np.float32) for w in o]
