"""Build the compact phone/laptop version of the small model: one graph that takes the previous rows and returns the next frame of 16 sound codes.
usage: onnx_build.py ckpt|base out.onnx [--mix best|mid|small] [--calib work/train.pt] [--check work/real.pt]
best 125 MB, mid 101 MB, small 85 MB. --calib: lines (from prep.py) that decide the rounding; mid and small need it. --check: other lines to compare with full precision."""
import argparse, os, sys, numpy as np, onnx
from onnx import helper as H, TensorProto as TP, numpy_helper as NH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shrink import gptq, half, layout, prepare, sequences
MS="com.microsoft"

class B:
    def __init__(s): s.n=[]; s.i={}; s.c=0; s.d=set()
    def init(s,name,a):
        if name not in s.i: s.i[name]=NH.from_array(np.array(a,order="C",copy=True),name)
        return name
    def op(s,t,inp,out=1,dom="",**k):
        s.c+=1; o=[f"t{s.c}_{j}" for j in range(out)] if isinstance(out,int) else out; s.n.append(H.make_node(t,inp,o,name=f"n{s.c}_{t}",domain=dom,**k)); return o[0] if len(o)==1 else o
    def k(s,v,t=np.int64): v=np.asarray(v,t); return s.init("c_%s_%s_%s"%(v.dtype,"x".join(map(str,v.shape)),"_".join(map(str,v.ravel()[:12]))),v)

def plan(mix):
    """which matrices get 4 bits instead of 8; the first layer and most of the per-frame network are too sensitive"""
    def f(k):
        if mix=="best": return 8
        if k.startswith("local_"): return 4 if k.endswith("fc_out") else 8
        return 4 if ".h.0." not in k and (mix=="small" or k.endswith(("c_attn","fc_out"))) else 8
    return f

def build(ready,out,maxlen=768,topk=50,test=False):
    """ready: from shrink.prepare(). test: the graph also takes the true codes ("forced") and returns every score ("logits")."""
    import torch
    g=B(); D=768; bs=32; sd,Z=ready; f=lambda k: sd[k].float().numpy()
    def mat(x,name,bits,q,s,bias=None):
        i=[x,g.init(name+".q",q),half(g,name+".s",s)]
        if bias is not None: i+=["","",g.init(name+".b",bias)]
        return g.op("MatMulNBits",i,dom=MS,K=q.shape[1]*bs,N=len(q),bits=bits,block_size=bs,accuracy_level=4)
    def lin(x,name): b,q,s,bias=Z[name]; return mat(x,name,b,q,s,bias)
    def ln(x,name): return g.op("LayerNormalization",[x,g.init(name+".w",f(name+".weight")),g.init(name+".lb",f(name+".bias"))],axis=-1,epsilon=1e-5)
    p=np.arange(maxlen)[:,None]/(10000.0**(np.arange(0,64,2)/64))[None]; cos,sin=g.init("cos",np.cos(p).astype(np.float32)),g.init("sin",np.sin(p).astype(np.float32))
    def block(x,name,pk,pv,sl,tl,outn=None,cut=False):
        o=g.op("GroupQueryAttention",[lin(ln(x,name+".ln_1"),name+".attn.c_attn"),"","",pk,pv,sl,tl,cos,sin],out=(["ga%d"%g.c]+outn) if outn else 3,dom=MS,num_heads=12,kv_num_heads=12,do_rotary=1,rotary_interleaved=1); y=o[0]
        if cut: x,y=[g.op("Gather",[z,g.k([-1])],axis=1) for z in (x,y)]       # last layer: only the newest row is needed from here on
        x=g.op("Add",[x,lin(y,name+".attn.c_proj")]); y=lin(ln(x,name+".ln_2"),name+".mlp.fc_in"); y=g.op("FastGelu",[y],dom=MS); return g.op("Add",[x,lin(y,name+".mlp.fc_out")]),o[1],o[2]
    # shared table: words, then the 16 sound streams (the very numbers of the 16 output heads, stored once), then one all-zero row for padding
    wte=f("transformer.wte.weight"); V=len(wte); nb=D//bs; plain=lambda W: layout(*gptq(torch.from_numpy(W).T,None,8,bs),8,bs); q,s=plain(wte); hq=[plain(f(f"audio_embeddings.{q_}.weight")) for q_ in range(16)]
    g.op("Concat",[g.init("words.q",q.reshape(V,D))]+[g.op("Reshape",[g.init(f"head{i}.q",a),g.k([1024,D])]) for i,(a,_) in enumerate(hq)]+[g.init("zero.q",np.full((1,D),128,np.uint8))],out=["emb"],axis=0)
    g.op("Concat",[g.op("Reshape",[half(g,"words.s",s),g.k([V,nb,1])])]+[g.op("Reshape",[half(g,f"head{i}.s",a),g.k([1024,nb,1])]) for i,(_,a) in enumerate(hq)]+[g.init("zero.s",np.zeros((1,nb,1),np.float32))],out=["emb_s"],axis=0)
    def look(ids,shape): x=g.op("Sub",[g.op("Cast",[g.op("Gather",["emb",ids],axis=0)],to=TP.FLOAT),g.k(128,np.float32)]); return g.op("Reshape",[g.op("Mul",[g.op("Reshape",[x,g.k([-1,nb,bs])]),g.op("Reshape",[g.op("Gather",["emb_s",ids],axis=0),g.k([-1,nb,1])])]),g.k(shape)])
    offs=g.init("offs",np.array([0]+[V+1024*q for q in range(16)],np.int64)); isp=g.op("Equal",["rows",g.k(1024)]); aud=g.init("audcol",np.array([False]+[True]*16)); isp=g.op("And",[isp,aud]); ids=g.op("Where",[isp,g.k(V+16*1024),g.op("Add",["rows",offs])])
    x=g.op("ReduceSum",[look(ids,[1,-1,17,D]),g.k([2])],keepdims=0)
    n=1+max(int(k.split(".")[2]) for k in sd if k.startswith("transformer.h."))
    for j in range(n): x,_,_=block(x,f"transformer.h.{j}",f"pk{j}",f"pv{j}","last_index","total_len",[f"nk{j}",f"nv{j}"],j==n-1)
    h=ln(x,"transformer.ln_f")                                                                          # [1,1,768]
    # ---- the per-frame network, unrolled for its 17 steps; the first two inputs are known in advance and go together
    codes=[]; scores=[]; tq,pq,nq=[g.op("Split",[z],16,axis=0,num_outputs=16) for z in ("temps","top_ps","noise")]
    cur=g.op("Concat",[h,look(g.init("slotid",np.array([[9]],np.int64)),[1,1,D])],axis=1); pk=pv=""
    for q in range(16):
        o,pk,pv=block(cur,"local_transformer.h.0",pk,pv,g.init(f"li{q}",np.array([q+1],np.int32)),g.init(f"lt{q}",np.array(q+2,np.int32))); o=ln(o,"local_transformer.ln_f")
        if q==0: st,o=g.op("Split",[o],2,axis=1,num_outputs=2); g.op("Reshape",[g.op("MatMul",[st,g.init("stopw",wte[[9,7]].T.copy())]),g.k([2])],out=["stop_logits"])
        l=mat(o,f"head{q}",8,*hq[q]); scores.append(l); v,ix=g.op("TopK",[l,g.k([topk])],out=2,axis=-1); v=g.op("Div",[v,tq[q]]); cs=g.op("CumSum",[g.op("Softmax",[v],axis=-1),g.k(2)],exclusive=1)
        a=g.op("ArgMax",[g.op("Add",[g.op("Where",[g.op("Greater",[cs,pq[q]]),g.k(-1e9,np.float32),v]),nq[q]])],axis=-1,keepdims=1); c=g.op("Squeeze",[g.op("GatherElements",[ix,a],axis=-1),g.k([-1])]); codes.append(c)
        if q<15: cur=look(g.op("Add",[g.op("Reshape",[g.op("Gather",["forced",g.k([q])],axis=0),g.k([1,1])]) if test else c,g.k(V+1024*q)]),[1,1,D])
    g.op("Reshape",[g.op("Concat",codes,axis=0),g.k([16])],out=["codes"]); vi=H.make_tensor_value_info
    if test: g.op("Reshape",[g.op("Concat",scores,axis=0),g.k([16,1024])],out=["logits"])
    I=[vi("rows",TP.INT64,[1,"T",17]),vi("last_index",TP.INT32,[1]),vi("total_len",TP.INT32,[]),vi("noise",TP.FLOAT,[16,topk]),vi("temps",TP.FLOAT,[16]),vi("top_ps",TP.FLOAT,[16])]+[vi(f"p{c}{j}",TP.FLOAT,[1,12,"M",64]) for j in range(n) for c in "kv"]+([vi("forced",TP.INT64,[16])] if test else [])
    O=[vi("codes",TP.INT64,[16]),vi("stop_logits",TP.FLOAT,[2])]+[vi(f"n{c}{j}",TP.FLOAT,[1,12,"M",64]) for j in range(n) for c in "kv"]+([vi("logits",TP.FLOAT,[16,1024])] if test else [])
    m=H.make_model(H.make_graph(g.n,"capricorn",I,O,list(g.i.values())),opset_imports=[H.make_opsetid("",18),H.make_opsetid(MS,1)],producer_name="capricorn"); m.ir_version=10
    for k,v in dict(layers=n,maxlen=maxlen,topk=topk).items(): e=m.metadata_props.add(); e.key=k; e.value=str(v)
    onnx.save(m,out); return os.path.getsize(out)/1e6

class Run:
    def __init__(s,path,threads=4):
        import onnxruntime as ort
        o=ort.SessionOptions(); o.intra_op_num_threads=threads; o.inter_op_num_threads=1; o.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL; s.ort=ort; s.s=ort.InferenceSession(path,o,providers=["CPUExecutionProvider"]); md=s.s.get_modelmeta().custom_metadata_map; s.L,s.M,s.K=int(md["layers"]),int(md["maxlen"]),int(md["topk"]); s.reset()
    def reset(s): s.kv=[s.ort.OrtValue.ortvalue_from_numpy(np.zeros((1,12,s.M,64),np.float32)) for _ in range(2*s.L)]; s.n=0
    def step(s,rows,temps,top_ps,rng,forced=None):
        T=rows.shape[1]; s.n+=T; b=s.s.io_binding(); u=rng.random((16,s.K),dtype=np.float32); fd=dict(rows=rows,last_index=np.array([s.n-1],np.int32),total_len=np.array(s.n,np.int32),noise=-np.log(-np.log(u*.999998+1e-6)),temps=temps,top_ps=top_ps)
        if forced is not None: fd["forced"]=forced
        for k,v in fd.items(): b.bind_cpu_input(k,v)
        for j in range(s.L):
            for c,z in (("k",0),("v",1)): q=s.kv[2*j+z]; b.bind_ortvalue_input(f"p{c}{j}",q); b.bind_ortvalue_output(f"n{c}{j}",q)
        k=2 if forced is None else 3; [b.bind_output(x) for x in ("codes","stop_logits","logits")[:k]]; s.s.run_with_iobinding(b); return tuple(x.numpy() for x in b.get_outputs()[-k:])

def check(m,path,seqs,threads=4):
    """Real lines, one frame at a time, always continuing with the true codes. Prints how far the scores are from full precision."""
    import torch,time; from net import embed,full,SLOT,AEND
    R=Run(path,threads); K=[];S=[];A=[];t_=[]; o1=np.ones(16,np.float32); rng=np.random.default_rng(0); lsm=lambda x: torch.log_softmax(torch.as_tensor(x),-1); W=torch.stack([e.weight for e in m.audio_embeddings]); kl=lambda a,b: (a.exp()*(a-b)).sum(-1)
    with torch.inference_mode():
        for r,p in seqs:
            c=torch.from_numpy(r[p:,1:].copy()); c[-1]=c[-2]; h=full(m.transformer,embed(m,torch.from_numpy(r)[None,:-1]))[0,p-1:]
            e=W[torch.arange(15)[None],c[:,:15]]; o=full(m.local_transformer,torch.cat((h[:,None],m.transformer.wte.weight[SLOT].expand(len(h),1,-1),e),1)); lp=lsm(torch.einsum("bqd,qvd->bqv",o[:,1:],W)); ls=lsm(o[:,0]@m.transformer.wte.weight[[SLOT,AEND]].T); R.n=0
            for i in range(len(c)):
                t=time.perf_counter(); _,s,l=R.step(r[None,:p] if i==0 else r[None,p+i-1:p+i],o1,o1,rng,c[i].numpy()); t_+=[time.perf_counter()-t] if i else []; S.append(kl(ls[i],lsm(s)))
                if i<len(c)-1: K.append(kl(lp[i],lsm(l))); A.append((lp[i].argmax(-1)==torch.from_numpy(l).argmax(-1)).float())
    K=torch.stack(K).mean(0); print("difference from full precision over %d frames (KL divergence, nats): mean %.4f, worst stream %.4f (#%d), stop decision %.5f; same first choice %.2f; %.1f ms per frame with %d threads"%(len(A),K.mean(),K.max(),K.argmax()+1,torch.stack(S).mean(),torch.stack(A).mean(),np.median(t_)*1000,threads)); print("per stream"," ".join("%.4f"%x for x in K))

if __name__=="__main__":
    a=argparse.ArgumentParser(); a.add_argument("ckpt"); a.add_argument("out"); a.add_argument("--mix",default="best",choices=["best","mid","small"]); a.add_argument("--calib"); a.add_argument("--lines",type=int,default=100); a.add_argument("--check"); a.add_argument("--threads",type=int,default=4); a=a.parse_args()
    import torch; from net import *
    if a.mix!="best" and not a.calib: sys.exit("4-bit parts need real lines to choose the rounding: add --calib work/train.pt")
    torch.set_num_threads(a.threads); m=load_net(BASE if a.ckpt=="base" else a.ckpt,"cpu").eval(); ready=prepare(state(m),plan(a.mix),sequences(a.calib,a.lines) if a.calib else None); print("size %.0f MB"%build(ready,a.out),flush=True)
    if a.check: t=a.out+".test"; build(ready,t,test=True); del ready; check(m,t,sequences(a.check,20,1),a.threads); os.remove(t)
