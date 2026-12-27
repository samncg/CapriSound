"""Build the streaming sound decoder for phone/laptop: codes in, 48 kHz mono sound out, with a short memory so it never slows down.
usage: onnx_codec.py tuned.pt|base out.onnx [--bits 10,9,8]
The three numbers are bits per weight in the file: stages 1-3, first layer and edges of stage 4, rest of stage 4. It computes with ordinary floats, which is also the fastest way for a net this small."""
import argparse, os, sys, numpy as np, onnx, torch
from onnx import helper as H, TensorProto as TP
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_build import B, MS
from shrink import half, packed
from codec_ft import CTX, stages

def build(codec,out,bits=(10,9,8),bs=128,ctx=CTX):
    g=B(); n_=lambda p: p.detach().float().cpu().numpy(); ctx=list(ctx)
    def lin(x,name,L):
        b=12 if name=="s0.in" else bits[0] if name[:2]!="s3" else bits[1] if name[3:] in ("in","outp") or name[3:5]=="l0" else bits[2]     # rounding in the early stages adds most of the error; the very first matrix is small and matters more than any other
        y=g.op("MatMul",[x,packed(g,name,n_(L.weight).T,b,64 if name=="s0.in" else bs)]); return y if L.bias is None else g.op("Add",[y,g.init(name+".b",n_(L.bias))])
    def ln(x,name,L): return g.op("LayerNormalization",[x,g.init(name+".w",n_(L.weight)),g.init(name+".lb",n_(L.bias))],axis=-1,epsilon=float(L.eps))
    # codes -> latent: every codebook vector and projection is linear, so fold them into one small table and one matrix
    Q=codec.quantizer; qs=list(Q.quantizers); cb=np.stack([n_(q.codebook.weight) for q in qs]); d=cb.shape[-1]
    with torch.no_grad():
        dev=qs[0].codebook.weight.device; z0=Q.decode_codes(torch.zeros(16,1,1,dtype=torch.long,device=dev)).float()[0,:,0]
        def f(v): x=sum(q.out_proj(v[i][None,:,None].float()) for i,q in enumerate(qs)); return Q.output_proj(x).float()[0,:,0] if hasattr(Q,"output_proj") else x[0,:,0]
        O=[torch.zeros(d,device=dev) for _ in qs]; b0=f(O); M=[]
        for i in range(16):
            for j in range(d): e=[o.clone() for o in O]; e[i][j]=1.; M.append((f(e)-b0).cpu().numpy())
    M=np.stack(M).astype(np.float32); chk=sum(cb[i][0]@M[i*d:(i+1)*d] for i in range(16))+b0.cpu().numpy(); print("latent table error %.6f"%np.abs(chk-z0.cpu().numpy()).max())
    ids=g.op("Add",["codes",g.init("cofs",np.arange(16,dtype=np.int64)*1024)]); x=g.op("Reshape",[g.op("Gather",[half(g,"cb",cb.reshape(-1,d)),ids],axis=0),g.k([1,-1,16*d])]); x=g.op("Add",[g.op("MatMul",[x,half(g,"latM",M)]),g.init("latb",b0.cpu().numpy())])     # [1,F,768]
    S,last=stages(codec); rate=1; k=0; I=[H.make_tensor_value_info("codes",TP.INT64,["F",16]),H.make_tensor_value_info("pos",TP.INT64,[])]; O=[]; F=g.op("Gather",[g.op("Shape",["codes"]),g.k(0)],axis=0)
    for si,((h,pt),cx) in enumerate(zip(S,ctx)):
        rate*=h; ly=pt.transformer.layers; D=ly[0].norm1.weight.shape[0]; Hd=ly[0].self_attn.num_heads; hd=D//Hd
        dh=pt.input_proj.weight.shape[1]; x=g.op("Reshape",[x,g.k([1,-1,dh,h])]); x=g.op("Transpose",[x],perm=[0,1,3,2]); x=g.op("Reshape",[x,g.k([1,-1,dh])]); x=lin(x,f"s{si}.in",pt.input_proj)     # channel-first patches -> longer sequence
        # places are counted from the start of the memory: slot j holds position pos*rate-cx+j, the new ones sit in slots cx..cx+T-1
        T=g.op("Mul",[F,g.k(rate)]); kl=g.op("Add",[T,g.k(cx)]); kj=g.op("Range",[g.k(0),kl,g.k(1)]); ab=g.op("Add",[kj,g.op("Sub",[g.op("Mul",["pos",g.k(rate)]),g.k(cx)])]); fr=g.init(f"invf{hd}",(1.0/(10000.0**(np.arange(0,hd,2)/hd))).astype(np.float32)[None]); th=g.op("MatMul",[g.op("Unsqueeze",[g.op("Cast",[ab],to=TP.FLOAT),g.k([1])]),fr]); c,s=g.op("Cos",[th]),g.op("Sin",[th])
        dl=g.op("Sub",[g.op("Unsqueeze",[g.op("Slice",[kj,g.k([cx]),g.k([2**31]),g.k([0])]),g.k([1])]),g.op("Unsqueeze",[kj,g.k([0])])]); ok=g.op("And",[g.op("Less",[dl,g.k(cx)]),g.op("GreaterOrEqual",[ab,g.k(0)])]); bias=g.op("Unsqueeze",[g.op("Where",[ok,g.k(0.,np.float32),g.k(-1e9,np.float32)]),g.k([0,1])]); tl=g.op("Cast",[kl],to=TP.INT32); sl=g.op("Reshape",[g.op("Sub",[tl,g.k(1,np.int32)]),g.k([1])])
        for li,L in enumerate(ly):
            nm=f"s{si}.l{li}"; y=lin(ln(x,nm+".n1",L.norm1),nm+".qkv",L.self_attn.in_proj); y,K,V=g.op("GroupQueryAttention",[y,"","",f"ck{k}",f"cv{k}",sl,tl,c,s,"",bias],out=3,dom=MS,num_heads=Hd,kv_num_heads=Hd,do_rotary=1,rotary_interleaved=1)
            for a_,z in (("k",K),("v",V)): g.op("Slice",[z,g.k([-cx]),g.k([2**31]),g.k([2])],out=[f"o{a_}{k}"]); I.append(H.make_tensor_value_info(f"c{a_}{k}",TP.FLOAT,[1,Hd,cx,hd])); O.append(H.make_tensor_value_info(f"o{a_}{k}",TP.FLOAT,[1,Hd,cx,hd]))
            y=lin(y,nm+".out",L.self_attn.out_proj); sc=lambda z,q_: g.op("Mul",[z,g.init(q_[0],n_(q_[1].scale))]); x=g.op("Add",[x,sc(y,(nm+".ls1",L.layer_scale_1))]); y=lin(ln(x,nm+".n2",L.norm2),nm+".f1",L.ffn[0]); y=g.op("Gelu",[y],dom=MS); x=g.op("Add",[x,sc(lin(y,nm+".f2",L.ffn[2]),(nm+".ls2",L.layer_scale_2))]); k+=1
        x=lin(x,f"s{si}.outp",pt.output_proj)
    x=g.op("ReduceMean",[g.op("Reshape",[x,g.k([-1,2])]),g.k([1])],keepdims=0); g.op("Clip",[x,g.k(-1.,np.float32),g.k(1.,np.float32)],out=["audio"])
    m=H.make_model(H.make_graph(g.n,"capricorn_sound",I,[H.make_tensor_value_info("audio",TP.FLOAT,["N"])]+O,list(g.i.values())),opset_imports=[H.make_opsetid("",18),H.make_opsetid(MS,1)],producer_name="capricorn"); m.ir_version=10; onnx.save(m,out); return os.path.getsize(out)/1e6

class Dec:
    def __init__(s,path,threads=2):
        import onnxruntime as ort
        o=ort.SessionOptions(); o.intra_op_num_threads=threads; o.log_severity_level=3; s.s=ort.InferenceSession(path,o,providers=["CPUExecutionProvider"]); s.names=[(i.name,i.shape) for i in s.s.get_inputs()[2:]]; s.reset()
    def reset(s): s.st={n:np.zeros(sh,np.float32) for n,sh in s.names}; s.p=0
    def __call__(s,codes): r=s.s.run(None,dict(codes=np.asarray(codes,np.int64),pos=np.array(s.p,np.int64),**s.st)); s.p+=len(codes); s.st={n:v for (n,_),v in zip(s.names,r[1:])}; return r[0]

if __name__=="__main__":
    import time; from net import Codec; from codec_ft import decode; from spk import ROOT
    a=argparse.ArgumentParser(); a.add_argument("tuned"); a.add_argument("out"); a.add_argument("--bits",type=lambda t:tuple(map(int,t.split(","))),default=(10,9,8)); a.add_argument("--threads",type=int,default=4); a.add_argument("--check",help="file from prep.py or prep_real.py: lines to compare on"); a=a.parse_args()
    torch.set_num_threads(a.threads); C=Codec("cpu",None if a.tuned=="base" else a.tuned).m.float(); print("size %.1f MB"%build(C,a.out,a.bits)); D=Dec(a.out,a.threads); db=lambda y,o: 10*np.log10((y**2).mean()/((y-o)**2).mean())
    X=[torch.as_tensor(d["codes"]).long() for d in torch.load(a.check,weights_only=False)[:20]] if a.check else [x.long() for x in torch.load(os.path.join(ROOT,"ref_codes.pt"),weights_only=False).values()]; R=[]
    for c in X:
        with torch.no_grad(): y=decode(C,C.quantizer.decode_codes(c.T[:,None]).float())[0].mean(0).numpy()
        r=[]
        for k in (1,5): D.reset(); t=time.perf_counter(); o=np.concatenate([D(c[i:i+k].numpy()) for i in range(0,len(c),k)]); r+=[db(y,o),(time.perf_counter()-t)/len(c)*1000]
        R.append(r)
    R=np.array(R); print("%d lines of real codes, match to full precision: %.1f dB on average, worst line %.1f (5 frames at a time: %.1f, %.1f); %.1f / %.1f ms per 80 ms frame with %d threads"%(len(X),R[:,0].mean(),R[:,0].min(),R[:,2].mean(),R[:,2].min(),R[:,1].min(),R[:,3].min(),a.threads))
