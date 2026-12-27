"""One self-contained listening page: rows of clips under neutral names; the user marks which rows sound like one person and like the friend.
usage: mk_listen.py out.html rows.json   rows.json: {"name": [[language, file], ...], ...}   the key goes to rows_key.json (sound is inside the page; nothing is sent anywhere)"""
import base64, io, json, os, random, sys, numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import refs as RF
out, rj = sys.argv[1:3]; Q = json.load(open(rj, encoding="utf-8")); sets = list(Q); random.Random(rj).shuffle(sets)
def b64(x, s):
    if x.ndim > 1: x = x.mean(1)
    x = x * min(.12 / max(1e-4, np.sqrt(np.mean(x[np.abs(x) > .01] ** 2))), .97 / np.abs(x).max()); b = io.BytesIO(); sf.write(b, x, s, format="MP3"); return "data:audio/mpeg;base64," + base64.b64encode(b.getvalue()).decode()
C = RF.clips(); real = [b64(*sf.read(C[k]["path"], dtype="float32")) for k in (28, 29, 9, 55)]; N = dict(en="English", ja="Japanese", zh="Chinese"); rows = []
for i, s in enumerate(sets): rows.append(dict(n=chr(65 + i), c=[dict(l=N[l], a=b64(*sf.read(p, dtype="float32"))) for l, p in Q[s]]))
json.dump({chr(65 + i): s for i, s in enumerate(sets)}, open(rj.replace(".json", "_key.json"), "w"))
H = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Capricorn listening test</title>
<style>body{font:16px/1.5 system-ui,sans-serif;max-width:760px;margin:0 auto;padding:20px 16px 60px;background:#fff;color:#1c1c1c}h1{font-size:22px;margin:0 0 8px}h2{font-size:17px;margin:0 0 8px}section{border-top:1px solid #ccc;padding:16px 0}.p{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px}button{font:inherit;padding:8px 12px;border:1px solid #888;border-radius:6px;background:#f4f4f4;color:inherit;cursor:pointer;min-height:44px}button.on{background:#1f4f8f;border-color:#1f4f8f;color:#fff}label{margin-right:14px;display:inline-block;padding:4px 0}fieldset{border:0;padding:0;margin:4px 0}legend{padding:0;float:left;width:210px}textarea{width:100%;height:110px;font:14px ui-monospace,monospace;box-sizing:border-box}
@media(max-width:560px){legend{float:none;width:auto}}@media(prefers-color-scheme:dark){body{background:#161616;color:#eee}button,textarea{background:#262626;color:#eee}section{border-color:#444}}</style>
<h1>Which row sounds like one person?</h1><p>Each row has six clips: two English, two Japanese, two Chinese. Play a row from start to end, then answer the two questions. At the end, copy the result to Claude.</p><section><h2>Your friend, real recordings</h2><div class="p" id="real"></div></section><div id="rows"></div>
<section><h2>Result</h2><textarea id="out" readonly aria-label="Result"></textarea><p><button id="copy">Copy result</button></p></section>
<script>const D=@D@;let cur=null,q=[];const el=(t,x)=>{const e=document.createElement(t);if(x)e.textContent=x;return e};
function stop(){q=[];if(cur){cur.a.pause();cur.b.classList.remove('on');cur=null}}
function play(l){stop();q=l.slice();next()}function next(){if(!q.length)return;const[s,b]=q.shift(),a=new Audio(s);cur={a,b};b.classList.add('on');a.onended=()=>{b.classList.remove('on');cur=null;setTimeout(next,250)};a.play()}
function strip(p,c){const L=[];const all=el('button','Play all');p.append(all);c.forEach(([s,t])=>{const b=el('button',t);L.push([s,b]);b.onclick=()=>{if(cur&&cur.b===b)stop();else play([[s,b]])};p.append(b)});all.onclick=()=>play(L)}
strip(document.getElementById('real'),D.real.map((s,i)=>[s,'Real '+(i+1)]));const A={};
D.rows.forEach(r=>{const s=el('section');s.append(el('h2','Row '+r.n));const p=el('div');p.className='p';strip(p,r.c.map((c,i)=>[c.a,(i+1)+' '+c.l]));s.append(p);[['one','One person?'],['her','Like your friend?']].forEach(([k,t])=>{const f=el('fieldset');f.append(el('legend',t));['yes','mostly','no'].forEach(v=>{const l=el('label'),i=el('input');i.type='radio';i.name=r.n+k;i.onchange=()=>{(A[r.n]=A[r.n]||{})[k]=v;show()};l.append(i,' '+v);f.append(l)});s.append(f)});document.getElementById('rows').append(s)});
function show(){document.getElementById('out').value=D.rows.map(r=>r.n+': one person '+((A[r.n]||{}).one||'-')+', like friend '+((A[r.n]||{}).her||'-')).join('\\n')}show();
document.getElementById('copy').onclick=async()=>{const o=document.getElementById('out');try{await navigator.clipboard.writeText(o.value)}catch(e){o.select();document.execCommand('copy')}document.getElementById('copy').textContent='Copied'};</script></html>"""
open(out, "w", encoding="utf-8").write(H.replace("@D@", json.dumps(dict(real=real, rows=rows)))); print(len(rows), "rows,", [len(r["c"]) for r in rows], "clips,", os.path.getsize(out) // 1000, "kB")
