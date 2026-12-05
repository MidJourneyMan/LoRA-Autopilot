"""Interactive image inspector for the run page (report.html). Plain HTML/CSS/JS, no internet.

- Stage: base model vs a checkpoint, synced hover zoom (wheel = zoom level),
  three modes: side by side, wipe, flicker.
- Checkpoint scrubber + filmstrip (left/right keys), prompt chips (up/down), seeds.
- Scores and vision ratings of the shown checkpoint.
- Matrix: every prompt x checkpoint, click to inspect.
- Lightbox for any image with data-zoom: wheel zoom at cursor, drag to pan, arrows.
"""

import json
import re
from pathlib import Path

from PIL import Image, ImageOps

from autopilot import evaluate

NAME_RE = re.compile(r"^s(\d+\.\d\d)_(.+)_(\d+)\.png$")


def _thumb(src: Path, dst: Path, size: int = 384) -> None:
    try:
        if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
            return
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((size, size))
            dst.parent.mkdir(parents=True, exist_ok=True)
            im.save(dst, quality=86)
    except Exception:
        pass


def thumb_for(run_dir: Path, src: Path) -> str:
    """Make (if needed) a small JPEG of src under run_dir/thumbs and return its relative path."""
    rel = src.relative_to(run_dir)
    dst = run_dir / "thumbs" / rel.with_suffix(".jpg")
    _thumb(src, dst)
    return dst.relative_to(run_dir).as_posix()


def collect(run_dir: Path, state: dict) -> dict | None:
    rd = evaluate.render_dir(run_dir)
    if not rd.exists():
        return None
    have, strengths = [], set()
    cols = sorted(p.name for p in rd.iterdir() if p.is_dir() and p.name.startswith("step_"))
    for folder in ["baseline", *cols]:
        for f in sorted((rd / folder).glob("*.png")):
            m = NAME_RE.match(f.name)
            if not m:
                continue
            thumb_for(run_dir, f)
            have.append(f"{folder}|{m.group(1)}|{m.group(2)}|{m.group(3)}")
            if folder != "baseline":
                strengths.add(m.group(1))
    if not have:
        return None
    pick = state.get("pick") or {}
    scores = state.get("scores") or {}
    judge = state.get("vision_judgement") or {}
    info = {}
    for st_key, sc in scores.items():
        for r in sc.get("checkpoints", []):
            info.setdefault(r["id"], {}).setdefault(st_key, {}).update(
                {k: r.get(k) for k in ("likeness_gain", "adherence_change", "leak_gain", "score")})
        if sc.get("suggested"):
            info.setdefault(sc["suggested"], {}).setdefault(st_key, {})["suggested"] = True
    for st_key, rows in judge.items():
        for r in rows:
            info.setdefault(r["checkpoint"], {}).setdefault(st_key, {}).update(
                {"v_" + k: r.get(k) for k in ("match", "prompts", "artifacts", "no_trigger", "note")})
    return {
        "root": rd.relative_to(run_dir).as_posix(),
        "thumbs": ("thumbs/" + rd.relative_to(run_dir).as_posix()),
        "prompts": [{"id": p["id"], "text": p["text"], "kind": p["kind"]} for p in evaluate.prompts_for(state)],
        "seeds": evaluate.seeds_for(state),
        "cols": cols,
        "strengths": sorted(strengths, key=float, reverse=True) or ["1.00"],
        "have": have,
        "pick": {"checkpoint": pick.get("checkpoint"), "strength": f"{pick.get('strength', 1.0):.2f}"} if pick else None,
        "info": info,
    }


CSS = """
.insp{user-select:none}
.insp .bar2{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:8px 0}
.insp .chip{border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:99px;padding:4px 11px;font:13px system-ui;cursor:pointer}
.insp .chip.on{background:var(--acc);border-color:var(--acc);color:#0e0f12}
.insp .chip.leak{border-style:dashed}
.insp .lab{color:var(--mid);font-size:12px;margin-right:4px;min-width:64px}
.insp .stage{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:10px}
.insp .stage.one{grid-template-columns:1fr;max-width:760px;margin-left:auto;margin-right:auto}
.insp .pane{position:relative;overflow:hidden;border-radius:8px;border:1px solid var(--line);background:#000;cursor:zoom-in;aspect-ratio:1/1}
.insp .pane img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;transition:transform .06s linear;will-change:transform}
.insp .pane .clip{position:absolute;inset:0;overflow:hidden}
.insp .pane .line{position:absolute;top:0;bottom:0;width:2px;background:#fff;box-shadow:0 0 6px #000;pointer-events:none}
.insp .pane .lbl{position:absolute;left:8px;top:8px;background:#000a;padding:2px 8px;border-radius:6px;font-size:12px;pointer-events:none;z-index:3}
.insp .pane .lbl.r{left:auto;right:8px}
.insp .pane .zr{position:absolute;right:8px;bottom:8px;background:#000a;padding:1px 7px;border-radius:6px;font-size:11px;color:var(--mid);z-index:3}
.insp .missing{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:var(--mid);font-size:13px}
.insp .film{display:flex;gap:6px;overflow-x:auto;padding:8px 0 4px}
.insp .film div{flex:0 0 auto;width:96px;cursor:pointer;text-align:center;font-size:11px;color:var(--mid)}
.insp .film img{width:96px;height:96px;object-fit:cover;border-radius:6px;border:2px solid transparent;display:block}
.insp .film div.on img{border-color:var(--acc)}.insp .film div.on{color:var(--ink)}
.insp .film .star{color:var(--good)}
.insp input[type=range]{width:100%;accent-color:var(--acc)}
.insp .facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px;margin-top:10px}
.insp .fact{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 10px}
.insp .fact b{display:block;font-size:18px}.insp .fact span{font-size:12px;color:var(--mid)}
.insp .note{margin-top:8px;color:#c9c6c0;font-size:14px}
.insp .keys{font-size:12px;color:var(--mid);margin-top:6px}
.insp kbd{border:1px solid var(--line);border-radius:4px;padding:0 5px;font-size:11px}
.mx{border-collapse:separate;border-spacing:4px;font-size:12px;width:auto}
.mx td,.mx th{padding:0;border:0;text-align:center;color:var(--mid);font-weight:400}
.mx th.p{text-align:left;max-width:180px;padding-right:6px;font-size:12px;line-height:1.3}
.mx img{width:92px;height:92px;object-fit:cover;border-radius:5px;display:block;cursor:pointer;border:2px solid transparent}
.mx img.on{border-color:var(--acc)}.mx td.pk img{outline:2px solid var(--good);outline-offset:1px}
.mx .none{width:92px;height:92px;border-radius:5px;background:#1a1c21}
.gal{display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:8px}
.gal figure{margin:0;position:relative}.gal img{width:100%;aspect-ratio:1/1;object-fit:cover;border-radius:6px;cursor:zoom-in;display:block}
.gal figcaption{position:absolute;inset:auto 0 0 0;background:#000c;font-size:11px;line-height:1.35;padding:6px;border-radius:0 0 6px 6px;opacity:0;transition:opacity .15s;pointer-events:none;max-height:100%;overflow:hidden}
.gal figure:hover figcaption{opacity:1}
.gal .n{position:absolute;left:5px;top:5px;background:#000a;border-radius:4px;padding:0 5px;font-size:11px}
img[data-zoom]{cursor:zoom-in}
#lb{position:fixed;inset:0;background:#000e;z-index:99;display:none;overflow:hidden}
#lb.open{display:block}
#lb img{position:absolute;left:0;top:0;transform-origin:0 0;max-width:none;cursor:grab;user-select:none}
#lb .cap{position:absolute;left:0;right:0;bottom:0;padding:10px 16px calc(10px + env(safe-area-inset-bottom,0px));background:#000b;font-size:14px;text-align:center}
#lb .x{position:absolute;right:14px;top:calc(10px + env(safe-area-inset-top,0px));font-size:26px;cursor:pointer;color:#fff;z-index:2}
#lb .nav{position:absolute;top:50%;font-size:40px;color:#fff8;cursor:pointer;padding:10px;z-index:2;transform:translateY(-50%)}
#lb .nav.l{left:6px}#lb .nav.r{right:6px}
"""

LIGHTBOX_JS = r"""
(()=>{
const lb=document.createElement('div');lb.id='lb';
lb.innerHTML="<span class='x' title='Close (Esc)'>✕</span><span class='nav l'>‹</span><span class='nav r'>›</span><img><div class='cap'></div>";
document.body.appendChild(lb);
const im=lb.querySelector('img'),cap=lb.querySelector('.cap');
let group=[],idx=0,s=1,x=0,y=0,drag=null;
function fit(){const W=innerWidth,H=innerHeight-50,w=im.naturalWidth||1,h=im.naturalHeight||1;s=Math.min(W/w,H/h);x=(W-w*s)/2;y=(H-h*s)/2;apply()}
function apply(){im.style.transform=`translate(${x}px,${y}px) scale(${s})`}
function show(i){idx=(i+group.length)%group.length;const g=group[idx];im.onload=fit;im.src=g.src;cap.textContent=g.cap||'';
  lb.querySelectorAll('.nav').forEach(n=>n.style.display=group.length>1?'':'none')}
window.LB={open(g,i){group=g;lb.classList.add('open');document.body.dataset.busy=1;show(i||0)},
  close(){lb.classList.remove('open');delete document.body.dataset.busy}};
lb.querySelector('.x').onclick=LB.close;
lb.querySelector('.l').onclick=e=>{e.stopPropagation();show(idx-1)};
lb.querySelector('.r').onclick=e=>{e.stopPropagation();show(idx+1)};
lb.addEventListener('wheel',e=>{e.preventDefault();const f=e.deltaY<0?1.2:1/1.2;x=e.clientX-(e.clientX-x)*f;y=e.clientY-(e.clientY-y)*f;s*=f;apply()},{passive:false});
im.addEventListener('mousedown',e=>{e.preventDefault();drag=[e.clientX-x,e.clientY-y];im.style.cursor='grabbing'});
addEventListener('mousemove',e=>{if(drag){x=e.clientX-drag[0];y=e.clientY-drag[1];apply()}});
addEventListener('mouseup',()=>{drag=null;im.style.cursor='grab'});
im.addEventListener('dblclick',fit);
lb.addEventListener('click',e=>{if(e.target===lb)LB.close()});
addEventListener('keydown',e=>{if(!lb.classList.contains('open'))return;
  if(e.key==='Escape')LB.close();else if(e.key==='ArrowLeft')show(idx-1);else if(e.key==='ArrowRight')show(idx+1);else return;
  e.preventDefault();e.stopImmediatePropagation()},true);
document.addEventListener('click',e=>{const t=e.target.closest('img[data-zoom]');if(!t)return;
  const name=t.dataset.group;const all=name?[...document.querySelectorAll(`img[data-zoom][data-group="${name}"]`)]:[t];
  LB.open(all.map(a=>({src:a.dataset.zoom||a.src,cap:a.dataset.cap||a.alt||''})),all.indexOf(t))});
})();
"""

INSPECTOR_JS = r"""
(()=>{
const D=JSON.parse(document.getElementById('insp-data').textContent);
const root=document.getElementById('insp');if(!root)return;
const have=new Set(D.have);
const ss=(()=>{try{return JSON.parse(sessionStorage.getItem('insp')||'{}')}catch(e){return {}}})();
const pickI=D.pick?D.cols.indexOf(D.pick.checkpoint):-1;
let st=Object.assign({p:0,seed:0,c:pickI>=0?pickI:D.cols.length-1,mode:'side',zoom:3,str:D.pick?D.pick.strength:D.strengths[0]},ss);
if(st.c>=D.cols.length)st.c=D.cols.length-1;if(!D.strengths.includes(st.str))st.str=D.strengths[0];
const save=()=>{try{sessionStorage.setItem('insp',JSON.stringify(st))}catch(e){}};
const q=s=>root.querySelector(s);
const sOf=c=>c==='baseline'?'1.00':st.str;
const pid=()=>D.prompts[st.p].id,seed=()=>D.seeds[st.seed];
const ok=(c,p,sd)=>have.has(`${c}|${sOf(c)}|${p}|${sd}`);
const src=(c,p,sd,th)=>`${th?D.thumbs:D.root}/${c}/s${sOf(c)}_${p}_${sd}.${th?'jpg':'png'}`;
const lbl=c=>c==='baseline'?'Base model · no LoRA':'step '+parseInt(c.slice(5),10)+(D.pick&&c===D.pick.checkpoint?' ★ picked':'')+(st.str!=='1.00'?` · strength ${st.str}`:'');
const esc=t=>String(t??'').replace(/[&<>"']/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));

function chips(){
  q('.prompts').innerHTML="<span class='lab'>Prompt</span>"+D.prompts.map((p,i)=>`<button class='chip ${i===st.p?'on':''} ${p.kind==='leak'?'leak':''}' data-p='${i}' title='${esc(p.text)}'>${esc(p.text.length>34?p.text.slice(0,32)+'…':p.text)}${p.kind==='leak'?' · no trigger':''}</button>`).join('');
  q('.seeds').innerHTML="<span class='lab'>Seed</span>"+D.seeds.map((s,i)=>`<button class='chip ${i===st.seed?'on':''}' data-s='${i}'>${s}</button>`).join('')
    +(D.strengths.length>1?"<span class='lab' style='margin-left:14px'>Strength</span>"+D.strengths.map(s=>`<button class='chip ${s===st.str?'on':''}' data-str='${s}'>${s}</button>`).join(''):'')
    +"<span class='lab' style='margin-left:14px'>View</span>"+[['side','Side by side'],['wipe','Wipe'],['flick','Flicker']].map(([m,t])=>`<button class='chip ${m===st.mode?'on':''}' data-m='${m}'>${t}</button>`).join('');
}
function pane(c,cls){return ok(c,pid(),seed())?`<img src='${src(c,pid(),seed())}' draggable=false>`:`<div class='missing'>not rendered yet</div>`}
function stage(){
  const c=D.cols[st.c],S=q('.stage');
  if(st.mode==='side'){S.className='stage';
    S.innerHTML=`<div class='pane' data-c='baseline'>${pane('baseline')}<span class='lbl'>${lbl('baseline')}</span><span class='zr'></span></div>`
      +`<div class='pane' data-c='${c}'>${pane(c)}<span class='lbl'>${esc(lbl(c))}</span><span class='zr'></span></div>`;
  }else{S.className='stage one';
    S.innerHTML=`<div class='pane' data-c='${c}'>${pane('baseline')}<div class='clip'>${pane(c)}</div>${st.mode==='wipe'?"<div class='line'></div>":''}`
      +`<span class='lbl'>${st.mode==='wipe'?'◀ base':''}</span><span class='lbl r'>${esc(lbl(c))}${st.mode==='wipe'?' ▶':''}</span><span class='zr'></span></div>`;
    setWipe(st.mode==='wipe'?(st.wipe??50):0);
  }
  S.querySelectorAll('.zr').forEach(z=>z.textContent=`hover to zoom · ${st.zoom}× · wheel to change · click for full screen`);
  flick();
}
function setWipe(pct){st.wipe=pct;const cl=q('.stage .clip'),ln=q('.stage .line');if(cl)cl.style.clipPath=`inset(0 0 0 ${pct}%)`;if(ln)ln.style.left=pct+'%'}
let ft=null;function flick(){clearInterval(ft);if(st.mode!=='flick')return;let on=true;const lb=q('.stage .lbl.r');
  ft=setInterval(()=>{on=!on;const cl=q('.stage .clip');if(!cl){clearInterval(ft);return}cl.style.clipPath=on?'inset(0)':'inset(0 0 0 100%)';
    q('.stage .lbl').textContent=on?'':'base model';lb.style.opacity=on?1:.25},700)}
function film(){
  const cs=['baseline',...D.cols];
  q('.film').innerHTML=cs.map(c=>{const i=D.cols.indexOf(c);const on=c==='baseline'?'':(i===st.c?'on':'');
    return `<div class='${on}' data-c='${i}'>${ok(c,pid(),seed())?`<img src='${src(c,pid(),seed(),1)}' draggable=false>`:"<img style='background:#1a1c21'>"}${c==='baseline'?'base':c.replace('step_','').replace(/^0+/,'')}${D.pick&&c===D.pick.checkpoint?" <span class='star'>★</span>":''}</div>`}).join('');
  const r=q('.scrub');r.max=D.cols.length-1;r.value=st.c;
}
function facts(){
  const c=D.cols[st.c],I=(D.info[c]||{})[st.str]||{};const f=(v,d=3)=>v==null?'–':(v>0?'+':'')+Number(v).toFixed(d);
  const cards=[['Likeness gain',f(I.likeness_gain),'closer to the training set than the base'],['Prompt-following',f(I.adherence_change),'vs base (below −0.02 = overriding prompts)'],
    ['Leak',f(I.leak_gain),'look shows without the trigger'],['Balance score',f(I.score),I.suggested?'highest of all checkpoints':'likeness minus penalties'],
    ['Vision: look',I.v_match!=null?I.v_match+'/10':'–','how much of the style shows'],['Vision: prompts',I.v_prompts!=null?I.v_prompts+'/10':'–','subjects still right'],
    ['Artifacts',esc(I.v_artifacts??'–'),'seen by the vision model'],['No-trigger',esc(I.v_no_trigger??'–'),'should be “same”']];
  q('.facts').innerHTML=cards.map(([a,b,c])=>`<div class='fact'><span>${a}</span><b>${b}</b><span>${c}</span></div>`).join('');
  q('.note').innerHTML=I.v_note?`<b>Vision model on ${esc(c.replace('step_','step '))}:</b> ${esc(I.v_note)}`:'';
}
function matrix(){
  const cs=['baseline',...D.cols];
  let h="<table class='mx'><tr><th></th>"+cs.map(c=>`<th>${c==='baseline'?'base':c.replace('step_','').replace(/^0+/,'')}${D.pick&&c===D.pick.checkpoint?' ★':''}</th>`).join('')+'</tr>';
  D.prompts.forEach((p,pi)=>{h+=`<tr><th class='p'>${esc(p.text)}${p.kind==='leak'?' <i>(no trigger)</i>':''}</th>`+cs.map(c=>{const ci=D.cols.indexOf(c);
    const on=(pi===st.p&&(ci===st.c||c==='baseline'))?'on':'';
    return `<td class='${D.pick&&c===D.pick.checkpoint?'pk':''}'>${ok(c,p.id,seed())?`<img class='${on}' src='${src(c,p.id,seed(),1)}' data-p='${pi}' data-c='${ci}' loading='lazy' draggable=false>`:"<div class='none'></div>"}</td>`}).join('')+'</tr>'});
  q('.matrix').innerHTML=h+'</table>';
}
function draw(){chips();stage();film();facts();matrix();save()}

// zoom: same spot on every pane
root.addEventListener('mousemove',e=>{const P=e.target.closest('.stage .pane');if(!P)return;const r=P.getBoundingClientRect();
  const fx=(e.clientX-r.left)/r.width*100,fy=(e.clientY-r.top)/r.height*100;
  if(st.mode==='wipe'&&e.buttons===1){setWipe(Math.max(0,Math.min(100,fx)));return}
  q('.stage').querySelectorAll('.pane img').forEach(i=>{i.style.transformOrigin=`${fx}% ${fy}%`;i.style.transform=`scale(${st.zoom})`});document.body.dataset.hover=1});
root.addEventListener('mouseout',e=>{const P=e.target.closest('.stage .pane');if(!P||P.contains(e.relatedTarget))return;
  q('.stage').querySelectorAll('.pane img').forEach(i=>i.style.transform='');delete document.body.dataset.hover});
root.addEventListener('wheel',e=>{if(!e.target.closest('.stage .pane'))return;e.preventDefault();
  st.zoom=Math.max(1.5,Math.min(10,+(st.zoom*(e.deltaY<0?1.25:0.8)).toFixed(1)));q('.stage').querySelectorAll('.zr').forEach(z=>z.textContent=`${st.zoom}×`);
  q('.stage').querySelectorAll('.pane img').forEach(i=>i.style.transform=`scale(${st.zoom})`);save()},{passive:false});
root.addEventListener('mousedown',e=>{if(st.mode==='wipe'&&e.target.closest('.stage .pane')){e.preventDefault();const r=e.target.closest('.pane').getBoundingClientRect();setWipe((e.clientX-r.left)/r.width*100)}});
root.addEventListener('click',e=>{const t=e.target.closest('[data-p],[data-s],[data-m],[data-str],[data-c]');
  if(e.target.closest('.stage .pane')&&st.mode!=='wipe'){const cs=['baseline',...D.cols].filter(c=>ok(c,pid(),seed()));
    LB.open(cs.map(c=>({src:src(c,pid(),seed()),cap:`${lbl(c)} — ${D.prompts[st.p].text} — seed ${seed()}`})),Math.max(0,cs.indexOf(e.target.closest('.pane').dataset.c)));return}
  if(!t)return;
  if(t.dataset.p!=null)st.p=+t.dataset.p;if(t.dataset.s!=null)st.seed=+t.dataset.s;if(t.dataset.m)st.mode=t.dataset.m;if(t.dataset.str)st.str=t.dataset.str;
  if(t.dataset.c!=null&&+t.dataset.c>=0)st.c=+t.dataset.c;
  if(t.closest('.matrix'))q('.stage').scrollIntoView({behavior:'smooth',block:'center'});
  draw()});
let prev=null;
root.addEventListener('mouseover',e=>{const t=e.target.closest('.film [data-c]');if(!t||+t.dataset.c<0||st.mode!=='side')return;
  const c=D.cols[+t.dataset.c],img=q('.stage .pane:last-child img');if(img&&ok(c,pid(),seed())){prev=prev||img.src;img.src=src(c,pid(),seed())}});
root.addEventListener('mouseout',e=>{if(prev&&e.target.closest('.film')&&!e.target.closest('.film').contains(e.relatedTarget)){const img=q('.stage .pane:last-child img');if(img)img.src=prev;prev=null}});
q('.scrub').addEventListener('input',e=>{st.c=+e.target.value;stage();film();facts();matrix();save()});
addEventListener('keydown',e=>{if(document.querySelector('#lb.open')||/INPUT|TEXTAREA/.test(e.target.tagName)&&e.target.type!=='range')return;
  const k=e.key;if((k==='ArrowUp'||k==='ArrowDown')&&!root.matches(':hover'))return;  // keep normal page scrolling
  if(k==='ArrowRight')st.c=Math.min(D.cols.length-1,st.c+1);else if(k==='ArrowLeft')st.c=Math.max(0,st.c-1);
  else if(k==='ArrowDown')st.p=Math.min(D.prompts.length-1,st.p+1);else if(k==='ArrowUp')st.p=Math.max(0,st.p-1);
  else if(k==='1')st.mode='side';else if(k==='2')st.mode='wipe';else if(k==='3')st.mode='flick';else if(k==='s')st.seed=(st.seed+1)%D.seeds.length;else return;
  e.preventDefault();draw()});
draw();
})();
"""


def section(run_dir: Path, state: dict, title: str = "Inspect the results") -> str:
    """The inspector block (or '' if nothing is rendered yet)."""
    data = collect(run_dir, state)
    if not data:
        return ""
    js_data = json.dumps(data).replace("</", "<\\/")
    return (f"<h3>{title}</h3>"
            "<p class='sub'>Base model on the left, LoRA on the right: same prompt, same seed. "
            "Hover to zoom both at the same spot; scroll to zoom further; click for full screen.</p>"
            "<div id='insp' class='insp'>"
            "<div class='bar2 prompts'></div><div class='bar2 seeds'></div>"
            "<div class='stage'></div>"
            "<div class='bar2' style='margin-top:12px'><span class='lab'>Checkpoint</span></div>"
            "<input type='range' class='scrub' min='0' step='1'>"
            "<div class='film'></div>"
            "<div class='facts'></div><div class='note'></div>"
            "<div class='keys'><kbd>←</kbd> <kbd>→</kbd> checkpoint · <kbd>↑</kbd> <kbd>↓</kbd> prompt · "
            "<kbd>1</kbd> side by side · <kbd>2</kbd> wipe (drag) · <kbd>3</kbd> flicker · <kbd>s</kbd> seed · "
            "hover a filmstrip frame to preview it</div>"
            "<h3 style='margin-top:26px'>Every prompt × every checkpoint</h3>"
            "<p class='sub'>Click any cell to inspect it above. ★ = picked.</p>"
            "<div class='scroll matrix'></div>"
            "</div>"
            f"<script type='application/json' id='insp-data'>{js_data}</script>"
            f"<script>{INSPECTOR_JS}</script>")


def gallery(run_dir: Path, files: list[Path], captions: bool = True, group: str = "dataset") -> str:
    """Training images as a zoomable gallery; caption shown on hover."""
    out = ["<div class='gal'>"]
    for i, f in enumerate(files, 1):
        cap = ""
        t = f.with_suffix(".txt")
        if captions and t.exists():
            cap = t.read_text(encoding="utf-8", errors="replace").strip()
        th = thumb_for(run_dir, f)
        full = f.relative_to(run_dir).as_posix()
        c = _esc(f"{i}. {f.name}" + (f" — {cap}" if cap else ""))
        out.append(f"<figure><img src='{th}' data-zoom='{full}' data-group='{group}' data-cap='{c}' loading='lazy'>"
                   f"<span class='n'>{i}</span>{f'<figcaption>{_esc(cap)}</figcaption>' if cap else ''}</figure>")
    out.append("</div>")
    return "".join(out)


def _esc(s: str) -> str:
    import html
    return html.escape(s, quote=True)
