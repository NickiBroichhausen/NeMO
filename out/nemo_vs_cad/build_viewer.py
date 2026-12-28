import numpy as np, json, base64, io, glob, os
from PIL import Image
from plotly.offline import get_plotlyjs
order=['acrimsat_final','near_07','juice','rosetta','stardust_35','proba_2']; D={}
r3=lambda a:[round(float(x),3) for x in a]
for s in order:
    p=f'out/nemo_vs_cad/{s}.npz'
    if not os.path.exists(p): continue
    z=np.load(p,allow_pickle=True); V,F=z['V']-z['ctr'],z['F']; im=[]
    for a in z['img']:
        b=io.BytesIO(); Image.fromarray(a).save(b,'JPEG',quality=85); im.append('data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode())
    dec=[]
    for d in z['dec']:
        d=np.array(d,float); X=d[:,:3]-z['ctr']; dec.append(dict(x=r3(X[:,0]),y=r3(X[:,1]),z=r3(X[:,2]),e=r3(100*d[:,3]),c=r3(d[:,4])))
    e=z['enc']-z['ctr']
    D[s]=dict(mesh=dict(x=r3(V[:,0]),y=r3(V[:,1]),z=r3(V[:,2]),i=F[:,0].tolist(),j=F[:,1].tolist(),k=F[:,2].tolist()),enc=dict(x=r3(e[:,0]),y=r3(e[:,1]),z=r3(e[:,2])),dec=dec,names=[str(n) for n in z['dec_names']],img=im,size=float(z['size']),
      m={k:float(z[k]) for k in ['enc_on_cad','wrong_cad_on','outer_covered','dec_ref_surface','dec_ref','dec_q']})
html='''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>NeMO vs CAD</title><style>
body{margin:0;font:15px system-ui,sans-serif;background:#14161a;color:#e8eaed}header{display:flex;flex-wrap:wrap;gap:18px;align-items:center;padding:10px 16px}
select{font:inherit;background:#23262d;color:inherit;border:1px solid #4a4f5a;border-radius:4px;padding:5px}label{display:flex;gap:7px;align-items:center}
.row{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;padding:0 6px}.c{background:#1c1f25;min-width:0}.c h2{font-size:16px;margin:10px 12px 2px}.c p{margin:0 12px 6px;color:#b4bac5;font-size:13px;min-height:34px}
.p{height:calc(100vh - 190px);min-height:320px}#im{height:96px}</style></head><body>
<header><label>Satellite <select id="s"></select></label><label>Decoder image <select id="d"></select></label><label><input type="checkbox" id="g" checked> CAD behind the points</label><img id="im" alt="selected image"></header>
<div class="row"><div class="c"><h2>1. CAD model</h2><p>The true shape.</p><div class="p" id="p0"></div></div>
<div class="c"><h2>2. NeMO encoder</h2><p id="t1"></p><div class="p" id="p1"></div></div>
<div class="c"><h2>3. NeMO decoder</h2><p id="t2"></p><div class="p" id="p2"></div></div></div>
<script>PLOTLY</script><script>const D=DATA;const $=i=>document.getElementById(i);const pc=x=>Math.round(100*x)+'%';
for(const s in D)$('s').add(new Option(s,s));let cam={eye:{x:.8,y:.65,z:.6}},busy=false;
const q=new URLSearchParams(location.search);if(q.get('s'))$('s').value=q.get('s');if(q.get('e')){const e=q.get('e').split(',').map(Number);cam={eye:{x:e[0],y:e[1],z:e[2]}}}
function imgs(){const d=D[$('s').value];$('d').innerHTML='';$('d').add(new Option('all 8 references','all'));d.names.forEach((n,i)=>$('d').add(new Option(n,i)))}
function lay(d){const r=.62*d.size,a={range:[-r,r],visible:false};return{margin:{l:0,r:0,t:0,b:0},paper_bgcolor:'#1c1f25',font:{color:'#e8eaed'},showlegend:false,scene:{xaxis:a,yaxis:a,zaxis:a,aspectmode:'cube',camera:cam,dragmode:'orbit'}}}
function draw(){const d=D[$('s').value],k=$('d').value,L=()=>lay(d),cfg={responsive:true,displaylogo:false};
const mesh=o=>({type:'mesh3d',...d.mesh,color:'#aeb6c2',opacity:o,hoverinfo:'skip',...(o==1?{intensity:d.mesh.z.map((z,i)=>z+.5*d.mesh.x[i]),colorscale:[[0,'#5b6b86'],[1,'#e6e9ee']],showscale:false}:{})});const gh=$('g').checked?[mesh(.13)]:[];
const pts=(p,m)=>({type:'scatter3d',mode:'markers',x:p.x,y:p.y,z:p.z,marker:m});
let p;if(k==='all'){p={x:[],y:[],z:[],e:[]};d.dec.slice(0,8).forEach(q=>{for(const f in p)p[f]=p[f].concat(q[f].filter((_,i)=>i%2==0))})}else p=d.dec[k];
$('im').style.visibility=k==='all'?'hidden':'visible';if(k!=='all')$('im').src=d.img[k];
$('t1').textContent=`The 1500 points NeMO stores. ${pc(d.m.enc_on_cad)} lie on the CAD surface (${pc(d.m.wrong_cad_on)} if fitted to a wrong satellite).`;
$('t2').textContent=`3D points predicted for the image pixels. In the right place: ${pc(d.m.dec_ref)} on references, ${pc(d.m.dec_q)} on new images.`;
Promise.all([Plotly.react('p0',[mesh(1)],L(),cfg),Plotly.react('p1',[...gh,pts(d.enc,{size:2.6,color:'#ffb74d'})],L(),cfg),
Plotly.react('p2',[...gh,{...pts(p,{size:2,color:p.e,cmin:0,cmax:40,colorscale:[[0,'#4dd0e1'],[.25,'#fff176'],[1,'#ff5252']],colorbar:{title:{text:'distance to true point,<br>% of satellite size'},thickness:12,len:.6}}),text:p.e,hovertemplate:'off by %{text}%<extra></extra>'}],L(),cfg)]).then(()=>{
[0,1,2].forEach(i=>{const e=$('p'+i);if(e.h)return;e.h=1;e.on('plotly_relayouting',v=>sync(i,v));e.on('plotly_relayout',v=>sync(i,v))});document.title='ready '+$('s').value})}
function sync(i,v){const c=v['scene.camera'];if(!c||busy)return;busy=true;cam=c;Promise.all([0,1,2].filter(j=>j!==i).map(j=>Plotly.relayout('p'+j,{'scene.camera':c}))).then(()=>busy=false)}
$('s').onchange=()=>{imgs();draw()};$('d').onchange=draw;$('g').onchange=draw;imgs();if(q.get('d'))$('d').value=q.get('d');draw();</script></body></html>'''
open('out/nemo_vs_cad/viewer.html','w').write(html.replace('DATA',json.dumps(D),1).replace('PLOTLY',get_plotlyjs(),1))
