"""Original vs painted panels. 'notebook' = the notebook's own numbers. 'turns ok' = within 20 deg in the best common frame, equal-looking turns counted as right (same rule for all runs)."""
import sys,os,glob,csv,json; sys.path.insert(0,'/home/nicki/code/NeMO')
import numpy as np, run_spe3r_eval as E
from scipy.spatial.transform import Rotation as Rot
from paint_panels import SPEC,Painter
O='out/painted_eval/results'; root=os.path.expanduser('~/code/Spe3r'); K,_=E.load_camera(root); VS=['ref8_rgb','ref8_paintsame','ref8_paint']; D={}
def turns(sat):
    if sat not in SPEC or SPEC[sat][0]=='one': return [np.eye(3)]
    V,F=E.load_mesh(f'{root}/{sat}/models/model_normalized.obj'); U=Painter(sat,V,F,K).U; k=SPEC[sat][0]
    v=[U[:,2]*2*np.pi*j/k[1] for j in range(k[1])] if isinstance(k,tuple) else [U[:,0]*0]+[U[:,a]*np.pi for a in range(3)]
    return [Rot.from_rotvec(x).as_matrix() for x in v]
def okturn(sat,var,S):
    z=np.load(f'{O}/raw_rot/{var}__{sat}.npz'); A=np.stack([z[k] for k in z.files]); g=~np.isnan(A[:,0,0]); B=A[g]; e=np.min([E.rot_angle_deg(B[None],(s@B)[:,None]) for s in S],0)  # candidate frame x image
    return (e<20).sum(1).max(),len(A)
for sat in E.find_satellites(root,None,'all'):
    S=None
    for v in VS:
        f=f'{O}/per_image/{v}__{sat}.csv'
        if not os.path.exists(f) or not os.path.exists(f'{O}/raw_rot/{v}__{sat}.npz'): continue
        S=S or turns(sat); r=[x for x in csv.DictReader(open(f))]; g=lambda c:np.array([float(x[c]) if x[c] not in('',None) else np.nan for x in r]); a=json.load(open(f'{O}/alignment/{v}__{sat}.json')); n,N=okturn(sat,v,S)
        D[sat,v]=dict(rot=g('rot_err_deg'),iou=g('iou_rot_only'),dz=g('org_dz_rel'),conf=g('mean_conf'),rec=g('obj_recall'),al=a['aligned_with'],turn=n/N)
kind=lambda s:'none' if s not in SPEC else 'one' if SPEC[s][0]=='one' else 'several'
for k in('several','one','none'):
    vs=[v for v in VS if v!='ref8_paintsame' or k=='several'][:1 if k=='none' else 3]; ss=[s for s in E.find_satellites(root,None,'all') if kind(s)==k and all((s,v) in D for v in vs)]
    if not ss: continue
    print(f'\n== {k} panels: {len(ss)} satellites')
    for v in vs:
        c=lambda q:np.concatenate([D[s,v][q] for s in ss]); r=c('rot'); print(f"{v:15s} notebook: median {np.nanmedian(r):.1f} deg, <10 deg {100*np.mean(r<10):.0f}%, <30 deg {100*np.mean(r<30):.0f}%, IoU(rot) {np.nanmedian(c('iou')):.2f} | turns ok, within 20 deg: {100*np.mean([D[s,v]['turn'] for s in ss]):.0f}% | frame reliable (>=16/24) {sum(D[s,v]['al']>=16 for s in ss)} | depth within 10% {100*np.mean(abs(c('dz'))<.1):.0f}% | covered by PnP pixels {np.nanmedian(c('rec')):.2f} | satellites with >=80% right {sum(D[s,v]['turn']>=.8 for s in ss)}")
if '-v' in sys.argv:
    print('\nshare within 20 deg, turns ok: original / same colour / own colours (notebook median deg)')
    for s in sorted([s for s in SPEC if (s,VS[0]) in D and (s,VS[2]) in D],key=lambda s:D[s,VS[2]]['turn']-D[s,VS[0]]['turn']): print(f'{s:24s}',' / '.join(f"{100*D[s,v]['turn']:3.0f}% ({np.nanmedian(D[s,v]['rot']):5.1f})" if (s,v) in D else '   -        ' for v in VS))
