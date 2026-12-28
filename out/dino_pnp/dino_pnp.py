"""DINOv2 patch matches (query -> 8 references) + PnP. 3D of the reference patches comes from mesh + true pose (oracle).
Rotation error is direct (body frame), no frame alignment involved."""
import sys,os,json; sys.path.insert(0,'/home/nicki/code/NeMO')
import numpy as np, torch, cv2, torch.nn.functional as Fn, run_spe3r_eval as E
from scipy.spatial.transform import Rotation as Rot
root=os.path.expanduser('~/code/Spe3r'); K256,nu=E.load_camera(root); sat=sys.argv[1]
S=448; N=S//14; f=S/nu; K=np.array([[K256[0,0]*f,0,K256[0,2]*f],[0,K256[1,1]*f,K256[1,2]*f],[0,0,1.]])
be=E.NemoBackend('checkpoints/checkpoint.pth',K256,nu,0.1,False,500,6.0,0.0,256,0.3)
rng=np.random.default_rng(0); c=np.arange(7,S,14); uv=np.stack(np.meshgrid(c,c),-1).reshape(-1,2).astype(np.float64)
SYM={'acrimsat_final':90,'near_07':90,'proba_2':360,'stardust_35':360}[sat]
G=[Rot.from_euler('z',a,degrees=True).as_matrix() for a in range(0,360,SYM)]
names,Rg,tg=E.load_labels(f'{root}/{sat}/labels.json'); refs,q=E.choose_refs_queries(Rg,8,24,0)
im=E.read_images(root,sat,[names[i] for i in refs+q],'rgb'); V,F=E.load_mesh(f'{root}/{sat}/models/model_normalized.obj')
a,b,d=V[F[:,0]],V[F[:,1]],V[F[:,2]]; ar=np.linalg.norm(np.cross(b-a,d-a),axis=1); i=rng.choice(len(F),2000000,p=ar/ar.sum())
u,v=rng.random((2,len(i))); m=u+v>1; u[m],v[m]=1-u[m],1-v[m]; P=a[i]+u[:,None]*(b-a)[i]+v[:,None]*(d-a)[i]
size=2*np.percentile(np.linalg.norm(P-P.mean(0),axis=1),99)
def pts(i):
    X=P@Rg[i].T+tg[i]; p=np.round(X[:,:2]/X[:,2:]*K[0,0]+K[0,2]).astype(int); ok=((p>=0)&(p<S)).all(1); o=np.where(ok)[0][np.argsort(-X[ok,2])]
    M=np.full((S,S,3),np.nan); M[p[o,1],p[o,0]]=P[o]; return M[np.ix_(c,c)].reshape(-1,3)
mean=torch.tensor([.485,.456,.406],device=be.device)[None,:,None,None]; std=torch.tensor([.229,.224,.225],device=be.device)[None,:,None,None]
def feat(im):
    x=torch.from_numpy(np.array(im.convert('RGB'))).to(be.device).float().permute(2,0,1)[None]/255
    x=Fn.interpolate(x,(S,S),mode='bicubic',antialias=True).clamp(0,1)
    with torch.no_grad(): z=be.model.extract_feature((x-mean)/std)[0].reshape(768,-1).T
    return Fn.normalize(z,dim=1).cpu().numpy()
X={i:pts(i) for i in refs+q}; D={i:feat(im[names[i]]) for i in refs+q}
rk={i:~np.isnan(X[i][:,0]) for i in X}
def pnp(X3,x2,px=14.0):
    if len(X3)<6: return None,0
    cv2.setRNGSeed(0)
    try: ok,r,t,inl=cv2.solvePnPRansac(X3.astype(np.float64),x2,K,None,iterationsCount=2000,reprojectionError=px,confidence=0.9999,flags=cv2.SOLVEPNP_EPNP)
    except cv2.error: return None,0
    if not ok or inl is None or len(inl)<6: return None,0
    j=inl[:,0]; r,t=cv2.solvePnPRefineLM(X3[j].astype(np.float64),x2[j],K,None,r,t); return cv2.Rodrigues(r)[0],len(j)
def err(R,Rt):                      # plain error, error modulo symmetry, tilt of the z axis
    if R is None: return (180.,180.,180.)
    return (float(E.rot_angle_deg(R,Rt)),min(float(E.rot_angle_deg(R,Rt@g)) for g in G),float(np.degrees(np.arccos(np.clip(R[:,2]@Rt[:,2],-1,1)))))
meth={k:[] for k in ['oracle matches','random matches','nearest reference (no PnP)','DINO pooled','DINO best single ref','NeMO (best frame)']}; tiles=[]
allD=np.concatenate([D[r][rk[r]] for r in refs]); allX=np.concatenate([X[r][rk[r]] for r in refs]); nemo=be.encode([im[names[i]] for i in refs],0); Rn=[]
for i in q:
    k=rk[i]; x2=uv[k]; Rt=Rg[i]; sim=D[i][k]@allD.T
    o=np.linalg.norm(X[i][k][:,None]-allX[None],axis=2); s=o.min(1)<.05*size
    meth['oracle matches'].append(err(pnp(allX[o.argmin(1)][s],x2[s])[0],Rt))
    meth['random matches'].append(err(pnp(allX[rng.integers(0,len(allX),k.sum())],x2)[0],Rt))
    meth['nearest reference (no PnP)'].append(min((err(Rg[r],Rt) for r in refs),key=lambda e:e[1]))
    meth['DINO pooled'].append(err(pnp(allX[sim.argmax(1)],x2)[0],Rt))
    best=max((pnp(X[r][rk[r]][(D[i][k]@D[r][rk[r]].T).argmax(1)],x2) for r in refs),key=lambda z:z[1]); e=err(best[0],Rt); meth['DINO best single ref'].append(e)
    tiles.append(E.rot_tile(im[names[i]],V,F,K256,Rt,tg[i],best[0],f"{names[i][:9]} {e[0]:.0f} deg"+(f" (mod sym {e[1]:.0f})" if len(G)>1 else "")+f" inl {best[1]}/{k.sum()}"))
    p=be.pnp(nemo,im[names[i]]); Rn.append(None if p is None else p['R'])
rel=[None if R is None else Rt.T@R for R,Rt in zip(Rn,[Rg[i] for i in q])]
def cnt(B): return sum(r is not None and min(E.rot_angle_deg(r,g@B) for g in G)<20 for r in rel)
B=max((r for r in rel if r is not None),key=cnt)
meth['NeMO (best frame)']=[err(None if r is None else r@B.T,np.eye(3)) for r in rel]
print(f'\n== {sat} (symmetry {SYM if SYM<360 else "none"}), {len(q)} queries, patches on object: median {int(np.median([rk[i].sum() for i in q]))}')
print(f'{"":28s} axis<20  rot<20  rot<20 mod sym | median error mod sym')
for n,e in meth.items():
    e=np.array(e); print(f'{n:28s} {(e[:,2]<20).sum():5d} {(e[:,0]<20).sum():7d} {(e[:,1]<20).sum():9d}         | {np.median(e[:,1]):.0f}')
json.dump({k:np.array(v).tolist() for k,v in meth.items()},open(f'out/dino_pnp/{sat}.json','w'))
E.write_sheet(f'out/dino_pnp/{sat}.png',tiles,f'{sat}: DINOv2 matches + PnP (green true, cyan predicted rotation)',cols=6)
