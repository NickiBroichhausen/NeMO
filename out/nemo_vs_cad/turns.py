"""Does the decoder recover when the encoder's 3D points are better?
 a) as is: 1500 random points moved once to the surface    b) moved 5 times    c) points taken from the CAD surface (oracle geometry)
Features are always computed by NeMO's own encoder at those points. Frame from compare.py."""
import sys,os; sys.path.insert(0,'/home/nicki/code/NeMO')
import numpy as np, torch, run_spe3r_eval as E
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
root=os.path.expanduser('~/code/Spe3r'); K256,nu=E.load_camera(root); be=E.NemoBackend('checkpoints/checkpoint.pth',K256,nu,0.1,False,500,6.0,0.0,256,0.3); K=be.K; dev=be.device
def gtmap(P,R,t):
    X=P@R.T+t; uv=np.round(X[:,:2]/X[:,2:]*K[0,0]+K[0,2]).astype(int); ok=((uv>=0)&(uv<224)).all(1); o=np.where(ok)[0][np.argsort(-X[ok,2])]
    M=np.full((224,224,3),np.nan); M[uv[o,1],uv[o,0]]=P[o]; return M.reshape(-1,3)
def surf(V,F,n,rng):
    a,b,c=V[F[:,0]],V[F[:,1]],V[F[:,2]]; ar=np.linalg.norm(np.cross(b-a,c-a),axis=1); i=rng.choice(len(F),n,p=ar/ar.sum())
    u,v=rng.random((2,n)); m=u+v>1; u[m],v[m]=1-u[m],1-v[m]; return a[i]+u[:,None]*(b-a)[i]+v[:,None]*(c-a)[i]
def umeyama(A,B):
    ma,mb=A.mean(0),B.mean(0); U,S,Vt=np.linalg.svd((B-mb).T@(A-ma)/len(A)); D=np.diag([1,1,np.sign(np.linalg.det(U@Vt))]); R=U@D@Vt; s=np.trace(np.diag(S)@D)/((A-ma)**2).sum(1).mean(); return s,R,mb-s*R@ma
SY=dict(acrimsat_final=90,near_07=90)
for sat in sys.argv[1:]:
    rng=np.random.default_rng(0); z=np.load(f'out/nemo_vs_cad/{sat}.npz',allow_pickle=True); size,ctr,vis=float(z['size']),z['ctr'],z['vis']
    names,Rg,tg=E.load_labels(f'{root}/{sat}/labels.json'); refs,q=E.choose_refs_queries(Rg,8,24,0); im=E.read_images(root,sat,[names[i] for i in refs+q],'rgb'); P=surf(z['V'],z['F'],300000,rng); tP=cKDTree(P[:150000])
    G=[Rot.from_euler('z',a,degrees=True).as_matrix() for a in range(0,360,SY.get(sat,360))]; GT={}
    for i in refs+q: m=gtmap(P,Rg[i],tg[i]); ok=np.where(~np.isnan(m[:,0]))[0]; ok=rng.choice(ok,min(1500,len(ok)),replace=False); GT[i]=(ok,m[ok])
    imgs=be.rearrange(be._tensor([im[names[i]] for i in refs]),'t c h w -> 1 t c h w')
    def enc(sp):
        with torch.no_grad(): return be.model.encode_images(imgs,sp)
    n0=be.encode([im[names[i]] for i in refs],0); Q=n0['surface_points'][0].cpu().numpy().astype(float); s,R,t=umeyama(Q,z['enc']); T=lambda X:s*X@R.T+t; Ti=lambda Y:(Y-t)@R/s
    assert np.abs(T(Q)-z['enc']).max()<1e-2*size
    tt=lambda X:torch.tensor(X[None],dtype=torch.float32,device=dev)
    def finish(n,pts): n=dict(n); n['surface_points']=pts; n['features_3d_updated']=n['features_3d']+be.model.point_encoder(pts); n['scale_factor']=None; return n
    n=n0
    C=vis[rng.choice(len(vis),1500,replace=False)]; c=tt(Ti(C)); nc=enc(c); cad=finish(nc,c)
    ax={a:Rot.from_euler(a,180,degrees=True).as_matrix() for a in 'xyz'}; sub=P[rng.choice(len(P),3000)]; md={a:tP.query((sub-ctr)@ax[a].T+ctr)[0].mean()/size for a in ax}
    sets={'exact':G}
    if len(G)==1: sets.update({'180 '+a:[np.eye(3),ax[a]] for a in 'xyz'}); sets['180 any axis']=[np.eye(3)]+list(ax.values())
    print(f"\n{sat}: mesh change after a 180 turn, fraction of size: "+', '.join(f'{a} {v:.3f}' for a,v in md.items()))
    ang=lambda r,B,S:min(E.rot_angle_deg(r,g@B) for g in S)
    best=lambda rel,S:max([sum(r is not None and ang(r,B,S)<20 for r in rel) for B in rel if B is not None]+[0])
    ch={k:np.mean([best(list(Rot.random(24,random_state=j).as_matrix()),S) for j in range(5)]) for k,S in sets.items()}
    def shape(X,g):      # best similarity for THIS image alone: rotation cannot be blamed any more
        b=0
        for _ in range(150):
            k=rng.choice(len(X),4,replace=False)
            try: s_,R_,t_=umeyama(X[k],g[k])
            except np.linalg.LinAlgError: continue
            m=np.linalg.norm(s_*X@R_.T+t_-g,axis=1)<.05*size
            if m.sum()>b*len(X): b=m.mean()
        return b
    out={}
    for name,nm in [('NeMO points',n0),('CAD points',cad)]:
        be._cache={}; rel=[]; pl={k:[] for k in sets}; sh=[]; cols=[]
        for i in q:
            p=be.pnp(nm,im[names[i]]); d=be._cache[('dec',be._h(im[names[i]]))]; ok,g=GT[i]; X=T(d['pts3d'][ok].astype(float)); rel.append(None if p is None else Rg[i].T@p['R'])
            for k,S in sets.items(): pl[k].append(max(np.mean(np.linalg.norm((g-ctr)@A.T+ctr-X,axis=1)<.1*size) for A in S))
            sh.append(shape(X[:700],g[:700])); out[f'{name[0]}_{i}']=np.c_[X,g]
        print(f"  {name:12s} shape ok ignoring rotation: {np.median(sh):.2f} | "+' | '.join(f"{k}: rot {best(rel,S)}/24 (chance {ch[k]:.0f}), pixels {np.mean(pl[k]):.2f}" for k,S in sets.items()),flush=True)
    np.savez(f'out/nemo_vs_cad/turns_{sat}.npz',vis=vis,ctr=ctr,size=size,q=q,**out)
