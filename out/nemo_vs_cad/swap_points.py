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
    for _ in range(4): n=enc(n['surface_points'].clamp(-1,1))
    it=finish(n,n['surface_points']); C=vis[rng.choice(len(vis),1500,replace=False)]; c=tt(Ti(C)); nc=enc(c); cad=finish(nc,c)
    # does the distance field know the gaps? hull points that are truly off the surface vs true surface points
    Y=T(Q); d_true=tP.query(Y)[0]/size; gap=d_true>.05; dg=np.nan
    if gap.sum()>10: dg=float(np.median(enc(tt(Q[gap]))['distances'].cpu().numpy())*s/size)
    ds=float(np.median(nc['distances'].cpu().numpy())*s/size)
    print(f"\n{sat}: field value at true surface {ds:.3f} (should be 0) | at {gap.sum()} hull points in gaps {dg:.3f} (true {np.median(d_true[gap]) if gap.any() else np.nan:.3f}), fractions of size")
    save={}
    for name,nm in [('a) as is',n0),('b) moved 5 times',it),('c) CAD points',cad)]:
        be._cache={}; good={'r':[],'q':[]}; rel=[]; cl=[]
        Y=T(nm['surface_points'][0].detach().cpu().numpy().astype(float)); e_on=np.mean(tP.query(Y)[0]<.03*size); cov=np.mean(cKDTree(Y).query(vis)[0]<.03*size)
        for i in refs+q:
            p=be.pnp(nm,im[names[i]]); d=be._cache[('dec',be._h(im[names[i]]))]; ok,g=GT[i]; X=T(d['pts3d'][ok].astype(float))
            ee=[np.linalg.norm((g-ctr)@S.T+ctr-X,axis=1)/size for S in G]; good['r' if i in refs else 'q'].append(max(np.mean(e<.1) for e in ee))
            if i in refs: cl.append(np.c_[X,min(ee,key=lambda e:-np.mean(e<.1))][::2])
            else: rel.append(None if p is None else Rg[i].T@p['R'])
        cnt=lambda B:sum(r is not None and min(E.rot_angle_deg(r,g@B) for g in G)<20 for r in rel)
        best=max([cnt(r) for r in rel if r is not None]+[0]); fr=sum(r is not None and min(E.rot_angle_deg(r,g@R.T@np.eye(3)) for g in G)<20 for r in rel) if False else sum(r is not None and min(E.rot_angle_deg(r@np.eye(3),g@R) for g in G)<20 for r in rel)
        print(f"  {name:18s} encoder on CAD {e_on:.2f}, CAD covered {cov:.2f} | decoder right place: refs {np.mean(good['r']):.2f}, new {np.mean(good['q']):.2f} | rotation right: {best}/24 best frame, {fr}/24 CAD-fitted frame",flush=True)
        save[name[0]+'_enc']=Y; save[name[0]+'_dec']=np.concatenate(cl)
    np.savez(f'out/nemo_vs_cad/swap_{sat}.npz',vis=vis,ctr=ctr,size=size,**save)
