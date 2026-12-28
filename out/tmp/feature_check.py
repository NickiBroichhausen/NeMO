"""For each query pixel: true body-frame 3D point (mesh + true pose) vs NeMO's pointmap, and DINOv2 / NeMO-independent patch matching."""
import sys,os; sys.path.insert(0,'/home/nicki/code/NeMO')
import numpy as np, torch, run_spe3r_eval as E
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
root=os.path.expanduser('~/code/Spe3r'); K256,nu=E.load_camera(root)
be=E.NemoBackend('checkpoints/checkpoint.pth',K256,nu,0.1,False,500,6.0,0.0,256,0.0); K=be.K
rng=np.random.default_rng(0)
def surf(V,F,n=600000):
    a,b,c=V[F[:,0]],V[F[:,1]],V[F[:,2]]; ar=np.linalg.norm(np.cross(b-a,c-a),axis=1); i=rng.choice(len(F),n,p=ar/ar.sum())
    u,v=rng.random((2,n)); m=u+v>1; u[m],v[m]=1-u[m],1-v[m]; return a[i]+u[:,None]*(b-a)[i]+v[:,None]*(c-a)[i]
def gtmap(P,R,t):
    X=P@R.T+t; uv=np.round(X[:,:2]/X[:,2:]*K[0,0]+K[0,2]).astype(int); ok=((uv>=0)&(uv<224)).all(1); o=np.where(ok)[0][np.argsort(-X[ok,2])]
    M=np.full((224,224,3),np.nan); M[uv[o,1],uv[o,0]]=P[o]; return M
def umeyama(A,B):
    ma,mb=A.mean(0),B.mean(0); U,S,Vt=np.linalg.svd((B-mb).T@(A-ma)/len(A)); D=np.diag([1,1,np.sign(np.linalg.det(U@Vt))]); R=U@D@Vt
    s=np.trace(np.diag(S)@D)/((A-ma)**2).sum(1).mean(); return s,R,mb-s*R@ma
def robust(A,B,tol,it=400):
    best=None;bn=-1
    for _ in range(it):
        i=rng.choice(len(A),4,replace=False); s,R,t=umeyama(A[i],B[i]); n=(np.linalg.norm(s*A@R.T+t-B,axis=1)<tol).sum()
        if n>bn: bn,best=n,(s,R,t)
    m=np.linalg.norm(best[0]*A@best[1].T+best[2]-B,axis=1)<tol; return (umeyama(A[m],B[m]) if m.sum()>10 else best),m.mean()
def dino(im):
    with torch.no_grad():
        x=be.model.img_transformations(be._tensor([im]).float()); f=be.model.extract_feature(x)[0].reshape(768,-1).T
    return torch.nn.functional.normalize(f,dim=1).cpu().numpy()
c=np.arange(7,224,14)
for sat in sys.argv[1:]:
    names,Rg,tg=E.load_labels(f'{root}/{sat}/labels.json'); refs,q=E.choose_refs_queries(Rg,8,24,0)
    im=E.read_images(root,sat,[names[i] for i in refs+q],'rgb'); V,F=E.load_mesh(f'{root}/{sat}/models/model_normalized.obj'); P=surf(V,F)
    ext=np.linalg.norm(P-P.mean(0),axis=1); size=2*np.percentile(ext,99); sub=P[rng.choice(len(P),4000)]; tree=cKDTree(P[:200000])
    sym=[]
    for ax in 'xyz':
        for a in (60,90,180):
            r=Rot.from_euler(ax,a,degrees=True).as_matrix(); ctr=P.mean(0); d=tree.query((sub-ctr)@r.T+ctr)[0].mean()/size
            sym.append((d,ax,a,r))
    sym.sort(key=lambda z:z[0]); print(f'\n== {sat}  best mesh symmetries (mean dist/size):',[(z[1],z[2],round(z[0],3)) for z in sym[:4]])
    nemo=be.encode([im[names[i]] for i in refs],0); Rnb=[];fr=[];conf_far=[];conf_near=[];cov=[]
    gm={i:gtmap(P,Rg[i],tg[i]) for i in refs+q}
    # far = outer parts (panels/booms), near = body: split at half the max radius from the centre
    for i in q:
        be.pnp(nemo,im[names[i]]); d=be._cache[('dec',be._h(im[names[i]]))]; X=d['pts3d']; C=d['conf']; G=gm[i].reshape(-1,3)
        ok=~np.isnan(G[:,0]); far=np.linalg.norm(G-P.mean(0),axis=1)>0.5*np.percentile(ext,99)
        conf_far.append(np.median(C[ok&far]) if (ok&far).any() else np.nan); conf_near.append(np.median(C[ok&~far]))
        m=np.where(ok&(C>0.1))[0]
        if len(m)<200: continue
        m=rng.choice(m,min(3000,len(m)),replace=False); (s,R,t),f=robust(X[m],G[m],0.05*size); Rnb.append(R); fr.append(f)
    print(f'conf body {np.nanmedian(conf_near):.2f}, outer parts {np.nanmedian(conf_far):.2f} | per-image pointmap shape fit (within 5% of size): {np.median(fr):.2f} of pixels')
    # frames of all images should be ONE rotation. Largest group within 20 deg, and what the others differ by
    Rn=np.stack(Rnb); D=np.array([E.rot_angle_deg(Rn,Rn[a][None]) for a in range(len(Rn))]); b=np.argmax((D<20).sum(1)); print(f'images sharing one frame: {(D[b]<20).sum()}/{len(Rn)}; angles to it:',np.sort(D[b]).astype(int).tolist())
    S=[('same',np.eye(3))]+[(f'{z[1]}{z[2]*k}',np.linalg.matrix_power(z[3],k)) for z in sym if z[0]<0.01 for k in range(1,360//z[2])]
    n=0
    for R in Rn: n+=min(E.rot_angle_deg(R,g@Rn[b]) for _,g in S)<20
    print(f'  after allowing the mesh symmetries {[x[0] for x in S[1:]]}: {n}/{len(Rn)}')
    cnt=[sum(min(E.rot_angle_deg(R,g@B) for _,g in S)<20 for R in Rn) for B in Rn]; B=Rn[int(np.argmax(cnt))]
    cr=[np.mean([min(E.rot_angle_deg(Q,g) for _,g in S)<20 for Q in Rot.random(3000,random_state=0).as_matrix()])]
    spin=[np.mean([min(E.rot_angle_deg(Rot.from_euler('z',a,degrees=True).as_matrix(),g) for _,g in S)<20 for a in range(360)])]
    tilt=np.sort([np.degrees(np.arccos(np.clip((R@B.T)[2,2],-1,1))) for R in Rn])
    print(f'  best frame modulo symmetry: {max(cnt)}/{len(Rn)} (chance: random rotation {cr[0]:.2f}, right axis but random spin {spin[0]:.2f})')
    print(f'  z axis tilt vs that frame: {tilt.astype(int).tolist()} -> {(tilt<20).sum()}/{len(Rn)} have the axis right')
    # DINOv2 patch matching query -> 8 refs
    fR=np.concatenate([dino(im[names[i]]) for i in refs]); gR=np.concatenate([gm[i][np.ix_(c,c)].reshape(-1,3) for i in refs]); kr=~np.isnan(gR[:,0]); fR,gR=fR[kr],gR[kr]
    res={'body':[], 'outer':[]}; rsym={'body':[], 'outer':[]}; ch={'body':[], 'outer':[]}
    for i in q:
        f=dino(im[names[i]]); g=gm[i][np.ix_(c,c)].reshape(-1,3); k=~np.isnan(g[:,0]); f,g=f[k],g[k]
        vis=np.array([np.linalg.norm(gR-p,axis=1).min()<0.05*size for p in g]); f,g=f[vis],g[vis]
        if len(g)==0: continue
        h=gR[(f@fR.T).argmax(1)]; e=np.linalg.norm(h-g,axis=1)/size; ctr=P.mean(0)
        es=np.min([np.linalg.norm((h-ctr)@M.T+ctr-g,axis=1)/size for _,M in S],0); far=np.linalg.norm(g-ctr,axis=1)>0.5*np.percentile(ext,99)
        h2=gR[rng.integers(0,len(gR),len(g))]; ec=np.min([np.linalg.norm((h2-ctr)@M.T+ctr-g,axis=1)/size for _,M in S],0); ch['body']+=list(ec[~far]); ch['outer']+=list(ec[far])
        res['body']+=list(e[~far]);res['outer']+=list(e[far]);rsym['body']+=list(es[~far]);rsym['outer']+=list(es[far])
    for k in res:
        if res[k]: print(f'DINOv2 best match lands within 10% of size, {k}: {np.mean(np.array(res[k])<.1):.2f}  | allowing symmetry: {np.mean(np.array(rsym[k])<.1):.2f}  | random patch, allowing symmetry: {np.mean(np.array(ch[k])<.1):.2f}  (n={len(res[k])})')
