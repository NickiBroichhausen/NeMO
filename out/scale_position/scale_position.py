"""Scale and position with NeMO's own points vs CAD points. Position = the satellite's centre in the camera frame (metres),
so equal-looking turns do not matter. Correction factor fitted on 20 images, errors measured on 20 others."""
import sys,os; sys.path.insert(0,'/home/nicki/code/NeMO')
import numpy as np, torch, cv2, run_spe3r_eval as E
root=os.path.expanduser('~/code/Spe3r'); K256,nu=E.load_camera(root); be=E.NemoBackend('checkpoints/checkpoint.pth',K256,nu,0.1,False,500,6.0,0.0,256,0.3); K=be.K; dev=be.device
def umeyama(A,B):
    ma,mb=A.mean(0),B.mean(0); U,S,Vt=np.linalg.svd((B-mb).T@(A-ma)/len(A)); D=np.diag([1,1,np.sign(np.linalg.det(U@Vt))]); R=U@D@Vt; s=np.trace(np.diag(S)@D)/((A-ma)**2).sum(1).mean(); return s,R,mb-s*R@ma
def gtmap(P,R,t):
    X=P@R.T+t; uv=np.round(X[:,:2]/X[:,2:]*K[0,0]+K[0,2]).astype(int); ok=((uv>=0)&(uv<224)).all(1); o=np.where(ok)[0][np.argsort(-X[ok,2])]
    M=np.full((224,224,3),np.nan); M[uv[o,1],uv[o,0]]=P[o]; return M.reshape(-1,3)
for sat in sys.argv[1:]:
    rng=np.random.default_rng(0); z=np.load(f'out/nemo_vs_cad/{sat}.npz',allow_pickle=True); size,ctr,vis,V,F=float(z['size']),z['ctr'],z['vis'],z['V'],z['F']
    names,Rg,tg=E.load_labels(f'{root}/{sat}/labels.json'); refs,q=E.choose_refs_queries(Rg,8,40,0); q=list(rng.permutation(q)); im=E.read_images(root,sat,[names[i] for i in refs+q],'rgb')
    a,b,d=V[F[:,0]],V[F[:,1]],V[F[:,2]]; ar=np.linalg.norm(np.cross(b-a,d-a),axis=1); j=rng.choice(len(F),200000,p=ar/ar.sum()); u,v=rng.random((2,200000)); m=u+v>1; u[m],v[m]=1-u[m],1-v[m]; P=a[j]+u[:,None]*(b-a)[j]+v[:,None]*(d-a)[j]
    n0=be.encode([im[names[i]] for i in refs],0); Q=n0['surface_points'][0].cpu().numpy().astype(float); s,R,t=umeyama(Q,z['enc']); qc=(ctr-t)@R/s
    C=vis[rng.choice(len(vis),1500,replace=False)]; ct=torch.tensor(((C-t)@R/s)[None],dtype=torch.float32,device=dev); imgs=be.rearrange(be._tensor([im[names[i]] for i in refs]),'t c h w -> 1 t c h w')
    with torch.no_grad(): nc=dict(be.model.encode_images(imgs,ct)); nc['features_3d_updated']=nc['features_3d']+be.model.point_encoder(ct)
    true=np.array([Rg[i]@ctr+tg[i] for i in q]); est={}
    for nm,nn_ in (('NeMO points',n0),('CAD points',nc)):
        be._cache={}; c=[]
        for i in q:
            p=be.pnp(nn_,im[names[i]]); c.append(np.full(3,np.nan) if p is None else s*(p['R']@qc+p['t']))
        est[nm]=np.array(c)
    c=[]                                                     # control: true 3D points through the same PnP
    for i in q:
        g=gtmap(P,Rg[i],tg[i]); ok=~np.isnan(g[:,0]); po=be._run_pnp(ok[None],be.points_2d[None],np.nan_to_num(g)[None].astype(np.float32),K[None],confidence=.99999,iterationsCount=500,reprojectionError=6.,min_inlier_ratio=.3,verbose=False)[0]
        c.append(np.full(3,np.nan) if po is None else po[:3,:3]@ctr+po[:3,3])
    est['control: true points']=np.array(c)
    A,B=np.arange(20),np.arange(20,40); print(f'\n{sat}: size {size:.1f} m, distance {np.median(true[:,2]):.1f} m',flush=True); cal={}
    for nm,c in est.items():
        r=c[:,2]/true[:,2]; k=1/np.nanmedian(r[A]); cal[nm]=k; x=c[B]; ok=~np.isnan(x[:,0]); T=true[B]; rr=r[B][ok]*k; e0=np.linalg.norm(x-T,axis=1)[ok]; e=np.linalg.norm(x*k-T,axis=1)[ok]; lat=np.linalg.norm((x[:,:2]*k-T[:,:2]),axis=1)[ok]; dep=abs(x[:,2]*k-T[:,2])[ok]
        print(f'  {nm:21s} poses {ok.sum()}/20 | distance est/true {np.nanmedian(r):.2f} (middle 80%: {np.nanpercentile(r,10):.2f}-{np.nanpercentile(r,90):.2f}) | error raw {np.median(e0):.2f} m | after one correction factor: {np.median(e):.2f} m (sideways {np.median(lat):.2f}, distance {np.median(dep):.2f}), 80% of images below {np.percentile(e,80):.2f}',flush=True)
    g=np.linalg.norm(true[A].mean(0)-true[B],axis=1); print(f'  baseline: always guess the average position: {np.median(g):.2f} m, 80% below {np.percentile(g,80):.2f}',flush=True)
    rows=[]
    for nm in ('NeMO points','CAD points'):
        tl=[]
        for w in B[:8]:
            i=q[w]; o=cv2.resize(np.array(im[names[i]].convert('RGB')),(320,320)); c=est[nm][w]*cal[nm]
            for tt,col in ((tg[i],(0,255,0)),(c-Rg[i]@ctr,(0,220,255))):
                if np.isnan(tt).any(): continue
                cs,_=cv2.findContours(cv2.resize(E.silhouette(V,F,Rg[i],tt,K256),(320,320),interpolation=cv2.INTER_NEAREST),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(o,cs,-1,col,2)
            cv2.putText(o,f'{nm} '+('NO POSE' if np.isnan(c).any() else f'{np.linalg.norm(c-true[w]):.2f} m'),(6,16),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA); tl.append(o)
        rows.append(np.concatenate(tl,1))
    cv2.imwrite(f'out/scale_position/{sat}.png',cv2.cvtColor(np.concatenate(rows,0),cv2.COLOR_RGB2BGR)); np.savez(f'out/scale_position/{sat}.npz',true=true,**{k.split()[0]:v for k,v in est.items()})
