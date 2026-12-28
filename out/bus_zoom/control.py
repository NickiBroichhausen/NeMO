"""Close-ups of the bus instead of the full satellite, no paint. The crop position comes from the true pose (stands in for a detector)."""
import sys,os; sys.path.insert(0,'/home/nicki/code/NeMO')
import numpy as np, cv2, run_spe3r_eval as E
from PIL import Image
from scipy.spatial.transform import Rotation as Rot
root=os.path.expanduser('~/code/Spe3r'); K256,nu=E.load_camera(root); be=E.NemoBackend('checkpoints/checkpoint.pth',K256,nu,0.1,False,500,6.0,0.0,256,0.3); K0=be.K.copy()
for sat,ZOOM in zip(sys.argv[1::2],map(float,sys.argv[2::2])):
    rng=np.random.default_rng(0); names,Rg,tg=E.load_labels(f'{root}/{sat}/labels.json'); refs,q=E.choose_refs_queries(Rg,16,60,0); im=E.read_images(root,sat,[names[i] for i in refs+q],'rgb'); V,F=E.load_mesh(f'{root}/{sat}/models/model_normalized.obj')
    a,b,c=V[F[:,0]],V[F[:,1]],V[F[:,2]]; ar=np.linalg.norm(np.cross(b-a,c-a),axis=1); ce=(a+b+c)/3; ctr=(ce*ar[:,None]).sum(0)/ar.sum(); size=2*np.percentile(np.linalg.norm(V-ctr,axis=1),99.5)
    def crop(i,frac):
        x=Rg[i]@ctr+tg[i]; u=x[:2]/x[2]*K256[0,0]+K256[0,2]; side=frac*size*K256[0,0]/x[2]; o=u-side/2; f=224/side
        return im[names[i]].convert('RGB').transform((224,224),Image.AFFINE,(1/f,0,o[0],0,1/f,o[1]),resample=Image.BICUBIC),np.array([[K256[0,0]*f,0,(K256[0,2]-o[0])*f],[0,K256[1,1]*f,(K256[1,2]-o[1])*f],[0,0,1.]])
    P=(lambda j,u,v:a[j]+u[:,None]*(b-a)[j]+v[:,None]*(c-a)[j]); j=rng.choice(len(F),300000,p=ar/ar.sum()); u,v=rng.random((2,300000)); m=u+v>1; u[m],v[m]=1-u[m],1-v[m]; P=P(j,u,v)
    def gmap(i,k,n=224):
        X=P@Rg[i].T+tg[i]; w=np.round(np.c_[X[:,0]/X[:,2]*k[0,0]+k[0,2],X[:,1]/X[:,2]*k[1,1]+k[1,2]]).astype(int); ok=((w>=0)&(w<n)).all(1); o=np.where(ok)[0][np.argsort(-X[ok,2])]; M=np.full((n,n,3),np.nan); M[w[o,1],w[o,0]]=P[o]; return M
    L=np.linalg.eigh(np.cov(P.T))[1][:,-1]; Y=(P-ctr)/size; al=Y@L; Qp=Y-np.outer(al,L); kk=np.where(abs(al)<.12)[0]; d=Qp[kk[np.argmax(np.linalg.norm(Qp[kk],axis=1))]]; d/=np.linalg.norm(d)
    def paint(i):
        g=np.nan_to_num(gmap(i,K256,256)); ok=(g!=0).any(-1); y=(g-ctr)/size; l=y@L; I=np.array(im[names[i]].convert('RGB')).astype(float); D_=ok&(abs(l)<.12)&(y@d>.075)
        for m_,c_,w_ in((ok&(l>.12),[255,40,40],.55),(ok&(l<-.12),[40,90,255],.55),(D_,[255,240,0],.75)): I[m_]=(1-w_)*I[m_]+w_*np.array(c_)
        return Image.fromarray(I.astype(np.uint8))
    jobs=[('full image',None,0),('zoom',ZOOM,0)]+([('full, painted',None,1),('bus zoom, painted',.36,1)] if sat=='rosetta' else [])
    orig=dict(im)
    for nm,fr,pt in jobs:
        for i in refs+q: im[names[i]]=paint(i) if pt else orig[names[i]]
        D={i:(im[names[i]].convert('RGB'),K0) if fr is None else crop(i,fr) for i in refs[:8]+q}; n=be.encode([D[i][0] for i in refs[:8]],0); rel=[];tr=0
        for i in q:
            be.K=D[i][1]; p=be.pnp(n,D[i][0]); rel.append(None if p is None else Rg[i].T@p['R']); g=gmap(i,D[i][1]).reshape(-1,3); ok=~np.isnan(g[:,0]); po=be._run_pnp(ok[None],be.points_2d[None],np.nan_to_num(g)[None].astype(np.float32),be.K[None],confidence=.99999,iterationsCount=500,reprojectionError=6.,min_inlier_ratio=.3,verbose=False)[0]; tr+=po is not None and E.rot_angle_deg(po[:3,:3],Rg[i])<5
        good=[r for r in rel if r is not None]; print(f'{sat:12s} {nm:18s} rotation right {max(sum(E.rot_angle_deg(r,B)<20 for r in good) for B in good)}/60 | control, true points through the same crop: {tr}/60',flush=True)
    be.K=K0
