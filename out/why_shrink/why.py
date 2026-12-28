"""Why does the decoder shrink a satellite even with CAD points? Shows confidence, PnP pixels and WHERE on the satellite each pixel
is placed; then paints equal-looking panels in different colours (references and test images) to remove the ambiguity."""
import sys,os; sys.path.insert(0,'/home/nicki/code/NeMO')
import numpy as np, torch, cv2, run_spe3r_eval as E
from PIL import Image
root=os.path.expanduser('~/code/Spe3r'); K256,nu=E.load_camera(root); be=E.NemoBackend('checkpoints/checkpoint.pth',K256,nu,0.1,False,500,6.0,0.0,256,0.3); K=be.K; dev=be.device
def umeyama(A,B):
    ma,mb=A.mean(0),B.mean(0); U,S,Vt=np.linalg.svd((B-mb).T@(A-ma)/len(A)); D=np.diag([1,1,np.sign(np.linalg.det(U@Vt))]); R=U@D@Vt; s=np.trace(np.diag(S)@D)/((A-ma)**2).sum(1).mean(); return s,R,mb-s*R@ma
def gtmap(P,R,t,k,n):
    X=P@R.T+t; uv=np.round(X[:,:2]/X[:,2:]*k[0,0]+k[0,2]).astype(int); ok=((uv>=0)&(uv<n)).all(1); o=np.where(ok)[0][np.argsort(-X[ok,2])]
    M=np.full((n,n,3),np.nan); M[uv[o,1],uv[o,0]]=P[o]; return M
COL=np.array([[255,40,40],[40,90,255],[40,220,60],[240,60,230]],float)
for sat in sys.argv[1:]:
    rng=np.random.default_rng(0); z=np.load(f'out/nemo_vs_cad/{sat}.npz',allow_pickle=True); size,ctr,vis,V,F=float(z['size']),z['ctr'],z['vis'],z['V'],z['F']; four=sat in('acrimsat_final','near_07')
    names,Rg,tg=E.load_labels(f'{root}/{sat}/labels.json'); refs,q=E.choose_refs_queries(Rg,8,40,0); q=list(rng.permutation(q)); im=E.read_images(root,sat,[names[i] for i in refs+q],'rgb')
    a,b,d=V[F[:,0]],V[F[:,1]],V[F[:,2]]; ar=np.linalg.norm(np.cross(b-a,d-a),axis=1); j=rng.choice(len(F),400000,p=ar/ar.sum()); u,v=rng.random((2,400000)); m=u+v>1; u[m],v[m]=1-u[m],1-v[m]; P=a[j]+u[:,None]*(b-a)[j]+v[:,None]*(d-a)[j]
    ax=np.linalg.eigh(np.cov((vis-ctr).T))[1][:,-1]
    def part(X):                      # panel index, distance from the middle (fraction of size)
        Y=(X-ctr)/size
        if four: return np.round(np.arctan2(Y[...,1],Y[...,0])/(np.pi/2)).astype(int)%4,np.linalg.norm(Y[...,:2],axis=-1)
        return (Y@ax>0).astype(int),abs(Y@ax)
    lim=.25 if four else .12
    G={i:gtmap(P,Rg[i],tg[i],K,224) for i in refs+q}; paint={}
    for i in refs+q:
        g=gtmap(P,Rg[i],tg[i],K256,256); ok=~np.isnan(g[...,0]); pi,ra=part(np.nan_to_num(g)); I=np.array(im[names[i]].convert('RGB')).astype(float); k=ok&(ra>lim); I[k]=.45*I[k]+.55*COL[pi[k]]; paint[i]=Image.fromarray(I.astype(np.uint8))
    n0=be.encode([im[names[i]] for i in refs],0); Q=n0['surface_points'][0].cpu().numpy().astype(float); s,R,t=umeyama(Q,z['enc']); qc=(ctr-t)@R/s; C=vis[rng.choice(len(vis),1500,replace=False)]; ct=torch.tensor(((C-t)@R/s)[None],dtype=torch.float32,device=dev)
    S=[np.eye(3)]; rows=[]; big=lambda x:cv2.resize(x,(260,260),interpolation=cv2.INTER_NEAREST)
    def poscol(X,ok):                 # colour = where on the satellite; grey/white = the middle
        pi,ra=part(np.nan_to_num(X)); w=np.clip(ra/.45,0,1)[...,None]; o=(1-w)*np.array([235,235,235])+w*COL[pi]; o[~ok]=15; return o.astype(np.uint8)
    for nm,src in (('original',{i:im[names[i]].convert('RGB') for i in refs+q}),('painted',paint)):
        imgs=be.rearrange(be._tensor([src[i] for i in refs]),'t c h w -> 1 t c h w'); be._cache={}
        with torch.no_grad(): n=dict(be.model.encode_images(imgs,ct)); n['features_3d_updated']=n['features_3d']+be.model.point_encoder(ct)
        rat=[];pan=[];ra_=[];cp=[];cb=[];use=[];T=[[] for _ in range(5)]
        for w,i in enumerate(q):
            p=be.pnp(n,src[i]); dd=be._cache[('dec',be._h(src[i]))]; X=s*dd['pts3d'].astype(float)@R.T+t; X=X.reshape(224,224,3); cf=dd['conf'].reshape(224,224); g=G[i]; ok=~np.isnan(g[...,0]); pi,ra=part(np.nan_to_num(g)); pp,rp=part(X); k=ok&(ra>lim*1.5)
            r=np.nan if p is None else (s*(p['R']@qc+p['t']))[2]/(Rg[i]@ctr+tg[i])[2]; rat.append(r); far=k
            if k.sum()>20: ra_.append(np.median(rp[k]/ra[k])); pan.append(np.mean(pp[k]==pi[k])); cp.append(np.median(cf[k])); use.append(np.mean((ra>lim*1.5)[ok&(cf>.1)]))
            kb=ok&(ra<lim*.8); cb.append(np.median(cf[kb]) if kb.any() else np.nan)
            if w<8:
                H=cv2.cvtColor(cv2.applyColorMap((np.clip(cf/1.5,0,1)*255).astype(np.uint8),cv2.COLORMAP_VIRIDIS),cv2.COLOR_BGR2RGB); U=np.array(src[i].resize((224,224))).astype(float)*.6
                if p is not None: U[p['maps']['valid']]=.5*U[p['maps']['valid']]+.5*np.array([255,220,0]); U[p['maps']['inl']]=.3*U[p['maps']['inl']]+.7*np.array([0,255,255])
                for l,x in enumerate((np.array(src[i].resize((224,224))),H,U.astype(np.uint8),poscol(g,ok),poscol(X,ok))): T[l].append(big(x))
                cv2.putText(T[0][-1],'no pose' if p is None else f'scale {r:.2f}',(6,18),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
        for l,x in enumerate(('image','confidence','used by PnP','true place','NeMO place')):
            if nm=='painted' and l==3: continue
            bar=np.full((260,120,3),40,np.uint8); cv2.putText(bar,nm,(6,120),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA); cv2.putText(bar,x,(6,142),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA); rows.append(np.concatenate([bar]+T[l],1))
        rat=np.array(rat); print(f'{sat:15s} {nm:9s} panel pixels: placed at {np.median(ra_):.2f} of true distance from the middle, on the right panel {np.median(pan):.2f}, confidence {np.median(cp):.2f} (body {np.nanmedian(cb):.2f}) | panels are {np.mean(use):.2f} of PnP pixels | scale median {np.nanmedian(rat):.2f}, within 10%: {np.sum(abs(rat-1)<.1)}/40',flush=True)
    cv2.imwrite(f'out/why_shrink/{sat}.png',cv2.cvtColor(np.concatenate(rows,0),cv2.COLOR_RGB2BGR))
