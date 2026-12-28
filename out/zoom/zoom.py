"""Zoomed crops (true bounding box, stands in for a detector) and more references: effect on hull, shape and rotation."""
import sys; sys.path.insert(0,'/home/nicki/code/NeMO')
exec(open('out/nemo_vs_cad/compare.py').read().split('sats=sys.argv')[0].replace("random(384","random(192"))
from PIL import Image
def um(A,B):
    ma,mb=A.mean(0),B.mean(0); U,S,Vt=np.linalg.svd((B-mb).T@(A-ma)/len(A)); D=np.diag([1,1,np.sign(np.linalg.det(U@Vt))]); R=U@D@Vt; s=np.trace(np.diag(S)@D)/((A-ma)**2).sum(1).mean(); return s,R,mb-s*R@ma
def gmap(P,R,t,k):
    X=P@R.T+t; uv=np.round(np.c_[X[:,0]/X[:,2]*k[0,0]+k[0,2],X[:,1]/X[:,2]*k[1,1]+k[1,2]]).astype(int); ok=((uv>=0)&(uv<224)).all(1); o=np.where(ok)[0][np.argsort(-X[ok,2])]
    M=np.full((224,224,3),np.nan); M[uv[o,1],uv[o,0]]=P[o]; return M.reshape(-1,3)
for sat in sys.argv[1:]:
    rng=np.random.default_rng(0); names,Rg,tg=E.load_labels(f'{root}/{sat}/labels.json'); refs,q=E.choose_refs_queries(Rg,8,24,0); more=[int(i) for i in E.farthest_point_views(Rg,64,0) if i not in q and i not in refs][:24]
    im=E.read_images(root,sat,[names[i] for i in refs+more+q],'rgb'); V,F=E.load_mesh(f'{root}/{sat}/models/model_normalized.obj'); P=surf(V,F,300000,rng); ctr=P.mean(0); vis=visible(P,Rg,tg,range(0,len(Rg),50)); vis=vis[rng.choice(len(vis),20000)]; tP=cKDTree(P[:150000]); size=2*np.percentile(np.linalg.norm(P-ctr,axis=1),99)
    flips=[Rot.from_euler(a,180,degrees=True).as_matrix() for a in 'xyz']; S=[np.eye(3)]+flips if sat in('juice','rosetta') else [Rot.from_euler('z',a,degrees=True).as_matrix() for a in range(0,360,90)] if sat in('acrimsat_final','near_07') else [np.eye(3)]
    def crop(i):
        X=P[:60000]@Rg[i].T+tg[i]; uv=X[:,:2]/X[:,2:]*K256[0,0]+K256[0,2]; lo,hi=np.clip(uv.min(0),0,255),np.clip(uv.max(0),0,255); side=max(hi-lo)*1.1; o=(lo+hi)/2-side/2; f=224/side
        return im[names[i]].convert('RGB').transform((224,224),Image.AFFINE,(1/f,0,o[0],0,1/f,o[1]),resample=Image.BICUBIC),np.array([[K256[0,0]*f,0,(K256[0,2]-o[0])*f],[0,K256[1,1]*f,(K256[1,2]-o[1])*f],[0,0,1.]]),side/256
    cr={i:crop(i) for i in refs+more+q}; fl={i:(im[names[i]],K,1.) for i in cr}; z=np.array([cr[i][2] for i in q]); print(f'\n{sat}: the satellite spans {np.median(z)/1.1:.2f} of the image width (median), zoom gain {np.median(1/z):.2f}x, max {np.max(1/z):.2f}x',flush=True); save={}
    for nm,src,rr in [('as is, 8 refs',fl,refs),('zoom, 8 refs',cr,refs),('zoom, 32 refs',cr,refs+more)]:
        nemo=be.encode([src[i][0] for i in rr],0); Q=nemo['surface_points'][0].detach().cpu().numpy().astype(float); fits,_=align(Q,vis,rng); Y=fits[0][1](Q); d=tP.query(Y)[0]/size; cov=np.mean(cKDTree(Y).query(vis)[0]<.03*size); rel=[];sh=[]
        for i in q:
            be.K=src[i][1]; p=be.pnp(nemo,src[i][0]); X=be._cache[('dec',be._h(src[i][0]))]['pts3d'].astype(float); g=gmap(P,Rg[i],tg[i],src[i][1]); ok=np.where(~np.isnan(g[:,0]))[0]; ok=rng.choice(ok,min(700,len(ok)),replace=False); X,g=X[ok],g[ok]; rel.append(None if p is None else Rg[i].T@p['R']); b=0
            for _ in range(150):
                k=rng.choice(len(X),4,replace=False)
                try: s,R,t=um(X[k],g[k])
                except np.linalg.LinAlgError: continue
                b=max(b,np.mean(np.linalg.norm(s*X@R.T+t-g,axis=1)<.05*size))
            sh.append(b)
        cnt=max(sum(r is not None and min(E.rot_angle_deg(r,g@B) for g in S)<20 for r in rel) for B in rel if B is not None)
        print(f'  {nm:14s} encoder points in empty space {np.mean(d>.05):.2f}, CAD covered {cov:.2f} | shape ok ignoring rotation {np.median(sh):.2f} | rotation right {cnt}/24',flush=True); save[nm]=Y-ctr
    np.savez(f'out/zoom/{sat}.npz',vis=vis-ctr,size=size,**save); Image.fromarray(np.concatenate([np.concatenate([np.array(im[names[i]].convert('RGB').resize((224,224))),np.array(cr[i][0])],0) for i in q[1::3][:8]],1)).save(f'out/zoom/crops_{sat}.png')
