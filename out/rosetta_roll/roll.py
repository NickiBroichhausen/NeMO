"""Is the wrong rotation on two-panel satellites a symmetry flip? Error split into tilt of the long axis and roll around it.
Paint: none / ends differ / ends AND front-back sides differ. CAD points as stand-in for a better encoder."""
import sys,os; sys.path.insert(0,'/home/nicki/code/NeMO')
import numpy as np
src=open('/home/nicki/code/NeMO/out/why_shrink/why.py').read().split('for sat in sys.argv[1:]:')
exec(src[0]); from scipy.spatial.transform import Rotation as Rot
SIDE=np.array([[255,40,40],[40,90,255],[255,230,0],[0,230,120]],float)   # end red / end blue / front yellow / back green
body=src[1].split("    G={i:gtmap")[0]
for sat in sys.argv[1:]:
    exec('if 1:\n'+body)
    pn=vis[abs((vis-ctr)@ax)/size>.2]; w,U=np.linalg.eigh(np.cov((pn-pn.mean(0)).T)); nrm=U[:,0]; print(f'\n{sat}: panel thickness/width/length spread {np.sqrt(w).round(3).tolist()}')
    two={};four_={}
    for i in refs+q:
        g=gtmap(P,Rg[i],tg[i],K256,256); ok=~np.isnan(g[...,0]); pi,ra=part(np.nan_to_num(g)); I=np.array(im[names[i]].convert('RGB')).astype(float); k=ok&(ra>lim); side=int(((-Rg[i].T@tg[i])-ctr)@nrm>0)
        for D,c in((two,pi),(four_,np.where(ra>.3,pi,2+side))): J=I.copy(); J[k]=.45*J[k]+.55*SIDE[c[k]]; D[i]=Image.fromarray(J.astype(np.uint8))
    n0=be.encode([im[names[i]] for i in refs],0); Q=n0['surface_points'][0].cpu().numpy().astype(float); s,R,t=umeyama(Q,z['enc']); C=vis[rng.choice(len(vis),1500,replace=False)]; ct=torch.tensor(((C-t)@R/s)[None],dtype=torch.float32,device=dev)
    sheet=[]
    for nm,S_ in(('original',{i:im[names[i]].convert('RGB') for i in refs+q}),('ends painted',two),('ends + sides',four_)):
        be._cache={}; imgs=be.rearrange(be._tensor([S_[i] for i in refs]),'t c h w -> 1 t c h w')
        with torch.no_grad(): n=dict(be.model.encode_images(imgs,ct)); n['features_3d_updated']=n['features_3d']+be.model.point_encoder(ct)
        rel=[]
        for i in q: p=be.pnp(n,S_[i]); rel.append(None if p is None else Rg[i].T@p['R'])
        good=[r for r in rel if r is not None]; B=max(good,key=lambda b:sum(E.rot_angle_deg(r,b)<20 for r in good))
        near=[r for r in good if E.rot_angle_deg(r,B)<20]; B=Rot.from_matrix(np.stack(near)).mean().as_matrix()
        tilt=[];roll=[];err=[]
        for r in good:
            D=r@B.T; v=D@ax; tl=np.degrees(np.arccos(np.clip(v@ax,-1,1))); err.append(float(E.rot_angle_deg(r,B)))
            if tl>90: continue
            e=np.cross(v,ax); T=Rot.from_rotvec(e/max(np.linalg.norm(e),1e-9)*np.radians(tl)).as_matrix(); rv=Rot.from_matrix(T@D).as_rotvec(); tilt.append(tl); roll.append(abs(np.degrees(np.linalg.norm(rv))))
        roll=np.array(roll); tilt=np.array(tilt)
        print(f'  {nm:13s} right {np.sum(np.array(err)<20)}/40 | long axis right (same end) {np.sum(tilt<20)}/40 | roll of those: <20 deg {np.sum(roll[tilt<20]<20)}, 20-160 {np.sum((roll[tilt<20]>=20)&(roll[tilt<20]<160))}, >160 {np.sum(roll[tilt<20]>=160)} | rolls {np.sort(roll[tilt<20]).astype(int).tolist()}',flush=True)
        row=[]
        for w_,i in enumerate(q[:9]):
            rr=None if rel[w_] is None else Rg[i]@rel[w_]@B.T@np.eye(3)
            e=np.nan if rr is None else E.rot_angle_deg(rel[w_],B); row.append(E.rot_tile(S_[i],V,F,K256,Rg[i],tg[i],rr if rr is None else rr,f'{nm} {"NO POSE" if rr is None else f"{e:.0f} deg"}',size=230))
        sheet.append(np.concatenate(row,1))
    cv2.imwrite(f'out/rosetta_roll/{sat}.png',cv2.cvtColor(np.concatenate(sheet,0),cv2.COLOR_RGB2BGR))
