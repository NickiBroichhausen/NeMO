"""Rosetta: does a brightly painted dish fix the roll, with NeMO's own points and with CAD points? argv: half (0/1)."""
import sys,os; sys.path.insert(0,'/home/nicki/code/NeMO'); half=int(sys.argv[1]); sat='rosetta'
src=open('/home/nicki/code/NeMO/out/why_shrink/why.py').read().split('for sat in sys.argv[1:]:'); exec(src[0]); from scipy.spatial.transform import Rotation as Rot
exec('if 1:\n'+src[1].split("    G={i:gtmap")[0].replace("Rg,8,40,0); q=list(rng.permutation(q))","Rg,8,80,0); q=list(rng.permutation(q))[half*40:half*40+40]"))
al=(P-ctr)@ax/size; Qp=(P-ctr)/size-np.outer(al,ax); k=np.where(abs(al)<.12)[0]; dd_=Qp[k[np.argmax(np.linalg.norm(Qp[k],axis=1))]]; dd_/=np.linalg.norm(dd_)
isd=lambda X:(abs((X-ctr)@ax/size)<.12)&((X-ctr)@dd_/size>.075)
ends={};both={};dish={};npx={}
for i in refs+q:
    g=np.nan_to_num(gtmap(P,Rg[i],tg[i],K256,256)); ok=(g!=0).any(-1); pi,ra=part(g); I=np.array(im[names[i]].convert('RGB')).astype(float); e=ok&(ra>lim); d=ok&isd(g); npx[i]=int(d.sum())
    for D,a_,b_ in((ends,1,0),(both,1,1),(dish,0,1)):
        J=I.copy()
        if a_: J[e]=.45*J[e]+.55*COL[pi[e]]
        if b_: J[d]=.25*J[d]+.75*np.array([255,240,0])
        D[i]=Image.fromarray(J.astype(np.uint8))
n0=be.encode([im[names[i]] for i in refs],0); Q=n0['surface_points'][0].cpu().numpy().astype(float); s,R,t=umeyama(Q,z['enc']); C=vis[rng.choice(len(vis),1500,replace=False)]; ct=torch.tensor(((C-t)@R/s)[None],dtype=torch.float32,device=dev); sheet=[]
seen=np.array([npx[i] for i in q]); print(f'half {half}: dish visible in {np.sum(seen>=40)}/40 images, median {int(np.median(seen[seen>=40]))} of 256x256 pixels; references showing it: {sum(npx[i]>=40 for i in refs)}/8',flush=True)
for pn,S_ in(('ends',ends),('ends+dish',both),('dish only',dish)):
    for own in(1,0):
        be._cache={}; be._cache_key=None; L=[S_[i] for i in refs]
        if own: n=be.encode(L,half)
        else:
            with torch.no_grad(): n=dict(be.model.encode_images(be.rearrange(be._tensor(L),'t c h w -> 1 t c h w'),ct)); n['features_3d_updated']=n['features_3d']+be.model.point_encoder(ct)
        rel=[]
        for i in q: p=be.pnp(n,S_[i]); rel.append(None if p is None else Rg[i].T@p['R'])
        good=[r for r in rel if r is not None]; B=max(good,key=lambda b:sum(E.rot_angle_deg(r,b)<20 for r in good)); B=Rot.from_matrix(np.stack([r for r in good if E.rot_angle_deg(r,B)<20])).mean().as_matrix()
        err=np.array([180. if r is None else float(E.rot_angle_deg(r,B)) for r in rel]); tl=np.array([180. if r is None else np.degrees(np.arccos(np.clip((r@B.T@ax)@ax,-1,1))) for r in rel]); ok=err<20; v=seen>=40
        A_=[];B_=[]
        for i in refs:
            be.pnp(n,S_[i]); o=be._cache[('dec',be._h(S_[i]))]; g=gtmap(P,Rg[i],tg[i],K,224).reshape(-1,3); kk=~np.isnan(g[:,0])&(o['conf']>.5); A_.append(o['pts3d'][kk].astype(float)); B_.append(g[kk])
        A_,B_=np.concatenate(A_),np.concatenate(B_); f=umeyama(A_,B_) if len(A_)>200 else None
        print(f"  {pn:10s} {'NeMO points' if own else 'CAD points ':11s} long axis {np.sum(tl<20)}/40 | rotation right {ok.sum()}/40 | dish visible: {ok[v].sum()}/{v.sum()}, hidden: {ok[~v].sum()}/{(~v).sum()}",flush=True)
        if own and f: np.savez(f'out/dish/hull_{pn.replace(" ","_")}_{half}.npz',hull=((f[0]*n['surface_points'][0].cpu().numpy()@f[1].T+f[2])-ctr)/size,ax=ax,d=dd_)
        if pn!='dish only':
            row=[]
            for w_ in np.where(v)[0][:9]: i=q[w_]; row.append(E.rot_tile(S_[i],V,F,K256,Rg[i],tg[i],None if rel[w_] is None else Rg[i]@rel[w_]@B.T,f"{pn} {'NeMO' if own else 'CAD'} {err[w_]:.0f} deg",size=230))
            sheet.append(np.concatenate(row,1))
cv2.imwrite(f'out/dish/overlay_{half}.png',cv2.cvtColor(np.concatenate(sheet,0),cv2.COLOR_RGB2BGR))
