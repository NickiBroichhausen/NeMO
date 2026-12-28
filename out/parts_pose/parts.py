"""Pose from part masks: every part (bus, panels, dish) is ONE ellipsoid; search the pose whose drawn ellipsoids best cover the true part masks.
Every panel order is tried. No NeMO, no image features. Oracle: part masks from CAD + true pose; reference poses true. argv: satellite, then conditions (cad, ref, drawn, outline, rough)"""
import sys,os,itertools; sys.path.insert(0,'/home/nicki/code/NeMO')
import numpy as np, torch, cv2, run_spe3r_eval as E
from scipy.spatial.transform import Rotation as Rot
root=os.path.expanduser('~/code/Spe3r'); K256,nu=E.load_camera(root); f0,c0=K256[0,0],K256[0,2]; dev='cuda' if torch.cuda.is_available() else 'cpu'
T=lambda x:torch.tensor(np.asarray(x),dtype=torch.float32,device=dev)
def label_map(P,lab,R,t,n=256):
    X=P@R.T+t; uv=np.round(X[:,:2]/X[:,2:]*f0+c0).astype(int); ok=((uv>=0)&(uv<n)).all(1); o=np.where(ok)[0][np.argsort(-X[ok,2])]
    M=np.full((n,n),-1); M[uv[o,1],uv[o,0]]=lab[o]; return M
def draw(m,A,R,t,n):                       # H poses -> H,n,n part index (-1 = empty)
    u=(torch.arange(n,device=dev)+.5)*256/n-.5; y,x=torch.meshgrid(u,u,indexing='ij'); ray=torch.stack([(x-c0)/f0,(y-c0)/f0,torch.ones_like(x)],-1).reshape(-1,3); out=[]
    for a in range(0,len(R),200):
        r=R[a:a+200]; d=torch.einsum('nj,hjk->hnk',ray,r); o=-torch.einsum('hj,hjk->hk',t[a:a+200],r); lam=[]
        for k in range(len(m)):
            q=o-m[k]; Ad=d@A[k]; aa=(Ad*d).sum(-1); b=(Ad*q[:,None]).sum(-1); c=((q@A[k])*q).sum(-1)[:,None]-1; D=b*b-aa*c; lam.append(torch.where(D>0,(-b-D.clamp(min=0).sqrt())/aa,torch.inf))
        v,i=torch.stack(lam,-1).min(-1); out.append(torch.where(torch.isinf(v),-1,i).reshape(-1,n,n))
    return torch.cat(out)
OUT=False
def small(M,n):                            # majority-free downsample: nearest
    i=((np.arange(n)+.5)*256/n).astype(int); return T(M[np.ix_(i,i)]).long()
def score(L,M,nk,npan):                    # mean IoU over parts, best panel order
    if OUT: L=torch.where(L>=0,0,-1); M=torch.where(M>=0,0,-1)
    H=len(L); a=torch.stack([(L==k).reshape(H,-1) for k in range(nk)],1).float(); b=torch.stack([(M==k).reshape(-1) for k in range(nk)]).float()
    I=torch.einsum('hkn,jn->hkj',a,b); U=a.sum(-1)[:,:,None]+b.sum(-1)[None,None]-I; J=I/U.clamp(min=1); here=((a.sum(-1)[:,:,None]+b.sum(-1)[None,None])>0).float(); best=None
    for p in itertools.permutations(range(npan)):
        j=list(p)+list(range(npan,nk)); s=J[:,range(nk),j].sum(1)/here[:,range(nk),j].sum(1).clamp(min=1); best=s if best is None else torch.maximum(best,s)
    return best
ROT0=T(Rot.random(3000,random_state=0).as_matrix())
def fit(m,A,M256,npan,g):
    nk=len(m); R=ROT0; t=torch.zeros(len(R),3,device=dev); t[:,2]=5.5; M=small(M256,48); w=(M>=0).float(); u=((torch.arange(48,device=dev)+.5)*256/48-.5-c0)/f0; am=w.sum(); cx=(w.sum(0)*u).sum()/am; cy=(w.sum(1)*u).sum()/am
    for _ in range(2):
        l=(draw(m,A,R,t,48)>=0).float(); ar=l.sum((1,2)).clamp(min=1); rx=(l.sum(1)*u).sum(1)/ar; ry=(l.sum(2)*u).sum(1)/ar
        z=(t[:,2]*(ar/am).sqrt().clamp(.8,1.25)).clamp(3,9); t=torch.stack([(t[:,0]/t[:,2]+cx-rx)*z,(t[:,1]/t[:,2]+cy-ry)*z,z],1)
    s=score(draw(m,A,R,t,48),M,nk,npan); o=s.topk(400).indices; co=(torch.einsum('aij,bij->ab',R[o],R[o])-1)/2; pick=[]
    for a in range(400):                   # best starts that differ by more than 20 deg
        if len(pick)<32 and (not pick or co[a,pick].max()<np.cos(np.radians(20))): pick.append(a)
    i=o[pick]; R,t,s=R[i],t[i],s[i]; M=small(M256,96); s=score(draw(m,A,R,t,96),M,nk,npan)
    for sig in(.2,.15,.1,.07,.05,.03,.02,.01):   # each start searches around itself
        n=20; dR=T(Rot.from_rotvec(g.normal(0,sig,(len(R)*n,3))).as_matrix()); R2=dR@R.repeat_interleave(n,0); t2=t.repeat_interleave(n,0)+T(g.normal(0,1,(len(R)*n,3))*[sig*.2,sig*.2,sig*2]); s2=score(draw(m,A,R2,t2,96),M,nk,npan).reshape(-1,n); v,j=s2.max(1); j=j+torch.arange(len(R),device=dev)*n; b=v>s; R=torch.where(b[:,None,None],R2[j],R); t=torch.where(b[:,None],t2[j],t); s=torch.where(b,v,s)
    o=s.argsort(descending=True); return R[o].cpu().numpy().astype(float),t[o].cpu().numpy().astype(float),s[o].cpu().numpy()
def rough(M,g,nk):                         # sloppy masks: each part shifted by up to 4 px and grown or shrunk by 2 px
    o=np.full_like(M,-1)
    for k in range(nk):
        a=(M==k).astype(np.uint8); a=(cv2.dilate if g.random()<.5 else cv2.erode)(a,np.ones((5,5),np.uint8)); a=cv2.warpAffine(a,np.array([[1,0,g.integers(-4,5)],[0,1,g.integers(-4,5)]],float),(256,256),flags=0); o[a>0]=k
    return o
def ell(mu,S): w,U=np.linalg.eigh(S); w=np.maximum(2*np.sqrt(np.maximum(w,0)),.012); return mu,U@np.diag(1/w**2)@U.T
for sat in sys.argv[1:2]:
    z=np.load(f'out/nemo_vs_cad/{sat}.npz',allow_pickle=True); size,ctr,vis,V,F=float(z['size']),z['ctr'],z['vis'],z['V'],z['F']; four=sat=='acrimsat_final'; rng=np.random.default_rng(0)
    names,Rg,tg=E.load_labels(f'{root}/{sat}/labels.json'); refs,q=E.choose_refs_queries(Rg,8,40,0); q=list(rng.permutation(q)); im=E.read_images(root,sat,[names[i] for i in refs+q],'rgb')
    tri=V[F]; ar=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1); ti=rng.choice(len(F),1500000,p=ar/ar.sum()); b=rng.random((len(ti),2)); b[b.sum(1)>1]=1-b[b.sum(1)>1]; P=tri[ti,0]+b[:,:1]*(tri[ti,1]-tri[ti,0])+b[:,1:]*(tri[ti,2]-tri[ti,0])
    w_,U_=np.linalg.eigh(np.cov((vis-ctr).T)); Q=(P-ctr)/size
    if four:                               # spin axis = direction of least spread; panels = four arms
        ax=U_[:,0]; e1,e2=U_[:,1],U_[:,2]; x,y=Q@e1,Q@e2; r=np.hypot(x,y); th=np.arctan2(y,x); h=np.histogram(th[r>.35]%(np.pi/2),45)[0]; ph=np.angle((np.exp(4j*th[r>.35])).sum())/4; lab=np.where(r>.25,np.round((th-ph)/(np.pi/2)).astype(int)%4,4); npan=4; nm=['panel']*4+['bus']
        SYM=[Rot.from_rotvec(ax*k*np.pi/2).as_matrix() for k in range(4)]
    else:
        ax=U_[:,-1]; al=Q@ax; Qp=Q-np.outer(al,ax); k=np.where(abs(al)<.12)[0]; d_=Qp[k[np.argmax(np.linalg.norm(Qp[k],axis=1))]]; d_/=np.linalg.norm(d_); lab=np.where(al>.12,0,np.where(al<-.12,1,np.where(Q@d_>.075,3,2))); npan=2; nm=['panel','panel','bus','dish']
        SYM=[np.eye(3),Rot.from_rotvec(d_*np.pi).as_matrix()]
    nk=len(nm); L={i:label_map(P,lab,Rg[i],tg[i]) for i in refs+q}
    cad=[ell(P[lab==k].mean(0),np.cov(P[lab==k].T)) for k in range(nk)]; own=[]
    for k in range(nk):                    # blob from the 8 reference masks only: centre by triangulation, spread by least squares
        Aa=[];bb=[];rows=[];rhs=[]; seen=[i for i in refs if (L[i]==k).sum()>=30]
        for i in seen:
            yx=np.argwhere(L[i]==k)[:,::-1]; u=(yx.mean(0)-c0)/f0; Aa.append(Rg[i][:2]-u[:,None]*Rg[i][2]); bb.append(u*tg[i][2]-tg[i][:2])
        mu=np.linalg.lstsq(np.concatenate(Aa),np.concatenate(bb),rcond=None)[0]
        for i in seen:
            yx=np.argwhere(L[i]==k)[:,::-1]; C=np.cov(yx.T)*((Rg[i]@mu+tg[i])[2]/f0)**2; B=Rg[i][:2]
            for a_,b_ in((0,0),(1,1),(0,1)): G=np.outer(B[a_],B[b_]); G=(G+G.T)/2; rows.append([G[0,0],G[1,1],G[2,2],2*G[0,1],2*G[0,2],2*G[1,2]]); rhs.append(C[a_,b_])
        s=np.linalg.lstsq(np.array(rows),np.array(rhs),rcond=None)[0]; own.append(ell(mu,np.array([[s[0],s[3],s[4]],[s[3],s[1],s[5]],[s[4],s[5],s[2]]])))
        print(f'{sat} {nm[k]}: seen in {len(seen)}/8 references, blob centre {100*np.linalg.norm(mu-cad[k][0]):.1f} cm from CAD one',flush=True)
    err=lambda R,i:min(float(E.rot_angle_deg(R,Rg[i]@S)) for S in SYM); sheet=[]
    for cond in sys.argv[2:]:
        OUT=cond=='outline'; bn,Bl=('CAD blobs',cad) if cond in('cad','drawn') else ('reference blobs',own)
        m,A=T([b[0] for b in Bl]),T([b[1] for b in Bl])
        for mode in(cond,):   # 'drawn' = masks made from the blobs themselves: checks the search
            g=np.random.default_rng(1); e1_=[];eb=[];dz=[];ds=[];gt=[];cam=[]
            Nq=40 if cond=='ref' else 20
            for w,i in enumerate(q[:Nq]):
                M=L[i] if mode in('cad','ref','outline') else rough(L[i],g,nk) if mode=='rough' else draw(m,A,T(Rg[i][None]),T(tg[i][None]),256)[0].cpu().numpy()
                R,t,s=fit(m,A,M,npan,g); keep=[0]
                for j in range(1,len(R)):
                    if len(keep)<4 and all(min(float(E.rot_angle_deg(R[j],R[h]@S)) for S in SYM)>25 for h in keep): keep.append(j)
                ee=[err(R[j],i) for j in keep]; e1_.append(ee[0]); eb.append(min(ee[:2])); dz.append(t[0][2]/tg[i][2]); ds.append(int((M==3).sum()) if not four else 99); gt.append(float(score(draw(m,A,T(Rg[i][None]),T(tg[i][None]),128),small(M,128),nk,npan)[0])-s[0])
                # is the wrong answer the front/back mirror? compare viewing direction of the parts seen in the image plane
                if w<10:
                    PAL=np.array([[255,60,60],[60,110,255],[70,220,80],[240,80,230],[150,150,150]] if four else [[255,60,60],[60,110,255],[150,150,150],[255,235,0]]+[[0,0,0]],np.uint8); PAL=np.vstack([PAL,[[0,0,0]]]).astype(np.uint8); S_=min(SYM,key=lambda S:float(E.rot_angle_deg(R[0],Rg[i]@S)))
                    a=E.rot_tile(im[names[i]],V,F,K256,Rg[i],tg[i],R[0]@S_.T,f'{bn} {ee[0]:.0f} / 2nd {ee[1] if len(ee)>1 else -1:.0f} deg',size=230); c=cv2.resize(PAL[M],(230,230),interpolation=0); d=cv2.resize(PAL[draw(m,A,T(R[:1]),T(t[:1]),256)[0].cpu().numpy()],(230,230),interpolation=0); sheet.append(np.concatenate([a,c,d],0))
            e1_,eb,dz,ds,gt=map(np.array,(e1_,eb,dz,ds,gt)); ok=e1_<20; v=ds>=40
            print(f'{sat} {bn} [{mode}]: right {ok.sum()}/{Nq}, right within best two {np.sum(eb<20)}/{Nq}, median of right {np.median(e1_[ok]) if ok.any() else -1:.0f} deg | dish seen {ok[v].sum()}/{v.sum()}, hidden {ok[~v].sum()}/{(~v).sum()} | distance within 10%: {np.sum(abs(dz-1)<.1)}/{Nq} | wrong ones: true pose scores better than answer in {np.sum(gt[~ok]>0)}, gap {np.median(gt[~ok]) if (~ok).any() else 0:.3f} | errors {np.sort(e1_).round()[::3].astype(int).tolist()}',flush=True)
        n=len(sheet)//2; cv2.imwrite(f'out/parts_pose/{sat}_{cond}.png',cv2.cvtColor(np.concatenate([np.concatenate(sheet[:n],1),np.concatenate(sheet[n:],1)],0),cv2.COLOR_RGB2BGR)); sheet=[]
