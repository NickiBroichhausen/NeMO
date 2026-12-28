"""Encoder surface points and decoder pointmaps vs the CAD mesh. Alignment (rotation, scale, offset) is fitted from the
ENCODER points and the CAD shape only; the decoder is then drawn in that same frame."""
import sys,os; sys.path.insert(0,'/home/nicki/code/NeMO')
import numpy as np, torch, run_spe3r_eval as E
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
root=os.path.expanduser('~/code/Spe3r'); K256,nu=E.load_camera(root); out='out/nemo_vs_cad'
be=E.NemoBackend('checkpoints/checkpoint.pth',K256,nu,0.1,False,500,6.0,0.0,256,0.3); K=be.K; dev=be.device
def surf(V,F,n,rng):
    a,b,c=V[F[:,0]],V[F[:,1]],V[F[:,2]]; ar=np.linalg.norm(np.cross(b-a,c-a),axis=1); i=rng.choice(len(F),n,p=ar/ar.sum())
    u,v=rng.random((2,n)); m=u+v>1; u[m],v[m]=1-u[m],1-v[m]; return a[i]+u[:,None]*(b-a)[i]+v[:,None]*(c-a)[i]
def gtmap(P,R,t):
    X=P@R.T+t; uv=np.round(X[:,:2]/X[:,2:]*K[0,0]+K[0,2]).astype(int); ok=((uv>=0)&(uv<224)).all(1); o=np.where(ok)[0][np.argsort(-X[ok,2])]
    M=np.full((224,224,3),np.nan); M[uv[o,1],uv[o,0]]=P[o]; return M.reshape(-1,3)
def sixd(x):
    a=torch.nn.functional.normalize(x[:,:3],dim=1); b=torch.nn.functional.normalize(x[:,3:]-(a*x[:,3:]).sum(1,True)*a,dim=1); return torch.stack([a,b,torch.linalg.cross(a,b)],2)
def fit(A,B,R0,s0,steps,lr):
    """many starts at once, two-way chamfer (L1, truncated): min over R,s,t of |s R A + t - B|"""
    x=torch.cat([R0[:,:,0],R0[:,:,1]],1).clone().requires_grad_(); ls=torch.full((len(R0),1),float(np.log(s0)),device=dev).requires_grad_(); t=torch.zeros(len(R0),3,device=dev).requires_grad_()
    opt=torch.optim.Adam([x,ls,t],lr=lr)
    for k in range(steps+1):
        Y=ls.exp()[:,:,None]*(A[None]@sixd(x).transpose(1,2))+t[:,None]; d=torch.cdist(Y,B[None].expand(len(Y),-1,-1))
        l=.5*(d.min(2)[0].clamp(max=.3).mean(1)+d.min(1)[0].clamp(max=.3).mean(1))
        if k==steps: break
        opt.zero_grad(); l.sum().backward(); opt.step()
    return l.detach(),sixd(x).detach(),ls.exp().detach()[:,0],t.detach()
def align(Q,P,rng):          # both in own units; P is divided by its size
    ca,cb=np.median(Q,0),P.mean(0); size=2*np.percentile(np.linalg.norm(P-cb,axis=1),99)
    A=(Q-ca); B=(P-cb)/size; s0=np.median(np.linalg.norm(B,axis=1))/np.median(np.linalg.norm(A,axis=1))
    T=lambda x:torch.tensor(x,dtype=torch.float32,device=dev)
    R0=T(Rot.random(384,random_state=0).as_matrix())
    l,R,s,t=fit(T(A[rng.choice(len(A),300,replace=False)]),T(B[rng.choice(len(B),300,replace=False)]),R0,s0,60,.04)
    top=l.argsort()[:24]; l,R,s,t=fit(T(A[rng.choice(len(A),1000,replace=False)]),T(B[rng.choice(len(B),1000,replace=False)]),R[top],float(s[top].median()),80,.01)
    o=l.argsort().cpu().numpy(); l,R,s,t=[z.cpu().numpy().astype(float) for z in (l,R,s,t)]
    keep=[]
    for i in o:                                  # drop near-duplicates: keep clearly different rotations only
        if all(E.rot_angle_deg(R[i],R[j])>15 for j in keep): keep.append(i)
    return [(l[i],lambda X,i=i:(s[i]*(X-ca)@R[i].T+t[i])*size+cb) for i in keep],size
def visible(P,Rg,tg,ids): return np.concatenate([(lambda m:m[~np.isnan(m[:,0])])(gtmap(P,Rg[i],tg[i])) for i in ids])
sats=sys.argv[1:]
for sat in sats:
    rng=np.random.default_rng(0); names,Rg,tg=E.load_labels(f'{root}/{sat}/labels.json'); refs,q=E.choose_refs_queries(Rg,8,24,0)
    im=E.read_images(root,sat,[names[i] for i in refs+q],'rgb'); V,F=E.load_mesh(f'{root}/{sat}/models/model_normalized.obj'); P=surf(V,F,300000,rng); ctr=P.mean(0)
    vis=visible(P,Rg,tg,range(0,len(Rg),50)); vis=vis[rng.choice(len(vis),20000)]; tP=cKDTree(P[:150000])       # surface that can be seen from outside
    G=[np.eye(3)]; symname='none'; sz=2*np.percentile(np.linalg.norm(P-ctr,axis=1),99); sub=P[rng.choice(len(P),3000)]
    for a in (60,90,180):
        r=Rot.from_euler('z',a,degrees=True).as_matrix()
        if tP.query((sub-ctr)@r.T+ctr)[0].mean()/sz<.008: G=[np.linalg.matrix_power(r,k) for k in range(360//a)]; symname=f'{a} deg'; break
    nemo=be.encode([im[names[i]] for i in refs],0); Q=nemo['surface_points'][0].detach().cpu().numpy(); ud=nemo['distances'][0,:,0].detach().cpu().numpy()
    fits,size=align(Q,vis,rng); GT={i:gtmap(P,Rg[i],tg[i]) for i in refs+q}; dec={}
    for i in refs+q: be.pnp(nemo,im[names[i]]); d=be._cache[('dec',be._h(im[names[i]]))]; ok=np.where(~np.isnan(GT[i][:,0]))[0]; ok=rng.choice(ok,min(1500,len(ok)),replace=False); GT[i]=GT[i][ok]; dec[i]=(d['pts3d'][ok].astype(float),d['conf'][ok])
    def corr(f,i):            # share of object pixels whose decoder point lies within 10% of size of the true point (one symmetry turn per image)
        X=f(dec[i][0]); g=GT[i]; return max(np.mean(np.linalg.norm((g-ctr)@S.T+ctr-X,axis=1)<.1*size) for S in G)
    cand=[f for f in fits if f[0]<1.15*fits[0][0]]; sc=[np.mean([corr(f[1],i) for i in refs]) for f in cand]; b=int(np.argmax(sc)); T=cand[b][1]
    Y=T(Q); acc=tP.query(Y)[0]/size; comp=cKDTree(Y).query(vis)[0]/size; far=np.linalg.norm(vis-ctr,axis=1)>.25*size
    on=lambda i:np.mean(tP.query(T(dec[i][0]))[0]<.03*size)
    r=dict(enc_on_cad=np.mean(acc<.03),cad_covered=np.mean(comp<.03),outer_covered=np.mean(comp[far]<.03),dec_ref_surface=np.mean([on(i) for i in refs]),dec_ref=np.mean([corr(T,i) for i in refs]),dec_q_surface=np.mean([on(i) for i in q]),dec_q=np.mean([corr(T,i) for i in q]))
    # control: random points in the bounding box, and the same encoder points fitted to another satellite
    other='tess' if sat!='tess' else 'proba_2'; V2,F2=E.load_mesh(f'{root}/{other}/models/model_normalized.obj'); P2=surf(V2,F2,100000,rng); f2,s2=align(Q,P2,rng); Y2=f2[0][1](Q)
    r['wrong_cad_on']=np.mean(cKDTree(P2).query(Y2)[0]/s2<.03); r['wrong_cad_covered']=np.mean(cKDTree(Y2).query(P2[:20000])[0]/s2<.03)
    print(f"{sat:15s} sym {symname:7s} cands {len(cand):2d}/{len(fits):2d} chamfer {cand[b][0]:.3f} vs wrong CAD {f2[0][0]:.3f} | ENCODER on CAD {r['enc_on_cad']:.2f}, CAD covered {r['cad_covered']:.2f} (outer {r['outer_covered']:.2f}) | wrong CAD: on {r['wrong_cad_on']:.2f}, covered {r['wrong_cad_covered']:.2f} | DECODER refs: on surface {r['dec_ref_surface']:.2f}, right place {r['dec_ref']:.2f} | queries: on surface {r['dec_q_surface']:.2f}, right place {r['dec_q']:.2f}",flush=True)
    D=[]
    for i in refs+q[::6]:
        X=T(dec[i][0]); g=GT[i]
        es=[np.linalg.norm((g-ctr)@S.T+ctr-X,axis=1)/size for S in G]; e=es[int(np.argmax([np.mean(z<.1) for z in es]))]; D.append(np.c_[X,e,dec[i][1]])
    np.savez(f'{out}/{sat}.npz',V=V,F=F,enc=Y,dec=np.array(D,dtype=object),dec_names=[('ref ' if k<8 else 'query ')+names[i] for k,i in enumerate(refs+q[::6])],img=np.stack([np.array(im[names[i]].convert('RGB')) for i in refs+q[::6]]),size=size,ctr=ctr,vis=vis[:6000],**r)
