"""Which panel is it? How well can the panel (or the turn of the whole satellite) be read from the features at each stage.
Decoder uses CAD points as a stand-in for a better encoder. Probe = small MLP trained on 300 images, tested on 120 others."""
import sys,os; sys.path.insert(0,'/home/nicki/code/NeMO')
import numpy as np, torch, torch.nn as nn, json, run_spe3r_eval as E
from scipy.spatial import cKDTree
root=os.path.expanduser('~/code/Spe3r'); K256,nu=E.load_camera(root); be=E.NemoBackend('checkpoints/checkpoint.pth',K256,nu); K=be.K; dev=be.device; M=be.model
def umeyama(A,B):
    ma,mb=A.mean(0),B.mean(0); U,S,Vt=np.linalg.svd((B-mb).T@(A-ma)/len(A)); D=np.diag([1,1,np.sign(np.linalg.det(U@Vt))]); R=U@D@Vt; s=np.trace(np.diag(S)@D)/((A-ma)**2).sum(1).mean(); return s,R,mb-s*R@ma
cap={}; M.backbone_out.register_forward_hook(lambda m,i,o:cap.update(dino=i[0].detach(),proj=o.detach())); skip=[False]
class Stop(Exception): pass
def last(m,i,o):
    cap.update(tok=o.detach())
    if skip[0]: raise Stop          # training images: the 3D output is not needed
M.dense_xyz_mapping.self_attention[-1].register_forward_hook(last)
import time; T0=time.time()
c=np.arange(7,224,14)
def probe(X,y,Xt,nc,seed=0):
    torch.manual_seed(seed); mu,sd=X.mean(0),X.std(0)+1e-6; X=(X-mu)/sd; Xt=(Xt-mu)/sd; net=nn.Sequential(nn.Dropout(.2),nn.Linear(X.shape[1],256),nn.GELU(),nn.Dropout(.5),nn.Linear(256,nc)).to(dev); opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=.05)
    for _ in range(700):
        k=torch.randint(0,len(X),(1024,),device=dev); opt.zero_grad(); nn.functional.cross_entropy(net(X[k]),y[k]).backward(); opt.step()
    net.eval()
    with torch.no_grad(): return net(Xt).log_softmax(1)
def score(lp,y,im,nc):       # patch accuracy; per image: does the correct turn win against the other turns that look the same
    acc=(lp.argmax(1)==y).float().mean().item(); ok=[]
    for i in im.unique():
        m=im==i
        if m.sum()<5: continue
        v=torch.stack([lp[m].gather(1,((y[m]+k)%nc)[:,None]).sum() for k in range(nc)]); ok.append(float(v[0]>v[1:].max()))   # ties count as wrong
    return acc,np.mean(ok),len(ok)
allr={}
for sat in sys.argv[1:]:
    rng=np.random.default_rng(0); z=np.load(f'out/nemo_vs_cad/{sat}.npz',allow_pickle=True); size,ctr,vis=float(z['size']),z['ctr'],z['vis']; four=sat in('acrimsat_final','near_07'); nc=4 if four else 2
    names,Rg,tg=E.load_labels(f'{root}/{sat}/labels.json'); refs,_=E.choose_refs_queries(Rg,8,24,0); rest=rng.permutation(np.setdiff1d(np.arange(len(Rg)),refs)); tr,te=rest[:300],rest[300:420]; ids=np.r_[refs,tr,te]
    im=E.read_images(root,sat,[names[i] for i in ids],'rgb'); V,F=z['V'],z['F']; a,b,d=V[F[:,0]],V[F[:,1]],V[F[:,2]]; ar=np.linalg.norm(np.cross(b-a,d-a),axis=1); j=rng.choice(len(F),150000,p=ar/ar.sum()); u,v=rng.random((2,150000)); m=u+v>1; u[m],v[m]=1-u[m],1-v[m]; P=a[j]+u[:,None]*(b-a)[j]+v[:,None]*(d-a)[j]
    ax=np.linalg.eigh(np.cov((vis-ctr).T))[1][:,-1]
    def lab(X):
        Y=(X-ctr)/size
        if four: return np.round(np.arctan2(Y[:,1],Y[:,0])/(np.pi/2)).astype(int)%4,np.linalg.norm(Y[:,:2],axis=1)
        return (Y@ax>0).astype(int),abs(Y@ax)
    n0=be.encode([im[names[i]] for i in refs],0); Q=n0['surface_points'][0].cpu().numpy().astype(float); s,R,t=umeyama(Q,z['enc']); C=vis[rng.choice(len(vis),1500,replace=False)]
    ct=torch.tensor(((C-t)@R/s)[None],dtype=torch.float32,device=dev); imgs=be.rearrange(be._tensor([im[names[i]] for i in refs]),'t c h w -> 1 t c h w')
    with torch.no_grad(): n=M.encode_images(imgs,ct); f3=n['features_3d']+M.point_encoder(ct)
    st={k:[] for k in('dino','proj','tok','pm','pm_hull')}; Y=[];rad=[];img=[]
    for q in range(0,len(ids),12):
        B=ids[q:q+12]; x=be._tensor([im[names[i]] for i in B])[None]
        skip[0]=q+12<=len(refs)+300; o=None
        with torch.no_grad():
            try: o=M.decode_images(x,f3)
            except Stop: pass
            f={'dino':cap['dino'].flatten(2).transpose(1,2),'proj':cap['proj'].flatten(2).transpose(1,2),'tok':cap['tok']}
            oh=None if skip[0] else M.decode_images(x,n0['features_3d_updated'])
        for r,i in enumerate(B):
            X=P@Rg[i].T+tg[i]; uv=np.round(X[:,:2]/X[:,2:]*K[0,0]+K[0,2]).astype(int); ok=((uv>=0)&(uv<224)).all(1); od=np.where(ok)[0][np.argsort(-X[ok,2])]; G=np.full((224,224,3),np.nan); G[uv[od,1],uv[od,0]]=P[od]; g=G[np.ix_(c,c)].reshape(-1,3); k=np.where(~np.isnan(g[:,0]))[0]; y,rr=lab(g[k]); kt=torch.tensor(k,device=dev)
            for w in('dino','proj','tok'): st[w].append(f[w][r][kt].float())
            for w,oo in(('pm',o),('pm_hull',oh)): st[w].append(np.zeros((len(k),2)) if oo is None else np.stack(lab(s*oo['pts3d'][0,r].cpu().numpy()[np.ix_(c,c)].reshape(-1,3)[k].astype(float)@R.T+t),1))
            Y.append(y);rad.append(rr);img.append(np.full(len(k),i))
    Y,rad,img=map(np.concatenate,(Y,rad,img)); T=lambda a:torch.tensor(a,device=dev); y=T(Y).long(); it=T(img)
    print(f'features done {time.time()-T0:.0f}s',flush=True)
    lo=.21 if four else .1; hi=.25 if four or sat=='stardust_35' else .13
    print(f'\n{sat}: {nc} equal-looking turns, chance {1/nc:.2f}. Values: patch accuracy / turn of the satellite right per image',flush=True); res={}
    fl=torch.randint(0,nc,(len(Rg),),device=dev)[it]                 # negative control: random turn per image
    for reg,mk in(('panels',rad>hi),('body',(rad<lo)&(rad>.03)),('all',rad>.03)):
        A=T(mk&np.isin(img,tr)); Z=T(mk&np.isin(img,te)); r8=T(mk&np.isin(img,refs)); line=[]
        for w,nm in(('dino','DINOv2'),('proj','NeMO image features'),('tok','decoder tokens')):
            X=torch.cat(st[w]); lp=probe(X[A],y[A],X[Z],nc); e=score(lp,y[Z],it[Z],nc); line.append(f'{nm} {e[0]:.2f}/{e[1]:.2f}'); res[f'{reg}|{nm}']=e
            if w=='dino':
                N=nn.functional.normalize; sm=N(X[Z],dim=1)@N(X[r8],dim=1).T; cl=torch.stack([sm[:,y[r8]==k].max(1)[0] if (y[r8]==k).any() else sm.min(1)[0] for k in range(nc)],1); e=score(cl,y[Z],it[Z],nc); line.append(f'(matching to 8 refs {e[0]:.2f}/{e[1]:.2f})'); res[f'{reg}|match8']=e
                yn=(y+fl)%nc; e=score(probe(X[A],yn[A],X[Z],nc),yn[Z],it[Z],nc); line.append(f'[random labels {e[0]:.2f}/{e[1]:.2f}]')
                if reg=='panels': h=T((rad>np.median(rad[mk])).astype(int)); e=(probe(X[A],h[A],X[Z],2).argmax(1)==h[Z]).float().mean().item(); line.append(f'[inner/outer half {e:.2f}, chance 0.5]')
        for w,nm in(('pm_hull','decoder 3D points, hull'),('pm','decoder 3D points, CAD')):
            pl=T(np.concatenate(st[w])[:,0]).long(); e=score(nn.functional.one_hot(pl[Z],nc).float(),y[Z],it[Z],nc); line.append(f'{nm} {e[0]:.2f}/{e[1]:.2f}'); res[f'{reg}|{nm}']=e
        print(f'  {reg:6s} ({e[2]} images) '+' | '.join(line),flush=True)
    json.dump(res,open(f'out/panel_info/{sat}.json','w'))
