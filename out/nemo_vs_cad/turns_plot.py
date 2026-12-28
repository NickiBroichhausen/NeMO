import numpy as np, os, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sys; sys.path.insert(0,'.'); import run_spe3r_eval as E
root=os.path.expanduser('~/code/Spe3r')
def um(A,B,w=None):
    ma,mb=A.mean(0),B.mean(0); U,S,Vt=np.linalg.svd((B-mb).T@(A-ma)/len(A)); D=np.diag([1,1,np.sign(np.linalg.det(U@Vt))]); R=U@D@Vt; s=np.trace(np.diag(S)@D)/((A-ma)**2).sum(1).mean(); return s,R,mb-s*R@ma
def rob(A,B,tol,rng):
    b=(-1,None)
    for _ in range(300):
        k=rng.choice(len(A),4,replace=False)
        try: s,R,t=um(A[k],B[k])
        except np.linalg.LinAlgError: continue
        m=np.linalg.norm(s*A@R.T+t-B,axis=1)<tol
        if m.sum()>b[0]: b=(m.sum(),m)
    return um(A[b[1]],B[b[1]])[1]
for s in ['juice','rosetta','acrimsat_final','near_07','stardust_35']:
    z=np.load(f'out/nemo_vs_cad/turns_{s}.npz'); vis,c,size,q=z['vis'],z['ctr'],float(z['size']),z['q']
    a=np.linalg.eigh(np.cov((vis-c).T))[1][:,-1] if s in('juice','rosetta','stardust_35') else np.array([0,0,1.]); rng=np.random.default_rng(0)   # long axis / symmetry axis
    for N in 'NC':
        ti=[];ro=[]
        for i in q:
            d=z[f'{N}_{i}'][:800]; R=rob(d[:,:3],d[:,3:],.05*size,rng); v=abs(a@(R@a)); ti.append(np.degrees(np.arccos(min(v,1))))
        ti=np.sort(ti).astype(int); print(f'{s:15s} {"NeMO" if N=="N" else "CAD "} points: main axis right within 20 deg (either end counts): {(ti<20).sum()}/{len(q)}  {ti.tolist()}')
for s,b in [('juice',2),('rosetta',1)]:
    z=np.load(f'out/nemo_vs_cad/turns_{s}.npz'); vis,c,size,q=z['vis'],z['ctr'],float(z['size']),z['q']; ids=q[1::3][:8]; h=.6*size
    names,_,_=E.load_labels(f'{root}/{s}/labels.json'); im=E.read_images(root,s,[names[i] for i in ids],'rgb'); fig,ax=plt.subplots(4,8,figsize=(24,12.3))
    ax_=np.linalg.eigh(np.cov((vis-c).T))[1][:,-1]; ax_=ax_*np.sign(ax_[np.argmax(abs(ax_))])
    for k,i in enumerate(ids):
        ax[0,k].imshow(im[names[i]]); ax[0,k].set_title(names[i][:9])
        for r,(key,t) in enumerate([('C','true points'),('N','decoder, NeMO points'),('C','decoder, CAD points')],1):
            d=z[f'{key}_{i}']; X=(d[:,3:] if r==1 else d[:,:3])-c; col=(d[:,3:]-c)@ax_/size; A=ax[r,k]; A.scatter(vis[:,0]-c[0],vis[:,b]-c[b],s=.4,c='lightgray'); A.scatter(X[:,0],X[:,b],s=2,c=col,cmap='coolwarm',vmin=-.4,vmax=.4); A.set(xlim=(-h,h),ylim=(-h,h),aspect='equal'); A.set_title(t,fontsize=10)
        for A in ax[:,k]: A.set(xticks=[],yticks=[])
    plt.tight_layout(); plt.savefig(f'out/nemo_vs_cad/turns_{s}.png',dpi=65); plt.close()
