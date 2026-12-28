import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=['acrimsat_final','near_07','juice','rosetta','stardust_35','proba_2']; fig,ax=plt.subplots(6,6,figsize=(21,21))
for r,s in enumerate(S):
    z=np.load(f'out/nemo_vs_cad/{s}.npz',allow_pickle=True); c=z['ctr']; h=.6*float(z['size']); vis,enc=z['vis']-c,z['enc']-c; d=np.concatenate([np.array(x,float) for x in z['dec'][:8]])
    for v,(a,b,n) in enumerate([(0,1,'along z'),(0,2,'side')]):
        for k,(X,col,t) in enumerate([(vis,'gray','CAD'),(enc,'darkorange','encoder'),(d[:,:3]-c,d[:,3],'decoder, 8 refs')]):
            A=ax[r,3*v+k]; A.scatter(vis[:,a],vis[:,b],s=.6,c='lightgray') if k else None
            A.scatter(X[:,a],X[:,b],s=.7 if k!=1 else 3,c=col,**(dict(cmap='turbo',vmin=0,vmax=.4) if k==2 else {})); A.set(xlim=(-h,h),ylim=(-h,h),aspect='equal',xticks=[],yticks=[]); A.set_title(f'{s} {t} ({n})',fontsize=10)
plt.tight_layout(); plt.savefig('out/nemo_vs_cad/preview.png',dpi=75)
