import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, os
S=[s for s in ['acrimsat_final','near_07','juice','rosetta','stardust_35','proba_2'] if os.path.exists(f'out/nemo_vs_cad/swap_{s}.npz')]; fig,ax=plt.subplots(len(S),6,figsize=(21,3.6*len(S)))
for r,s in enumerate(S):
    z=np.load(f'out/nemo_vs_cad/swap_{s}.npz'); c=z['ctr']; h=.6*float(z['size']); b=2 if s in('juice',) else 1; v=z['vis']-c
    for k,(key,t) in enumerate([('a_enc','encoder as is'),('b_enc','encoder moved 5x'),('c_enc','CAD points'),('a_dec','decoder as is'),('b_dec','decoder, moved 5x'),('c_dec','decoder, CAD points')]):
        A=ax[r,k]; X=z[key]; Y=X[:,:3]-c; A.scatter(v[:,0],v[:,b],s=.5,c='lightgray'); A.scatter(Y[:,0],Y[:,b],s=3 if k<3 else .8,c='darkorange' if k<3 else X[:,3],**({} if k<3 else dict(cmap='turbo',vmin=0,vmax=.4))); A.set(xlim=(-h,h),ylim=(-h,h),aspect='equal',xticks=[],yticks=[]); A.set_title(f'{s}: {t}',fontsize=10)
plt.tight_layout(); plt.savefig('out/nemo_vs_cad/swap_preview.png',dpi=70)
