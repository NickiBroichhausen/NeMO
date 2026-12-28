import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
z=np.load('out/nemo_vs_cad/rosetta.npz',allow_pickle=True); S=float(z['size']); V=(z['V']-z['ctr'])/S; F=z['F']; enc=(z['enc']-z['ctr'])/S; rng=np.random.default_rng(0)
a,b,c=V[F[:,0]],V[F[:,1]],V[F[:,2]]; ar=np.linalg.norm(np.cross(b-a,c-a),axis=1); i=rng.choice(len(F),60000,p=ar/ar.sum()); u,v=rng.random((2,60000)); m=u+v>1; u[m],v[m]=1-u[m],1-v[m]; P=a[i]+u[:,None]*(b-a)[i]+v[:,None]*(c-a)[i]
L=np.linalg.eigh(np.cov(P.T))[1][:,-1]; al=P@L; Q=P-np.outer(al,L); k=np.where(abs(al)<.12)[0]; d=Q[k[np.argmax(np.linalg.norm(Q[k],axis=1))]]; d/=np.linalg.norm(d); C=lambda X:np.c_[X@L,X@d,X@np.cross(L,d)]; p,n=C(P),C(enc); dish=(abs(p[:,0])<.12)&(p[:,1]>.075); tip=abs(p[:,0])>.42
fig,ax=plt.subplots(2,3,figsize=(19,9),gridspec_kw=dict(width_ratios=[2.4,2.4,1]))
for j,(x,y,t,h) in enumerate([(0,1,'side view, dish up',.6),(0,2,'top view',.6),(2,1,'end view',.25)]):
    for r in (0,1):
        col=np.where(dish,['#d62728','#f2b8b8'][r],np.where(tip,['#1f77b4','#b9d3ea'][r],['#8a8f98','#dcdee1'][r])); A=ax[r,j]; A.scatter(p[:,x],p[:,y],s=1,c=col)
        if r: A.scatter(n[:,x],n[:,y],s=7,c='darkorange')
        A.set(xlim=(-h,h),ylim=(-.25,.25),aspect='equal',xticks=[],yticks=[]); A.set_title(['Real shape: ','NeMO model: '][r]+t,fontsize=13)
ax[1,0].annotate('extra bulge, no part here',(0,-.1),(.15,-.2),color='#b30000',fontsize=12,arrowprops=dict(arrowstyle='->',color='#b30000')); ax[1,0].annotate('dish merged into the hull',(.01,.12),(.12,.2),color='#b30000',fontsize=12,arrowprops=dict(arrowstyle='->',color='#b30000')); ax[1,0].annotate('tip missing',(-.47,0),(-.57,-.15),color='#b30000',fontsize=12,arrowprops=dict(arrowstyle='->',color='#b30000'))
plt.tight_layout(); plt.savefig('out/rosetta_model/rosetta.png',dpi=65)
