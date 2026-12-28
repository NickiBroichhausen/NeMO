"""Thin, flat parts of every CAD model = panel candidates; coloured by which side they are on. Writes points + labels and a sheet to check by eye."""
import sys,os; sys.path.insert(0,'/home/nicki/code/NeMO')
import numpy as np, cv2, run_spe3r_eval as E
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from multiprocessing import Pool
root=os.path.expanduser('~/code/Spe3r'); K,_=E.load_camera(root)
def mesh(sat):                             # fast reader, same result as E.load_mesh for triangles
    L=open(f'{root}/{sat}/models/model_normalized.obj').read().split('\n'); V=np.array([l.split()[1:4] for l in L if l.startswith('v ')],float); f=[l.split()[1:] for l in L if l.startswith('f ')]
    return V,np.array([[int(t.split('/')[0])-1 for t in (x[0],x[i],x[i+1])] for x in f for i in range(1,len(x)-1)])
def one(sat):
    V,F=mesh(sat); rng=np.random.default_rng(0); tri=V[F]; N=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]); a=np.linalg.norm(N,axis=1); N=N/np.maximum(a,1e-12)[:,None]
    ti=rng.choice(len(F),30000,p=a/a.sum()); b=rng.random((30000,2)); b[b.sum(1)>1]=1-b[b.sum(1)>1]; P=tri[ti,0]+b[:,:1]*(tri[ti,1]-tri[ti,0])+b[:,1:]*(tri[ti,2]-tri[ti,0]); n=N[ti]
    size=np.linalg.norm(np.ptp(V,axis=0)); T=cKDTree(P); q=np.arange(0,30000,5); thin=np.zeros(len(q),bool); flat=np.zeros(len(q),bool)
    for j,(i,nb) in enumerate(zip(q,T.query_ball_point(P[q],.05*size))):
        d=P[nb]-P[i]; h=d@n[i]; al=abs(n[nb]@n[i])>.9; r=np.sqrt(np.maximum((d**2).sum(1)-h*h,0)); s_=n[nb]@n[i]; near=abs(h)<.022*size; flat[j]=near.mean()>.85 and np.mean(s_[near]<-.9)>.25    # everything nearby lies in one thin sheet
    Q=P[q]; k=np.where(flat)[0]
    if len(k)<200: return sat,Q,np.full(len(q),-1),size
    pr=cKDTree(Q[k]).query_pairs(.035*size,output_type='ndarray'); c=connected_components(coo_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(len(k),)*2),directed=False)[1]; cnt=np.bincount(c); keep=cnt[c]>.02*len(q); k=k[keep]; lab=np.full(len(q),-1)
    if len(k): order=np.argsort(-cnt); lab[k]=np.argsort(order)[c[keep]]
    return sat,Q,lab,size
if __name__=='__main__':
    sats=E.find_satellites(root,None,'all'); COL=np.array([[255,40,40],[40,90,255],[40,220,60],[240,60,230],[255,200,0],[0,220,220],[255,130,0],[150,90,255]],np.uint8)
    with Pool(8) as p: res=p.map(one,sats,chunksize=1)
    np.savez('out/painted_eval/cand.npz',**{f'{s}|P':P for s,P,_,_ in res},**{f'{s}|L':L for s,_,L,_ in res}); T=[]
    for s,P,L,size in res:
        c=(P.max(0)+P.min(0))/2; U=np.linalg.eigh(np.cov((P-c).T))[1]; row=[]
        for ij in((2,1),(2,0)):
            I=np.full((150,150,3),0,np.uint8); X=((P-c)@U)[:,list(ij)]/size*140+75; o=np.argsort(L); 
            for (x,y),l in zip(X[o].astype(int),L[o]): I[np.clip(y,0,148):np.clip(y,0,148)+2,np.clip(x,0,148):np.clip(x,0,148)+2]=(110,110,110) if l<0 else COL[l%8]
            row.append(I)
        t=np.concatenate(row,1); cv2.putText(t,f'{s[:22]} {L.max()+1}',(3,12),0,.42,(255,255,255),1,cv2.LINE_AA); T.append(t)
    for p in range(2): t=T[p*32:p*32+32]; cv2.imwrite(f'out/painted_eval/cand{p}.png',cv2.cvtColor(np.concatenate([np.concatenate(t[i:i+4],1) for i in range(0,32,4)],0),cv2.COLOR_RGB2BGR))
