"""Close-ups of the bus instead of the full satellite, no paint. The crop position comes from the true pose (stands in for a detector)."""
import sys,os; sys.path.insert(0,'/home/nicki/code/NeMO')
import numpy as np, cv2, run_spe3r_eval as E
from PIL import Image
from scipy.spatial.transform import Rotation as Rot
root=os.path.expanduser('~/code/Spe3r'); K256,nu=E.load_camera(root); be=E.NemoBackend('checkpoints/checkpoint.pth',K256,nu,0.1,False,500,6.0,0.0,256,0.3); K0=be.K.copy()
for sat in sys.argv[1:]:
    rng=np.random.default_rng(0); names,Rg,tg=E.load_labels(f'{root}/{sat}/labels.json'); refs,q=E.choose_refs_queries(Rg,16,60,0); im=E.read_images(root,sat,[names[i] for i in refs+q],'rgb'); V,F=E.load_mesh(f'{root}/{sat}/models/model_normalized.obj')
    a,b,c=V[F[:,0]],V[F[:,1]],V[F[:,2]]; ar=np.linalg.norm(np.cross(b-a,c-a),axis=1); ce=(a+b+c)/3; ctr=(ce*ar[:,None]).sum(0)/ar.sum(); size=2*np.percentile(np.linalg.norm(V-ctr,axis=1),99.5)
    def crop(i,frac):
        x=Rg[i]@ctr+tg[i]; u=x[:2]/x[2]*K256[0,0]+K256[0,2]; side=frac*size*K256[0,0]/x[2]; o=u-side/2; f=224/side
        return im[names[i]].convert('RGB').transform((224,224),Image.AFFINE,(1/f,0,o[0],0,1/f,o[1]),resample=Image.BICUBIC),np.array([[K256[0,0]*f,0,(K256[0,2]-o[0])*f],[0,K256[1,1]*f,(K256[1,2]-o[1])*f],[0,0,1.]])
    S={'full image':{i:(im[names[i]].convert('RGB'),K0) for i in refs+q},'bus zoom':{i:crop(i,.36) for i in refs+q},'wider zoom':{i:crop(i,.55) for i in refs+q}}; rows=[]
    print(f'\n{sat}: bus close-up covers {np.median([.36*size*K256[0,0]/(Rg[i]@ctr+tg[i])[2] for i in q]):.0f} of 256 pixels, zoom {256/np.median([.36*size*K256[0,0]/(Rg[i]@ctr+tg[i])[2] for i in q]):.1f}x',flush=True)
    for nm,rr in (('full image',refs[:8]),('bus zoom',refs[:8]),('bus zoom',refs),('wider zoom',refs[:8])):
        D=S[nm]; n=be.encode([D[i][0] for i in rr],0); rel=[];cf=[];mp=[]
        for i in q:
            be.K=D[i][1]; p=be.pnp(n,D[i][0]); rel.append(None if p is None else Rg[i].T@p['R']); cf.append(0 if p is None else p['mean_conf']*np.sqrt(p['n_valid'])); mp.append(None if p is None else p['maps'])
        good=[r for r in rel if r is not None]; cnt=lambda B,G:sum(min(E.rot_angle_deg(r,g@B) for g in G)<20 for r in good); I3=[np.eye(3)]; B=max(good,key=lambda x:cnt(x,I3)); G=I3+[Rot.from_euler(x,180,degrees=True).as_matrix() for x in 'xyz']
        B=Rot.from_matrix(np.stack([r for r in good if E.rot_angle_deg(r,B)<20])).mean().as_matrix(); err=np.array([180. if r is None else float(E.rot_angle_deg(r,B)) for r in rel]); top=np.argsort(cf)[::-1][:30]
        print(f'  {nm:10s} {len(rr):2d} refs: rotation right {np.sum(err<20)}/60 | also counting 180 turns {max(cnt(x,G) for x in good)}/60 | most confident half: {np.sum(err[top]<20)}/30 | median error of right ones {np.median(err[err<20]):.0f} deg',flush=True)
        if len(rr)==8 and nm!='wider zoom':
            r1=[];r2=[];r3=[]
            for w,i in enumerate(q[::6][:10]):
                k=q.index(i); r1.append(cv2.resize(np.array(D[i][0]),(200,200))); m=mp[k]; h=np.zeros((224,224),np.uint8) if m is None else (np.clip(m['conf']/1.5,0,1)*255).astype(np.uint8); r2.append(cv2.resize(cv2.cvtColor(cv2.applyColorMap(h,cv2.COLORMAP_VIRIDIS),cv2.COLOR_BGR2RGB),(200,200))); r3.append(E.rot_tile(im[names[i]],V,F,K256,Rg[i],tg[i],None if rel[k] is None else Rg[i]@rel[k]@B.T,f'{nm} {err[k]:.0f}',size=200))
            rows+=[np.concatenate(r,1) for r in(r1,r2,r3)]
    be.K=K0; cv2.imwrite(f'out/bus_zoom/{sat}.png',cv2.cvtColor(np.concatenate(rows,0),cv2.COLOR_RGB2BGR))
