"""Contact sheets to define panels by eye: two axis views (ticks = 0.1 of half length along each principal axis) + two photos."""
import sys; sys.argv=['x']; exec(open('/home/nicki/code/NeMO/out/painted_eval/find_panels.py').read().split("def one(sat):")[0])
def frame(P):                              # centre = middle of the box along the principal axes, U columns: longest first
    m=P.mean(0); U=np.linalg.eigh(np.cov((P-m).T))[1][:,::-1].copy(); U[:,2]=np.cross(U[:,0],U[:,1]); X=(P-m)@U; mid=(X.max(0)+X.min(0))/2; return m+U@mid,U,(X.max(0)-X.min(0)).max()/2
def pts(sat,n=60000):
    V,F=mesh(sat); rng=np.random.default_rng(0); tri=V[F]; a=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1); ti=rng.choice(len(F),n,p=a/a.sum()); b=rng.random((n,2)); b[b.sum(1)>1]=1-b[b.sum(1)>1]; return tri[ti,0]+b[:,:1]*(tri[ti,1]-tri[ti,0])+b[:,1:]*(tri[ti,2]-tri[ti,0])
def tile(sat):
    P=pts(sat); c,U,h=frame(P); X=(P-c)@U/h; S=190; row=[]
    for i,j,k in((0,1,2),(0,2,1)):
        I=np.zeros((S,S,3),np.uint8); o=np.argsort(X[:,k]); u=((X[o][:,[i,j]]*[.47,-.47]+.5)*S).astype(int).clip(0,S-1); g=(90+130*(X[o,k]-X[:,k].min())/np.ptp(X[:,k])).astype(np.uint8); I[u[:,1],u[:,0]]=g[:,None]
        for t in np.arange(-10,11): 
            p=int((t/10*.47+.5)*S); L=9 if t%5==0 else 4; col=(255,200,0) if t%5==0 else (0,200,255); I[S-L:,p]=col; I[S-int(p)-1 if False else p,:L]=col
        row.append(I)
    nm,R,t=E.load_labels(f'{root}/{sat}/labels.json'); r=[int(np.argmax(abs(R[:,2]@U[:,a]))) for a in(2,1)]; im=E.read_images(root,sat,[nm[i] for i in r],'rgb')
    row+=[np.array(im[nm[i]].resize((S,S))) for i in r]; T=np.concatenate(row,1); cv2.putText(T,sat,(12,13),0,.45,(255,255,0),1,cv2.LINE_AA); return T
if __name__=='__main__':
    sats=E.find_satellites(root,None,'all')
    with Pool(8) as p: T=p.map(tile,sats,chunksize=1)
    for g in range(4): t=T[g*16:g*16+16]; cv2.imwrite(f'out/painted_eval/look{g}.png',cv2.cvtColor(np.concatenate([np.concatenate(t[i:i+2],1) for i in range(0,16,2)],0),cv2.COLOR_RGB2BGR))
