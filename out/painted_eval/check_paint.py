import sys,os; sys.path.insert(0,'/home/nicki/code/NeMO'); import numpy as np, cv2, run_spe3r_eval as E
from paint_panels import SPEC,Painter; from multiprocessing import Pool
root=os.path.expanduser('~/code/Spe3r'); K,_=E.load_camera(root)
def f(s):
    V,F=E.load_mesh(f'{root}/{s}/models/model_normalized.obj'); p=Painter(s,V,F,K); nm,R,t=E.load_labels(f'{root}/{s}/labels.json'); r=[int(np.argmax(abs(R[:,2]@p.U[:,a]))) for a in(2,1)]; im=E.read_images(root,s,[nm[i] for i in r],'rgb')
    T=np.concatenate([np.array(p(im[nm[i]],R[i],t[i]).resize((165,165))) for i in r],1); cv2.putText(T,s[:24],(3,12),0,.42,(255,255,0),1,cv2.LINE_AA); return T
if __name__=='__main__':
    with Pool(8) as P: T=P.map(f,list(SPEC),chunksize=1)
    T+=[T[0]*0]*(-len(T)%5); cv2.imwrite('out/painted_eval/check.png',cv2.cvtColor(np.concatenate([np.concatenate(T[i:i+5],1) for i in range(0,len(T),5)],0),cv2.COLOR_RGB2BGR))
