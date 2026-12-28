p='out/tmp/feature_check.py'; s=open(p).read()
def r(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
r("if z[0]<0.03 for k","if z[0]<0.01 for k")
# consensus frame chosen modulo symmetry, plus axis tilt / spin split and chance level
r("    # DINOv2 patch matching","""    cnt=[sum(min(E.rot_angle_deg(R,g@B) for _,g in S)<20 for R in Rn) for B in Rn]; B=Rn[int(np.argmax(cnt))]
    cr=[np.mean([min(E.rot_angle_deg(Q,g) for _,g in S)<20 for Q in Rot.random(3000,random_state=0).as_matrix()])]
    spin=[np.mean([min(E.rot_angle_deg(Rot.from_euler('z',a,degrees=True).as_matrix(),g) for _,g in S)<20 for a in range(360)])]
    tilt=np.sort([np.degrees(np.arccos(np.clip((R@B.T)[2,2],-1,1))) for R in Rn])
    print(f'  best frame modulo symmetry: {max(cnt)}/{len(Rn)} (chance: random rotation {cr[0]:.2f}, right axis but random spin {spin[0]:.2f})')
    print(f'  z axis tilt vs that frame: {tilt.astype(int).tolist()} -> {(tilt<20).sum()}/{len(Rn)} have the axis right')
    # DINOv2 patch matching""")
r("rsym={'body':[], 'outer':[]}","rsym={'body':[], 'outer':[]}; ch={'body':[], 'outer':[]}")
r("; far=np.linalg.norm(g-ctr,axis=1)>0.5*np.percentile(ext,99)\n        res","""; far=np.linalg.norm(g-ctr,axis=1)>0.5*np.percentile(ext,99)
        h2=gR[rng.integers(0,len(gR),len(g))]; ec=np.min([np.linalg.norm((h2-ctr)@M.T+ctr-g,axis=1)/size for _,M in S],0); ch['body']+=list(ec[~far]); ch['outer']+=list(ec[far])
        res""")
r("  (n={len(res[k])})","  | random patch, allowing symmetry: {np.mean(np.array(ch[k])<.1):.2f}  (n={len(res[k])})")
open(p,'w').write(s)
