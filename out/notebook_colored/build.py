"""Copy of SPE3R_NeMO_eval.ipynb with coloured panels: same analysis cells, local paths, each analysis for original and coloured."""
import json, nbformat as nf
C=[''.join(c['source']) for c in json.load(open('SPE3R_NeMO_eval.ipynb'))['cells']]; md,co=nf.v4.new_markdown_cell,nf.v4.new_code_cell; L=[]
loc=lambda s:s.replace('/content/spe3r/%s','/home/nicki/code/Spe3r/%s').replace('/content/spe3r','/home/nicki/code/Spe3r').replace('%cd /content/NeMO','%cd /home/nicki/code/NeMO')
def rep(s,a,b): assert a in s,a; return s.replace(a,b)
L+=[md("# NeMO zero-shot on SPE3R, original vs coloured panels\nThe cells of `SPE3R_NeMO_eval.ipynb` with the same settings (8 references, 50 test images, confidence 1.2, 2 px RANSAC). The only change: every solar panel gets its own colour, in the reference, alignment and test images.\n\n- `ref8_rgb` = original images\n- `ref8_paint` = coloured panels. 15 satellites have no separate panels and stay unpainted.\n\nThe colours need the CAD model and the true pose: this is a diagnosis, not a method. Translation and scale are after the alignment with true poses, as in the original."),
    co("%cd /home/nicki/code/NeMO\nOUT = '/home/nicki/code/NeMO/out/notebook_colored/results'\n!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"),
    md("## Coloured panels"),co("import matplotlib.pyplot as plt\nplt.figure(figsize=(16, 16)); plt.imshow(plt.imread('out/painted_eval/check.png')); plt.axis('off'); plt.show()"),
    md("## Full run: 64 satellites, original and coloured\nFinished satellites are skipped, so running this cell again only prints the table."),
    co("!python -W ignore run_spe3r_eval.py --out-dir $OUT --backgrounds rgb paint --viz 4 2>&1 | grep -v -E 'already done|cache|xFormers'".replace('!python','!.venv/bin/python')),
    md("## Overlays (green = true outline, red = NeMO pose after alignment)\nHere the red outline uses NeMO's own rotation, position and scale. Diagnostic panels: outlines | pixels used by PnP and inliers | confidence | pointmap.")]
ov=rep(C[12],"glob.glob(OUT + '/viz/*/*.png')","glob.glob(OUT + '/viz/' + VARIANT + '/*.png')"); ov=rep(ov,"glob.glob(OUT + '/viz/*/*_diag.png')","glob.glob(OUT + '/viz/' + VARIANT + '/*_diag.png')")
for v,t in(('ref8_rgb','Original'),('ref8_paint','Coloured')): L+=[md(f'### {t}'),co(f"VARIANT = '{v}'\n"+ov)]
L+=[md("### Same image, original above coloured"),co("""import os
for sat in ['near_07', 'sorce_vfinal', 'cygnss_solo_39', 'juice', 'rosetta', 'dawn_19', 'tess', 'stardust_35']:
    f = sorted(glob.glob(OUT + '/viz/ref8_rgb/%s_*_diag.png' % sat))[1]
    fig, ax = plt.subplots(2, 1, figsize=(18, 9.4))
    for a, v, t in zip(ax, ['ref8_rgb', 'ref8_paint'], ['original', 'coloured']):
        a.imshow(cv2.cvtColor(cv2.imread(f.replace('ref8_rgb', v)), cv2.COLOR_BGR2RGB)); a.set_title('%s  %s' % (os.path.basename(f)[:-9], t)); a.axis('off')
    plt.tight_layout(); plt.show()""")]
dev=loc(C[14]); dev=rep(dev,'!python','!.venv/bin/python -W ignore'); dev=rep(dev,'--n-refs 8','--backgrounds rgb paint --n-refs 8'); L+=[md(C[13]+"\n\nHere run for both: names with `paint` are the coloured ones."),co(dev),co(C[15]),md("## Summary"),co(C[16])]
for i,t in((18,C[17]),(20,C[19]),(22,C[21])):
    for v,n in(('ref8_rgb','original'),('ref8_paint','coloured')):
        s=loc(C[i]); s=rep(s,"VARIANT = 'ref8_rgb'",f"VARIANT = '{v}'") if i==18 else s
        if i!=18: s=f"VARIANT = '{v}'\nd = pd.concat([pd.read_csv(f) for f in glob.glob(OUT + '/per_image/%s__*.csv' % VARIANT)]); ok = d[d.status == 'ok'].copy()\n"+s
        L+=[md(f"{t}: {n}"),co(s)]
L+=[md("## Side by side"),co("""import numpy as np, sys; sys.path.insert(0, '.')
from paint_panels import SPEC
D = {v: pd.concat([pd.read_csv(f) for f in glob.glob(OUT + '/per_image/%s__*.csv' % v)]) for v in ['ref8_rgb', 'ref8_paint']}
kind = lambda s: 'none' if s not in SPEC else 'one' if SPEC[s][0] == 'one' else 'several'
rows = []
for k in ['all', 'several', 'one', 'none']:
    for v, x in D.items():
        x = x if k == 'all' else x[x.satellite.map(kind) == k]
        rows.append(dict(panels=k, run={'ref8_rgb': 'original', 'ref8_paint': 'coloured'}[v], satellites=x.satellite.nunique(), images=len(x), rot_median_deg=x.rot_err_deg.median(), lt10_pct=100 * (x.rot_err_deg < 10).mean(), lt30_pct=100 * (x.rot_err_deg < 30).mean(),
                         flips_gt150_pct=100 * (x.rot_err_deg > 150).mean(), trans_median_m=x.trans_err_m.median(), depth_within_10pct=100 * (x.org_dz_rel.abs() < .1).mean(), mean_conf=x.mean_conf.median(), covered_by_pnp=x.obj_recall.median(), iou_full=x.iou_full.median()))
pd.DataFrame(rows).round(2)""")]
n=nf.v4.new_notebook(cells=L,metadata=dict(kernelspec=dict(display_name='Python 3',name='python3',language='python'),language_info=dict(name='python'))); nf.write(n,'SPE3R_NeMO_eval_colored.ipynb'); print(len(L),'cells')
