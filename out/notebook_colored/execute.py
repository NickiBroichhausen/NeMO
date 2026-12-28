import sys,nbformat as nf; from nbclient import NotebookClient
n=nf.read('SPE3R_NeMO_eval_colored.ipynb',4); test='test' in sys.argv
if test: n.cells=[c for c in n.cells if 'run_spe3r_eval.py --' not in c.source and '_dev' not in c.source and 'summary.csv' not in c.source]
NotebookClient(n,timeout=1500,allow_errors=test,resources=dict(metadata=dict(path='.'))).execute()
if test:
    for i,c in enumerate(n.cells):
        for o in c.get('outputs',[]):
            if o.output_type=='error': print(i,o.ename,o.evalue[:300])
    print(''.join(o.get('data',{}).get('text/plain','') for o in n.cells[-1].outputs)[:1500])
else: nf.write(n,'SPE3R_NeMO_eval_colored.ipynb')
