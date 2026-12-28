#!/bin/bash
# all 64 satellites with the notebook's settings: original, panels in different colours, panels in one colour. argv: 0 or 1 (which half)
cd /home/nicki/code/NeMO; export TMPDIR=$PWD/out/tmp OMP_NUM_THREADS=3
M=$(.venv/bin/python -c "
from paint_panels import SPEC; import os; r=os.path.expanduser('~/code/Spe3r'); h=$1
a=[s for s in SPEC if SPEC[s][0]!='one']; b=[s for s in SPEC if SPEC[s][0]=='one']; c=sorted(s for s in os.listdir(r) if os.path.exists(f'{r}/{s}/labels.json') and s not in SPEC)
print(' '.join(a[h::2])+'|'+' '.join(b[h::2])+'|'+' '.join(c[h::2]))"); IFS='|' read -r A B C <<< "$M"
P=".venv/bin/python -u -W ignore run_spe3r_eval.py --out-dir out/painted_eval/results --viz 0 --rot-sheet"
$P --satellites $A --backgrounds rgb paint paintsame; $P --satellites $B --backgrounds rgb paint; $P --satellites $C
