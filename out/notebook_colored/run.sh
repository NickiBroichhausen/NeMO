#!/bin/bash
# the notebook's full run (8 references, 50 test images, conf 1.2, 2 px, 4 overlays per satellite), original and coloured. argv: half (0/1)
cd /home/nicki/code/NeMO; export TMPDIR=$PWD/out/tmp OMP_NUM_THREADS=3
S=$(ls -d ~/code/Spe3r/*/ | xargs -n1 basename | awk "NR%2==$1")
.venv/bin/python -u -W ignore run_spe3r_eval.py --out-dir out/notebook_colored/results --satellites $S --backgrounds rgb paint --viz 4
