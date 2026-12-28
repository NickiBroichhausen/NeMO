"""Side-by-side view of what PnP receives, for the same image under every PnP setting.

    python montage_inputs.py ~/results/dev                 # all satellites
    python montage_inputs.py ~/results/dev --sat acrimsat_final tess

Top row    : the pixels handed to PnP (yellow) and the ones that agree with the final pose (cyan), green = true outline
Bottom row : resulting pose (green = truth, red = prediction, cyan = predicted rotation with true translation)
Writes <out-dir>/montage/<satellite>_<image>.png and prints the paths.
"""
import argparse
import glob
import os

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--sat", nargs="*")
ap.add_argument("--size", type=int, default=360)
a = ap.parse_args()

by = {}
for f in glob.glob(os.path.join(a.out, "viz", "*", "*_diag.png")):
    by.setdefault(os.path.basename(f), {})[os.path.basename(os.path.dirname(f))] = f
if not by:
    raise SystemExit("no *_diag.png found under " + a.out + "/viz  (run with --viz 2 or more)")

os.makedirs(os.path.join(a.out, "montage"), exist_ok=True)
S = a.size
written = []
for key, variants in sorted(by.items()):
    sat = key.split("_img")[0]
    if a.sat and sat not in a.sat:
        continue
    names = sorted(variants, key=lambda v: (v != "ref8_rgb", v))  # baseline first
    top, bot = [], []
    for v in names:
        im = cv2.imread(variants[v])
        if im is None or im.shape[1] < 1024:
            continue
        p1 = cv2.resize(im[:, :512], (S, S))
        p2 = cv2.resize(im[:, 512:1024], (S, S))
        for p in (p1, p2):
            cv2.rectangle(p, (0, S - 22), (S, S), (0, 0, 0), -1)
            cv2.putText(p, v.replace("ref8_rgb", "ref8") or "baseline", (4, S - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
        top.append(p2)
        bot.append(p1)
    if not top:
        continue
    m = np.concatenate([np.concatenate(top, 1), np.concatenate(bot, 1)], 0)
    out = os.path.join(a.out, "montage", key.replace("_diag", ""))
    cv2.imwrite(out, m)
    written.append(out)
print(len(written), "montages written:")
for w in written:
    print("  ", w)
