"""Paint the solar panels of SPE3R satellites (diagnosis only: needs the CAD model and the true pose of every image).
Panel regions were set by eye in each satellite's principal-axis frame: centre 0, half length 1, x = longest axis.
  kind 'x' / 'y': panels lie beyond +-lim on that axis, one colour per side;  ('arms', n): n arms around z;  'one': a single panel
  the lambda limits the region further. Satellites not listed have no separate panels and stay unpainted."""
import os, numpy as np
from PIL import Image
all_ = lambda x, y, z: np.ones(len(x), bool)
SPEC = {
 'acrimsat_final': (('arms', 4), .42, all_), 'near_07': (('arms', 4), .42, all_), 'sorce_vfinal': (('arms', 6), .42, all_), 'juno': (('arms', 3), .25, all_, (0, .22)),
 'apollo_soyuz_carbajal': ('y', .2, lambda x, y, z: x > .75), 'aquarius_dep': ('y', .2, lambda x, y, z: x < -.65), 'hst': ('y', .38, lambda x, y, z: abs(x + .12) < .1),
 'parkersolarprobe': ('y', .35, lambda x, y, z: (x > .45) & (x < .65)), 'stardust_35': ('y', .2, all_),
 'bepi_mtm': ('x', .2, all_), 'calipso_v016_trip': ('x', .27, all_), 'chandra_v09': ('x', .3, all_), 'clementine_v01': ('x', .42, all_), 'cloudsat_v19': ('x', .37, all_),
 'cygnss_solo_39': ('x', .4, all_), 'dawn_19': ('x', .15, all_), 'deep_space_1_11': ('x', .2, all_), 'icesat_v015_uv_final': ('x', .25, all_), 'integral': ('x', .25, all_),
 'jason-1_final': ('x', .2, all_), 'juice': ('x', .2, all_), 'loral-1300com-main': ('x', .2, all_), 'magellan_16': ('x', .48, all_), 'mars_global_surveyor': ('x', .17, all_),
 'maven': ('x', .25, lambda x, y, z: y < .25), 'messenger': ('x', .5, all_), 'mro_13': ('x', .25, lambda x, y, z: z > -.3), 'ostm_jason-2': ('x', .2, all_), 'proba_2': ('x', .4, all_),
 'quikscat_v006': ('x', .36, all_), 'rosetta': ('x', .15, all_), 'smart_1': ('x', .15, all_), 'soho': ('x', .3, all_), 'solar_orbiter': ('x', .25, lambda x, y, z: (y > 0) & (y < .27)),
 'tdrs': ('x', .3, lambda x, y, z: z > -.05), 'tess': ('x', .4, all_), 'tgo_edm': ('x', .2, all_), 'trmm_vfinal': ('x', .42, all_), 'venus_express': ('x', .3, all_), 'xmm_newton': ('x', .28, all_),
 'aqua': ('one', 0, lambda x, y, z: x < .4), 'aura_v002': ('one', 0, lambda x, y, z: x > -.3), 'bepi_mpo': ('one', 0, lambda x, y, z: x < .1), 'eo-1_final': ('one', 0, lambda x, y, z: x > -.4),
 'lro_35': ('one', 0, lambda x, y, z: x < -.03), 'mars_odyssey': ('one', 0, lambda x, y, z: (abs(x - .59 + .225 * y) < .06) & (z > -.08)), 'npp_16': ('one', 0, lambda x, y, z: x > -.5),
 'proba_3_csc': ('one', 0, lambda x, y, z: x > .2), 'terra_vfinal': ('one', 0, lambda x, y, z: x < .3)}
COL = np.array([[255, 40, 40], [40, 90, 255], [40, 220, 60], [240, 60, 230], [255, 200, 0], [0, 220, 220]], float)


def sample(V, F, n, seed=0):
    rng = np.random.default_rng(seed); tri = V[F]; a = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    ti = rng.choice(len(F), n, p=a / a.sum()); b = rng.random((n, 2)); b[b.sum(1) > 1] = 1 - b[b.sum(1) > 1]
    return tri[ti, 0] + b[:, :1] * (tri[ti, 1] - tri[ti, 0]) + b[:, 1:] * (tri[ti, 2] - tri[ti, 0])


class Painter:
    def __init__(self, sat, V, F, K, same=False):
        self.K, self.same, self.sat = K, same, sat
        P = sample(V, F, 60000); m = P.mean(0); U = np.linalg.eigh(np.cov((P - m).T))[1][:, ::-1].copy(); U[:, 2] = np.cross(U[:, 0], U[:, 1])  # same frame as the contact sheets
        X = (P - m) @ U; mid = (X.max(0) + X.min(0)) / 2; self.c, self.U, self.h = m + U @ mid, U, np.ptp(X, axis=0).max() / 2
        self.P = sample(V, F, 500000, 1); self.lab = self.label(self.P)

    def label(self, P):
        if self.sat not in SPEC:
            return np.full(len(P), -1)
        kind, lim, extra = SPEC[self.sat][:3]; x, y, z = ((P - self.c) @ self.U / self.h).T
        if kind == 'one':
            return np.where(extra(x, y, z), 0, -1)
        if kind in ('x', 'y'):
            a = x if kind == 'x' else y; return np.where((abs(a) > lim) & extra(x, y, z), (a > 0).astype(int), -1)
        n = kind[1]; cx, cy = SPEC[self.sat][3] if len(SPEC[self.sat]) > 3 else (0, 0); th = np.arctan2(y - cy, x - cx); r = np.hypot(x - cx, y - cy)
        ph = np.angle(np.exp(1j * n * th[r > max(.6, lim)]).sum()) / n; return np.where(r > lim, np.round((th - ph) / (2 * np.pi / n)).astype(int) % n, -1)

    def __call__(self, im, R, t):
        I = np.array(im).astype(float); n = I.shape[0]; X = self.P @ R.T + t; uv = np.round(X[:, :2] / X[:, 2:] * self.K[0, 0] + self.K[0, 2]).astype(int)
        ok = ((uv >= 0) & (uv < n)).all(1); o = np.where(ok)[0][np.argsort(-X[ok, 2])]; L = np.full((n, n), -1); L[uv[o, 1], uv[o, 0]] = self.lab[o]
        k = L >= 0; I[k] = .45 * I[k] + .55 * COL[np.zeros_like(L[k]) if self.same else L[k]]
        return Image.fromarray(I.astype(np.uint8))
