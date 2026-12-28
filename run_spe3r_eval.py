"""Zero-shot NeMO on SPE3R: build one NeMO per satellite from a few reference images,
run PnP on held-out query images, align the NeMO frame to the SPE3R body frame using the
reference images, and report rotation / translation error.

Run from the NeMO repo root in Colab (after `pip install .` and joining the checkpoint):

    !python run_spe3r_eval.py --spe3r-root /content/spe3r --out-dir /content/drive/MyDrive/spe3r_results

Everything NeMO-specific is in `NemoBackend` (copied from examples/run_encoder.py and
examples/run_pnp_on_camera_feed.py). `--selftest` runs the whole pipeline with a fake backend
(no torch needed) to check the data / alignment / metrics code.

Extra labelled images (--n-align) are used only to fit the NeMO->body alignment, so that the alignment
does not hinge on the handful of reference images alone. PnP is never skipped for lack of confident points
(--min-points relaxes the confidence threshold per image) and each pose is logged with its mean confidence.

Besides the rotation / translation error, two silhouette IoUs against the ground-truth outline are logged:
  iou_rot_only : predicted rotation with the TRUE translation  (shape/orientation agreement; a symmetric
                 satellite that is flipped by ~180 deg still scores high, unlike the angle error)
  iou_full     : predicted rotation and translation             (what a downstream user would see)

Translation is logged in two ways. trans_err_m is the error of the satellite's BODY origin; it also inherits the
rotation error through the offset between the NeMO origin and the body origin. org_* is the error of the NeMO frame
ORIGIN (a point fixed in the NeMO frame, so a pure translation error that does not depend on the predicted rotation):
org_dz_m / org_dz_rel are its signed error along the optical axis (absolute and relative to the distance), org_dxy_m the
lateral error. A consistent negative org_dz_rel means NeMO places the object too close (its apparent size is too large).

IMPORTANT: translation is reported AFTER aligning the NeMO frame and scale with the ground-truth
poses of the reference images (oracle alignment). NeMO itself has no metric scale.
"""
import argparse
import csv
import hashlib
import glob
import json
import os
import time
import zipfile
import zlib

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as Rot


# ============================================================================ labels / geometry
# Conventions verified against masks + meshes (IoU check):
#   q_vbs2tango_true = [w, x, y, z];  R_body->cam = Rotation.from_quat([x, y, z, w]).as_matrix()
#   r_Vo2To_vbs_true = translation body->cam, expressed in the camera frame (metres)
def load_labels(path):
    L = json.load(open(path))
    names = [x["filename"] for x in L]
    q = np.array([x["q_vbs2tango_true"] for x in L], float)
    R = Rot.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
    t = np.array([x["r_Vo2To_vbs_true"] for x in L], float)
    return names, R, t


def rot_angle_deg(Ra, Rb):
    M = np.einsum("...ji,...jk->...ik", Ra, Rb)
    c = np.clip((np.trace(M, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(c))


def load_camera(root):
    cam = json.load(open(os.path.join(root, "camera.json")))
    return np.array(cam["cameraMatrix"], float), int(cam["Nu"])


def load_mesh(path):
    V, F = [], []
    for l in open(path):
        if l.startswith("v "):
            V.append([float(x) for x in l.split()[1:4]])
        elif l.startswith("f "):
            idx = [int(tok.split("/")[0]) - 1 for tok in l.split()[1:]]
            for i in range(1, len(idx) - 1):
                F.append([idx[0], idx[i], idx[i + 1]])
    return np.array(V), np.array(F)


# ============================================================================ selection
def farthest_point_views(R, k, seed=0):
    """k indices with widely spread rotations (farthest point sampling on SO(3))."""
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(R)))]
    d = rot_angle_deg(R, R[chosen[0]][None])
    for _ in range(k - 1):
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        d = np.minimum(d, rot_angle_deg(R, R[nxt][None]))
    return chosen


def choose_refs_queries(R, n_ref, n_query, seed=0):
    refs = farthest_point_views(R, n_ref, seed)
    rest = np.setdiff1d(np.arange(len(R)), refs)
    rng = np.random.default_rng(seed + 1)
    queries = np.sort(rng.choice(rest, size=min(n_query, len(rest)), replace=False))
    return refs, queries.tolist()


def choose_align_views(R, exclude, n, seed=0):
    cand = np.setdiff1d(np.arange(len(R)), exclude)
    rng = np.random.default_rng(seed + 2)
    return np.sort(rng.choice(cand, size=min(n, len(cand)), replace=False)).tolist()


# ============================================================================ alignment
def fit_alignment(R_pnp, t_pnp, R_gt, t_gt, rot_outlier_deg=20.0):
    """Fixed similarity between the NeMO frame and the body frame, from reference images.

        R_pnp_i = R_gt_i @ R_nb                    (constant rotation offset)
        s * t_pnp_i = R_gt_i @ t_nb + t_gt_i       (s: NeMO units -> metres)
    PnP gives X_cam = R_pnp X_nemo + t_pnp. Entries of R_pnp / t_pnp may be None.
    """
    ok = [i for i in range(len(R_pnp)) if R_pnp[i] is not None]
    if len(ok) < 2:
        raise RuntimeError("fewer than 2 reference images got a PnP pose")
    Rn = np.stack([R_gt[i].T @ R_pnp[i] for i in ok])
    # consensus: the largest group of references whose rotation offsets agree (robust to bad PnP results)
    agree = np.array([[rot_angle_deg(Rn[a], Rn[b]) < rot_outlier_deg for b in range(len(ok))]
                      for a in range(len(ok))])
    best = int(np.argmax(agree.sum(1)))
    keep = [j for j in range(len(ok)) if agree[best, j]]
    mean = Rot.from_matrix(Rn[keep]).mean().as_matrix()
    keep = [j for j in range(len(ok)) if rot_angle_deg(Rn[j], mean) < rot_outlier_deg] or keep
    mean = Rot.from_matrix(Rn[keep]).mean().as_matrix()
    use = [ok[j] for j in keep]
    A = np.concatenate([np.concatenate([t_pnp[i][:, None], -R_gt[i]], axis=1) for i in use])
    b = np.concatenate([t_gt[i] for i in use])
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    spread = float(np.mean([rot_angle_deg(Rn[j], mean) for j in keep]))
    return dict(R_nb=mean, s=float(x[0]), t_nb=x[1:], used=use, n_refs=len(R_pnp),
                ref_rot_spread_deg=spread)


def apply_alignment(al, R_pnp, t_pnp):
    R = R_pnp @ al["R_nb"].T
    t = al["s"] * t_pnp - R @ al["t_nb"]
    return R, t


# ============================================================================ visualisation
def silhouette(V, F, R, t, K, size=256):
    Xc = V @ R.T + t
    img = np.zeros((size, size), np.uint8)
    if Xc[:, 2].min() < 0.1:  # object behind / at the camera: no meaningful silhouette
        return img
    uv = (Xc[:, :2] / Xc[:, 2:3]) * K[0, 0] + K[0, 2]
    uv = np.clip(uv, -2000, 2000)
    cv2.fillPoly(img, list(uv[F].astype(np.int32)), 1)
    return img


def sil_iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def overlay(img_rgb, V, F, K, R_gt, t_gt, R_pred, t_pred):
    """Green = ground truth, red = predicted pose (after alignment),
    cyan = predicted ROTATION with the ground-truth translation (shows how good the rotation alone is)."""
    out = cv2.resize(np.array(img_rgb), None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    for (R, t, col) in ((R_pred, t_gt, (0, 200, 255)), (R_gt, t_gt, (0, 255, 0)), (R_pred, t_pred, (255, 0, 0))):
        s = cv2.resize(silhouette(V, F, R, t, K), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(s, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, col, 1)
    return out


def rot_tile(img_rgb, V, F, K, R_gt, t_gt, R_pred, label, size=384):
    """Rotation-only check: green = true outline, cyan = predicted rotation at the TRUE translation."""
    out = cv2.resize(np.array(img_rgb), (size, size), interpolation=cv2.INTER_LINEAR)
    for (R, col) in ((R_gt, (0, 255, 0)), (R_pred, (0, 220, 255))):
        if R is None:
            continue
        s = cv2.resize(silhouette(V, F, R, t_gt, K), (size, size), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(s, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, col, 2)
    cv2.putText(out, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def write_sheet(path, tiles, title, warn=False, cols=5):
    tiles = tiles + [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    m = np.concatenate([np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)], 0)
    bar = np.zeros((34, m.shape[1], 3), np.uint8)
    cv2.putText(bar, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 90, 90) if warn else (255, 255, 255), 1, cv2.LINE_AA)
    m = np.concatenate([bar, m], 0)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(m, cv2.COLOR_RGB2BGR))


def diag_panels(img_rgb, maps, sil224, overlay_img):
    """4 panels: [outlines] [pixels used by PnP (yellow) / inliers (cyan) + GT outline (green)] [confidence] [pointmap xyz as RGB]."""
    S = 512
    big = lambda a, interp=cv2.INTER_NEAREST: cv2.resize(a, (S, S), interpolation=interp)
    base = big(np.array(img_rgb.resize((224, 224))), cv2.INTER_LINEAR).astype(np.float32)
    v, inl = big(maps["valid"].astype(np.uint8)).astype(bool), big(maps["inl"].astype(np.uint8)).astype(bool)
    p2 = base.copy()
    p2[v] = 0.55 * p2[v] + 0.45 * np.array([255, 220, 0])
    p2[inl] = 0.5 * p2[inl] + 0.5 * np.array([0, 255, 255])
    cs, _ = cv2.findContours(big(sil224.astype(np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    p2 = np.ascontiguousarray(p2.astype(np.uint8)); cv2.drawContours(p2, cs, -1, (0, 255, 0), 1)
    c = np.clip(maps["conf"] / max(float(np.percentile(maps["conf"], 99)), 1e-6), 0, 1)
    p3 = cv2.cvtColor(cv2.applyColorMap((big(c.astype(np.float32), cv2.INTER_NEAREST) * 255).astype(np.uint8),
                                        cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
    pm = np.clip((maps["pts3d"] + 1) / 2, 0, 1) * maps["valid"][..., None]
    p4 = big((pm * 255).astype(np.uint8))
    p1 = cv2.resize(overlay_img, (S, S))
    for p, txt in ((p1, "green GT, red pred, cyan rot-only"), (p2, "PnP pixels yellow, inliers cyan"),
                   (p3, "confidence"), (p4, "pointmap xyz as RGB (valid)")):
        cv2.putText(p, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([p1, p2, p3, p4], axis=1)


# ============================================================================ backends
class NemoBackend:
    """Real NeMO. Mirrors examples/run_encoder.py and examples/run_pnp_on_camera_feed.py."""

    def __init__(self, checkpoint, K256, nu, conf_threshold=1.2, use_pred_mask=False, pnp_iters=500, reproj_px=2.0, conf_rel=0.0,
                 min_points=2000, min_inlier_ratio=0.0):
        os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "torch"))
        import torch
        from einops import rearrange
        from nemolib.model import Model, _run_pnp_on_multiple_images
        from nemolib.utils import get_device, image_to_tensor

        self.torch, self.rearrange, self.image_to_tensor = torch, rearrange, image_to_tensor
        self._run_pnp = _run_pnp_on_multiple_images
        self.device = get_device()
        # The checkpoint already contains the DINOv2 backbone, so build it without downloading the pretrained
        # weights. from_checkpoint loads with strict=False, so check explicitly that nothing was left out.
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        hub_load = torch.hub.load
        torch.hub.load = lambda *a, **k: hub_load(*a, **{**k, "pretrained": False})
        try:
            self.model = Model.from_checkpoint(ckpt, device=self.device)
        finally:
            torch.hub.load = hub_load
        want = {k: v.shape for k, v in self.model.state_dict().items()}
        have = {k[len("model."):]: v.shape for k, v in ckpt["state_dict"].items()}
        missing = [k for k in want if have.get(k) != want[k]]
        if missing:
            raise RuntimeError(f"{len(missing)} model weights are not in the checkpoint, e.g. {missing[:5]}")
        print("device:", self.device, "| all", len(want), "weights loaded from the checkpoint")
        self.model.eval()
        self.conf_threshold, self.use_pred_mask, self.pnp_iters = conf_threshold, use_pred_mask, pnp_iters
        self.reproj_px, self.conf_rel = reproj_px, conf_rel
        self._cache_key, self._cache = None, {}  # forward-pass cache for ONE satellite (reused across PnP settings)
        self.min_points = min_points
        self.min_inlier_ratio = min_inlier_ratio
        # NeMO resizes the (square) image to 224x224 -> scale the intrinsics accordingly
        f = 224.0 / nu
        self.K = np.array([[K256[0, 0] * f, 0, K256[0, 2] * f],
                           [0, K256[1, 1] * f, K256[1, 2] * f],
                           [0, 0, 1]], dtype=np.float64)
        ii = np.indices((224, 224))
        self.points_2d = np.stack([ii[1], ii[0]], -1).reshape(-1, 2).astype(np.float32)  # (x, y)

    def _tensor(self, pil_images):
        t = [self.image_to_tensor(im, device=self.device, normalize=False) for im in pil_images]
        return self.torch.cat(t, dim=0)  # (T, 3, 224, 224)

    @staticmethod
    def _get_mask(dec):
        try:
            return dec["mask"][0, 0].reshape(-1).cpu().numpy()
        except (KeyError, TypeError, IndexError):
            return None

    @staticmethod
    def _h(im):
        return hashlib.md5(np.asarray(im).tobytes()).hexdigest()

    def encode(self, pil_images, seed):
        key = (tuple(self._h(im) for im in pil_images), seed)
        if key != self._cache_key:  # new satellite / references: drop the old forward passes
            self._cache_key, self._cache = key, {}
        if "nemo" in self._cache:
            return self._cache["nemo"]
        torch = self.torch
        torch.manual_seed(seed)
        images = self.rearrange(self._tensor(pil_images), "t c h w -> 1 t c h w")
        sample_points = torch.rand(1, 1500, 3, device=self.device) * 2 - 1
        with torch.no_grad():
            nemo = self.model.encode_images(images, sample_points)
            nemo["features_3d_updated"] = nemo["features_3d"] + self.model.point_encoder(nemo["surface_points"])
        nemo["scale_factor"] = None
        self._cache["nemo"] = nemo
        return nemo

    def pnp(self, nemo, pil_image, info=None):
        torch = self.torch
        ck = ("dec", self._h(pil_image))
        if ck not in self._cache:
            img = self.rearrange(self._tensor([pil_image]), "t c h w -> 1 t c h w")
            with torch.no_grad():
                dec = self.model.decode_images(img, nemo["features_3d_updated"])
            self._cache[ck] = dict(
                pts3d=dec["pts3d"][0, 0].reshape(-1, 3).cpu().numpy().astype(np.float32),
                conf=dec["conf"][0, 0].reshape(-1).cpu().numpy(),
                mask=self._get_mask(dec))
        d = self._cache[ck]
        pts3d, conf = d["pts3d"], d["conf"]
        thr = self.conf_threshold
        if self.conf_rel > 0:  # relative cutoff: a fraction of this image's own 99th-percentile confidence
            thr = float(self.conf_rel * np.percentile(conf, 99))
        allowed = np.ones_like(conf, bool)
        if self.use_pred_mask:  # restrict to NeMO's own predicted object mask BEFORE relaxing the threshold
            allowed = d["mask"] > 0.5
        valid = allowed & (conf > thr)
        if self.min_points > 0 and valid.sum() < self.min_points and allowed.sum() > 0:
            k = min(self.min_points, int(allowed.sum()))
            thr = float(np.partition(conf[allowed], -k)[-k])  # keep the best k pixels (inside the mask)
            valid = allowed & (conf >= thr)
        n_valid = int(valid.sum())
        mean_conf = float(conf[valid].mean()) if n_valid else float("nan")
        poses = self._run_pnp(valid[None], self.points_2d[None], pts3d[None], self.K[None],
                              confidence=0.99999, iterationsCount=self.pnp_iters,
                              reprojectionError=self.reproj_px, min_inlier_ratio=self.min_inlier_ratio, verbose=False)
        if poses[0] is None:
            return None
        R, t = poses[0][:3, :3], poses[0][:3, 3]
        # which of the used pixels agree with the PnP pose (same 2 px threshold as RANSAC)?
        pc = pts3d @ R.T + t
        uv = (pc[:, :2] / np.clip(pc[:, 2:3], 1e-6, None)) * self.K[0, 0] + self.K[0, 2]
        inl = valid & (np.linalg.norm(uv - self.points_2d, axis=1) < self.reproj_px)
        maps = dict(valid=valid.reshape(224, 224), inl=inl.reshape(224, 224), conf=conf.reshape(224, 224),
                    pts3d=pts3d.reshape(224, 224, 3))
        return dict(R=R, t=t, n_valid=n_valid, conf_thr_used=thr, mean_conf=mean_conf, maps=maps)


class FakeBackend:
    """Stand-in used by --selftest: a made-up NeMO frame + noisy / failing 'PnP' from the labels."""

    def encode(self, pil_images, seed):
        rng = np.random.default_rng(seed)
        return dict(R_nb=Rot.random(random_state=seed).as_matrix(), s=float(rng.uniform(0.2, 0.6)),
                    t_nb=rng.normal(size=3) * 0.1)

    def pnp(self, nemo, pil_image, info):
        rng = np.random.default_rng(zlib.crc32(info["name"].encode()))
        if rng.random() < 0.05:
            return None
        if rng.random() < 0.10:
            R = Rot.random(random_state=int(rng.integers(1 << 30))).as_matrix()
        else:
            R = info["R_gt"] @ nemo["R_nb"] @ Rot.from_rotvec(rng.normal(size=3) * np.radians(2)).as_matrix()
        t = (info["R_gt"] @ nemo["t_nb"] + info["t_gt"]) / nemo["s"] + rng.normal(size=3) * 0.002
        yy, xx = np.mgrid[:224, :224]
        valid = ((xx - 112) ** 2 + (yy - 112) ** 2) < (40 + 30 * rng.random()) ** 2
        maps = dict(valid=valid, inl=valid & (rng.random((224, 224)) < 0.8), conf=rng.random((224, 224)) * 5,
                    pts3d=rng.normal(size=(224, 224, 3)) * 0.3)
        return dict(R=R, t=t, n_valid=int(valid.sum()), conf_thr_used=1.2, mean_conf=float(rng.uniform(1, 5)), maps=maps)


# ============================================================================ per-satellite run
CSV_COLS = ["variant", "satellite", "image", "status", "rot_err_deg", "trans_err_m",
            "const_baseline_trans_err_m", "n_valid_points", "conf_thr_used", "mean_conf", "iou_rot_only", "iou_full", "org_err_m", "org_dz_m", "org_dz_rel", "org_dxy_m",
            "valid_on_obj", "inlier_on_obj", "obj_recall", "n_inliers", "org_uv_px"]


def read_images(root, sat, names, background):
    zi = zipfile.ZipFile(os.path.join(root, sat, "images.zip"))
    zm = zipfile.ZipFile(os.path.join(root, sat, "masks.zip")) if background == "mask" else None
    out = {}
    for n in names:
        im = Image.open(zi.open(n + ".jpg")).convert("RGB")
        if zm is not None:
            m = np.array(Image.open(zm.open(n + ".png")))[..., 0] > 127
            im = Image.fromarray((np.array(im) * m[..., None]).astype(np.uint8))
        out[n] = im
    return out


def run_satellite(backend, root, sat, args, n_ref, background, variant, K256, out_dir):
    csv_path = os.path.join(out_dir, "per_image", f"{variant}__{sat}.csv")
    if os.path.exists(csv_path) and not args.overwrite:
        print(f"[{variant}] {sat}: already done, skipping (use --overwrite)")
        return
    names, R_gt, t_gt = load_labels(os.path.join(root, sat, "labels.json"))
    refs, queries = choose_refs_queries(R_gt, n_ref, args.n_query, args.seed)
    extra = choose_align_views(R_gt, refs + queries, args.n_align, args.seed)
    need = [names[i] for i in refs + queries + extra]
    imgs = read_images(root, sat, need, background)
    if background.startswith("paint"):
        from paint_panels import Painter
        painter = Painter(sat, *load_mesh(os.path.join(root, sat, "models", "model_normalized.obj")), K256, same=background == "paintsame")
        for i in refs + queries + extra:
            imgs[names[i]] = painter(imgs[names[i]], R_gt[i], t_gt[i])
    t0 = time.time()

    nemo = backend.encode([imgs[names[i]] for i in refs], args.seed)
    align_idx = refs + extra  # images with known pose used only to fit the NeMO->body alignment
    ref_res = [backend.pnp(nemo, imgs[names[i]], dict(name=names[i], R_gt=R_gt[i], t_gt=t_gt[i])) for i in align_idx]
    row_base = dict(variant=variant, satellite=sat)
    rows = []
    try:
        al = fit_alignment([r["R"] if r else None for r in ref_res], [r["t"] if r else None for r in ref_res],
                           [R_gt[i] for i in align_idx], [t_gt[i] for i in align_idx])
    except RuntimeError as e:
        print(f"[{variant}] {sat}: alignment failed ({e})")
        for i in queries:
            rows.append(dict(row_base, image=names[i], status="align_fail", rot_err_deg="", trans_err_m="",
                             const_baseline_trans_err_m="", n_valid_points="", conf_thr_used="", mean_conf="",
                             iou_rot_only="", iou_full="", org_err_m="", org_dz_m="", org_dz_rel="", org_dxy_m=""))
        write_csv(csv_path, rows)
        return
    # how consistent is the fit itself? residual of  s*t_pnp - (R_gt t_nb + t_gt)  on the images used for the fit
    uj = [j for j in al["used"]]  # positions within align_idx
    res = np.array([al["s"] * ref_res[j]["t"] - (R_gt[align_idx[j]] @ al["t_nb"] + t_gt[align_idx[j]]) for j in uj])
    zrel = np.array([res[k][2] / t_gt[align_idx[j]][2] for k, j in enumerate(uj)])
    al["resid_rms_m"] = float(np.sqrt((res ** 2).sum(1).mean()))
    al["resid_z_rel_rms"] = float(np.sqrt((zrel ** 2).mean()))
    al["resid_xy_rms_m"] = float(np.sqrt((res[:, :2] ** 2).sum(1).mean()))
    const = np.array([0, 0, np.median(t_gt[refs, 2])])
    mesh = load_mesh(os.path.join(root, sat, "models", "model_normalized.obj"))
    if args.viz > 0:
        os.makedirs(os.path.join(out_dir, "viz", variant), exist_ok=True)
    n_viz = 0
    tiles, raw = [], {}
    for i in queries:
        r = backend.pnp(nemo, imgs[names[i]], dict(name=names[i], R_gt=R_gt[i], t_gt=t_gt[i]))
        base_err = float(np.linalg.norm(const - t_gt[i]))
        raw[names[i]] = np.full((3, 3), np.nan) if r is None else R_gt[i].T @ r["R"]  # NeMO frame -> body frame as seen in this image
        if r is None:
            if args.rot_sheet:
                tiles.append(rot_tile(imgs[names[i]], mesh[0], mesh[1], K256, R_gt[i], t_gt[i], None, names[i] + " NO POSE"))
            rows.append(dict(row_base, image=names[i], status="pnp_fail", rot_err_deg="", trans_err_m="",
                             const_baseline_trans_err_m=base_err, n_valid_points="", conf_thr_used="", mean_conf="", iou_rot_only="", iou_full="",
                             org_err_m="", org_dz_m="", org_dz_rel="", org_dxy_m=""))
            continue
        R, t = apply_alignment(al, r["R"], r["t"])
        if args.rot_sheet:
            tiles.append(rot_tile(imgs[names[i]], mesh[0], mesh[1], K256, R_gt[i], t_gt[i], R,
                                  f"{names[i]}  {rot_angle_deg(R, R_gt[i]):.0f} deg"))
        o_pred = al["s"] * r["t"]                       # NeMO-frame origin in the camera frame (metres)
        o_gt = R_gt[i] @ al["t_nb"] + t_gt[i]
        e = o_pred - o_gt
        # scale-free: pixel error of the NeMO-frame origin (s cancels in x/z)
        uv_pred = K256[0, 0] * o_pred[:2] / o_pred[2]
        uv_gt = K256[0, 0] * o_gt[:2] / o_gt[2]
        uv_err = float(np.linalg.norm(uv_pred - uv_gt))
        sg = silhouette(mesh[0], mesh[1], R_gt[i], t_gt[i], K256)
        sil224 = cv2.resize(sg, (224, 224), interpolation=cv2.INTER_NEAREST).astype(bool)
        mp = r.get("maps")
        if mp is not None:
            nv, ni = max(int(mp["valid"].sum()), 1), max(int(mp["inl"].sum()), 1)
            d_valid_on = float((mp["valid"] & sil224).sum() / nv)
            d_inl_on = float((mp["inl"] & sil224).sum() / ni)
            d_recall = float((mp["valid"] & sil224).sum() / max(int(sil224.sum()), 1))
            d_ninl = int(mp["inl"].sum())
        else:
            d_valid_on = d_inl_on = d_recall = d_ninl = ""
        iou_rot = sil_iou(silhouette(mesh[0], mesh[1], R, t_gt[i], K256), sg)
        iou_full = sil_iou(silhouette(mesh[0], mesh[1], R, t, K256), sg)
        rows.append(dict(row_base, image=names[i], status="ok",
                         rot_err_deg=float(rot_angle_deg(R, R_gt[i])),
                         trans_err_m=float(np.linalg.norm(t - t_gt[i])),
                         const_baseline_trans_err_m=base_err, n_valid_points=r["n_valid"],
                         conf_thr_used=r.get("conf_thr_used", ""), mean_conf=r.get("mean_conf", ""),
                         iou_rot_only=iou_rot, iou_full=iou_full, org_err_m=float(np.linalg.norm(e)),
                         org_dz_m=float(e[2]), org_dz_rel=float(e[2] / o_gt[2]), org_dxy_m=float(np.linalg.norm(e[:2])),
                         valid_on_obj=d_valid_on, inlier_on_obj=d_inl_on, obj_recall=d_recall, n_inliers=d_ninl,
                         org_uv_px=uv_err))
        if args.viz > 0 and n_viz < args.viz:
            vis = overlay(imgs[names[i]], mesh[0], mesh[1], K256, R_gt[i], t_gt[i], R, t)
            cv2.imwrite(os.path.join(out_dir, "viz", variant, f"{sat}_{names[i]}.png"),
                        cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
            if mp is not None:
                dv = diag_panels(imgs[names[i]], mp, sil224, vis)
                cv2.imwrite(os.path.join(out_dir, "viz", variant, f"{sat}_{names[i]}_diag.png"),
                            cv2.cvtColor(dv, cv2.COLOR_RGB2BGR))
            n_viz += 1
    if tiles:
        n_ok, n_all = len(al["used"]), al["n_refs"]
        warn = n_ok < 0.5 * n_all
        write_sheet(os.path.join(out_dir, "rot_sheets", variant, f"{sat}.png"), tiles,
                    f"{sat}   green = truth, cyan = predicted rotation   alignment {n_ok}/{n_all}"
                    + ("  UNRELIABLE: cyan may be wrong because of the alignment" if warn else ""), warn)
    os.makedirs(os.path.join(out_dir, "raw_rot"), exist_ok=True)
    np.savez(os.path.join(out_dir, "raw_rot", f"{variant}__{sat}.npz"), **raw)
    write_csv(csv_path, rows)
    os.makedirs(os.path.join(out_dir, "alignment"), exist_ok=True)
    json.dump(dict(satellite=sat, variant=variant, refs=[names[i] for i in refs],
                   scale_m_per_nemo_unit=al["s"], t_nb=al["t_nb"].tolist(), R_nb=al["R_nb"].tolist(),
                   aligned_with=len(al["used"]), aligned_candidates=al["n_refs"],
                   ref_rot_spread_deg=al["ref_rot_spread_deg"], fit_resid_rms_m=al["resid_rms_m"],
                   fit_resid_xy_rms_m=al["resid_xy_rms_m"], fit_resid_z_rel_rms=al["resid_z_rel_rms"], seconds=time.time() - t0),
              open(os.path.join(out_dir, "alignment", f"{variant}__{sat}.json"), "w"), indent=1)
    ok = [r for r in rows if r["status"] == "ok"]
    med = np.median([r["rot_err_deg"] for r in ok]) if ok else float("nan")
    print(f"[{variant}] {sat}: {len(ok)}/{len(rows)} poses, median rot err {med:.1f} deg, "
          f"scale {al['s']:.3f} m/unit, alignment images agreeing {len(al['used'])}/{al['n_refs']}, {time.time() - t0:.0f}s")


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        w.writeheader()
        w.writerows(rows)


# ============================================================================ aggregation
def summarize(rows):
    n = len(rows)
    ok = [r for r in rows if r["status"] == "ok"]
    out = {"n_images": n, "n_ok": len(ok)}
    if ok:
        re = np.array([float(r["rot_err_deg"]) for r in ok])
        te = np.array([float(r["trans_err_m"]) for r in ok])
        be = np.array([float(r["const_baseline_trans_err_m"]) for r in rows if r["const_baseline_trans_err_m"] != ""])
        out.update(rot_median_deg=float(np.median(re)), rot_mean_deg=float(np.mean(re)),
                   rot_lt5_pct=100 * float((re < 5).sum()) / n, rot_lt10_pct=100 * float((re < 10).sum()) / n,
                   rot_lt30_pct=100 * float((re < 30).sum()) / n,
                   trans_median_m=float(np.median(te)), const_baseline_median_m=float(np.median(be)))
        vo = np.array([float(r["valid_on_obj"]) for r in ok if r.get("valid_on_obj", "") != ""])
        if len(vo):
            out.update(valid_on_obj_median=float(np.median(vo)))
        oe = np.array([float(r["org_err_m"]) for r in ok if r.get("org_err_m", "") != ""])
        if len(oe):
            out.update(org_err_median_m=float(np.median(oe)))
        io = np.array([float(r["iou_rot_only"]) for r in ok if r.get("iou_rot_only", "") != ""])
        if len(io):
            out.update(iou_rot_only_median=float(np.median(io)), iou_rot_only_gt07_pct=100 * float((io > 0.7).sum()) / n)
    return out


def aggregate(out_dir):
    by_variant = {}
    for p in sorted(glob.glob(os.path.join(out_dir, "per_image", "*.csv"))):
        for r in csv.DictReader(open(p)):
            by_variant.setdefault(r["variant"], {}).setdefault(r["satellite"], []).append(r)
    lines, table = [], []
    for v, sats in sorted(by_variant.items()):
        allrows = []
        for s, rows in sorted(sats.items()):
            table.append(dict(variant=v, satellite=s, **summarize(rows)))
            allrows += rows
        table.append(dict(variant=v, satellite="ALL (pooled)", **summarize(allrows)))
    if table:
        cols = ["variant", "satellite", "n_images", "n_ok", "rot_median_deg", "rot_mean_deg", "rot_lt5_pct",
                "rot_lt10_pct", "rot_lt30_pct", "trans_median_m", "const_baseline_median_m",
                "iou_rot_only_median", "iou_rot_only_gt07_pct", "org_err_median_m", "valid_on_obj_median"]
        with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in table:
                w.writerow({c: (f"{r[c]:.3f}" if isinstance(r.get(c), float) else r.get(c, "")) for c in cols})
        print("\n" + " | ".join(cols[:2] + ["ok/n", "rot med", "<5deg%", "<10deg%", "<30deg%", "trans med m", "const m", "IoU(rot) med", "IoU(rot)>0.7 %", "origin err m", "PnP px on object"]))
        for r in table:
            if "rot_median_deg" in r:
                print(f"{r['variant']} | {r['satellite']} | {r['n_ok']}/{r['n_images']} | {r['rot_median_deg']:.1f} | "
                      f"{r['rot_lt5_pct']:.0f} | {r['rot_lt10_pct']:.0f} | {r['rot_lt30_pct']:.0f} | "
                      f"{r['trans_median_m']:.3f} | {r['const_baseline_median_m']:.3f} | "
                      f"{r.get('iou_rot_only_median', float('nan')):.2f} | {r.get('iou_rot_only_gt07_pct', float('nan')):.0f} | "
                      f"{r.get('org_err_median_m', float('nan')):.3f} | "
                      f"{r.get('valid_on_obj_median', float('nan')):.2f}")
            else:
                print(f"{r['variant']} | {r['satellite']} | 0/{r['n_images']} | no successful poses")
        print("\nTranslation is after oracle alignment of the NeMO frame/scale with the reference-image labels.")
        print("Written:", os.path.join(out_dir, "summary.csv"))


# ============================================================================ main
def find_satellites(root, which, split):
    if which:
        return which
    sats = sorted(d for d in os.listdir(root) if os.path.exists(os.path.join(root, d, "labels.json")))
    sp = os.path.join(root, "splits.csv")
    if split != "all" and os.path.exists(sp):
        keep = {r[0] for r in csv.reader(open(sp)) if len(r) > 1 and r[1].strip() == split}
        sats = [s for s in sats if s in keep]
    return sats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spe3r-root", default=os.path.expanduser("~/code/Spe3r"))
    ap.add_argument("--out-dir", default="out/spe3r_results")
    ap.add_argument("--checkpoint", default="checkpoints/checkpoint.pth")
    ap.add_argument("--satellites", nargs="*", help="folder names; default: all found under the root")
    ap.add_argument("--split", default="all", choices=["all", "train", "test"], help="filter by splits.csv")
    ap.add_argument("--n-refs", nargs="+", type=int, default=[8], help="reference-image counts to try")
    ap.add_argument("--backgrounds", nargs="+", default=["rgb"], choices=["rgb", "mask", "paint", "paintsame"],
                    help="'mask' blacks out everything outside the satellite (uses masks.zip); 'paint' gives every solar panel its own "
                         "colour, 'paintsame' gives all panels one colour (both need CAD + true poses: diagnosis only)")
    ap.add_argument("--n-query", type=int, default=50)
    ap.add_argument("--n-align", type=int, default=16,
                    help="extra labelled images (not refs, not queries) used only to fit the frame alignment")
    ap.add_argument("--min-points", type=int, default=2000,
                    help="always give PnP at least this many points by relaxing the confidence threshold (0 = off)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conf-threshold", type=float, default=1.2)
    ap.add_argument("--conf-rel", type=float, default=0.0,
                    help="if > 0: use cutoff = conf_rel * (99th percentile of this image's confidence) instead of --conf-threshold")
    ap.add_argument("--pnp-reproj", type=float, default=2.0,
                    help="RANSAC inlier threshold in pixels of the 224 px input (NeMO's own default is 5)")
    ap.add_argument("--pnp-iters", type=int, default=500, help="RANSAC iterations (NeMO's own default is 100000)")
    ap.add_argument("--min-inlier-ratio", type=float, default=0.0,
                    help="reject a pose if fewer than this share of the PnP points agree with it (NeMO paper: 0.3)")
    ap.add_argument("--pnp-mask", action="store_true", help="also require decoder mask > 0.5 for PnP points")
    ap.add_argument("--sweep", nargs="+", help="several PnP settings in ONE process (model is loaded once). "
                    "Each item is comma separated, e.g. thr=0.5 rel=0.3 rel=0.3,mask rel=0.3,rp=5 (keys: thr, rel, rp, it, inl, mask)")
    ap.add_argument("--viz", type=int, default=4, help="overlay images to save per satellite and variant")
    ap.add_argument("--rot-sheet", action="store_true", help="one image per satellite with ALL queries: "
                    "green = true outline, cyan = predicted rotation at the true translation")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="run with a fake backend (no torch / GPU needed)")
    args = ap.parse_args()

    K256, nu = load_camera(args.spe3r_root)
    sats = find_satellites(args.spe3r_root, args.satellites, args.split)
    print("satellites:", sats)
    backend = FakeBackend() if args.selftest else NemoBackend(
        args.checkpoint, K256, nu, args.conf_threshold, args.pnp_mask, pnp_iters=args.pnp_iters,
        reproj_px=args.pnp_reproj, conf_rel=args.conf_rel, min_points=args.min_points,
        min_inlier_ratio=args.min_inlier_ratio)
    os.makedirs(args.out_dir, exist_ok=True)
    base = dict(thr=args.conf_threshold, rel=args.conf_rel, rp=args.pnp_reproj, it=args.pnp_iters, mask=args.pnp_mask,
                inl=args.min_inlier_ratio)
    cfgs = [base]
    if args.sweep:
        cfgs = []
        for item in args.sweep:
            c = dict(base)
            for kv in item.split(","):
                k, _, v = kv.partition("=")
                c[k] = True if k == "mask" and v == "" else (float(v) if k != "mask" else v not in ("0", "false"))
            cfgs.append(c)
    # satellite outermost, PnP settings innermost: the model forward passes of a satellite are cached and
    # reused by every setting, so a sweep costs ~ one forward pass + one (cheap) PnP per setting
    for bg in args.backgrounds:
        for n_ref in args.n_refs:
            for sat in sats:
                for cfg in cfgs:
                    backend.conf_threshold, backend.conf_rel = cfg["thr"], cfg["rel"]
                    backend.reproj_px, backend.pnp_iters, backend.use_pred_mask = cfg["rp"], int(cfg["it"]), bool(cfg["mask"])
                    backend.min_inlier_ratio = cfg["inl"]
                    variant = (f"ref{n_ref}_{bg}" + ("_pnpmask" if cfg["mask"] else "")
                               + (f"_rel{cfg['rel']:g}" if cfg["rel"] > 0 else
                                  ("" if abs(cfg["thr"] - 1.2) < 1e-9 else f"_thr{cfg['thr']:g}"))
                               + ("" if abs(cfg["rp"] - 2.0) < 1e-9 else f"_rp{cfg['rp']:g}")
                               + ("" if int(cfg["it"]) == 500 else f"_it{int(cfg['it'])}")
                               + (f"_inl{cfg['inl']:g}" if cfg["inl"] > 0 else ""))
                    run_satellite(backend, args.spe3r_root, sat, args, n_ref, bg, variant, K256, args.out_dir)
    aggregate(args.out_dir)


if __name__ == "__main__":
    main()

