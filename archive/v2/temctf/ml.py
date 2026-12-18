"""Optional ML branch (Section 11): learn (defocus, Ax, Ay) from the normalised power spectrum.

Data: images rendered with the TEM-view image model (temctf.twin) from dumped specimen fields. Fields are split so
that NO field is shared between train and test:
    train: au_cal/au_val/au_t* (carbon) + nb_cal + xyzg_cal + xyzg_val + xyzv_*  (gold and carbon fields)
    test : nb_test + xyzg_test (the same held-out gold fields as the physics benchmark)
Randomised per image: field, defocus (-160..+10 nm), A1 (0..45 nm), axis, dose (25..2000 or noise-free), sub-field
shift (random 224-px crop window of the 256 grid via circular shift of the exit wave), detector blur (0-1 px).
Input: Welch power spectrum (tile 128, stride 32) divided by its azimuthal-median background, log, binned to 64 x 64.
Models: ridge regression on the input (baseline), a small CNN (torch, CPU). Outputs standardised (df, Ax, Ay).
"""
import json
import time
from pathlib import Path

import numpy as np

from . import config

ML = config.RESULTS / "ml"
DATA = config.CACHE / "ml"
TRAIN_PREFIX = ("au_cal_", "au_val_", "au_t5_", "au_t30_", "au_t50_", "nb_cal_", "xyzg_cal_", "xyzg_val_", "xyzv_")
TEST_PREFIX = ("nb_test_", "xyzg_test_")


def features(img, tile=128, stride=32, out=64):
    from .spectrum import welch_spectrum
    P, _ = welch_spectrum(img, tile, stride)
    P = np.fft.fftshift(P)
    n = P.shape[0]
    yy, xx = np.indices(P.shape) - n // 2
    r = np.hypot(yy, xx).astype(int)
    med = np.array([np.median(P[r == i]) if (r == i).any() else 1.0 for i in range(r.max() + 1)])
    Q = np.log(P / np.maximum(med[r], 1e-30) + 1e-3)
    b = n // out
    Q = Q[: out * b, : out * b].reshape(out, b, out, b).mean(axis=(1, 3))
    Q[out // 2 - 2: out // 2 + 3, out // 2 - 2: out // 2 + 3] = 0.0   # DC region carries no CTF information
    return Q.astype(np.float32)


def _gen(args):
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    from scipy.ndimage import gaussian_filter
    from . import datasets
    from .physics import polar_to_cart
    from .twin import TwinField
    seed, fields = args
    rng = np.random.default_rng(seed)
    fid = fields[rng.integers(len(fields))]
    F0 = datasets.field(fid)
    sh = tuple(int(s) for s in rng.integers(0, 256, 2))   # random periodic sub-field: different 224-px view
    F = TwinField(np.roll(np.fft.ifft2(F0.EX), sh, axis=(0, 1)), F0.meta)
    df = rng.uniform(-160, 10); A = rng.uniform(0, 45) * (rng.random() > 0.05); ang = rng.uniform(0, 180)
    I = F.image_polar(df, A, ang)
    if rng.random() < 0.3:
        I = gaussian_filter(I, rng.uniform(0.2, 1.0))
    dose = None if rng.random() < 0.15 else float(np.exp(rng.uniform(np.log(25), np.log(2000))))
    y = I if dose is None else rng.poisson(I / I.mean() * dose).astype(float)
    Ax, Ay = polar_to_cart(A, ang)
    return features(y), np.array([df, Ax, Ay], np.float32), fid, (dose or -1)


def generate(n, split, seed, workers=14):
    from concurrent.futures import ProcessPoolExecutor
    from .datasets import tem_fields
    pre = TRAIN_PREFIX if split == "train" else TEST_PREFIX
    fields = [f for p in pre for f in tem_fields(p)]
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"{split}_{n}.npz"
    if path.exists():
        return path
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_gen, [(seed * 1_000_003 + i, fields) for i in range(n)], chunksize=32))
    X = np.stack([r[0] for r in res]); Y = np.stack([r[1] for r in res])
    np.savez_compressed(path, X=X, Y=Y, field=np.array([r[2] for r in res]), dose=np.array([r[3] for r in res]))
    print(f"generated {n} {split} samples from {len(fields)} fields in {time.time() - t0:.0f}s -> {path.name}")
    return path


def build_net(width=32):
    import torch.nn as nn
    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1),
                             nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(block(1, width), block(width, 2 * width), block(2 * width, 4 * width), block(4 * width, 4 * width),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * width, 128), nn.ReLU(), nn.Linear(128, 3))


def load_cnn(path=None):
    """The saved CTF CNN (results/ml/cnn_ctf.pt) -> (net, norm). Needs torch (optional dependency)."""
    import torch
    d = torch.load(path or (ML / "cnn_ctf.pt"), map_location="cpu", weights_only=False)
    net = build_net(d.get("width", 32)); net.load_state_dict(d["state_dict"]); net.eval()
    return net, (np.array(d["norm"][0], np.float32), np.array(d["norm"][1], np.float32))


def train_cnn(Xtr, Ytr, Xva, Yva, epochs=30, lr=2e-3, batch=128, width=32, seed=0, log=None):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    torch.set_num_threads(16)
    mu, sd = Ytr.mean(0), Ytr.std(0)
    net = build_net(width)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(Xtr) / batch)))
    xt = torch.tensor(Xtr[:, None]); yt = torch.tensor((Ytr - mu) / sd)
    xv = torch.tensor(Xva[:, None])
    curve = []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt))
        tl = 0.0
        for i in range(0, len(xt), batch):
            idx = perm[i:i + batch]
            loss = nn.functional.smooth_l1_loss(net(xt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tl += float(loss) * len(idx)
        net.eval()
        with torch.no_grad():
            pv = np.concatenate([net(xv[i:i + 512]).numpy() for i in range(0, len(xv), 512)]) * sd + mu
        rm = np.sqrt(((pv - Yva) ** 2).mean(0))
        curve.append(dict(epoch=ep + 1, train_loss=tl / len(xt), val_rmse_df=float(rm[0]), val_rmse_Ax=float(rm[1]), val_rmse_Ay=float(rm[2])))
        if log:
            print(curve[-1], flush=True)
    return net, (mu, sd), curve


def predict_cnn(net, norm, X):
    import torch
    net.eval()
    with torch.no_grad():
        p = np.concatenate([net(torch.tensor(X[i:i + 512, None])).numpy() for i in range(0, len(X), 512)])
    return p * norm[1] + norm[0]
