"""Power-spectrum estimation for CTF fitting.

welch_spectrum: average |FFT|^2 of overlapping, windowed tiles (variance reduction; resolution 1/(tile*pixel)).
Bragg spots of crystalline particles are masked by comparing every pixel with the robust statistics of its
k-shell (median + MAD), iterated; masked pixels are replaced by the shell background and flagged.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal.windows import tukey


def window2d(n, kind="hann", alpha=0.5):
    w = np.hanning(n) if kind == "hann" else tukey(n, alpha)
    return np.outer(w, w)


def welch_spectrum(img, tile=160, stride=16, window="hann", full=False):
    """Mean periodogram of tiles (fft layout, DC at [0,0]). img is normalised to mean 1 and centred per tile."""
    img = np.asarray(img, float)
    img = img / img.mean() - 1.0
    n0, n1 = img.shape
    w = window2d(tile, window)
    acc = np.zeros((tile, tile))
    m = 0
    starts0 = list(range(0, n0 - tile + 1, stride)) or [0]
    starts1 = list(range(0, n1 - tile + 1, stride)) or [0]
    for y in starts0:
        for x in starts1:
            t = img[y:y + tile, x:x + tile]
            t = (t - t.mean()) * w
            acc += np.abs(np.fft.fft2(t)) ** 2
            m += 1
    return acc / m, m


class SpectrumGrid:
    """Half-plane annulus kmin <= k <= kmax of a tile x tile spectrum (centro-symmetric: one half suffices)."""

    def __init__(self, tile, pixel_A, kmin, kmax):
        f = np.fft.fftfreq(tile, pixel_A)
        kx, ky = np.meshgrid(f, f)
        k = np.hypot(kx, ky)
        half = (ky > 0) | ((ky == 0) & (kx > 0))
        self.sel = half & (k >= kmin) & (k <= kmax)
        self.k = k[self.sel]
        self.k2 = self.k**2
        self.phi = np.arctan2(ky, kx)[self.sel]
        self.kmin, self.kmax, self.tile = kmin, kmax, tile

    def shells(self, width=0.004):
        edges = np.arange(self.kmin, self.kmax + width, width)
        idx = np.clip(np.digitize(self.k, edges) - 1, 0, len(edges) - 2)
        return idx, 0.5 * (edges[1:] + edges[:-1])

    def radial_background(self, P, sigma_k=0.03, width=0.004):
        """Smooth radial background: azimuthal median per thin shell, Gaussian-smoothed in log along k."""
        idx, centers = self.shells(width)
        med = np.full(len(centers), np.nan)
        for i in range(len(centers)):
            v = P[idx == i]
            if v.size:
                med[i] = np.median(v)
        good = np.isfinite(med) & (med > 0)
        med = np.interp(centers, centers[good], med[good])
        lm = gaussian_filter1d(np.log(med), sigma_k / width, mode="nearest")
        return np.exp(np.interp(self.k, centers, lm))

    def mask_spots(self, P, thresh=6.0, mode="ratio", iterations=2, width=0.004):
        """Replace Bragg-spot pixels by the background. mode 'ratio': P > thresh * b (V1); 'robust': P exceeds the
        shell median by thresh robust standard deviations (MAD), iterated."""
        P = P.copy()
        bad_all = np.zeros(P.shape, bool)
        for _ in range(iterations):
            b = self.radial_background(P, width=width)
            if mode == "ratio":
                bad = P > thresh * b
            else:
                idx, _ = self.shells(width)
                q = P / b
                mad = np.zeros_like(q)
                for i in np.unique(idx):
                    s = idx == i
                    mad[s] = 1.4826 * np.median(np.abs(q[s] - np.median(q[s])))
                bad = (q - 1) > thresh * np.maximum(mad, 0.05)
            P[bad] = b[bad]
            bad_all |= bad
            if not bad.any():
                break
        return P, bad_all
