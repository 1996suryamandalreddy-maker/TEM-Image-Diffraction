"""Synthetic gold-on-carbon specimens (XYZ, Å) for independent validation fields.

Gold particles: fcc spheres (a = 4.078 Å) viewed along [110] with a random in-plane rotation (as TEM-view's own 'au'
specimen builds them), radius and count drawn per family; positions random in the field with a minimum gap.
TEM-view adds its amorphous carbon support when the structure is loaded (load_xyz).
"""
import numpy as np

A_AU = 4.078
FCC = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
# rows: lab x, y, z (beam) in crystal coordinates: x || [1,-1,0], y || [0,0,1], z || [110]
R110 = np.array([[1, -1, 0] / np.sqrt(2), [0, 0, 1], [1, 1, 0] / np.sqrt(2)])


def particle(r, rot, center):
    n = int(np.ceil(r / A_AU)) + 2
    g = np.arange(-n, n + 1)
    cells = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    pts = (cells[:, None, :] + FCC[None]).reshape(-1, 3) * A_AU
    pts = pts @ R110.T
    pts = pts[np.linalg.norm(pts, axis=1) < r]
    c, s = np.cos(rot), np.sin(rot)
    xy = pts[:, :2] @ np.array([[c, s], [-s, c]])
    return np.c_[xy + center, pts[:, 2]]


def specimen(rng, half=100.0, n=11, r_range=(7, 29), gap=7.0, anchor=True):
    parts = []
    tries = 0
    while len(parts) < n and tries < 5000:
        tries += 1
        p = (rng.uniform(-half, half), rng.uniform(-half, half), rng.uniform(*r_range))
        if all(np.hypot(p[0] - q[0], p[1] - q[1]) > p[2] + q[2] + gap for q in parts):
            parts.append(p)
    atoms = [particle(r, rng.uniform(0, np.pi), (x, y)) for x, y, r in parts]
    P = np.concatenate(atoms)
    sym = ["Au"] * len(P)
    if anchor:  # carbon atoms at the field corners keep the centroid (= field centre) at the origin
        corners = np.array([[-half, -half, 0], [half, -half, 0], [-half, half, 0], [half, half, 0]]) * 1.02
        k = max(1, len(P) // 4)
        P = np.concatenate([P - P.mean(0) * [1, 1, 0], np.repeat(corners, k, axis=0)])
        sym += ["C"] * (4 * k)
    return P, sym, parts


def write_xyz(path, P, sym, comment="gold on carbon"):
    with open(path, "w") as f:
        f.write(f"{len(P)}\n{comment}\n")
        for s, (x, y, z) in zip(sym, P):
            f.write(f"{s} {x:.3f} {y:.3f} {z:.3f}\n")


# ---------------------------------------------------------------- single-crystal slabs for diffraction validation
def _cells(basis_frac, a1, a2, a3, half_xy, thick):
    """Lattice points of a crystal with cell vectors a1,a2,a3 (Cartesian, Å) filling |x|,|y| < half_xy, 0 < z < thick."""
    M = np.array([a1, a2, a3]).T
    Minv = np.linalg.inv(M)
    corners = np.array([[sx * half_xy, sy * half_xy, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0, thick)])
    f = corners @ Minv.T
    lo, hi = np.floor(f.min(0)) - 1, np.ceil(f.max(0)) + 1
    g = [np.arange(lo[i], hi[i] + 1) for i in range(3)]
    cells = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    pts, syms = [], []
    for s, b in basis_frac:
        P = (cells + np.asarray(b)) @ M.T
        keep = (np.abs(P[:, 0]) < half_xy) & (np.abs(P[:, 1]) < half_xy) & (P[:, 2] >= 0) & (P[:, 2] < thick)
        pts.append(P[keep]); syms += [s] * int(keep.sum())
    return np.concatenate(pts), syms


def si_slab(a=5.431, half_xy=60.0, thick=100.0, rot_deg=0.0):
    """Diamond-cubic Si viewed along [110] (as TEM-view's si), in-plane rotation rot_deg."""
    fcc = [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]
    basis = [("Si", np.array(p)) for p in fcc] + [("Si", np.array(p) + 0.25) for p in fcc]
    R = R110 * a
    c, s = np.cos(np.radians(rot_deg)), np.sin(np.radians(rot_deg))
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    a1, a2, a3 = (Rz @ R[:, 0]), (Rz @ R[:, 1]), (Rz @ R[:, 2])
    return _cells(basis, a1, a2, a3, half_xy, thick)


def sto_slab(a=3.905, half_xy=60.0, thick=100.0, rot_deg=0.0):
    """Cubic perovskite SrTiO3 viewed along [001], in-plane rotation rot_deg."""
    basis = [("Sr", (0, 0, 0)), ("Ti", (0.5, 0.5, 0.5)), ("O", (0.5, 0.5, 0)), ("O", (0.5, 0, 0.5)), ("O", (0, 0.5, 0.5))]
    c, s = np.cos(np.radians(rot_deg)), np.sin(np.radians(rot_deg))
    a1, a2, a3 = np.array([c, s, 0]) * a, np.array([-s, c, 0]) * a, np.array([0, 0, a])
    return _cells([(k, np.array(v, float)) for k, v in basis], a1, a2, a3, half_xy, thick)


def au_poly(rng, a=4.078, half=60.0, n=10, r_range=(10, 25), gap=4.0):
    """Gold particles ([110], random in-plane rotation) with lattice parameter a, plus corner anchors."""
    global A_AU
    old, A_AU = A_AU, a
    try:
        P, sym, parts = specimen(rng, half=half, n=n, r_range=r_range, gap=gap)
    finally:
        A_AU = old
    return P, sym
