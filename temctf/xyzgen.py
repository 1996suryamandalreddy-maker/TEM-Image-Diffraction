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


# ---------------------------------------------------------------- V3: general zone axes, random grain orientations
def zone_rotation(zone, rot_deg=0.0):
    """Rows: lab x, y, z expressed in crystal coordinates, with the crystal direction `zone` along the beam (lab z)
    and an in-plane rotation rot_deg. Cartesian crystal coords map to lab coords as P_lab = P_cryst @ R.T."""
    z = np.asarray(zone, float); z = z / np.linalg.norm(z)
    trial = np.array([0, 0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0, 0])
    x = np.cross(trial, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = np.cos(np.radians(rot_deg)), np.sin(np.radians(rot_deg))
    xr, yr = c * x + s * y, -s * x + c * y
    return np.array([xr, yr, z])


def random_rotation(rng):
    """Uniformly random 3D rotation (rows = lab axes in crystal coordinates)."""
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


BASIS = {
    "au": [("Au", p) for p in [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]],
    "si": [("Si", p) for p in [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]]
          + [("Si", tuple(np.add(p, 0.25))) for p in [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]],
    "sto": [("Sr", (0, 0, 0)), ("Ti", (0.5, 0.5, 0.5)), ("O", (0.5, 0.5, 0)), ("O", (0.5, 0, 0.5)), ("O", (0, 0.5, 0.5))],
}


def crystal_slab(spec, a, R, half_xy=60.0, thick=100.0):
    """Cubic crystal (spec in au/si/sto, lattice a) with orientation R (zone_rotation / random_rotation), filling
    |x|,|y| < half_xy, 0 <= z < thick (Å)."""
    M = R * a     # columns: crystal axes in lab coordinates (a1 = M[:, 0] ...)
    return _cells([(s, np.array(b, float)) for s, b in BASIS[spec]], M[:, 0], M[:, 1], M[:, 2], half_xy, thick)


def grains(rng, spec, a, n, r_range, half=60.0, gap=4.0, orient="random", zone=(1, 1, 0)):
    """n spherical grains of `spec` (radius r_range Å) at random positions, each with its own orientation
    ('random' 3D, or `zone` along the beam with a random in-plane rotation); corner carbon anchors keep the centroid
    at the origin. Returns (P, sym, grain list)."""
    parts, tries = [], 0
    while len(parts) < n and tries < 5000:
        tries += 1
        p = (rng.uniform(-half, half), rng.uniform(-half, half), rng.uniform(*r_range))
        if all(np.hypot(p[0] - q[0], p[1] - q[1]) > p[2] + q[2] + gap for q in parts):
            parts.append(p)
    P_all, sym = [], []
    info = []
    for x, y, r in parts:
        R = random_rotation(rng) if orient == "random" else zone_rotation(zone, rng.uniform(0, 360))
        m = int(np.ceil(r / a)) + 2
        g = np.arange(-m, m + 1)
        cells = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        for s, b in BASIS[spec]:
            pts = (cells + np.asarray(b, float)) * a
            pts = pts[np.linalg.norm(pts - a / 2, axis=1) < r] @ R.T
            P_all.append(pts + [x, y, 0]); sym += [s] * len(pts)
        info.append(dict(x=round(x, 2), y=round(y, 2), r=round(r, 2)))
    P = np.concatenate(P_all) if P_all else np.zeros((0, 3))
    corners = np.array([[-half, -half, 0], [half, -half, 0], [-half, half, 0], [half, half, 0]]) * 1.02
    k = max(1, len(P) // 4)
    P = np.concatenate([P - (P.mean(0) if len(P) else 0) * np.array([1, 1, 0]), np.repeat(corners, k, axis=0)])
    sym += ["C"] * (4 * k)
    return P, sym, info


def nn_lattice_estimate(P, sym, spec):
    """Lattice parameter recovered from the written atoms (structure check, ~1e-3 Å precision): the median nearest-
    neighbour distance of the specimen's heavy atoms, converted with the structure's NN ratio."""
    from scipy.spatial import cKDTree
    el = {"au": "Au", "si": "Si", "sto": "Sr"}[spec]
    X = np.asarray(P)[np.array(sym) == el]
    if len(X) < 10:
        return np.nan
    d, _ = cKDTree(X).query(X[:: max(1, len(X) // 5000)], k=2)   # all atoms in the tree; a subset of query points
    nn = float(np.median(d[:, 1]))
    return nn * {"au": np.sqrt(2), "si": 4 / np.sqrt(3), "sto": 1.0}[spec]


def read_xyz(path):
    lines = open(path).read().splitlines()
    n = int(lines[0])
    sym, P = [], np.zeros((n, 3))
    for i, ln in enumerate(lines[2:2 + n]):
        f = ln.split()
        sym.append(f[0]); P[i] = [float(v) for v in f[1:4]]
    return P, sym, lines[1]
