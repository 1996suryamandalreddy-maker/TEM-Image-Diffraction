"""Experimental-data input: images / diffraction patterns and their calibration metadata.

Supported: .npz (challenge format: 'image' or 'pattern'), .npy, .tif/.tiff (tifffile), .mrc/.mrcs (mrcfile),
.h5/.hdf5 (h5py: first 2-D dataset or the given key), .dm3/.dm4/.emd/.emi/.ser and other formats readable by
RosettaSciIO (rsciio). Optional libraries are imported only when needed; a clear error says which one is missing.

Metadata keys returned (None when the file does not record them; pass them manually then):
    pixel_A (real-space pixel, Å), k_per_px_invA (diffraction calibration, 1/Å per pixel), kV, Cs_mm,
    camera_length_mm, dose_e_per_px (if recorded), source (where each value came from).
Experimental-mode caution: the blind CTF bias calibration was derived from SIMULATED gold-on-carbon images; on real
data use calibration='none' or a calibration measured on your own microscope (README, 'Experimental validation').
"""
from pathlib import Path

import numpy as np


def _first_2d(arr):
    arr = np.asarray(arr)
    while arr.ndim > 2:
        arr = arr[0]
    return arr


def load(path, key=None):
    """Returns (data2d float64, metadata dict)."""
    p = Path(path)
    ext = p.suffix.lower()
    meta = dict(pixel_A=None, k_per_px_invA=None, kV=None, Cs_mm=None, camera_length_mm=None, dose_e_per_px=None,
                source={}, file=str(p))
    if ext == ".npz":
        z = np.load(p, allow_pickle=False)
        k = key or next((c for c in ("image", "pattern", "data") if c in z.files), z.files[0])
        data = z[k]
        for mk in ("pixel_A", "k_per_px_invA", "kV", "Cs_mm", "camera_length_mm"):
            if mk in z.files:
                meta[mk] = float(z[mk]); meta["source"][mk] = "npz"
    elif ext == ".npy":
        data = np.load(p, allow_pickle=False)
    elif ext in (".tif", ".tiff"):
        import tifffile
        with tifffile.TiffFile(p) as t:
            data = t.asarray()
            try:
                tags = t.pages[0].tags
                if "XResolution" in tags and "ResolutionUnit" in tags:
                    num, den = tags["XResolution"].value
                    unit = tags["ResolutionUnit"].value
                    if num and int(unit) == 3:      # pixels per cm
                        meta["pixel_A"] = 1e8 * den / num; meta["source"]["pixel_A"] = "TIFF XResolution (cm)"
            except Exception:
                pass
    elif ext in (".mrc", ".mrcs", ".map"):
        import mrcfile
        with mrcfile.open(p, permissive=True) as m:
            data = np.array(m.data)
            vs = float(m.voxel_size.x)
            if vs > 0:
                meta["pixel_A"] = vs; meta["source"]["pixel_A"] = "MRC voxel_size"
    elif ext in (".h5", ".hdf5", ".hspy") and ext != ".hspy":
        import h5py
        with h5py.File(p, "r") as f:
            if key:
                data = f[key][()]
            else:
                found = []
                f.visititems(lambda n, o: found.append(n) if isinstance(o, h5py.Dataset) and o.ndim >= 2 else None)
                if not found:
                    raise ValueError("no 2-D dataset in " + str(p))
                data = f[found[0]][()]
    else:
        try:
            from rsciio import IO_PLUGINS  # noqa: F401
            import rsciio
        except ImportError as e:
            raise ImportError(f"reading {ext} needs RosettaSciIO: pip install rosettasciio") from e
        reader = _rsciio_reader(ext)
        objs = reader(str(p))
        o = objs[0]
        data = o["data"]
        ax = o.get("axes", [])
        if ax:
            a0 = ax[-1]
            units = str(a0.get("units", "")).lower()
            scale = float(a0.get("scale", 0) or 0)
            if scale > 0:
                if units in ("nm",):
                    meta["pixel_A"] = scale * 10
                elif units in ("å", "a", "angstrom"):
                    meta["pixel_A"] = scale
                elif units in ("1/nm", "nm^-1"):
                    meta["k_per_px_invA"] = scale / 10
                elif units in ("1/å", "1/a"):
                    meta["k_per_px_invA"] = scale
                meta["source"]["axes"] = f"{units} scale {scale}"
        md = o.get("original_metadata", {})
        meta["kV"] = _find(md, ("Voltage", "AccelerationVoltage", "HighTension")) or None
        if meta["kV"] and meta["kV"] > 1000:
            meta["kV"] = meta["kV"] / 1000.0
        meta["Cs_mm"] = _find(md, ("Cs", "SphericalAberration")) or None
        meta["camera_length_mm"] = _find(md, ("CameraLength", "Camera length")) or None
    data = _first_2d(data).astype(np.float64)
    return data, meta


def _rsciio_reader(ext):
    import importlib
    table = {".dm3": "rsciio.digitalmicrograph", ".dm4": "rsciio.digitalmicrograph", ".emd": "rsciio.emd",
             ".ser": "rsciio.tia", ".emi": "rsciio.tia", ".hspy": "rsciio.hspy", ".mib": "rsciio.quantumdetector",
             ".blo": "rsciio.blockfile"}
    mod = importlib.import_module(table.get(ext, "rsciio.image"))
    return mod.file_reader


def _find(d, names):
    """Depth-first search of a nested metadata dict for the first numeric value under any of `names`."""
    if isinstance(d, dict):
        for k, v in d.items():
            if any(n.lower() == str(k).lower() for n in names):
                try:
                    return float(v)
                except (TypeError, ValueError):
                    pass
            r = _find(v, names)
            if r is not None:
                return r
    return None


def counts_like(data):
    """True when the data look like integer electron counts (Poisson model applicable)."""
    d = np.asarray(data)
    return bool(np.all(d >= 0) and np.allclose(d, np.round(d)))
