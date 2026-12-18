"""NumPy re-implementation of TEM-view's TEM image formation (js/sim.js lensWave + crop) for the default au field.
Given the exit wave dumped by dump_exit.mjs, image(df_nm, A1_nm, A1_deg) reproduces the simulator's image."""
import json
from pathlib import Path
import numpy as np

class TwinTEM:
    def __init__(self, path=Path(__file__).resolve().parents[1] / "runs/exit_au.json", n=None):
        d = json.load(open(path))
        self.n, self.c, self.dx, self.lam, self.Cs, self.D, self.conv = d["n"], d["c"], d["dx"], d["lam"], d["Cs"], d["D"], d["conv"]
        ex = (np.array(d["re"]) + 1j * np.array(d["im"])).reshape(self.n, self.n)
        self.EX = np.fft.fft2(ex)
        f = np.fft.fftfreq(self.n, self.dx)
        self.kx, self.ky = np.meshgrid(f, f)  # x = column, y = row
        self.k2 = self.kx**2 + self.ky**2
        self.k = np.sqrt(self.k2)
        self.ph = np.arctan2(self.ky, self.kx)
        self.Et = np.exp(-0.5 * np.pi**2 * self.lam**2 * self.D**2 * self.k2**2)
        self.o = (self.n - self.c) // 2

    def transfer(self, df_nm, A1_nm, A1_deg):
        lam, df, A1 = self.lam, df_nm * 10, A1_nm * 10
        g = df * lam * self.k + self.Cs * lam**3 * self.k * self.k2
        Es = np.exp(-((np.pi * self.conv / lam) ** 2) * g * g)
        t2 = lam**2 * self.k2
        chi = (2 * np.pi / lam) * (0.5 * t2 * (df + A1 * np.cos(2 * (self.ph - np.deg2rad(A1_deg)))) + 0.25 * t2 * t2 * self.Cs)
        return self.Et * Es * np.exp(-1j * chi)

    def image(self, df_nm, A1_nm, A1_deg):
        w = np.fft.ifft2(self.EX * self.transfer(df_nm, A1_nm, A1_deg))
        I = (w.real**2 + w.imag**2)
        o, c = self.o, self.c
        return I[o:o + c, o:o + c]
