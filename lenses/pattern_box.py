r"""A periodic box of the web at one redshift, on which isolation_box.py and the catalogue of satellites
(satellite_catalogue.py) place their bodies.

The box has the side L (comoving Mpc/h) and N^3 cells, at one redshift of the table of halo_model.py, whose stage 1
of the run base gives the bodies' inventory: the mass function of Tinker et al. (2008), the bias of Tinker et al.
(2010), the stars of Moster et al. (2013) and the baryons of each halo mass (runs/base/halos/checkpoints/stage1.npz),
and the linear power of the Planck 2018 fit. Box holds the grid of wavenumbers, the transforms, and lognormal(),
which draws a Gaussian field G whose exponential has a given power, from white noise. The scripts that use it make
the fields of the box from that function:
    the dark sessile mass   a lognormal field whose power is the capped pattern's, (A T_cap(k, z))^2 P_lin(k, z), at
                            the mean density (1 - f_b) of the matter (transfer, law_common.pattern_transfer);
    the gas outside bodies  a lognormal field with the linear power, from the same white noise, so the two are coherent;
    the bodies              Poisson draws in each bin of halo mass whose rate in a cell follows the lognormal bias
                            exp(b G), with G the Gaussian field of the gas and b the halo's bias.
A body holds a standard halo above the mass threshold, 10^13 solar masses of halo mass (M_THRESHOLD), and the bodies
are counted from 10^10 solar masses (LOGM_MIN).
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
import numpy as np  # noqa: E402
import scipy.fft as sfft  # noqa: E402
import law_common as lc  # noqa: E402
import runs  # noqa: E402

STAGE1 = os.path.join(runs.checkpoints('halos', 'base'), 'stage1.npz')
M_THRESHOLD = 13.0                       # log10 of the halo mass above which a body holds a standard halo
LOGM_MIN = 10.0
W = max(1, min(8, (os.cpu_count() or 2) // 2))


def transfer(k, z):
    """The transfer of the dark sessile mass's pattern: the cap of Paper II Eq. (10)."""
    return lc.pattern_transfer(k, z)


class Box:
    def __init__(self, L, N, z, seed, say):
        self.L, self.N, self.z, self.say = L, N, z, say
        self.V = L ** 3
        self.cell = L / N
        self.rng = np.random.default_rng(seed)
        s1 = np.load(STAGE1)
        self.s1 = s1
        self.iz = int(np.argmin(np.abs(s1['ztab'] - z)))
        if abs(float(s1['ztab'][self.iz]) - z) > 1e-6:
            raise SystemExit(f'z = {z} is not in the table of redshifts {s1["ztab"]}')
        self.h = float(s1['h'])
        self.OM, self.FB = lc.OM, lc.FB
        self.FF = 1.0 - self.FB
        kf = 2.0 * math.pi / L
        self.k1 = (np.fft.fftfreq(N, d=1.0 / N) * kf).astype(np.float32)
        self.kz = (np.fft.rfftfreq(N, d=1.0 / N) * kf).astype(np.float32)
        k2 = (self.k1[:, None, None] ** 2 + self.k1[None, :, None] ** 2 + self.kz[None, None, :] ** 2).astype(np.float32)
        k2[0, 0, 0] = 1.0
        self.kmag = np.sqrt(k2)
        del k2
        self.kmag[0, 0, 0] = 0.0
        self.kf, self.knyq = kf, math.pi / self.cell
        self.Mcell = self.OM * lc.RHO_CRIT0_H2 * self.cell ** 3 / self.h          # mean mass of a cell, Msun

    def fft(self, a):
        return sfft.rfftn(a, workers=W)

    def ifft(self, a):
        return sfft.irfftn(a, s=(self.N,) * 3, workers=W).astype(np.float32, copy=False)

    def on_grid(self, ktab, tab):
        """A positive table of k interpolated in the logarithm onto the box's modes; zero at k = 0."""
        out = np.exp(np.interp(np.log(np.maximum(self.kmag, 1e-6)), np.log(ktab), np.log(np.maximum(tab, 1e-300)))).astype(np.float64)
        out[0, 0, 0] = 0.0
        return out

    def lognormal(self, Pk, wk):
        """The Gaussian field whose exponential has the power Pk, drawn from the white noise wk."""
        N3 = self.N ** 3
        xi = sfft.irfftn(Pk, s=(self.N,) * 3, workers=W) * (N3 / self.V)
        xiG = np.log1p(np.maximum(xi, -0.99))
        del xi
        PG = sfft.rfftn(xiG, workers=W).real * (self.V / N3)
        del xiG
        np.maximum(PG, 0.0, out=PG)
        G = self.ifft(wk * np.sqrt(PG * (N3 / self.V)).astype(np.float32))
        return G
