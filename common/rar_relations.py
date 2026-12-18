r"""The radial-acceleration relations of the isolated lenses of Brouwer et al. (2021).

RAR reads the two relations of the release's Figure 4, the GAMA lenses (spectroscopic isolation) and the KiDS lenses
(photometric isolation), each as g_obs = 4 G Delta Sigma against the baryonic acceleration g_bar, and places each point
at the radius R = sqrt(G M_REF / g_bar) of a lens of 10^10.6 solar masses at redshift 0.2 (Paper II Appendix B).
components() gives the masses round that lens (law_common.standard_pattern_mass): the dark sessile mass under its cap
and the baryons outside the lens ('f1h', 'f2h', 'b2h') and the standard halo ('cdm1h', 'cdm2h').

Inputs, under the data folder given as the first command-line argument (default data/ at the repository root):
    brouwer2021-rar/extracted/Fig-4-C1_RAR-GAMA-isolated_Nobins.txt and Fig-4-5-C1_RAR-KiDS-isolated_Nobins.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import law_common as lc  # noqa: E402
import galaxies as gal  # noqa: E402

DATA = gal.DATA
GSI = lc.G * lc.MSUN / lc.MPC ** 2                   # m/s^2 per (Msun / Mpc^2)
M_REF = 10 ** 10.6                                   # Msun, the lens of the radial-acceleration comparison
BANDS = ((-15.0, -13.0), (-13.0, -12.0), (-12.0, -11.0))   # bands of log g_bar (m/s^2)
RAR_FILES = {'GAMA': 'Fig-4-C1_RAR-GAMA-isolated_Nobins.txt', 'KiDS': 'Fig-4-5-C1_RAR-KiDS-isolated_Nobins.txt'}


class RAR:
    """The GAMA and KiDS relations of the isolated lenses, at the radii of a lens of M_REF."""

    def __init__(self, lp):
        folder = os.path.join(DATA, 'brouwer2021-rar', 'extracted')
        conv = 4.0 * lc.G * lc.MSUN / lc.PC ** 2
        self.data = {}
        for lab, name in RAR_FILES.items():
            rows = []
            with open(os.path.join(folder, name), encoding='utf-8', errors='replace') as f:
                for line in f:
                    if line.startswith('#') or not line.strip():
                        continue
                    try:
                        rows.append([float(x) for x in line.split()])
                    except ValueError:
                        pass
            a = np.array(rows)
            gbar, gobs, err = a[:, 0], a[:, 1] * conv, a[:, 3] * conv
            R = np.sqrt(lc.G * M_REF * lc.MSUN / gbar) / lc.MPC
            self.data[lab] = dict(gbar=gbar, gobs=gobs, err=err, R=R)
        ms = gal.mstar_from_mgal(M_REF)
        self.Mh = lc.moster_halo(ms, gal.Z_LENS)
        self.lp = lp
        self._comps = None

    def components(self):
        """The masses round the lens of M_REF on galaxies.R_GRID, as galaxies.lens_mass_profiles takes them."""
        if self._comps is None:
            f1h, f2h, b2h = lc.standard_pattern_mass(gal.R_GRID, self.Mh, gal.Z_LENS, self.lp, f2h=1.0)
            c1h, c2h, _ = lc.standard_pattern_mass(gal.R_GRID, self.Mh, gal.Z_LENS, self.lp, standard=True, A=1.0, f2h=1.0)
            self._comps = dict(f1h=f1h, f2h=f2h, b2h=b2h, cdm1h=c1h, cdm2h=c2h)
        return self._comps
