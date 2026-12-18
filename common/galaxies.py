r"""The isolated lenses of the KiDS-1000 release of Brouwer et al. (2021) and the law's lensing mass of a lens.

The release gives the excess surface density (ESD) of isolated lenses in four bins of stellar mass at 15 radii from
0.03 to 3 Mpc, with the full covariance (their Figure 3), which Paper II §3.2 and Appendix B compare with the model.
read_brouwer_fig3 reads it, with the release's multiplicative bias divided out.

A lens is a point mass M_gal of baryons (stars plus cold gas, Brouwer et al. Sect. 3.3) at redshift 0.2, the
masses round it are the three terms of law_common.standard_pattern_mass, and the lensing mass is the flux of the
law's field through a sphere, M(<r) = g r^2 / G, which law_common.esd_from_mass projects as the data are projected.
lens_mass_profiles gives that mass for four models of a lens:
    'no ambient field'   the law on the lens's baryons alone, with no ambient field;
    'as written'         the law as written: the law on the lens's baryons and the baryons round it, with the baryons'
                         field of structure boosted as an external field, by default 0.040 a_MOND (E_AS_WRITTEN),
                         the value of MOND's simple function, where the law gives 0.038 (Paper II §3.1);
    'lens boosted'       the lens's baryons boosted in an ambient field that sets part of the drive and adds no flux
                         (law_common.internal_boost_unboosted_external), 0.0100 a_MOND unless another is given, with
                         the dark sessile mass under its cap and the baryons outside the lens added unboosted; the
                         boost has no edge;
    'standard'           the standard model: the baryons, the standard halo and its two-halo term, Newtonian.

Inputs, under the data folder given as the first command-line argument (default data/ at the repository root):
    brouwer2021-rar/extracted/Fig-3_Lensing-rotation-curves_Massbin-<i>.txt and ..._Massbins_covmatrix.txt
from the KiDS release brouwer2021_rar.tar.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import law_common as lc  # noqa: E402
import runs  # noqa: E402

DATA = runs.data_folder(sys.argv)
BROUWER = os.path.join(DATA, 'brouwer2021-rar', 'extracted')

Z_LENS = 0.2
LOGMGAL = [10.14, 10.57, 10.78, 10.96]         # Brouwer et al., mean M_gal per stellar-mass bin
G_PC = 4.52e-30                                 # pc^3 / (Msun s^2), Brouwer's README
R_GRID = np.geomspace(1e-4, 200.0, 1400)        # Mpc, physical
MODELS = ('no ambient field', 'as written', 'lens boosted', 'standard')


def mstar_from_mgal(mgal):
    """Invert M_gal = M*(1 + f_cold), log f_cold = -0.69 log M* + 6.63 (Brouwer et al. Eq. 23)."""
    lo, hi = 7.0, 12.5
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f = 10 ** (-0.69 * mid + 6.63)
        if 10 ** mid * (1 + f) > mgal:
            hi = mid
        else:
            lo = mid
    return 10 ** (0.5 * (lo + hi))


def lens_mass_profiles(Mgal, comps, model, e_amb=None):
    """The lensing mass M(<r) on R_GRID (Msun) of a lens of baryonic mass Mgal under one of MODELS. comps holds the
    terms of law_common.standard_pattern_mass on R_GRID: 'f1h', 'f2h' and 'b2h' (the dark sessile mass's one- and
    two-halo terms and the baryons outside the lens) and, for 'standard', 'cdm1h' and 'cdm2h' (the standard halo's).
    e_amb is the ambient field of 'as written' or 'lens boosted' in a_MOND, by default E_AS_WRITTEN or E_WHOLE_FIELD."""
    r_m = R_GRID * lc.MPC
    z0 = np.zeros_like(R_GRID)
    f1h, f2h, b2h = comps['f1h'], comps['f2h'], comps['b2h']
    if model == 'no ambient field':
        boost, unb, e, mode = Mgal + z0, z0, 0.0, 'q'
    elif model == 'as written':
        e_amb = lc.E_AS_WRITTEN if e_amb is None else e_amb
        boost, unb, e, mode = Mgal + b2h, z0, e_amb * lc.A_MOND, 'q'
    elif model == 'lens boosted':
        e_amb = lc.E_WHOLE_FIELD if e_amb is None else e_amb
        boost, unb, e, mode = Mgal + z0, f1h + f2h + b2h, e_amb * lc.A_MOND, 'u'
    elif model == 'standard':
        cdm = comps['cdm1h'] + comps['cdm2h']
        return Mgal + cdm + b2h
    else:
        raise ValueError(model)
    gN = lc.G * np.maximum(boost, 0.0) * lc.MSUN / r_m ** 2
    if mode == 'q':
        eN = float(lc.newtonian_of_total(np.array([e]))[0]) if e > 0 else 0.0
        g = lc.qumond_monopole(gN, eN)
    else:
        g = lc.internal_boost_unboosted_external(gN, e)
    Mdyn = g * r_m ** 2 / lc.G / lc.MSUN
    return Mdyn + unb


def read_brouwer_fig3():
    """The four bins of Figure 3 (R in Mpc, ESD and error in Msun/pc^2, the bias divided out), the covariance of all
    60 points and the bins' masses as the covariance file labels them."""
    bins = []
    for i in range(1, 5):
        d = np.loadtxt(os.path.join(BROUWER, f'Fig-3_Lensing-rotation-curves_Massbin-{i}.txt'))
        bins.append(dict(R=d[:, 0], esd=d[:, 1] / d[:, 4], err=d[:, 3] / d[:, 4]))
    cv = np.loadtxt(os.path.join(BROUWER, 'Fig-3_Lensing-rotation-curves_Massbins_covmatrix.txt'))
    mvals = np.unique(cv[:, 0])
    rvals = [b['R'] for b in bins]
    n = sum(len(r) for r in rvals)
    C = np.zeros((n, n))
    off = np.cumsum([0] + [len(r) for r in rvals])
    for row in cv:
        m, nn, ri, rj, cov, corr, bias = row
        bm, bn = int(np.searchsorted(mvals, m)), int(np.searchsorted(mvals, nn))
        i = off[bm] + int(np.argmin(abs(rvals[bm] - ri)))
        j = off[bn] + int(np.argmin(abs(rvals[bn] - rj)))
        C[i, j] = cov / bias
    return bins, C, mvals


def vcirc(esd, R_mpc):
    """Brouwer et al. Eq. 23: v = sqrt(4 G Delta Sigma R) in km/s, ESD in Msun/pc^2, R in Mpc."""
    return np.sqrt(4.0 * G_PC * np.maximum(esd, 0.0) * R_mpc * 1e6) * 3.086e13
