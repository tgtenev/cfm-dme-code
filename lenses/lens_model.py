r"""The model of an isolated lens that the scripts of lenses/ share.

A lens is a point mass M_gal of baryons at redshift 0.2 (galaxies.py). comps_of gives the masses round a lens of halo
mass M200c = Mh on the radii of galaxies.R_GRID, the three terms of law_common.standard_pattern_mass: the dark sessile
mass under its cap ('f1h', 'f2h', its one- and two-halo terms, the first zero since none is gathered round a body) and
the baryons outside the lens on the linear field ('b2h'), in the halo model of Paper II Appendix A.

The profiles in the ambient field of a drive on the whole field, 0.0100 a_MOND (law_common.E_WHOLE_FIELD, Paper II
§3.1), times a scale; a stack draws that scale from NSHARE = 41 equal shares of a Maxwell distribution whose median
is 1, as the magnitude of a Gaussian random field (Paper II §3.2):
    whole_field_profile     the lens's baryons boosted with the ambient field in the drive, a field that adds no flux
                            (galaxies.lens_mass_profiles, 'lens boosted'), and the masses round the lens added
                            unboosted; kept with its binding radius (binding.binding_radius at the lens's redshift),
                            whole_field_binding_radius;
    newton_profile          the Newtonian mass, the lens's baryons and the masses round it.
ended(M_eff, M_newt, r, r_e) ends a boosted profile M_eff at the radius r_e, beyond which the mass is the Newtonian
M_newt, with r_e spread log-normally by SPREAD = 0.12 in its logarithm over the lenses of a stack, for the spread of
their masses and redshifts: M(<r) = M_newt + S(r) [M_eff - M_newt], with S the share of the lenses whose r_e lies
beyond r.

read_binned and read_single read the radial-acceleration relations of the release of Brouwer et al. (2021), the excess
surface density in Msun/pc^2 with the release's multiplicative bias divided out, and its covariance:
    brouwer2021-rar/extracted/<stem>_Massbin-<k>.txt, <stem>_Massbins_covmatrix.txt   four bins of stellar mass
    brouwer2021-rar/extracted/<stem>_Nobins.txt, <stem>_covmatrix.txt                 one bin
under the data folder given as the first command-line argument (default data/ at the repository root).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
import law_common as lc  # noqa: E402
import galaxies as gal  # noqa: E402
import binding as bnd  # noqa: E402

R = gal.R_GRID
NSHARE = 41                                  # the shares of the Maxwell distribution of the ambient field in a stack
SPREAD = 0.12                                # the spread of an edge in its logarithm over the lenses of a stack
E_WHOLE = lc.E_WHOLE_FIELD                   # a_MOND, the ambient field of a drive on the whole field, 0.0100
FOLDER = os.path.join(gal.DATA, 'brouwer2021-rar', 'extracted')


def comps_of(Mh, lp):
    """The masses round a lens of halo mass Mh (M200c, Msun) on R: the dark sessile mass under its cap and the
    baryons outside the lens."""
    f1h, f2h, b2h = lc.standard_pattern_mass(R, Mh, gal.Z_LENS, lp, f2h=1.0)
    return dict(f1h=f1h, f2h=f2h, b2h=b2h)


_WHOLE = {}


def whole_field_profile(Mgal, c, scale=1.0):
    """The lens's baryons boosted in the ambient field E_WHOLE x scale of a drive on the whole field, the masses round
    it added unboosted. Kept with its binding radius, since every stack needs both."""
    key = (float(Mgal), float(c['f2h'][-1]), float(scale))
    if key not in _WHOLE:
        M = gal.lens_mass_profiles(Mgal, c, 'lens boosted', e_amb=E_WHOLE * scale)
        _WHOLE[key] = (M, bnd.binding_radius(R, M, 'H0', gal.Z_LENS))
    return _WHOLE[key][0]


def whole_field_binding_radius(Mgal, c, scale=1.0):
    """The binding radius (Mpc) of whole_field_profile."""
    whole_field_profile(Mgal, c, scale)
    return _WHOLE[(float(Mgal), float(c['f2h'][-1]), float(scale))][1]


def newton_profile(Mgal, c):
    """The Newtonian enclosed mass of the lens and the masses round it."""
    return Mgal + c['f1h'] + c['f2h'] + c['b2h']


def _spread(S, r, t):
    """The share S(r) averaged over edges spread log-normally by t, the share taken as a function of r over the edge."""
    lr = np.log(r)
    ts_ = np.linspace(-4.0 * t, 4.0 * t, 161)
    wt = np.exp(-0.5 * (ts_ / t) ** 2)
    wt /= wt.sum()
    return sum(wi * np.interp(lr - ti, lr, S) for wi, ti in zip(wt, ts_))


def ended(M_eff, M_newt, r, r_e, spread=SPREAD):
    """The boosted profile M_eff ended at the radius r_e spread over a stack, the Newtonian M_newt beyond it."""
    if r_e <= 0:
        S = np.zeros_like(r)
    else:
        S = _spread((r <= r_e).astype(float), r, spread)
    return M_newt + S * (M_eff - M_newt)


def read_binned(stem, nbin=4, n=15):
    """The ESD (Msun/pc^2, bias divided out) in the four stellar-mass bins and its covariance, ordered by bin and
    radius; x is the radius or the baryons' acceleration, as the relation gives it."""
    bins = []
    for k in range(1, nbin + 1):
        a = np.loadtxt(os.path.join(FOLDER, f'{stem}_Massbin-{k}.txt'))
        bins.append(dict(x=a[:, 0], esd=a[:, 1] / a[:, 4]))
    c = np.loadtxt(os.path.join(FOLDER, f'{stem}_Massbins_covmatrix.txt'))
    mins = sorted(set(c[:, 0].tolist()))
    C = np.zeros((nbin * n, nbin * n))
    for row in c:
        m, mm = mins.index(row[0]), mins.index(row[1])
        i = int(np.argmin(np.abs(np.log(bins[m]['x'] / row[2]))))
        j = int(np.argmin(np.abs(np.log(bins[mm]['x'] / row[3]))))
        C[m * n + i, mm * n + j] = row[4] / row[6]
    return bins, C


def read_single(stem):
    """The ESD of a relation in one bin and its covariance."""
    a = np.loadtxt(os.path.join(FOLDER, stem + '_Nobins.txt'))
    c = np.loadtxt(os.path.join(FOLDER, stem + '_covmatrix.txt'))
    x, esd = a[:, 0], a[:, 1] / a[:, 4]
    C = np.zeros((x.size, x.size))
    for row in c:
        i = int(np.argmin(np.abs(np.log(x / row[2]))))
        j = int(np.argmin(np.abs(np.log(x / row[3]))))
        C[i, j] = row[4] / row[6]
    return [dict(x=x, esd=esd)], C


def maxwell_scales():
    """The NSHARE scales of the ambient field in a stack, Maxwell-distributed with median 1."""
    from scipy.stats import maxwell
    return maxwell.ppf((np.arange(NSHARE) + 0.5) / NSHARE) / maxwell.ppf(0.5)
