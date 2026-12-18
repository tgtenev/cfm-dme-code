r"""The baryons of a galaxy group and the law's field of them, and the halo masses of the GAMA groups of Viola et al.

The baryons of a group (baryons) are a central galaxy, the satellites and the hot gas, given the group's M500c, r500c
and r200c and the scale radius of its halo:
  - the central galaxy, a Hernquist sphere of scale a = 20 kpc (M_c/1e12)^0.5;
  - the satellites, in an NFW profile of the group's concentration c500 = r500c/r_s, so that the central and the
    satellites hold the total stellar mass within r500c, which is the bin's measured total or else the fraction
    f_star = 0.05 (M500/5e13)^-0.37 of Giodini et al. (2009);
  - the hot gas in a beta model (core radius 0.1 r500c, beta = 0.6) normalized to f_gas M500c within r500c, with f_gas
    from the relation of Lovisari et al. (2015, A&A 573, A118, Table 4, groups and all HIFLUGCS clusters),
    log(f_gas/0.1) = 0.16 log(M500/5e13) - 0.122, capped at the cosmic baryon fraction less the stars within r500c.
The gas and the satellites end at r500c, r200c (the default) or 3 r500c, and the gas fraction and the stars can be
scaled. groups-clusters/group_stack.py, groups-clusters/dark_mass_proportion.py and the scripts after it, and
accounts/mond_lenses_groups_clusters.py take the groups' baryons from here (Paper II §5.1).

law_field boosts a Newtonian field by the law with the ambient field of a drive on the whole field,
law_common.E_WHOLE_FIELD = 0.0100 a_MOND, in the drive (law_common.internal_boost_unboosted_external).

parse_viola reads the six luminosity bins of the GAMA groups of Viola et al. (2015, their Tables 1, 3 and 4): the
edges in group luminosity, the numbers of groups, the mean redshifts and BCG stellar masses, and the halo masses
M200m with their errors and the concentration factor f_c of their fit, all in their cosmology (h = 0.673,
Omega_m = 0.315). NFW and duffy_mean give the NFW halo in the papers' definitions and the concentration relation
c200m of Duffy et al. (2008) that Viola et al. take.

Inputs, under the data folder given as the first command-line argument (default data/ at the repository root):
    viola2015/x/M3K_paperFinal_v2.1_accepted.tex   the TeX source of Viola et al. (2015), arXiv:1507.00735v2
"""
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import law_common as lc  # noqa: E402
import galaxies as gal  # noqa: E402

DATA = gal.DATA
E_WHOLE = lc.E_WHOLE_FIELD * lc.A_MOND           # m/s^2, the ambient field of a drive on the whole field
R = gal.R_GRID                                   # Mpc, physical, 1e-4 to 200
RM = R * lc.MPC
GSI = lc.G * lc.MSUN / lc.MPC ** 2
FB = lc.OB / lc.OM

# the cosmology of Viola et al. (2015), used to convert h units and to set the overdensity radii
COSMO = {'viola2015': dict(h=0.673, om=0.315)}


# ----------------------------------------------------------------------------------------------
# NFW haloes in the papers' definitions
# ----------------------------------------------------------------------------------------------
def rho_ref(z, kind, h, om):
    """Critical ('c') or mean ('m') density at z, Msun/Mpc^3 physical."""
    if kind == 'c':
        return lc.rho_crit_phys(z, h, om)
    return lc.RHO_CRIT0_H2 * h * h * om * (1.0 + z) ** 3


def m_nfw(x):
    x = np.asarray(x, float)
    return np.log1p(x) - x / (1.0 + x)


class NFW:
    """An NFW halo of mass M within the radius of mean density Delta times the reference density."""

    def __init__(self, M, delta, kind, c, z, h, om):
        self.z, self.h, self.om = z, h, om
        self.rD = (3.0 * M / (4.0 * math.pi * delta * rho_ref(z, kind, h, om))) ** (1.0 / 3.0)
        self.c = c
        self.rs = self.rD / c
        self.norm = M / float(m_nfw(c))

    def mass(self, r, rt=None):
        r = np.asarray(r, float)
        if rt is not None:
            r = np.minimum(r, rt)
        return self.norm * m_nfw(r / self.rs)

    def radius(self, delta, kind):
        from scipy.optimize import brentq
        rho = delta * rho_ref(self.z, kind, self.h, self.om)
        f = lambda r: float(self.mass(r)) - rho * 4.0 / 3.0 * math.pi * r ** 3
        r = brentq(f, 1e-3 * self.rD, 20.0 * self.rD)
        return r, float(self.mass(r))


def duffy_mean(M200m_h, z):
    """Duffy et al. (2008) c200m, full sample, M in h^-1 Msun (Viola et al. 2015, the c_m^eff relation)."""
    return 10.14 * (M200m_h / 2e12) ** (-0.081) * (1.0 + z) ** (-1.01)


# ----------------------------------------------------------------------------------------------
# the halo masses of Viola et al. (2015)
# ----------------------------------------------------------------------------------------------
def read_text(*parts):
    with open(os.path.join(DATA, *parts), encoding='latin-1') as f:
        return f.read()


TRIPLE_SUP_SUB = re.compile(r'(\d+\.\d+)\s*\^\{\+(\d+\.\d+)\}\s*_\{-(\d+\.\d+)\}')


def sup_sub(s):
    """Values written x^{+hi}_{-lo}, returned as (x, hi, lo)."""
    return [(float(a), float(b), float(c)) for a, b, c in TRIPLE_SUP_SUB.findall(s)]


def parse_viola():
    t = read_text('viola2015', 'x', 'M3K_paperFinal_v2.1_accepted.tex')
    i = t.index('\\label{tab:binSummary}')
    block = t[i:t.index('\\end{tabular}', i)]
    line = [ln for ln in block.split('\n') if 'L_{grp}' in ln and '&' in ln][0]
    tup = [[float(x) for x in g.split(',')] for g in re.findall(r'\(([\d.,\s]+)\)', line)]
    edges, N, zz, mbcg = tup
    i = t.index('\\label{tab:summaryParam}')
    block = t[i:t.index('\\end{tabular}', i)]
    row = [ln for ln in block.split('\n') if ln.strip().startswith('\\texttt{BCG}')][0]
    masses = sup_sub(row)
    i = t.index('\\label{tab:summaryParamExtra}')
    block = t[i:t.index('\\end{tabular}', i)]
    row = [ln for ln in block.split('\n') if ln.strip().startswith('\\texttt{BCG}')][0]
    f_c = sup_sub(row)[1][0]
    assert len(masses) == 6 and len(N) == 6 and len(edges) == 7
    cos = COSMO['viola2015']
    bins = []
    for k in range(6):
        lm, up, lo = masses[k]
        bins.append(dict(source='viola2015', label=f'V15 L{k + 1}', N=int(N[k]), z=zz[k],
                         proxy=f'log L_grp/(h^-2 Lsun) {edges[k]:.1f} to {edges[k + 1]:.1f}',
                         selection='GAMA G3C friends-of-friends groups, at least 5 members; KiDS-DR1/2 lensing; BCG centre',
                         massdef='M200m (200 times the mean density)', delta=200.0, kind='m',
                         logM_h=lm, up=up, lo=lo, M=10 ** lm / cos['h'], Mlo=10 ** (lm - lo) / cos['h'],
                         Mhi=10 ** (lm + up) / cos['h'], conc='duffy_mean', f_c=f_c,
                         Mc=10 ** mbcg[k] / cos['h'] ** 2, Mc_src='paper (mean BCG stellar mass)',
                         Mstar_tot=None, Lx=None))
    return bins


# ----------------------------------------------------------------------------------------------
# the law, and the groups' baryons
# ----------------------------------------------------------------------------------------------
def law_field(gN):
    """The Newtonian field boosted by the law with the ambient field of a drive on the whole field in the drive."""
    return lc.internal_boost_unboosted_external(np.asarray(gN, float), E_WHOLE)


def stars_simple(r, M500, r500, c500, Mc, Mtot, rt=None):
    """Central Hernquist (a = 20 kpc (Mc/1e12)^0.5) plus satellites in an NFW of c500 that bring the total
    within r500 to Mtot."""
    r = np.asarray(r, float)
    a = 0.02 * math.sqrt(Mc / 1e12)
    rr = r if rt is None else np.minimum(r, rt)
    cen = Mc * r ** 2 / (r + a) ** 2
    rs = r500 / c500
    Msat = max(Mtot - Mc * r500 ** 2 / (r500 + a) ** 2, 0.0)
    sat = Msat * m_nfw(rr / rs) / float(m_nfw(c500))
    return cen + sat


def giodini_fstar(M500):
    return 0.05 * (M500 / 5e13) ** (-0.37)


def lovisari_fgas(M500):
    """Lovisari et al. 2015, A&A 573, A118, Table 4, groups and all HIFLUGCS clusters:
    log(f_gas/0.1) = 0.16 log(M500/5e13) - 0.122 (h70 = 1)."""
    return 0.1 * 10 ** (0.16 * math.log10(M500 / 5e13) - 0.122)


def beta_mass_shape(r500):
    """Enclosed mass of the beta model rho ~ (1 + (r/rc)^2)^(-3 beta/2), rc = 0.1 r500, beta = 0.6, on R,
    normalised to 1 at r500 (untruncated)."""
    rc = 0.1 * r500
    rho = (1.0 + (R / rc) ** 2) ** (-0.9)
    lr = np.log(R)
    integrand = rho * 4.0 * math.pi * R ** 3
    M = np.concatenate([[integrand[0] / 3.0], integrand[0] / 3.0 + np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(lr))])
    return M / np.interp(math.log(r500), lr, M)


def baryons(b, fgas=1.0, fstar=1.0, trunc='r200c'):
    """M_b(<r) on R for a group b (a dict with r500c, M500c, r200c, rs, Mc and Mstar_tot, None where not measured),
    and its components."""
    r500, M500 = b['r500c'], b['M500c']
    rt = {'r500': r500, 'r200c': b['r200c'], '3r500': 3.0 * r500}[trunc]
    c500 = r500 / b['rs']                               # the data halo's scale radius
    Mtot_star = b['Mstar_tot'] if b['Mstar_tot'] is not None else giodini_fstar(M500) * M500
    Mtot_star = max(Mtot_star, b['Mc'])
    Mc = b['Mc'] * fstar
    Mst = Mtot_star * fstar
    stars = stars_simple(R, M500, r500, c500, Mc, Mst, rt=rt)
    f = lovisari_fgas(M500) * fgas
    f_cap = max(FB - float(np.interp(math.log(r500), np.log(R), stars)) / M500, 0.0)
    f_used = min(f, f_cap)
    shape = beta_mass_shape(r500)
    gas = f_used * M500 * np.where(R <= rt, shape, np.interp(math.log(rt), np.log(R), shape))
    return dict(M=stars + gas, stars=stars, gas=gas, f_gas=f_used, f_gas_relation=lovisari_fgas(M500),
                capped=bool(f > f_cap), Mstar_tot=Mst, Mc=Mc, rt=rt, c500=c500)
