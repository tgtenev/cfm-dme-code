r"""The ultra-diffuse galaxies of the Coma cluster under the drive on the whole field, galaxy by galaxy and deprojected.

What it computes. Under a drive on the whole field a member galaxy of a cluster has the cluster's field in its drive,
and its boost is suppressed, as under MOND's external-field effect. The eleven ultra-diffuse galaxies of the Coma
cluster with measured velocity dispersions (Freundlich et al. 2022, A&A 658, A26, arXiv:2109.04487) sit at the values
of isolated galaxies. members.py (part 5) gives a typical member, at 0.5 and 1 r500 of the seven relaxed Chandra
clusters, 0.30 to 0.53 of the isolated dispersion under the whole field, and a coarse rubric, every galaxy at the ratio
0.53 with an error of a quarter of its dispersion, turns the 0.53 into a chi-squared difference of about 39 over the
eleven. This script asks how much that tension softens
  1. galaxy by galaxy, in Coma's own field, with each galaxy's true distance from the centre drawn from the
     line-of-sight distribution of the cluster's ultra-diffuse galaxies instead of its projected distance;
  2. with a systematic floor of 10 or 20 percent on each dispersion;
  3. and whether tidal heating could raise the members' dispersions toward the isolated values.

The model of a member. As in members.py, part 5 (its function udg), whose functions stretch, field and tidal are
copied here unchanged. A galaxy of baryonic mass M, half of it within the radius R, lies at the distance r from the
centre of a cluster whose hydrostatic mass within r is M_sys, with log slope s = dln M_sys / dln r. The drive on the
whole field puts the cluster's hydrostatic field, with the ambient field of 0.0100 a_MOND added in quadrature, across
the galaxy's own field. The galaxy's tidal radius is r_t = r [m_eff / ((3 - s) M_sys)]^(1/3), with m_eff its boosted
mass within r_t under that drive, and it holds the gathered mass M/2 - M (R / r_t)^3 within R (none if that is
negative). The cluster's own mass within R, s M_sys (R / r)^3 / 3, adds its field g_step unboosted. The field at R is
g = g' + g_step, where g' = nu(|g' + g_step, e| / a0) g_N boosts the Newtonian field g_N of the gathered mass, with nu
the law's boost at free volume 0.19 and scale a0 = 0.976e-10 m/s^2 and e the cluster's field across the galaxy's own.
The dispersion over the isolated dispersion is sqrt(g / g_iso), with g_iso the isolated galaxy's field at R. A
variant drops the edge and the cluster's mass within R.

The galaxies. Freundlich et al.'s Table 1 (arXiv:2109.04487v2): for each galaxy, projected distance d, luminosity L,
projected half-light radius Re, Sersic index n, stellar mass-to-light ratio M/L, and effective dispersion with its
statistical error. M = L M/L with no gas, as Freundlich et al. take it. R is the 3D half-mass radius of the
deprojection of the Sersic profile by Lima Neto et al. (1999) that Freundlich et al. use (their Eqs. 4 and 5), 1.32 to
1.35 Re.

The cluster. The isothermal beta model of Coma's hot gas that Freundlich et al. take from Sanders (2003) (their
section 4.1): beta = 0.71, kT = 8.6 keV, mu = 0.61, core radius 276 kpc. Its hydrostatic mass,
M_sys(<r) = 3 beta (kT r_c / G mu m_p) x^3 / (1 + x^2) with x = r / r_c, grows as r at large radii, so a second tail
holds the mass fixed beyond R200 = 2.94 Mpc, the value Freundlich et al. adopt (Kubo et al. 2007), where the field then
falls as 1/r^2. The two tails bracket the cluster's field beyond R200. A further case takes the mass, and so the field,
0.8 times the model's at every radius, for an outer temperature below the isothermal 8.6 keV.

The deprojection. Each galaxy's true distance is r = sqrt(d^2 + z^2), with the line-of-sight offset z >= 0 drawn from
p(z) proportional to nu(sqrt(d^2 + z^2)), Freundlich et al.'s Eq. (18) written in z. nu is the Einasto profile of the
ultra-diffuse galaxies of nearby clusters by van der Burg et al. (2016) that Freundlich et al. adopt, with concentration
R200 / r_-2 = 1.83, index 0.92 and R200 = 2.94 Mpc. Freundlich et al. show that it fits Coma's own ultra-diffuse galaxies,
which are if anything more concentrated (their Fig. 6), so it does not understate the distances. A variant takes an NFW
profile with the same scale radius, whose heavier tail puts more galaxies far in front of or behind the cluster. Each
draw gives every galaxy its own independent offset. The script makes 200,000 draws, to 50 Mpc along the line of sight.

The chi-squared. Freundlich et al. find all eleven dispersions in agreement with the isolated prediction, so the isolated
prediction of each galaxy is taken at its measured dispersion, and the whole field predicts r_i times it:
    Delta chi2 = sum_i [(1 - r_i) sigma_i / e_i]^2,
the chi-squared of the whole field over the isolated prediction, which is the rubric taken galaxy by galaxy. e_i is the
statistical error, or that error with f sigma_i added in quadrature, f = 0.1 or 0.2, an assumption. A cross-check
anchors the isolated prediction on the law instead, sigma_iso = sqrt(g_iso(R) R / 3), the estimator of Wolf et al.
(2010) that Freundlich et al. use in their Eq. (2), and gives the chi-squared of both predictions against the data and
their difference. Three standard deviations are Delta chi2 = 9 for the comparison of the two predictions. A more
lenient reading takes the whole field's chi-squared as a fit on eleven degrees of freedom, at a probability of 0.0027.

Tidal heating. A member bound in its own potential has 2K + W = 0 in equilibrium. Heating that raises its dispersion
above sqrt(2) times the equilibrium value makes K exceed -W, so its energy is positive and it is unbound. The script
gives, galaxy by galaxy, the tidal radius under the whole field against R, the ratio r, sqrt(2) r (the most that heating
can give a member that stays bound, as a fraction of the isolated dispersion), the crossing time R / sigma, and the
number of internal orbits per orbit about the cluster, gamma = sqrt(g(R) r / (R e)). McGaugh and Wolf (2010) report
the simulations of Brada and Milgrom (2000a) in those terms: above gamma = 8 a satellite is only slightly perturbed,
below about 8 it puffs up and its dispersion drops, and below 2 it disrupts into a stream, its dispersion first falling
and then rising.

The masses. The whole field could meet the data with larger masses, as MOND's external field does in Freundlich et al.'s
Fig. 11 with mass-to-light ratios averaging 11.5. A last part gives, galaxy by galaxy, the factor on the published mass
at which the whole field's dispersion reaches the isolated dispersion of the published mass, the measured one.

It supports Paper II §5.2: the typical member at 0.38 to 0.53 of the isolated dispersion in Coma's model under the
whole field; the eleven galaxies at 34.0 for the law's isolated prediction and 146.5 under the whole field at their
projected distances; and the whole field three standard deviations or more below them when deprojected, with
systematic errors of up to 20 percent of each dispersion, or with tidal heating.

Known answers, returned first.
  1. The whole-field column of members-results.txt, part 5, on the seven relaxed Chandra clusters: the nine model
     galaxies' dispersion ratios at 0.5 and 1 r500 and their edges, among them the typical member, 10^8.5 solar
     masses with half within 4 kpc, at 0.30 and 0.53.
  2. The rubric, Delta = 11 [(1 - r) / 0.25]^2, at r = 0.53: 38.9, about 39.
  3. Freundlich et al.'s mean deprojected distances, their Table 1 column 3, from the Einasto profile.
  4. Freundlich et al.'s baryonic and observed accelerations at 4/3 Re, their Table 2, from the inputs of Table 1.

Inputs: groups-clusters/chandra_clusters-figdata.json, the seven clusters of chandra_clusters.py.
Output: groups-clusters/coma_udgs-results.txt, also printed.
Command, from the repository root (under a minute):
    python -I -B groups-clusters/coma_udgs.py
Needs numpy and scipy.
"""
import json
import math
import os
import sys

import numpy as np
from scipy.special import gammainc, gammaincinv
from scipy.stats import chi2 as chi2dist
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding='utf-8')
CLUSTERS = os.path.join(HERE, 'chandra_clusters-figdata.json')
OUTFILE = os.path.join(HERE, 'coma_udgs-results.txt')

G, MSUN, MPC = 6.67430e-11, 1.98847e30, 3.0856775814913673e22    # as law_common.py
KPC = MPC / 1e3
A0, DFV = 0.976e-10, 0.19                                           # the law's scale and free volume
LAM = math.log1p(DFV)
E_AMB = 0.0100 * 1.2e-10                                            # the ambient field under the drive on the whole field
KEV, MP = 1.602176634e-16, 1.67262192369e-27
MYR, GYR = 3.15576e13, 3.15576e16

# Freundlich et al. (2022), Table 1: name, projected distance d and mean deprojected distance (kpc), luminosity (1e8
# solar luminosities; I band for DF44 and DFX1, R band for the rest), projected half-light radius Re (kpc), Sersic
# index n, stellar mass-to-light ratio, effective dispersion and its statistical error (km/s). DFX1's dispersion is
# central. n = 1 is assumed by Freundlich et al. for J130026 and J130038, and M/L = 1.3 for DF44 and DFX1.
TABLE1 = (
    ('DF44', 1809.0, 2336.2, 3.0, 4.7, 0.85, 1.3, 33.0, 3.0),
    ('DFX1', 1457.1, 1994.9, 1.9, 3.6, 0.90, 1.3, 30.0, 7.0),
    ('J125848.94+281037.1', 523.9, 1129.3, 0.38, 1.5, 0.95, 1.32, 18.0, 13.0),
    ('J125904.06+281422.4', 534.9, 1138.7, 0.43, 1.4, 0.76, 1.48, 25.0, 7.0),
    ('J125904.20+281507.7', 553.1, 1154.4, 0.46, 1.6, 1.36, 1.41, 17.0, 10.0),
    ('J125929.89+274303.0', 475.3, 1088.0, 1.2, 2.9, 1.21, 1.14, 21.0, 7.0),
    ('J125937.23+274815.2', 317.0, 960.2, 0.40, 1.8, 1.81, 1.45, 22.0, 8.0),
    ('J130005.40+275333.0', 187.6, 867.8, 0.82, 1.8, 0.99, 0.73, 37.0, 6.0),
    ('J130026.26+272735.2', 940.9, 1504.6, 3.6, 3.7, 1.0, 0.37, 19.0, 5.0),
    ('J130028.34+274820.5', 397.7, 1023.9, 0.71, 2.1, 1.37, 0.79, 23.0, 7.0),
    ('J130038.63+272835.3', 937.0, 1501.0, 1.5, 1.9, 1.0, 0.41, 27.0, 5.0),
)
# Freundlich et al. (2022), Table 2: log g_bar and log g_obs at 4/3 Re, m/s^2, in the order of Table 1
TABLE2 = ((-12.16, -10.77), (-12.12, -10.74), (-12.06, -10.81), (-11.89, -10.49), (-11.99, -10.87), (-12.20, -10.96),
          (-12.17, -10.72), (-12.13, -10.25), (-12.42, -11.15), (-12.30, -10.73), (-12.17, -10.55))

# Coma: the isothermal beta model of Sanders (2003) as Freundlich et al. give it (section 4.1), and the R200 and the
# Einasto profile of the ultra-diffuse galaxies (van der Burg et al. 2016) that they adopt
BETA_C, KT_C, MU_C, RC_C = 0.71, 8.6, 0.61, 0.276                  # -, keV, -, Mpc
R200, C_EIN, A_EIN = 2.94, 1.83, 0.92                               # Mpc, -, -
RM2 = R200 / C_EIN
M0_C = KT_C * KEV * RC_C * MPC / (G * MU_C * MP) / MSUN             # solar masses
Z_COMA, H0, OM = 0.0231, 67.36, 0.3152                              # for the bridge's r500 only (Planck 2018)

# the whole-field column of members-results.txt, part 5: ratio at 0.5 and 1 r500, edge in kpc at both
STORED = {(8.0, 2.0): (0.41, 0.57, 4, 7), (8.0, 4.0): (0.20, 0.36, 4, 7), (8.0, 6.0): (0.29, 0.13, 4, 7),
          (8.5, 2.0): (0.59, 0.74, 6, 11), (8.5, 4.0): (0.30, 0.53, 6, 11), (8.5, 6.0): (0.22, 0.39, 6, 11),
          (9.0, 2.0): (0.77, 0.90, 9, 16), (9.0, 4.0): (0.52, 0.70, 9, 16), (9.0, 6.0): (0.31, 0.57, 9, 16)}

NDRAW, ZMAX, NGRID = 200_000, 50.0, 1200
FLOORS = (0.0, 0.1, 0.2)
SEED = 20261130


# ------------------------------------------------------------------ the law and a member, as members.py
def stretch(X):
    return 1.0 + DFV / np.expm1(np.minimum(LAM * np.maximum(X, 1e-30), 700.0))


def field(gN, e_par=0.0, e_perp=0.0):
    """The boosted field g = l(|g + e_par, e_perp| / a0) gN, by bisection in log g, all in m/s^2."""
    gN = np.asarray(gN, float)
    ep = np.broadcast_to(np.asarray(e_par, float), gN.shape)
    eq = np.broadcast_to(np.asarray(e_perp, float), gN.shape)
    lo, hi = gN.copy(), gN * 1e5 + 1e-300
    for _ in range(90):
        mid = np.sqrt(np.maximum(lo, 1e-300) * hi)
        up = stretch(np.hypot(mid + ep, eq) / A0) * gN > mid
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return np.sqrt(np.maximum(lo, 1e-300) * hi)


def tidal(m, e_perp, dpos, msys, slope, stars_only=False):
    """The tidal radius in Mpc of satellites of stellar mass m at the distances dpos, with the boosted mass before the loss."""
    fac = np.maximum(3.0 - slope, 0.5) * msys
    rt = dpos * (m / fac) ** (1.0 / 3.0)
    if stars_only:
        return rt
    for _ in range(60):
        gN = G * m * MSUN / (rt * MPC) ** 2
        new = dpos * (m * field(gN, 0.0, e_perp) / gN / fac) ** (1.0 / 3.0)
        if np.all(np.abs(new / rt - 1.0) < 1e-7):
            return new
        rt = new
    return rt


def loglog(x, xp, fp):
    """Interpolation in log-log, continued as a power law beyond both ends."""
    lx, lxp, lf = np.log(np.asarray(x, float)), np.log(xp), np.log(np.maximum(fp, 1e-300))
    y = np.interp(lx, lxp, lf)
    s0 = (lf[1] - lf[0]) / (lxp[1] - lxp[0])
    s1 = (lf[-1] - lf[-2]) / (lxp[-1] - lxp[-2])
    y = np.where(lx < lxp[0], lf[0] + s0 * (lx - lxp[0]), y)
    y = np.where(lx > lxp[-1], lf[-1] + s1 * (lx - lxp[-1]), y)
    return np.exp(y)


def member(M, R, r, e, msys, s, edge=True):
    """The dispersion over the isolated dispersion of a galaxy of mass M (solar masses), half of it within R (Mpc), at the
    distances r (Mpc) with the further field e (m/s^2) across its own, the system's mass msys within r and its slope s.
    Returns the ratio, the tidal radius (Mpc), the gathered mass within R over M/2 and the isolated field at R (m/s^2).
    With edge=False the galaxy keeps M/2 within R and the system's mass within R is left out."""
    r, e, msys, s = (np.atleast_1d(np.asarray(v, float)) for v in (r, e, msys, s))
    gi = float(field(np.array([G * M / 2 * MSUN / (R * MPC) ** 2]))[0])
    if not edge:
        g = field(np.full(r.shape, G * M / 2 * MSUN / (R * MPC) ** 2), 0.0, e)
        return np.sqrt(g / gi), np.full(r.shape, np.nan), np.ones(r.shape), gi
    rt = tidal(M, e, r, msys, s)
    Mg = np.maximum(M / 2 - M * (R / rt) ** 3, 0.0)
    Mstep = s * msys * (R / r) ** 3 / 3.0
    gN = G * Mg * MSUN / (R * MPC) ** 2
    gstep = G * Mstep * MSUN / (R * MPC) ** 2
    g = field(gN, gstep, e) + gstep
    return np.sqrt(g / gi), rt, Mg / (M / 2), gi


# ------------------------------------------------------------------ the galaxies, the cluster and the deprojection
def sersic_params(Re, n):
    """Lima Neto et al. (1999), as Freundlich et al. give it: the scale a and the inner slope p."""
    return Re * math.exp(0.1789 - 0.6950 * n - n * math.log(n)), 1.0 - 0.6097 / n + 0.05563 / n ** 2


def sersic_mass_fraction(r, Re, n):
    a, p = sersic_params(Re, n)
    return float(gammainc(n * (3.0 - p), (r / a) ** (1.0 / n)))


def sersic_half_mass(Re, n):
    a, p = sersic_params(Re, n)
    return a * float(gammaincinv(n * (3.0 - p), 0.5)) ** n


def coma(r, tail='iso', scale=1.0):
    """Coma's hydrostatic mass within r (Mpc), in solar masses, its log slope and its field in m/s^2. tail='held' holds
    the mass fixed beyond R200; scale multiplies the mass at every radius (0.8 stands for a cooler outer temperature)."""
    r = np.asarray(r, float)
    x = r / RC_C
    M = 3.0 * BETA_C * M0_C * x ** 3 / (1.0 + x * x)
    s = (3.0 + x * x) / (1.0 + x * x)
    if tail == 'held':
        xh = R200 / RC_C
        M = np.where(r > R200, 3.0 * BETA_C * M0_C * xh ** 3 / (1.0 + xh * xh), M)
        s = np.where(r > R200, 0.0, s)
    M = scale * M
    return M, s, G * M * MSUN / (r * MPC) ** 2


def density(kind):
    """The number density of the cluster's ultra-diffuse galaxies, up to a constant."""
    if kind == 'einasto':
        return lambda r: np.exp(-2.0 / A_EIN * ((r / RM2) ** A_EIN - 1.0))
    return lambda r: 1.0 / ((r / RM2) * (1.0 + r / RM2) ** 2)


ZGRID = np.concatenate([np.linspace(0.0, 0.05, 2001)[:-1], np.geomspace(0.05, ZMAX, 30000)])


def los(d, kind):
    """The 3D distance on the line-of-sight grid and the cumulative probability of the offset, for projected distance d."""
    r = np.sqrt(d * d + ZGRID ** 2)
    w = density(kind)(r)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(ZGRID))])
    return r, cdf / cdf[-1], w


def chi2_whole(ratio, sig, err, f=0.0, how='quad'):
    """Delta chi2 of the whole field over the isolated prediction, with the isolated prediction at the data."""
    e = np.hypot(err, f * sig) if how == 'quad' else np.maximum(err, f * sig)
    return np.sum(((1.0 - ratio) * sig / e) ** 2, axis=-1)


def chi2_law(ratio, sig, err, siso, f=0.0):
    """chi2 of the isolated prediction of the law and of the whole field against the data, and their difference."""
    e = np.hypot(err, f * sig)
    ci = np.sum(((sig - siso) / e) ** 2, axis=-1)
    cw = np.sum(((sig - ratio * siso) / e) ** 2, axis=-1)
    return ci, cw, cw - ci


def sig_of(dchi2, dof=1):
    """The two-sided Gaussian equivalent of a chi-squared on dof degrees of freedom."""
    return float(norm.isf(0.5 * chi2dist.sf(dchi2, dof)))


def main():
    L = []

    def P(s=''):
        L.append(s)
        print(s, flush=True)

    P('The ultra-diffuse galaxies of the Coma cluster under the drive on the whole field, galaxy by galaxy and deprojected '
      '(coma_udgs.py)')
    P(f'law: free volume {DFV}, scale {A0:g} m/s^2; ambient field {E_AMB / 1.2e-10:.4f} of 1.2e-10 m/s^2 in the drive on the '
      'whole field; fields below in units of the law\'s scale')
    P(f'Coma: isothermal beta model, beta {BETA_C}, kT {KT_C} keV, mu {MU_C}, core radius {RC_C * 1e3:.0f} kpc (Freundlich et al. '
      f'2022 section 4.1, from Sanders 2003); R200 {R200} Mpc; ultra-diffuse galaxies on the Einasto profile of van der Burg '
      f'et al. (2016), concentration {C_EIN}, index {A_EIN}')
    crit11 = float(chi2dist.isf(2.0 * norm.sf(3.0), 11))
    P(f'three standard deviations: Delta chi2 = 9 between the two predictions; {crit11:.1f} for the whole field\'s own chi2 on '
      'eleven degrees of freedom')

    # ------------------------------------------------------------------ 1. known answers
    P('')
    P('1. Known answers')
    P('1a. The whole-field column of members.py, part 5: a galaxy of M solar masses, half within R, at 0.5 / 1 r500')
    P('    of the seven relaxed Chandra clusters, the median over the clusters; the dispersion over the isolated one (edge in kpc),')
    P('    against the stored results')
    cl = json.load(open(CLUSTERS, encoding='utf-8'))
    xg = np.array(cl['x'])
    XS = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
    cprep = []
    for c in cl['clusters']:
        X = np.array([float(np.interp(math.log(x), np.log(xg), c['X_obs'])) for x in XS])
        rr = XS * c['r500']
        cprep.append(dict(rr=rr, X=X, Mobs=X * A0 * (rr * MPC) ** 2 / G / MSUN, r500=c['r500']))

    def udg_seven(Mb, Rk, p, q):
        dpos = q * p['r500']
        msys = float(loglog(np.array([dpos]), p['rr'], p['Mobs'])[0])
        s = float(np.gradient(np.log(p['Mobs']), np.log(p['rr']))[np.argmin(abs(p['rr'] - dpos))])
        e = math.hypot(float(np.interp(dpos, p['rr'], p['X'])) * A0, E_AMB)
        rat, rt, _, _ = member(Mb, Rk / 1e3, dpos, e, msys, s)
        return float(rat[0]), float(rt[0])

    typical = None
    for (logM, Rk), (s1, s2, t1, t2) in STORED.items():
        v = [[udg_seven(10 ** logM, Rk, p, q) for p in cprep] for q in (0.5, 1.0)]
        rat = [float(np.median([x[0] for x in vq])) for vq in v]
        rts = [float(np.median([x[1] for x in vq])) * 1e3 for vq in v]
        P(f'    M = 10^{logM:.1f}, R = {Rk:.0f} kpc: {rat[0]:.3f} / {rat[1]:.3f} (edge {rts[0]:.1f} / {rts[1]:.1f} kpc);  '
          f'stored {s1:.2f} / {s2:.2f} (edge {t1} / {t2} kpc)')
        assert abs(rat[0] - s1) < 0.0051 and abs(rat[1] - s2) < 0.0051, (logM, Rk)
        assert abs(rts[0] - t1) < 0.51 and abs(rts[1] - t2) < 0.51, (logM, Rk)
        if (logM, Rk) == (8.5, 4.0):
            typical = rat
    P(f'    the typical member, 10^8.5 solar masses with half within 4 kpc: {typical[0]:.2f} to {typical[1]:.2f} of the isolated '
      'dispersion (Paper II §5.2: 0.30 to 0.53)')
    rub = [11.0 * ((1.0 - x) / 0.25) ** 2 for x in typical]
    rub2 = 11.0 * ((1.0 - round(typical[1], 2)) / 0.25) ** 2
    P(f'1b. The rubric, every galaxy at the typical ratio with an error of a quarter of its dispersion, Delta = 11 [(1 - r) / 0.25]^2: '
      f'{rub2:.1f} at r = {typical[1]:.2f} and {rub[1]:.1f} at the unrounded {typical[1]:.3f} (about 39); {rub[0]:.1f} at r = {typical[0]:.2f}')
    assert abs(rub2 - 39.0) < 0.5 and abs(rub[1] - 39.0) < 1.0

    P('1c. Freundlich et al.\'s mean deprojected distances from the Einasto profile, computed / their Table 1, column 3')
    row = []
    for t in TABLE1:
        r, cdf, w = los(t[1] / 1e3, 'einasto')
        mean = float(np.sum(0.5 * (r[1:] * w[1:] + r[:-1] * w[:-1]) * np.diff(ZGRID)) / np.sum(0.5 * (w[1:] + w[:-1]) * np.diff(ZGRID)))
        row.append(mean * 1e3 / t[2])
        assert abs(mean * 1e3 / t[2] - 1.0) < 0.002, t[0]
    P('    ' + ', '.join(f'{x:.4f}' for x in row))

    P('1d. Freundlich et al.\'s Table 2 from the inputs of Table 1: log g_bar and log g_obs at 4/3 Re, computed against the table')
    gal = []
    worst = 0.0
    for t, (gb, go) in zip(TABLE1, TABLE2):
        name, d, dmean, Lum, Re, n, ML, sig, err = t
        M = Lum * 1e8 * ML
        r12 = 4.0 / 3.0 * Re
        lgb = math.log10(G * M * MSUN * sersic_mass_fraction(r12, Re, n) / (r12 * KPC) ** 2)
        lgo = math.log10(9.0 / 4.0 * (sig * 1e3) ** 2 / (Re * KPC))
        worst = max(worst, abs(lgb - gb), abs(lgo - go))
        gal.append(dict(name=name, d=d / 1e3, dmean=dmean / 1e3, M=M, R=sersic_half_mass(Re, n) / 1e3, Re=Re, sig=sig, err=err))
    P(f'    the largest difference over the 22 values: {worst:.3f} dex (the inputs are given to two figures)')
    assert worst < 0.02
    sig = np.array([g['sig'] for g in gal])
    err = np.array([g['err'] for g in gal])
    P(f'    the sum over the eleven of (sigma / error)^2: {np.sum((sig / err) ** 2):.1f}; the rubric takes 11 / 0.25^2 = 176')

    # ------------------------------------------------------------------ 2. the cluster
    P('')
    P('2. Coma\'s whole field and the bridge from the seven clusters')
    rs_ = np.array([0.2, 0.5, 1.0, 1.5, 2.0, R200, 4.0, 5.0, 10.0, 20.0])
    Mi, si, gi_ = coma(rs_)
    Mh, sh, gh = coma(rs_, 'held')
    P('    r (Mpc):                          ' + ''.join(f'{x:8.2f}' for x in rs_))
    P('    hydrostatic mass (1e14 solar m.): ' + ''.join(f'{x / 1e14:8.2f}' for x in Mi))
    P('    field, isothermal tail:           ' + ''.join(f'{x / A0:8.3f}' for x in np.hypot(gi_, E_AMB)))
    P('    field, mass held beyond R200:     ' + ''.join(f'{x / A0:8.3f}' for x in np.hypot(gh, E_AMB)))
    P('    stretch at the isothermal field:  ' + ''.join(f'{x:8.2f}' for x in stretch(np.hypot(gi_, E_AMB) / A0)))
    rhoc = 2.77536627e11 * (H0 / 100.0) ** 2 * (OM * (1 + Z_COMA) ** 3 + 1.0 - OM)
    lo, hi = 0.3, 4.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if float(coma(mid)[0]) > 500.0 * rhoc * 4.0 / 3.0 * math.pi * mid ** 3:
            lo = mid
        else:
            hi = mid
    r500c = lo
    P(f'    r500 of the model at the Planck 2018 critical density at z = {Z_COMA}: {r500c:.2f} Mpc, with {float(coma(r500c)[0]) / 1e14:.2f}e14 '
      f'solar masses; the field at 0.5 / 1 r500: {float(np.hypot(coma(0.5 * r500c)[2], E_AMB)) / A0:.3f} / '
      f'{float(np.hypot(coma(r500c)[2], E_AMB)) / A0:.3f} (the seven clusters\' medians: 1.173 / 0.580)')
    br = []
    for q in (0.5, 1.0):
        Mq, sq, gq = coma(q * r500c)
        rat, rt, _, _ = member(10 ** 8.5, 0.004, q * r500c, math.hypot(float(gq), E_AMB), float(Mq), float(sq))
        br.append((float(rat[0]), float(rt[0]) * 1e3))
    P(f'    the typical member at 0.5 / 1 r500 of Coma\'s model: {br[0][0]:.2f} / {br[1][0]:.2f} (edge {br[0][1]:.0f} / {br[1][1]:.0f} kpc), '
      f'against {typical[0]:.2f} / {typical[1]:.2f} in the seven clusters')

    # ------------------------------------------------------------------ 3. face value
    P('')
    P('3. Each galaxy at its projected distance, the whole field (face value). M in 1e8 solar masses, R the 3D half-mass radius,')
    P('   e the field in the drive, r_t the tidal radius, M_g the gathered mass within R over M/2, r the dispersion over the isolated')
    P('   one, sigma_law the law\'s isolated prediction by the Wolf estimator, and the galaxy\'s term of Delta chi2 with no floor')
    P(f"   {'galaxy':21s}{'d Mpc':>7s}{'M':>6s}{'R kpc':>7s}{'sigma km/s':>12s}{'e':>7s}{'r_t kpc':>8s}{'M_g':>6s}{'r':>7s}"
      f"{'sigma_law':>10s}{'term':>7s}")
    face = {}
    for gx in gal:
        Mc, sc, gc = coma(gx['d'])
        e = math.hypot(float(gc), E_AMB)
        rat, rt, mg, gi = member(gx['M'], gx['R'], gx['d'], e, float(Mc), float(sc))
        gx['siso'] = math.sqrt(gi * gx['R'] * MPC / 3.0) / 1e3
        gx['face'] = float(rat[0])
        gx['face_rt'] = float(rt[0])
        gx['face_e'] = e
        rat_ne = member(gx['M'], gx['R'], gx['d'], e, float(Mc), float(sc), edge=False)[0]
        gx['face_noedge'] = float(rat_ne[0])
        Mm, sm, gm = coma(gx['dmean'])
        gx['mean'] = float(member(gx['M'], gx['R'], gx['dmean'], math.hypot(float(gm), E_AMB), float(Mm), float(sm))[0][0])
        term = ((1.0 - gx['face']) * gx['sig'] / gx['err']) ** 2
        P(f"   {gx['name']:21s}{gx['d']:7.3f}{gx['M'] / 1e8:6.2f}{gx['R'] * 1e3:7.2f}{gx['sig']:7.0f} +-{gx['err']:3.0f}{e / A0:7.3f}"
          f"{gx['face_rt'] * 1e3:8.2f}{float(mg[0]):6.2f}{gx['face']:7.3f}{gx['siso']:10.1f}{term:7.1f}")
    face['ratio'] = np.array([g['face'] for g in gal])
    face['noedge'] = np.array([g['face_noedge'] for g in gal])
    face['mean'] = np.array([g['mean'] for g in gal])
    siso = np.array([g['siso'] for g in gal])
    P('   Delta chi2 of the whole field over the isolated prediction, with the isolated prediction at the data:')
    for lab, rr_ in (('at the projected distances', face['ratio']), ('at Freundlich et al.\'s mean distances', face['mean']),
                     ('at the projected distances, no edge and no cluster mass within R', face['noedge'])):
        cells = []
        for f in FLOORS:
            c = float(chi2_whole(rr_, sig, err, f))
            cells.append(f'{c:6.1f} ({math.sqrt(c):.1f} sd; {sig_of(c, 11):.1f} sd on 11)')
        P(f'     {lab}: floor 0: {cells[0]};  10%: {cells[1]};  20%: {cells[2]}')
    P(f"   the median ratio at the projected distances {np.median(face['ratio']):.2f}, range {face['ratio'].min():.2f} to "
      f"{face['ratio'].max():.2f}; at the mean distances {np.median(face['mean']):.2f}, range {face['mean'].min():.2f} to {face['mean'].max():.2f}")
    P(f"   from the rubric to the face value: r = {typical[1]:.2f} for every galaxy with errors of a quarter of each dispersion gives "
      f"{11 * ((1 - round(typical[1], 2)) / 0.25) ** 2:.1f}; with the published errors {float(chi2_whole(np.full(len(gal), round(typical[1], 2)), sig, err)):.1f}; "
      f"r = {typical[0]:.2f} with the published errors {float(chi2_whole(np.full(len(gal), round(typical[0], 2)), sig, err)):.1f}; "
      f"each galaxy's own r at its projected distance {float(chi2_whole(face['ratio'], sig, err)):.1f}")
    ci, cw, dc_ = chi2_law(face['ratio'], sig, err, siso)
    P(f'   cross-check with the law\'s isolated prediction (Wolf estimator): chi2 of the isolated prediction {float(ci):.1f}, of the whole '
      f'field {float(cw):.1f}, difference {float(dc_):.1f}; with 10% / 20% floors the difference is '
      + ' / '.join(f'{float(chi2_law(face["ratio"], sig, err, siso, f)[2]):.1f}' for f in FLOORS[1:]))
    P('   the law\'s isolated prediction over the measured dispersion: ' + ', '.join(f'{x:.2f}' for x in siso / sig))

    # ------------------------------------------------------------------ 4. deprojected
    P('')
    P('4. Deprojected: each galaxy\'s offset along the line of sight drawn from the member distribution, '
      f'{NDRAW:,} joint draws')
    rng = np.random.default_rng(SEED)
    U = rng.random((NDRAW, len(gal)))
    configs = [('einasto', 'iso', True, 1.0), ('einasto', 'held', True, 1.0), ('nfw', 'iso', True, 1.0),
               ('nfw', 'held', True, 1.0), ('einasto', 'iso', False, 1.0), ('nfw', 'held', False, 1.0),
               ('einasto', 'iso', True, 0.8)]
    labels = {('einasto', 'iso', True, 1.0): 'Einasto members, isothermal tail, with the edge (primary)',
              ('einasto', 'held', True, 1.0): 'Einasto members, mass held beyond R200, with the edge',
              ('nfw', 'iso', True, 1.0): 'NFW members of the same scale, isothermal tail, with the edge',
              ('nfw', 'held', True, 1.0): 'NFW members of the same scale, mass held beyond R200, with the edge',
              ('einasto', 'iso', False, 1.0): 'Einasto members, isothermal tail, no edge and no cluster mass within R',
              ('nfw', 'held', False, 1.0): 'NFW members, mass held beyond R200, no edge and no cluster mass within R',
              ('einasto', 'iso', True, 0.8): 'the primary case with the cluster\'s mass, and so its field, 0.8 times the model\'s'}
    draws = {}
    rdraw = {}
    for kind in ('einasto', 'nfw'):
        rd = np.empty((NDRAW, len(gal)))
        for i, gx in enumerate(gal):
            r, cdf, _ = los(gx['d'], kind)
            rd[:, i] = np.interp(U[:, i], cdf, r)
        rdraw[kind] = rd
    grids = {}
    for kind, tail, edge, scale in configs:
        rat_d = np.empty((NDRAW, len(gal)))
        for i, gx in enumerate(gal):
            key = (tail, edge, scale, i)
            if key not in grids:
                rg = np.geomspace(gx['d'], ZMAX * 1.01, NGRID)
                Mc, sc, gc = coma(rg, tail, scale)
                rat, rt, mg, _ = member(gx['M'], gx['R'], rg, np.hypot(gc, E_AMB), Mc, sc, edge)
                grids[key] = (rg, rat, rt, mg)
            rg, rat, rt, mg = grids[key]
            rat_d[:, i] = np.interp(np.log(rdraw[kind][:, i]), np.log(rg), rat)
        draws[(kind, tail, edge, scale)] = rat_d

    prim = ('einasto', 'iso', True, 1.0)
    P('4a. Per galaxy, the primary case: the 3D distance and the ratio, median and 16th to 84th percentiles; the share of draws')
    P('    with no gathered mass left within R (r_t below 1.26 R) and with r below 1/sqrt(2)')
    P(f"    {'galaxy':21s}{'d Mpc':>7s}{'3D distance, Mpc':>24s}{'ratio r':>22s}{'no M_g':>8s}{'r<0.71':>8s}")
    rd = rdraw['einasto']
    for i, gx in enumerate(gal):
        q = np.percentile(rd[:, i], [16, 50, 84])
        a = np.percentile(draws[prim][:, i], [16, 50, 84])
        rg, rat, rt, mg = grids[('iso', True, 1.0, i)]
        nomg = float(np.mean(np.interp(np.log(rd[:, i]), np.log(rg), mg) <= 0.0))
        unb = float(np.mean(draws[prim][:, i] < 1.0 / math.sqrt(2.0)))
        gx['dep_med_r'] = float(q[1])
        P(f"    {gx['name']:21s}{gx['d']:7.3f}{q[1]:10.2f} ({q[0]:.2f} to {q[2]:.2f}){a[1]:9.3f} ({a[0]:.2f} to {a[2]:.2f}){nomg:8.2f}{unb:8.2f}")
    allr = draws[prim]
    P(f'    over all galaxies and draws: median ratio {np.median(allr):.2f}, 16th to 84th percentiles {np.percentile(allr, 16):.2f} to '
      f'{np.percentile(allr, 84):.2f}, 97.5th {np.percentile(allr, 97.5):.2f}; share of draws above 0.8: {np.mean(allr > 0.8):.3f}')
    P(f"    the Einasto draws beyond R200: {np.mean(rd > R200):.3f} of all; the NFW draws: {np.mean(rdraw['nfw'] > R200):.3f}; "
      f"beyond 10 Mpc: {np.mean(rd > 10):.4f} and {np.mean(rdraw['nfw'] > 10):.4f}")

    P('4b. Delta chi2 of the whole field over the isolated prediction over the draws: median (16th to 84th percentiles; 2.5th to')
    P('    97.5th), the share of draws below 9 and below the eleven-degree threshold; floors added in quadrature')
    summary = {}
    for cfg in configs:
        P(f'    {labels[cfg]}')
        for f in FLOORS:
            c = chi2_whole(draws[cfg], sig, err, f)
            q = np.percentile(c, [2.5, 16, 50, 84, 97.5])
            summary[(cfg, f)] = q
            P(f'      floor {int(f * 100):2d}%: {q[2]:6.1f} ({q[1]:.1f} to {q[3]:.1f}; {q[0]:.1f} to {q[4]:.1f});  below 9: {np.mean(c < 9):.4f};  '
              f'below {crit11:.1f}: {np.mean(c < crit11):.4f};  median as sd {math.sqrt(q[2]):.1f} (one), {sig_of(q[2], 11):.1f} (eleven)')
    P('    the primary case with each floor as a minimum on the error instead of a quadrature sum:')
    for f in FLOORS[1:]:
        c = chi2_whole(draws[prim], sig, err, f, how='max')
        q = np.percentile(c, [16, 50, 84])
        P(f'      floor {int(f * 100)}%: {q[1]:.1f} ({q[0]:.1f} to {q[2]:.1f})')
    P('    the primary case anchored on the law\'s isolated prediction (Wolf estimator): chi2 of the isolated prediction, and the')
    P('    whole field\'s chi2 and its excess over the isolated prediction, median (16th to 84th percentiles)')
    for f in FLOORS:
        ci, cw, dd = chi2_law(draws[prim], sig, err, siso, f)
        q = np.percentile(dd, [16, 50, 84])
        qw = np.percentile(cw, [16, 50, 84])
        P(f'      floor {int(f * 100):2d}%: isolated {float(ci[0]) if np.ndim(ci) else float(ci):.1f};  whole field {qw[1]:.1f} ({qw[0]:.1f} to {qw[2]:.1f});  '
          f'excess {q[1]:.1f} ({q[0]:.1f} to {q[2]:.1f})')

    # ------------------------------------------------------------------ 5. the floor that the tension would need
    P('')
    P('5. The systematic floor, as a share of each dispersion added in quadrature, at which the median Delta chi2 falls to 9 and')
    P(f'   to {crit11:.1f}')

    def floor_for(rat, target):
        lo, hi = 0.0, 5.0
        if np.median(chi2_whole(rat, sig, err, 0.0)) <= target:
            return 0.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if np.median(chi2_whole(rat, sig, err, mid)) > target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    for lab, rat in (('face value', face['ratio'][None, :]), ('deprojected, primary', draws[prim]),
                     ('deprojected, NFW members, mass held beyond R200', draws[('nfw', 'held', True, 1.0)]),
                     ('deprojected, primary, no edge', draws[('einasto', 'iso', False, 1.0)]),
                     ('deprojected, primary, the cluster\'s mass 0.8 times', draws[('einasto', 'iso', True, 0.8)])):
        P(f'   {lab}: {floor_for(rat, 9.0):.2f} and {floor_for(rat, crit11):.2f}')

    # ------------------------------------------------------------------ 6. tidal heating
    P('')
    P('6. Tidal heating. At the projected distance / at the median deprojected distance (primary case): the tidal radius under the')
    P('   whole field, R over it, the ratio r, sqrt(2) r (the most a bound member reaches after heating, as a share of the isolated')
    P('   dispersion), the crossing time R / sigma, the cluster orbital period 2 pi r / v_c at that distance, and gamma, the internal')
    P('   orbits per orbit about the cluster, sqrt(g(R) r / (R e)) with g(R) the member\'s field under the whole field (Brada and')
    P('   Milgrom 2000a, as McGaugh and Wolf (2010) report them: above 8 a satellite is')
    P('   only slightly perturbed, below about 8 it puffs up and its dispersion drops, below 2 it disrupts into a stream, its')
    P('   dispersion first falling and then rising)')
    P(f"   {'galaxy':21s}{'r_t kpc':>14s}{'R / r_t':>13s}{'r':>13s}{'sqrt(2) r':>13s}{'t_cross Myr':>12s}{'orbit Gyr':>13s}{'gamma':>13s}")
    tc = []
    gams = []
    for i, gx in enumerate(gal):
        vals = []
        for rpos in (gx['d'], gx['dep_med_r']):
            Mc, sc, gc = coma(rpos)
            e = math.hypot(float(gc), E_AMB)
            rat, rt, mg, gi = member(gx['M'], gx['R'], rpos, e, float(Mc), float(sc))
            torb = 2.0 * math.pi * rpos * MPC / math.sqrt(G * float(Mc) * MSUN / (rpos * MPC)) / GYR
            gam = math.sqrt(float(rat[0]) ** 2 * gi * rpos / (gx['R'] * e))
            vals.append((float(rt[0]) * 1e3, gx['R'] / float(rt[0]), float(rat[0]), math.sqrt(2.0) * float(rat[0]), torb, gam))
        gams.append((vals[0][5], vals[1][5]))
        t = gx['R'] * MPC / (gx['sig'] * 1e3) / MYR
        tc.append(t)
        P(f"   {gx['name']:21s}{vals[0][0]:6.1f} / {vals[1][0]:5.1f}{vals[0][1]:6.2f} / {vals[1][1]:4.2f}{vals[0][2]:6.2f} / {vals[1][2]:4.2f}"
          f"{vals[0][3]:6.2f} / {vals[1][3]:4.2f}{t:12.0f}{vals[0][4]:6.1f} / {vals[1][4]:4.1f}{vals[0][5]:6.1f} / {vals[1][5]:4.1f}")
    gams = np.array(gams)
    P(f'   gamma below 2 at the projected / median deprojected distance: {int(np.sum(gams[:, 0] < 2))} / {int(np.sum(gams[:, 1] < 2))} of eleven; '
      f'below 8: {int(np.sum(gams[:, 0] < 8))} / {int(np.sum(gams[:, 1] < 8))}')
    allr = draws[prim]
    P(f'   share of all draws in which a galaxy at its measured dispersion would be unbound under the whole field (r below 1/sqrt(2)): '
      f'{np.mean(allr < 1.0 / math.sqrt(2.0)):.3f}; in which every one of the eleven would be: {np.mean(np.all(allr < 1.0 / math.sqrt(2.0), axis=1)):.3f}')
    P(f'   share of draws in which at least 9 of the eleven would be: {np.mean(np.sum(allr < 1.0 / math.sqrt(2.0), axis=1) >= 9):.3f}')
    P(f'   crossing times {min(tc):.0f} to {max(tc):.0f} Myr')

    # ------------------------------------------------------------------ 7. the masses the whole field would need
    P('')
    P('7. The factor on each galaxy\'s mass at which the whole field\'s dispersion reaches the isolated dispersion of the published')
    P('   mass (the measured one), at the projected distance, at Freundlich et al.\'s mean distance with and without the edge, and at')
    P('   the median deprojected distance (primary case). Freundlich et al.\'s Fig. 11 gives, for MOND\'s external field at the mean')
    P('   distances, best-fit mass-to-light ratios averaging 11.5 (isotropic) and 7.0 (radial anisotropy 0.5) against their adopted')
    P('   0.37 to 1.48, which average 1.06')

    def mass_factor(gx, rpos, edge=True):
        Mc, sc, gc = coma(rpos)
        e = math.hypot(float(gc), E_AMB)
        gi0 = member(gx['M'], gx['R'], rpos, e, float(Mc), float(sc), edge)[3]

        def r_of(k):
            rat, _, _, gik = member(k * gx['M'], gx['R'], rpos, e, float(Mc), float(sc), edge)
            return float(rat[0]) * math.sqrt(gik / gi0)
        lo, hi = 0.0, math.log(1e4)
        if r_of(1.0) >= 1.0:
            return 1.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if r_of(math.exp(mid)) < 1.0:
                lo = mid
            else:
                hi = mid
        return math.exp(0.5 * (lo + hi))

    ks = []
    for gx in gal:
        k = (mass_factor(gx, gx['d']), mass_factor(gx, gx['dmean']), mass_factor(gx, gx['dmean'], edge=False),
             mass_factor(gx, gx['dep_med_r']))
        ks.append(k)
        P(f"   {gx['name']:21s} {k[0]:6.1f} {k[1]:6.1f} {k[2]:6.1f} {k[3]:6.1f}")
    ks = np.array(ks)
    P('   median over the eleven: ' + ', '.join(f'{x:.1f}' for x in np.median(ks, axis=0)) + ';  range of the last column '
      f'{ks[:, 3].min():.1f} to {ks[:, 3].max():.1f}')

    # ------------------------------------------------------------------ 8. summary
    P('')
    P('8. Summary: Delta chi2 of the whole field over the isolated prediction on the eleven galaxies (isolated prediction at the data)')
    P(f'   the rubric: {rub2:.1f}')
    for f in FLOORS:
        q = summary[(prim, f)]
        qmin = min(summary[(cfg, f)][2] for cfg in configs)
        P(f"   floor {int(f * 100):2d}%: face value {float(chi2_whole(face['ratio'], sig, err, f)):.1f};  deprojected {q[2]:.1f} "
          f"({q[1]:.1f} to {q[3]:.1f});  lowest median over the {len(configs)} cases {qmin:.1f}")

    with open(OUTFILE, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
