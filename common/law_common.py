r"""The boost law, the capped pattern of the dark sessile mass and the halo-model pieces that Paper II's computations
share.

The law. Paper I's boost law in the notation of Paper II §2.1, Eq. (3),
    nu(X) = 1 + delta_fv / (exp(lambda X) - 1),   lambda = ln(1 + delta_fv),   X = g / a0,
at the working pair of Papers I and II, a free volume delta_fv = 0.19 with the law's scale a0 = 0.976e-10 m/s^2. The
algebraic relation g = nu(g/a0) g_N is solved for the total field by bisection (law_g, newtonian_of_total). An
ambient field enters a body's drive in two ways: as an external field whose flux adds to the body's, in the
angle-averaged radial field of quasi-linear MOND (qumond_monopole), or as an unboosted field that sets part of the drive
and adds no flux (internal_boost_unboosted_external), the form the rule of gathered mass takes when the ambient field is
that of other bodies or of sessile mass (Paper II §§2.2 and 3.1). Ambient fields are given in units of
a_MOND = 1.2e-10 m/s^2, as in Paper II.

The ambient fields at isolated lenses at redshift 0.25 (Paper II §3.1, computed by lenses/ambient_at_lenses.py):
    E_BARYONS_NEWTONIAN  0.0016 a_MOND, the Newtonian field of the baryons, which trace the standard field of structure;
    E_AS_WRITTEN         0.040 a_MOND, that field boosted by MOND's simple function. The law boosts it to 0.038 a_MOND
                         (Paper II §3.1), but the scripts take 0.040 for the law as written as well: it is the default
                         ambient field of galaxies.lens_mass_profiles(..., 'as written') and the value that structure.py
                         reports;
    E_WHOLE_FIELD        0.0100 a_MOND, the unboosted field of sessile mass, the baryons' field of structure and that
                         of the dark sessile mass, which a drive on the whole field reads.

The pattern of the dark sessile mass (Paper II §2.3). It is the linear matter power of the Planck 2018 fit
(lensing_common.Template) at the amplitude A_PATTERN, in units of the Planck fit's field, under the cap of Eq. (10):
    T_cap(k, z) = min[1, cap / sigma_W(z, k)],
with sigma_W(z, k) the rms linear contrast under the window exp(-k'^2/k^2). The cap is 1 unless the environment
variable SESSILE_CAP gives another value (0.8 and 1.2 for the variants of Paper II §4.2, Table 1, and §4.3). No dark
sessile mass is gathered round a body, so the pattern has no one-halo term.

The halo-model pieces (Paper II Appendix A), taken as inputs: the stellar-to-halo relation of Moster, Naab and White
(2013), the concentrations of Duffy et al. (2008), the halo bias of Tinker et al. (2010), the linear power of the
Planck 2018 fit, and the densities of the stars and of the cold gas in galaxies in units of the critical density,
OMEGA_STARS and OMEGA_COLD_GAS, from the inventory of Fukugita and Peebles (2004, ApJ 616, 643), from which
halo_model.py takes the cold gas of a body. standard_pattern_mass gives the masses round a lens: the dark sessile mass under its cap and the
baryons outside the lens, or the standard model's halo and two-halo term. esd_from_mass projects a spherical
enclosed-mass profile to the excess surface density that lensing measures.

Inputs: none (the CAMB runs of lensing_common). The cap's table of sigma_W is built at the first call, from one CAMB run
of a few seconds.
"""
import json
import math
import os
import sys

import numpy as np
from scipy import special

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import planck2018_background as bg  # noqa: E402

# ----------------------------------------------------------------------------------------------
# constants (SI unless stated)
# ----------------------------------------------------------------------------------------------
G = 6.67430e-11
MSUN = 1.98847e30
KPC = 3.0856775814913673e19
MPC = 3.0856775814913673e22
PC = 3.0856775814913673e16
YR = 365.25 * 86400.0
A_MOND = 1.2e-10               # m/s^2, the unit of the ambient fields
A0 = 0.976e-10                 # m/s^2, the law's scale of the working pair
DELTA_FV = 0.19                # the free volume of the working pair
H_PLANCK = 0.6736              # the Planck 2018 fit's h, for wavenumbers in h/Mpc

OM, OB = bg.OM_P18, bg.OB_P18
FB = OB / OM                   # the baryons' share of the matter
RHO_CRIT0_H2 = 2.77536627e11   # rho_crit today in h^2 Msun/Mpc^3
OMEGA_STARS = 0.0027           # the stars in galaxies, in units of the critical density (Fukugita and Peebles 2004)
OMEGA_COLD_GAS = 0.0006        # the neutral atomic and molecular gas in galaxies, the same inventory

A_PATTERN = 1.00               # the amplitude of the dark sessile mass's pattern, in units of the Planck fit's field

E_BARYONS_NEWTONIAN = 0.0016   # a_MOND: the baryons' field of structure at isolated lenses, Newtonian
E_AS_WRITTEN = 0.040           # a_MOND: that field boosted by MOND's simple function (the law gives 0.038), which the
                               # scripts take for the law as written as well
E_WHOLE_FIELD = 0.0100         # a_MOND: the unboosted field of sessile mass at isolated lenses


# ----------------------------------------------------------------------------------------------
# the law
# ----------------------------------------------------------------------------------------------
def nu_law(y, delta=DELTA_FV):
    """The boost, Paper II Eq. (3), as a function of the Newtonian field y = g_N/a0, by bisection in the total
    field X: nu = 1 + delta/(exp(lambda X) - 1), y = X/nu."""
    y = np.atleast_1d(np.asarray(y, float))
    lam = math.log1p(delta)
    lo = np.full_like(y, -40.0)
    hi = np.full_like(y, 12.0)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        X = np.exp(mid)
        f = X / (1.0 + delta / np.expm1(np.minimum(lam * X, 700.0))) - y
        hi = np.where(f > 0, mid, hi)
        lo = np.where(f > 0, lo, mid)
    X = np.exp(0.5 * (lo + hi))
    return 1.0 + delta / np.expm1(np.minimum(lam * X, 700.0))


def law_g(gN, a0=A0):
    """The algebraic relation g = nu(g_N/a0) g_N (exact in spherical symmetry)."""
    gN = np.asarray(gN, float)
    return nu_law(np.maximum(gN, 1e-40) / a0) * gN


def newtonian_of_total(g_tot, a0=A0):
    """The inverse of the algebraic relation: the Newtonian field whose boosted value is g_tot."""
    g_tot = np.atleast_1d(np.asarray(g_tot, float))
    lo = np.log(np.maximum(g_tot, 1e-60)) - 40.0
    hi = np.log(np.maximum(g_tot, 1e-60))
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        f = law_g(np.exp(mid), a0) - g_tot
        hi = np.where(f > 0, mid, hi)
        lo = np.where(f > 0, lo, mid)
    return np.exp(0.5 * (lo + hi))


_XI, _WXI = np.polynomial.legendre.leggauss(96)


def qumond_monopole(gN, eN, a0=A0):
    """The angle-averaged radial field of a radial internal Newtonian field gN in a uniform Newtonian external field
    eN, in quasi-linear MOND with the law's boost: (1/2) int nu(|gN r + eN z|/a0) (gN - eN xi) d xi."""
    gN = np.atleast_1d(np.asarray(gN, float))
    if eN <= 0:
        return law_g(gN, a0)
    out = np.zeros_like(gN)
    for x, w in zip(_XI, _WXI):
        mag = np.sqrt(gN * gN + eN * eN - 2.0 * gN * eN * x)
        out += w * nu_law(np.maximum(mag, 1e-40) / a0) * (gN - eN * x)
    return 0.5 * out


def internal_boost_unboosted_external(gN, e, a0=A0):
    """A body's field boosted with an unboosted ambient field of total value e in its drive. The drive is the total
    field, so the ambient field enters the argument of nu as its Newtonian equivalent eN, the field whose boosted
    value is e; the body's Newtonian field is boosted with nu read at |gN r + eN z|, and the uniform field adds no
    flux: (1/2) int nu(|gN r + eN z|/a0) gN d xi."""
    gN = np.atleast_1d(np.asarray(gN, float))
    if e <= 0:
        return law_g(gN, a0)
    eN = float(newtonian_of_total(np.array([e]), a0)[0])
    out = np.zeros_like(gN)
    for x, w in zip(_XI, _WXI):
        mag = np.sqrt(gN * gN + eN * eN - 2.0 * gN * eN * x)
        out += w * nu_law(np.maximum(mag, 1e-40) / a0) * gN
    return 0.5 * out


# ----------------------------------------------------------------------------------------------
# the pattern of the dark sessile mass under its cap, Paper II Eq. (10)
# ----------------------------------------------------------------------------------------------
CAP = float(os.environ.get('SESSILE_CAP', '1.0'))
_CAP_TABLE = {}


def _cap_table():
    if not _CAP_TABLE:
        import lensing_common as lens
        tpl = lens.Template(zs=np.array([0.0, 0.2, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 20.0, 100.0, 1100.0]), kmax=50.0)
        kgrid = np.geomspace(0.01, 400.0, 220)                      # h/Mpc
        kint = np.geomspace(1e-4, 50.0, 4000)
        P0 = tpl.P(np.zeros_like(kint), kint, nonlinear=False)
        d2 = kint ** 3 * P0 / (2.0 * math.pi ** 2)
        s0 = np.array([math.sqrt(float(np.trapezoid(d2 * np.exp(-2.0 * (kint / kc) ** 2), np.log(kint))))
                       for kc in kgrid])
        _CAP_TABLE.update(tpl=tpl, k=kgrid, s0=s0)
    return _CAP_TABLE


def cap_sigma(k_h, z):
    """sigma_W(z, k): the rms linear contrast of the Planck fit's matter field under the Gaussian window
    exp(-k'^2/k^2), for comoving k in h/Mpc."""
    t = _cap_table()
    k_h = np.asarray(k_h, float)
    z = np.asarray(z, float)
    # the growth on the redshifts' own shape, a scalar or a row, which then broadcasts over the wavenumbers
    g = t['tpl'].growth(np.minimum(z, t['tpl'].zmax).ravel()).reshape(z.shape)
    return np.interp(np.log(np.clip(k_h, t['k'][0], t['k'][-1])), np.log(t['k']), t['s0']) * g


def cap_transfer(k_h, z, cap=None):
    """T_cap(k, z) of Paper II Eq. (10) for comoving k in h/Mpc and redshift z, a scalar or an array that broadcasts
    with k; the cap is SESSILE_CAP unless one is given."""
    cap = CAP if cap is None else cap
    return np.minimum(1.0, cap / np.maximum(cap_sigma(k_h, z), 1e-30))


def pattern_transfer(k_h, z):
    """The transfer of the dark sessile mass's linear pattern at comoving k (h/Mpc) and redshift z: the cap."""
    return cap_transfer(k_h, z)


def pattern_label():
    """One line that states the pattern of the dark sessile mass in a results file."""
    return f'the pattern of the dark sessile mass under a cap of {CAP:g} on its contrast, with none gathered round a body'


# ----------------------------------------------------------------------------------------------
# halo-model pieces
# ----------------------------------------------------------------------------------------------
def moster_mstar(Mh, z):
    """Moster, Naab & White (2013) stellar-to-halo mass relation, M200c in Msun."""
    a = z / (1.0 + z)
    M1 = 10 ** (11.590 + 1.195 * a)
    N = 0.0351 - 0.0247 * a
    beta = 1.376 - 0.826 * a
    gamma = 0.608 + 0.329 * a
    return 2.0 * N * Mh / ((Mh / M1) ** (-beta) + (Mh / M1) ** gamma)


def moster_halo(mstar, z):
    """The halo mass M200c (Msun) of the Moster relation for a stellar mass, by bisection."""
    lo, hi = 9.0, 16.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if moster_mstar(10 ** mid, z) > mstar:
            hi = mid
        else:
            lo = mid
    return 10 ** (0.5 * (lo + hi))


def duffy_c200(M200, z, h=0.70):
    """Duffy et al. (2008) NFW concentration, full sample, M200c."""
    return 5.71 * (M200 / (2e12 / h)) ** (-0.084) * (1.0 + z) ** (-0.47)


def rho_crit_phys(z, h=0.70, om=0.30):
    """Critical density at z (Msun/Mpc^3, physical) for a flat background of matter and a cosmological constant."""
    E2 = om * (1 + z) ** 3 + (1 - om)
    return RHO_CRIT0_H2 * h * h * E2


def nfw_params(M200, z, c=None, h=0.70, om=0.30):
    """r200c (Mpc), the concentration and the scale radius of an NFW halo of mass M200c."""
    rc = rho_crit_phys(z, h, om)
    r200 = (3.0 * M200 / (4.0 * math.pi * 200.0 * rc)) ** (1.0 / 3.0)
    c = duffy_c200(M200, z, h) if c is None else c
    return r200, c, r200 / c


def nfw_uk(k, r200, c):
    """Fourier transform (normalized to 1 at k = 0) of an NFW profile truncated at r200; k in 1/Mpc."""
    k = np.atleast_1d(np.asarray(k, float))
    rs = r200 / c
    x = k * rs
    si1, ci1 = special.sici((1.0 + c) * x)
    si0, ci0 = special.sici(x)
    norm = math.log1p(c) - c / (1.0 + c)
    u = (np.sin(x) * (si1 - si0) - np.sin(c * x) / ((1.0 + c) * x) + np.cos(x) * (ci1 - ci0)) / norm
    u[k <= 0] = 1.0
    return u


def nfw_mass(r, M200, r200, c):
    """Enclosed mass of an NFW halo truncated at r200 (Msun)."""
    r = np.asarray(r, float)
    rs = r200 / c
    m = lambda x: np.log1p(x) - x / (1.0 + x)
    return M200 * m(np.minimum(r, r200) / rs) / m(c)


def tinker_bias(nu_peak, Delta=200.0):
    """Tinker et al. (2010) halo bias, Table 2 parameters."""
    y = math.log10(Delta)
    A = 1.0 + 0.24 * y * math.exp(-(4.0 / y) ** 4)
    a = 0.44 * y - 0.88
    B = 0.183
    b = 1.5
    C = 0.019 + 0.107 * y + 0.19 * math.exp(-(4.0 / y) ** 4)
    c = 2.4
    dc = 1.686
    return 1.0 - A * nu_peak ** a / (nu_peak ** a + dc ** a) + B * nu_peak ** b + C * nu_peak ** c


class LinearPower:
    """The linear matter power of the Planck 2018 fit (lensing_common.Template), comoving h units, at one redshift."""

    def __init__(self, z):
        import lensing_common as lens
        self.z = z
        self.tpl = lens.Template(zs=np.unique(np.array([0.0, z, z + 0.05, 0.5, 1.0])), kmax=50.0)
        self.k = np.geomspace(1e-4, 4e2, 6000)          # h/Mpc
        self.P = self.tpl.P(np.full_like(self.k, z), self.k, nonlinear=False)   # (Mpc/h)^3
        self.h = self.tpl.h

    def sigma(self, R):
        """sigma(R) for a top-hat of comoving radius R (Mpc/h)."""
        x = self.k * R
        W = 3.0 * (np.sin(x) - x * np.cos(x)) / x ** 3
        I = np.trapezoid(self.P * W * W * self.k ** 3, np.log(self.k)) / (2.0 * math.pi ** 2)
        return math.sqrt(I)


def standard_pattern_mass(r_phys, Mh, z, lp, standard=False, A=A_PATTERN, fb=FB, f2h=1.0, h_halo=0.70, om_halo=0.30,
                          c=None, with_bias=False):
    """The enclosed Newtonian masses (Msun) round a lens of halo mass Mh (M200c, Msun) at redshift z, within the
    physical radii r_phys (Mpc), in three terms (M_1h, M_2h, M_b2h):
      the dark mass's one-halo term     (1 - fb) A [T * NFW],
      the dark mass's two-halo term     (1 - fb) A f2h b rho_m [T * xi_lin],
      the baryons' two-halo term        fb f2h b rho_m xi_lin, the baryons outside the lens on the linear field.
    With standard=False the dark mass is the dark sessile mass under its cap, T = T_cap of Eq. (10), which has no
    one-halo term since none is gathered round a body. With standard=True it is the standard model's halo, an NFW halo
    of the Duffy concentration (or c) in the cosmology (h_halo, om_halo) of the lens data, with T = 1. b is the
    Tinker bias of the halo at the background's mean matter density. With with_bias=True the bias is returned as a
    fourth value."""
    kphys = np.geomspace(1e-3, 3e3, 20000)                  # 1/Mpc physical
    if standard:
        r200, cc, rs = nfw_params(Mh, z, c=c, h=h_halo, om=om_halo)
        uk = nfw_uk(kphys, r200, cc)
        M_1h = _mass_k(r_phys, kphys, (1.0 - fb) * A * Mh * uk)
    else:
        M_1h = np.zeros(np.atleast_1d(np.asarray(r_phys, float)).size)
    # two-halo: the excess density rho_m b xi(r), worked in comoving Mpc/h and converted
    R_lag = (3.0 * Mh * lp.h / (4.0 * math.pi * RHO_CRIT0_H2 * OM)) ** (1.0 / 3.0)   # Mpc/h
    nu_peak = 1.686 / lp.sigma(R_lag)
    b = tinker_bias(nu_peak)
    rhom_com_h = RHO_CRIT0_H2 * OM                            # h^2 Msun / Mpc^3
    # rho~(k) in comoving Mpc/h: rho_m b P(k) T(k), units Msun/h
    r_com_h = np.asarray(r_phys) * (1.0 + z) * lp.h
    rho_k = (1.0 - fb) * A * f2h * b * rhom_com_h * lp.P
    if not standard:
        rho_k = rho_k * pattern_transfer(lp.k, z)
    rho_k_b = fb * f2h * b * rhom_com_h * lp.P
    M_2h = _mass_k(r_com_h, lp.k, rho_k) / lp.h
    M_b2h = _mass_k(r_com_h, lp.k, rho_k_b) / lp.h
    if with_bias:
        return M_1h, M_2h, M_b2h, b
    return M_1h, M_2h, M_b2h


def _mass_k(r, k, rho_k):
    """M(<r) = (2/pi) int dk rho~(k) (sin kr - kr cos kr)/k. On a log grid dk/k = dln k, so the sum is
    (2/pi) sum_i w_i rho~(k_i) (sin x_i - x_i cos x_i) with x_i = k_i r and w_i the ln-k weights.
    Units follow the inputs: r and 1/k alike, rho~ in mass units."""
    r = np.atleast_1d(np.asarray(r, float))
    lk = np.log(k)
    w = np.empty_like(k)
    w[1:-1] = 0.5 * (lk[2:] - lk[:-2])
    w[0] = 0.5 * (lk[1] - lk[0])
    w[-1] = 0.5 * (lk[-1] - lk[-2])
    out = np.empty(r.size)
    for i, rr in enumerate(r):
        x = k * rr
        out[i] = (2.0 / math.pi) * np.sum(rho_k * (np.sin(x) - x * np.cos(x)) * w)
    return out


# ----------------------------------------------------------------------------------------------
# projection of a spherical enclosed-mass profile to the excess surface density
# ----------------------------------------------------------------------------------------------
_T, _WT = np.polynomial.legendre.leggauss(200)


def esd_from_mass(R, r_grid, M_grid, M_point=0.0):
    """Excess surface density Delta Sigma(R) (Msun/Mpc^2) of a spherical distribution with enclosed
    mass M(<r) tabulated on a log grid r_grid (Mpc), plus a central point mass. Uses r = R cosh t, in
    which a shell at r > R puts the fraction 1 - sqrt(1 - R^2/r^2) = 1 - tanh t inside the cylinder:
      Sigma(R)   = (1/(2 pi R)) int_0^inf m'(R cosh t)/cosh t dt,
      Mcyl(<R)   = M(<R) + int_0^inf m'(R cosh t) (1 - tanh t) R sinh t dt."""
    R = np.atleast_1d(np.asarray(R, float))
    lr = np.log(r_grid)
    dMdlnr = np.gradient(M_grid, lr)
    mprime = lambda r: np.interp(np.log(r), lr, dMdlnr, left=0.0, right=0.0) / r
    tmax = np.arccosh(r_grid[-1] / R)
    out = np.empty(R.size)
    for i, Ri in enumerate(R):
        t = 0.5 * tmax[i] * (_T + 1.0)
        wt = 0.5 * tmax[i] * _WT
        rr = Ri * np.cosh(t)
        mp = mprime(rr)
        Sig = np.sum(wt * mp / np.cosh(t)) / (2.0 * math.pi * Ri)
        one_minus_tanh = 2.0 / (1.0 + np.exp(2.0 * t))        # 1 - tanh t without cancellation
        Mcyl = np.interp(math.log(Ri), lr, M_grid) + np.sum(wt * mp * one_minus_tanh * Ri * np.sinh(t))
        out[i] = (Mcyl + M_point) / (math.pi * Ri * Ri) - Sig
    return out


def banner():
    """One line that states the working pair, for the head of a results file."""
    lam = math.log1p(DELTA_FV)
    deep = DELTA_FV / lam
    return (f'the working pair: free volume delta_fv = {DELTA_FV}, scale a0 = {A0:.4e} m/s^2; lambda = {lam:.5f}, '
            f'deep-regime factor delta_fv/lambda = {deep:.4f}, deep normalization a0 delta_fv/lambda = {A0 * deep:.4e} m/s^2')


def dump(path, obj):
    """Write obj as JSON (arrays as lists) with LF line endings."""
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
