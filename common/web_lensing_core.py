"""The machinery of the lensing window of the web: CAMB runs, Limber integrals, the lensing likelihoods and the boost
of the baryons' field of structure.

web/lensing_window.py asks how large a boost nu of the lensing potential sourced by the baryons the measured lensing
of the microwave background and the cosmic shear require, if the gravitating mass beyond the baryons were smooth
(Paper II §4.2). This module holds the parts it uses, and the lensing likelihoods that samples.Web and
accounts/mond_lenses_groups_clusters.py use:

  * CAMB runs of the Planck 2018 best fit (Planck Collaboration 2020, A&A 641, A6, Table 1, Plik column) and its
    variants, evaluated on fixed grids so that worker processes can return plain arrays;
  * the flat background of matter and a cosmological constant at the Planck 2018 matter density, without radiation;
  * Limber integrals for the lensing convergence of the microwave background and for cosmic shear, with an effective
    density parameter Omega_eff(k, z) that carries the boost;
  * the Planck 2018 and ACT DR6 lensing bandpower likelihoods;
  * MOND's simple and standard interpolation functions and the law's boost as a function of the Newtonian field;
  * the Newtonian peculiar acceleration of a linear field, per logarithmic interval of wavenumber and as an rms.

Units: distances in Mpc, wavenumbers in 1/Mpc, P(k) in Mpc^3, H0 in 1/Mpc (c = 1) inside the Limber integrals, SI for
accelerations.
"""
import hashlib
import os
import sys

import numpy as np
from scipy.interpolate import RectBivariateSpline, CubicSpline
from scipy.integrate import cumulative_trapezoid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import planck2018_background as bg  # noqa: E402

C_KMS = 299792.458                 # speed of light, km/s
MPC_M = 3.0856775814913673e22      # metres per megaparsec
YR_S = 365.25 * 86400.0            # seconds per Julian year
A_MOND = 1.2e-10                   # MOND's acceleration scale, m s^-2, the unit of the ambient fields

# Planck 2018 best fit, TT,TE,EE+lowE+lensing, Plik column of Table 1 of
# Planck Collaboration VI (2020), A&A 641, A6.  One massive neutrino, 0.06 eV.
PBF = dict(H0=67.32, ombh2=0.022383, omch2=0.12011, tau=0.0543,
           lnAs=3.0448, ns=0.96605, mnu=0.06)
PBF_TABLE = dict(sigma8=0.8120, S8=0.8331, Om=0.3158)

OM_MODEL = bg.OM_P18               # the matter density of the Planck 2018 background (planck2018_background.py)


# --------------------------------------------------------------------------
# grids
# --------------------------------------------------------------------------
def default_z_grid():
    """Redshifts at which CAMB tabulates P(k, z): dense below 10, sparse to 1100."""
    z1 = np.linspace(0.0, 2.0, 41)
    z2 = np.linspace(2.1, 10.0, 40)
    z3 = np.array([11.0, 12.5, 14.0, 16.0, 18.0, 20.0, 23.0, 26.0, 30.0, 35.0,
                   40.0, 50.0, 60.0, 75.0, 90.0, 110.0, 140.0, 180.0, 230.0,
                   300.0, 400.0, 520.0, 680.0, 880.0, 1100.0])
    return np.concatenate([z1, z2, z3])


def default_k_grid():
    return np.geomspace(1.0e-4, 50.0, 420)


# --------------------------------------------------------------------------
# CAMB worker: returns only numpy arrays so that it can run in a process pool
# --------------------------------------------------------------------------
def _make_pars(cosmo, As, halofit, logT_AGN, lmax, kmax, zs):
    import camb
    from camb import model
    p = camb.CAMBparams()
    p.set_cosmology(H0=cosmo['H0'], ombh2=cosmo['ombh2'], omch2=cosmo['omch2'],
                    mnu=cosmo.get('mnu', 0.06), omk=0.0, tau=cosmo.get('tau', 0.0543))
    p.InitPower.set_params(As=As, ns=cosmo['ns'])
    if lmax:
        p.set_for_lmax(lmax, lens_potential_accuracy=4)
        p.NonLinear = model.NonLinear_both
    else:
        p.WantCls = False
        p.DoLensing = False
        p.NonLinear = model.NonLinear_pk
    if halofit == 'mead2020_feedback':
        p.NonLinearModel.set_params(halofit_version='mead2020_feedback',
                                    HMCode_logT_AGN=logT_AGN)
    else:
        p.NonLinearModel.set_params(halofit_version=halofit)
    if zs is not None:
        p.set_matter_power(redshifts=list(np.sort(zs)[::-1]), kmax=kmax, nonlinear=True)
    return p


def camb_worker(spec):
    """Run CAMB for one cosmology.

    spec keys: name, cosmo (dict like PBF), sigma8 (optional target, sets A_s),
    halofit, logT_AGN, lmax (lensing Cls wanted if set), want_weyl, want_tot.
    """
    import camb
    from camb import model
    cosmo = spec['cosmo']
    As = np.exp(cosmo['lnAs']) * 1.0e-10
    zs = default_z_grid()
    ks = default_k_grid()
    kmax = 60.0
    if spec.get('sigma8') is not None:
        p0 = _make_pars(cosmo, As, 'takahashi', None, None, 10.0, [0.0])
        p0.NonLinear = model.NonLinear_none
        r0 = camb.get_results(p0)
        As = As * (spec['sigma8'] / r0.get_sigma8_0()) ** 2
    p = _make_pars(cosmo, As, spec.get('halofit', 'takahashi'), spec.get('logT_AGN'),
                   spec.get('lmax'), kmax, zs)
    res = camb.get_results(p)
    out = dict(name=spec['name'], zs=zs, ks=ks, As=As)
    out['sigma8'] = float(res.get_sigma8_0())
    out['Om'] = float((res.get_Omega('cdm', 0) + res.get_Omega('baryon', 0)
                       + res.get_Omega('nu', 0)))
    out['Ob'] = float(res.get_Omega('baryon', 0))
    out['h'] = cosmo['H0'] / 100.0

    def grid(nonlinear, var):
        PK = res.get_matter_power_interpolator(nonlinear=nonlinear, var1=var, var2=var,
                                               hubble_units=False, k_hunit=False,
                                               extrap_kmax=1.0e3, silent=True)
        return PK.P(zs, ks)

    out['Pnl_nonu'] = grid(True, 'delta_nonu')
    out['Plin_nonu'] = grid(False, 'delta_nonu')
    if spec.get('want_tot'):
        out['Pnl_tot'] = grid(True, 'delta_tot')
    if spec.get('want_weyl'):
        out['Pnl_weyl'] = grid(True, 'Weyl')
    if spec.get('lmax'):
        cl = res.get_lens_potential_cls(lmax=spec['lmax'])   # [L(L+1)]^2 C^pp / 2pi
        out['clpp_camb'] = cl[:, 0].copy()
        chistar = res.conformal_time(0) - res.tau_maxvis
        out['chistar'] = float(chistar)
        zz = np.concatenate([np.linspace(0, 10, 2001)[1:], np.geomspace(10.01, 1100, 600)])
        out['bg_z'] = zz
        out['bg_chi'] = res.comoving_radial_distance(zz)
        out['zstar'] = float(res.get_derived_params()['zstar'])
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# power-spectrum interpolation
# --------------------------------------------------------------------------
class PowerGrid:
    """log-log bicubic interpolation of a P(z, k) table, zero outside the k range.

    Beyond the last tabulated redshift the table is continued as (1+z)^zpow,
    the matter-era scaling: zpow = -2 for a power spectrum, +1 for the
    peculiar acceleration of a linear mode.
    """

    def __init__(self, zs, ks, P, zpow=-2.0):
        self.zs, self.ks = zs, ks
        self.zmax = zs[-1]
        self.zpow = zpow
        self.lk0, self.lk1 = np.log(ks[0]), np.log(ks[-1])
        self.spl = RectBivariateSpline(zs, np.log(ks), np.log(np.maximum(P, 1e-300)),
                                       kx=3, ky=3)

    def __call__(self, z, k):
        z = np.asarray(z, float)
        k = np.asarray(k, float)
        lk = np.log(np.clip(k, 1e-300, None))
        zb = np.broadcast_to(z, lk.shape)
        zc = np.minimum(zb, self.zmax)
        val = np.exp(self.spl.ev(zc, lk))
        val = val * ((1.0 + zb) / (1.0 + zc)) ** self.zpow
        return np.where((lk >= self.lk0) & (lk <= self.lk1), val, 0.0)


# --------------------------------------------------------------------------
# backgrounds
# --------------------------------------------------------------------------
class Background:
    """Flat background given by tabulated chi(z) in Mpc."""

    def __init__(self, z, chi, H0_kms, label=''):
        self.z = np.asarray(z)
        self.chi = np.asarray(chi)
        self.H0 = H0_kms / C_KMS          # 1/Mpc
        self.label = label
        self._z_of_chi = CubicSpline(self.chi, self.z)
        self._chi_of_z = CubicSpline(self.z, self.chi)

    def z_of_chi(self, chi):
        return self._z_of_chi(chi)

    def chi_of_z(self, z):
        return self._chi_of_z(z)


def model_background(Om=OM_MODEL, H0_kms=PBF['H0'], zmax=3.0e5):
    """The flat background of matter and a cosmological constant, H^2/H0^2 = (1 - Om) + Om (1+z)^3, without
    radiation."""
    lnz = np.linspace(0.0, np.log1p(zmax), 400001)
    z = np.expm1(lnz)
    E = np.sqrt((1.0 - Om) + Om * (1.0 + z) ** 3)
    integrand = (1.0 + z) / E           # dchi/dlnz in units of c/H0
    chi = cumulative_trapezoid(integrand, lnz, initial=0.0) * (C_KMS / H0_kms)
    sel = np.r_[0, np.arange(1, z.size, 50), z.size - 1]
    lab = 'flat, Om=%.3f' % Om
    return Background(z[sel], chi[sel], H0_kms, lab)


# --------------------------------------------------------------------------
# Limber integrals
# --------------------------------------------------------------------------
def _chi_nodes(chi_max, n=2400):
    # denser near the observer; chi from ~1 Mpc to chi_max
    u = np.linspace(0.0, 1.0, n)
    chi = 1.0 + (chi_max - 1.0) * u ** 1.6
    return chi


def cmb_kappa_limber(Ls, bg, chistar, P, omega_eff, field_z_of_chi=None, n=2400):
    """Limber C_L^{kappa kappa} of the CMB lensing convergence.

    C_L^{phi phi} = 9 H0^4 / (L+1/2)^4  int dchi [(chistar-chi)/chistar]^2 (1+z)^2
                    Omega_eff(k,z)^2 P(k, z_f),  k = (L+1/2)/chi,
    C_L^{kk} = [L(L+1)]^2 C_L^{phi phi} / 4.

    bg       : background giving z(chi) for the kernel's (1+z) factor
    P        : PowerGrid of the density field that sources the potential
    omega_eff: callable (k, z) -> effective density parameter (array)
    field_z_of_chi: optional map chi -> redshift at which the field is read
                    (default: the background's z(chi))
    """
    chi = _chi_nodes(chistar, n)
    z = bg.z_of_chi(chi)
    zf = z if field_z_of_chi is None else field_z_of_chi(chi)
    w = ((chistar - chi) / chistar) ** 2 * (1.0 + z) ** 2
    out = np.empty(len(Ls))
    for i, L in enumerate(Ls):
        k = (L + 0.5) / chi
        integrand = w * omega_eff(k, z) ** 2 * P(zf, k)
        cpp = 9.0 * bg.H0 ** 4 / (L + 0.5) ** 4 * np.trapezoid(integrand, chi)
        out[i] = (L * (L + 1.0)) ** 2 / 4.0 * cpp
    return out


def cmb_kappa_limber_weyl(Ls, chi, z, chistar, Pweyl):
    """Limber C_L^{kk} from CAMB's Weyl-potential power (validation only)."""
    out = np.empty(len(Ls))
    win = ((chistar - chi) / (chi ** 2 * chistar)) ** 2
    for i, L in enumerate(Ls):
        k = (L + 0.5) / chi
        out[i] = np.trapezoid(win * Pweyl(z, k) / k ** 4, chi) * (L * (L + 1.0)) ** 2
    return out


def smail_nz(z, zmean, alpha=2.0, beta=1.5):
    """n(z) proportional to z^alpha exp[-(z/z0)^beta], z0 set by the mean."""
    from scipy.special import gamma
    z0 = zmean * gamma((alpha + 1) / beta) / gamma((alpha + 2) / beta)
    return z ** alpha * np.exp(-(z / z0) ** beta)


def shear_limber(ells, bg, P, omega_eff, zmean, zmax_src=4.0, n=1500):
    """Limber C_ell^{kk} of cosmic shear for a Smail source distribution."""
    chimax = bg.chi_of_z(zmax_src)
    chi = np.linspace(1.0, chimax, n)
    z = bg.z_of_chi(chi)
    dzdchi = np.gradient(z, chi)
    nchi = smail_nz(z, zmean) * dzdchi
    nchi /= np.trapezoid(nchi, chi)
    # g(chi) = int_chi^chimax dchi' n(chi') (chi'-chi)/chi'
    A = cumulative_trapezoid(nchi[::-1], chi[::-1], initial=0.0)[::-1] * -1.0
    B = cumulative_trapezoid((nchi / chi)[::-1], chi[::-1], initial=0.0)[::-1] * -1.0
    g = A - chi * B
    q = 1.5 * bg.H0 ** 2 * (1.0 + z) * chi * g      # Omega factored out
    out = np.empty(len(ells))
    for i, l in enumerate(ells):
        k = (l + 0.5) / chi
        out[i] = np.trapezoid(q ** 2 / chi ** 2 * omega_eff(k, z) ** 2 * P(z, k), chi)
    return out


# --------------------------------------------------------------------------
# lensing likelihoods
# --------------------------------------------------------------------------
class PlanckPR3Lensing:
    """Planck 2018 lensing, conservative 8 <= L <= 400, CMB-marginalized.

    Files in the cobaya format of planck_supp_data_and_covmats/lensing/2018.
    Bandpowers are binned [L(L+1)]^2 C_L^{pp}/2pi with the linear N1 correction
    M (C - C_fid) of the CMB-marginalized likelihood.
    """
    stem = 'smicadx12_Dec5_ftl_mv2_ndclpp_p_teb_consext8'

    def __init__(self, ddir):
        self.ddir = ddir
        bp = np.loadtxt(os.path.join(ddir, self.stem + '_bandpowers.dat'))
        self.Lmin, self.Lmax, self.Lav = bp[:, 1], bp[:, 2], bp[:, 3]
        self.data = bp[:, 4]
        self.err = bp[:, 5]
        self.Ahat_file = bp[:, 6]
        self.cov = np.loadtxt(os.path.join(ddir, self.stem + '_CMBmarged_cov.dat'))
        self.cinv = np.linalg.inv(self.cov)
        self.fidcorr = np.loadtxt(os.path.join(
            ddir, self.stem + '_CMBmarged_lensing_fiducial_correction.dat'))[:, 1]
        self.W = np.zeros((9, 3001))
        self.M = np.zeros((9, 3001))
        for b in range(9):
            w = np.loadtxt(os.path.join(ddir, 'win', 'window%d.dat' % (b + 1)))
            self.W[b, w[:, 0].astype(int)] = w[:, 1]
            m = np.loadtxt(os.path.join(ddir, 'lensdelta', 'window%d.dat' % (b + 1)))
            self.M[b, m[:, 0].astype(int)] = m[:, 1]
        self.files = [self.stem + s for s in ('_bandpowers.dat', '_CMBmarged_cov.dat',
                      '_CMBmarged_lensing_fiducial_correction.dat')]

    @staticmethod
    def pp_from_kk(L, ckk):
        return ckk * 2.0 / np.pi          # [L(L+1)]^2 C^pp / 2pi = (2/pi) C^kk

    def binned(self, ckk_full):
        """ckk_full: C_L^kk for L = 0..3000."""
        pp = self.pp_from_kk(None, ckk_full[:3001])
        return self.W @ pp + self.M @ pp - self.fidcorr

    def template(self, ckk_full):
        pp = self.pp_from_kk(None, ckk_full[:3001])
        return (self.W + self.M) @ pp

    def chi2(self, ckk_full):
        d = self.data - self.binned(ckk_full)
        return float(d @ self.cinv @ d)

    def amplitude(self, ckk_full):
        T = self.template(ckk_full)
        y = self.data + self.fidcorr
        F = T @ self.cinv @ T
        A = (T @ self.cinv @ y) / F
        return A, 1.0 / np.sqrt(F)


class ACTDR6Lensing:
    """ACT DR6 lensing bandpowers, baseline 40 < L < 763, lensing-only
    (CMB-marginalized covariance, no likelihood corrections), as in the variants
    act_baseline and actplanck_baseline of act_dr6_lenslike (v1.2 data)."""

    def __init__(self, ddir, with_planck=False):
        self.ddir = ddir
        start, end = 2, -6
        y = np.loadtxt(os.path.join(ddir, 'clkk_bandpowers_act.txt'))
        nb_tot = y.size
        B = np.loadtxt(os.path.join(ddir, 'binning_matrix_act.txt'))
        self.data = y[start:end].copy()
        self.B = B[start:end, :]
        self.files = ['clkk_bandpowers_act.txt', 'binning_matrix_act.txt']
        if with_planck:
            fcov = np.loadtxt(os.path.join(ddir, 'covmat_actplanck_cmbmarg.txt'))
            self.files += ['covmat_actplanck_cmbmarg.txt', 'clkk_bandpowers_planck.txt',
                           'binning_matrix_planck.txt']
        else:
            fcov = np.loadtxt(os.path.join(ddir, 'covmat_act_cmbmarg.txt'))
            self.files += ['covmat_act_cmbmarg.txt']
        sel = np.s_[nb_tot + end:nb_tot]
        cov = np.delete(np.delete(fcov, sel, 0), sel, 1)
        sel = np.s_[:start]
        cov = np.delete(np.delete(cov, sel, 0), sel, 1)
        if with_planck:
            yp = np.loadtxt(os.path.join(ddir, 'clkk_bandpowers_planck.txt'))
            Bp = np.loadtxt(os.path.join(ddir, 'binning_matrix_planck.txt'))
            self.data = np.append(self.data, yp)
            self.B = np.vstack([self.B, Bp])
            nsims = 400
        else:
            nsims = 796
        nb = self.data.size
        self.hartlap = (nsims - nb - 2.0) / (nsims - 1.0)
        self.cov = cov
        self.cinv = np.linalg.inv(cov) * self.hartlap
        self.nL = self.B.shape[1]
        Ls = np.arange(self.nL)
        self.Lcent = self.B @ Ls / self.B.sum(axis=1)

    def binned(self, ckk_full):
        return self.B @ ckk_full[:self.nL]

    def chi2(self, ckk_full):
        d = self.data - self.binned(ckk_full)
        return float(d @ self.cinv @ d)

    def amplitude(self, ckk_full):
        T = self.binned(ckk_full)
        F = T @ self.cinv @ T
        return (T @ self.cinv @ self.data) / F, 1.0 / np.sqrt(F)


# --------------------------------------------------------------------------
# MOND's interpolation functions and the law's boost
# --------------------------------------------------------------------------
def nu_simple(y):
    y = np.asarray(y, float)
    return 0.5 + np.sqrt(0.25 + 1.0 / y)


def nu_standard(y):
    y = np.asarray(y, float)
    return np.sqrt(0.5 + np.sqrt(0.25 + 1.0 / y ** 2))


def nu_law_of_newtonian(Y, delta):
    """The law's boost, Paper II Eq. (3), as a function of the Newtonian field Y in units of the law's scale:
    nu(X) = 1 + delta/(exp(lambda X) - 1), lambda = ln(1+delta), and Y = X/nu(X), solved by bisection in ln X."""
    Y = np.atleast_1d(np.asarray(Y, float))
    lam = np.log1p(delta)

    def Yof(X):
        return X / (1.0 + delta / np.expm1(lam * X))

    lo = np.full_like(Y, -40.0)
    hi = np.full_like(Y, 10.0)
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        f = Yof(np.exp(mid)) - Y
        hi = np.where(f > 0, mid, hi)
        lo = np.where(f > 0, lo, mid)
    X = np.exp(0.5 * (lo + hi))
    return 1.0 + delta / np.expm1(lam * X)


def log_slope(fn, y, eps=1e-4):
    """L = d ln nu / d ln y."""
    y = np.asarray(y, float)
    return (np.log(fn(y * (1 + eps))) - np.log(fn(y * (1 - eps)))) / (np.log1p(eps) - np.log1p(-eps))


def efe_power_factor(L):
    """Angle average of (1 + L mu^2)^2 for the QUMOND linear response in a
    uniform external field: 1 + 2L/3 + L^2/5."""
    return 1.0 + 2.0 * L / 3.0 + L ** 2 / 5.0


# --------------------------------------------------------------------------
# Newtonian peculiar accelerations of a linear field
# --------------------------------------------------------------------------
def accel_per_lnk(Omega, z, k, Plin, H0_kms):
    """Per-ln-k rms physical peculiar acceleration (m s^-2) of a component with
    density parameter Omega whose linear contrast has power Plin (Mpc^3) at
    comoving k (1/Mpc):  g = (3/2) H0^2 Omega (1+z)^2 Delta(k) / k."""
    H0s = H0_kms / (MPC_M / 1.0e3)        # 1/s
    Delta = np.sqrt(k ** 3 * Plin / (2.0 * np.pi ** 2))
    return 1.5 * H0s ** 2 * Omega * (1.0 + z) ** 2 * Delta / k * MPC_M


def accel_rms(Omega, z, ks, Plin_row, H0_kms, R=None):
    """3D rms peculiar acceleration (m s^-2) of the linear field, optionally
    smoothed with a top-hat of comoving radius R (Mpc)."""
    H0s = H0_kms / (MPC_M / 1.0e3)
    if R:
        x = ks * R
        W = 3.0 * (np.sin(x) - x * np.cos(x)) / x ** 3
    else:
        W = 1.0
    I = np.trapezoid(Plin_row * W ** 2 * ks, np.log(ks)) / (2.0 * np.pi ** 2)   # Mpc^2
    return 1.5 * H0s ** 2 * Omega * (1.0 + z) ** 2 * np.sqrt(I) * MPC_M
