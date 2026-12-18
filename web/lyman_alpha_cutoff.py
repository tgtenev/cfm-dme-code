r"""The Lyman-alpha forest's one-dimensional flux power against a pattern of the dark sessile mass that is smooth below a
comoving cutoff.

What it computes
    Paper II §4.3 tests in the forest whether the dark sessile mass grows and moves as Eq. (9) says, up to its cap. This
    script tests the alternative of a mass smooth on small scales: a pattern that follows the standard linear field at
    the papers' amplitude A = 1.00 (law_common.A_PATTERN) and passes through the Gaussian window
    W = exp(-k^2/k_c^2), with k_c fixed in comoving units at 0.5, 0.61 or 0.76 h/Mpc, or moving with redshift so that
    the windowed pattern's linear rms contrast stays at 0.8, 1.0 or 1.2. It computes the forest's one-dimensional flux
    power P1D(k_par, z) at z = 2.2 to 4.4 from the linear matter power, with the cutoff and without it (the standard
    model), maps both to the flux with one linear model, and fits both to the DESI DR1 measurement with the same
    nuisance parameters, so that the comparison tests the shape that no nuisance parameter absorbs. It supports
    Paper II §4.3: a mass smooth below a comoving cutoff of 0.5 to 0.76 h/Mpc fails by more than 10^5 in chi2, and the
    standard model's chi2 of 925.3 on 755 points; lyman_alpha.py runs the capped pattern with the same machinery.

    The window acts on the dark sessile mass's share of the matter. The forest traces the gas, and the field
    X(k, z) delta_lin that it traces is set by one of four treatments of the baryons:
      B0  the gas holds the standard field, X = 1, read literally for the gas; its forest is the standard model's
          exactly, so the forest cannot see the cutoff. It is stated and not fitted.
      B1  the forest traces the total matter, with the dark sessile mass's share windowed and the baryons' share
          unwindowed, X = f_b + (1 - f_b) A W.
      B2  the gas falls in the potential of the matter, unboosted outside the binding radii of bodies. With the dark
          sessile mass held at A W delta_lin, the forced solution of the linear equation of the gas is X = A W; the
          part of a standard gas contrast set at z_i that the dark sessile mass does not support then decays as the
          gas's own growth allows, X = A W + (1 - A W) R(z; z_i), with R from the growth under the baryons' gravity
          alone in the matter era (an estimate; z_i = 1100, the standard origin of the microwave background, and 30
          and 10 for a later start).
      B0v an intermediate case: the gas's density holds the standard field as in B0, while its peculiar
          velocities, which enter the redshift-space term, are those that the matter of B1 drives.

    The flux model is linear (Kaiser) with a pressure smoothing of the gas and a thermal broadening:
        P_F(k, mu) = b_F^2 (X + beta_F mu^2 X_v)^2 P_lin(k) exp(-k^2 / k_s^2),   X_v = X except in B0v,
        P1D(k_par) = exp(-(k_v sigma_th)^2) (1 / 2 pi) int_{k_par}^inf k dk P_F(k, k_par / k),
    times the correlated Si III and Si II absorption that the measurement keeps, [1 + a^2 + 2 a cos(k_v v)],
    with v = 2270 and 5573 km/s, averaged over each k bin. Per redshift the nuisance parameters are b_F
    (profiled analytically), beta_F in [0, 5], k_s in [0.3, 300] h/Mpc, sigma_th in [0, 60] km/s and the
    two silicon amplitudes in [-0.3, 0.3], fitted alike for every model from 27 starting points.

Inputs
    The DESI DR1 measurement by the optimal (QMLE) estimator, Karacayli et al. 2025 (arXiv:2505.07974),
    from Zenodo (doi:10.5281/zenodo.16943723), kept as fetched in desi-dr1-p1d-qmle-2026-11-22/data_points.tar
    under the data folder given as the first argument (default data/ at the repository root) and read in place
    (its SHA-256 is checked at each run, nothing is extracted). The baseline file has 12 redshift bins, 2.2 to 4.4, 85 k bins and
    the full covariance, statistical plus systematic; cov_diag_inflation.fits is the authors' diagonal
    term for a poor chi^2, used here in the baseline fits as they recommend; best_fit_arinyo.fits gives
    their k cuts and their own fit; the SNR > 3 file is a variant. The k cuts are the paper's:
    0.001 < k < 0.5 pi / R_z s/km, with R_z = c 0.8 A / ((1 + z) 1215.67 A).
    The linear matter power of the Planck 2018 template (lensing_common.Template, CAMB 2.0.5), and the model's
    background, flat with the Planck 2018 matter density (lensing_common.OM_MODEL), for the conversion
    k_v = k / q(z), q = 100 E(z) / (1 + z) km/s per Mpc/h; a variant takes the template's own CAMB background.
    The baryons' share of the matter is that of Planck 2018, f_b = Omega_b / Omega_m.

Output: web/lyman_alpha_cutoff-results.txt, also printed.
Command, from the repository root (about eight minutes on 4 workers):
    python -I -B web/lyman_alpha_cutoff.py data [--workers N]
N worker processes share the 124 fits (8 by default). Needs numpy, scipy, astropy and camb.

Numerics: 5 points per k bin, 1000 points of the k integral uniform in ln k up to 400 h/Mpc (a limit of
2000 h/Mpc moved Delta chi2 by at most 0.03 in a test), the pressure smoothing interpolated on a grid of
61 values. Each redshift is fitted alone on its block of the covariance, then all redshifts together on
the full covariance, whose terms between redshifts the blocks omit.
"""
import hashlib
import io
import math
import os
import sys
import tarfile
import time

import numpy as np
from scipy import special
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, nnls

sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
import lensing_common as rb  # noqa: E402
import law_common  # noqa: E402
import runs  # noqa: E402

_ARGS = list(sys.argv[1:])
WORKERS = 8
if '--workers' in _ARGS:
    _i = _ARGS.index('--workers')
    WORKERS = int(_ARGS[_i + 1])
    del _ARGS[_i:_i + 2]
DATA = _ARGS[0] if _ARGS and not _ARGS[0].startswith('-') else runs.DATA
FOLDER = 'desi-dr1-p1d-qmle-2026-11-22'
TAR = os.path.join(DATA, FOLDER, 'data_points.tar')
TAR_SHA256 = '07cd613944a7ee18af7b2e2044c08a48df5e4354a1e1ccd1e2f457ff0e89ade8'
BASELINE = 'desi_y1_baseline_p1d_sb1subt_qmle_power_estimate_contcorr_v3.fits'
SNR3 = 'desi_y1_snr3_p1d_sb1subt_qmle_power_estimate_contcorr_v3.fits'
INFLATION = 'cov_diag_inflation.fits'
ARINYO = 'best_fit_arinyo.fits'
RESULTS = os.path.join(HERE, 'lyman_alpha_cutoff-results.txt')

C_KMS = 299792.458
LYA, SI3, SI2 = 1215.67, 1206.50, 1193.28          # Angstrom
V_SI3 = C_KMS * math.log(LYA / SI3)                 # 2270 km/s
V_SI2 = C_KMS * math.log(LYA / SI2)                 # 5573 km/s
DLAM_DESI = 0.8                                     # Angstrom, the measurement paper's resolution scale

# the inputs of the windowed pattern
FB = rb.FB                                          # the baryons' share of the matter, Planck 2018
A_CENTRAL = law_common.A_PATTERN                   # the pattern's amplitude, in units of the Planck fit's field
KC_FIXED = (0.50, 0.61, 0.76)                       # h/Mpc, comoving
CAPS = (0.8, 1.0, 1.2)                              # the windowed pattern's rms contrast held fixed
ZI_START = (1100.0, 30.0, 10.0)

# numerics
NSUB = 5                                            # points per k bin for the bin average
NU = 1000                                           # points of the k integral, uniform in ln k
JOINT_NFEV = 60                                     # iterations of the joint refinement
K_INT_MAX = 400.0                                   # h/Mpc
KS_GRID = np.geomspace(0.3, 300.0, 61)              # pressure-smoothing grid, h/Mpc
LO = np.array([0.0, math.log(0.3), 0.0, -0.3, -0.3])
HI = np.array([5.0, math.log(300.0), 60.0, 0.3, 0.3])
STARTS = [np.array([b, math.log(ks), s, 0.0, 0.0]) for b in (0.7, 1.5, 3.0) for ks in (2.0, 10.0, 50.0)
          for s in (5.0, 15.0, 30.0)]

_LOG = None


def out(s=''):
    print(s, flush=True)
    _LOG.write(s + '\n')
    _LOG.flush()


# ------------------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------------------
def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def tar_members(names):
    """Read members of the archive as fetched, in memory; nothing is written or extracted."""
    out_ = {}
    with tarfile.open(TAR, 'r:') as t:
        for n in names:
            m = t.getmember(n)
            if not m.isfile():
                raise ValueError(f'{n} is not a regular file')
            out_[n] = t.extractfile(m).read()
    return out_


def kmax_desi(z):
    """The measurement paper's upper cut, 0.5 pi / R_z, in s/km."""
    Rz = C_KMS * DLAM_DESI / ((1.0 + z) * LYA)
    return 0.5 * math.pi / Rz


class Measurement:
    """The DESI DR1 P1D of one file: per redshift the selected bins, data and covariance blocks."""

    def __init__(self, raw, infl_raw=None, zmax=None):
        from astropy.io import fits
        hd = fits.open(io.BytesIO(raw))
        d = hd['P1D_BLIND'].data
        self.z = np.array(d['Z'], float)
        self.k = np.array(d['K'], float)
        self.k1 = np.array(d['K1'], float)
        self.k2 = np.array(d['K2'], float)
        self.p = np.array(d['PLYA'], float)
        self.e = np.array(d['E_PK'], float)
        self.cov = np.array(hd['COVARIANCE'].data, float)
        self.cov_stat = np.array(hd['COVARIANCE_STAT'].data, float)
        self.cov_syst = np.array(hd['COVARIANCE_SYST'].data, float)
        self.blinding = hd['P1D_BLIND'].header.get('BLINDING', '')
        self.infl = None
        if infl_raw is not None:
            self.infl = np.array(fits.open(io.BytesIO(infl_raw))[0].data, float)
        zs = np.unique(np.round(self.z, 3))
        if zmax is not None:
            zs = zs[zs <= zmax + 1e-6]
        self.zs = zs
        self.sel = {}
        for zz in zs:
            s = np.isclose(self.z, zz) & (self.k > 1e-3) & (self.k < kmax_desi(zz))
            self.sel[float(zz)] = np.where(s)[0]
        self.all_idx = np.concatenate([self.sel[float(zz)] for zz in zs])

    def block(self, zz, inflate):
        i = self.sel[float(zz)]
        C = self.cov[np.ix_(i, i)].copy()
        if inflate:
            C[np.diag_indices_from(C)] += self.infl[i]
        return C

    def full(self, inflate):
        i = self.all_idx
        C = self.cov[np.ix_(i, i)].copy()
        if inflate:
            C[np.diag_indices_from(C)] += self.infl[i]
        return C


# ------------------------------------------------------------------------------------------------
# cosmology, the cutoff and the treatments of the baryons
# ------------------------------------------------------------------------------------------------
class Cosmo:
    def __init__(self, zs):
        self.tpl = rb.Template(zs=np.unique(np.concatenate([[0.0, 0.2, 2.0], np.asarray(zs, float)])),
                               kmax=100.0)
        self.geom = rb.ModelGeometry(om=rb.OM_MODEL)
        self.h = self.tpl.h

    def PL(self, z, k):
        return self.tpl.P(np.full_like(k, z), k, nonlinear=False)

    def q(self, z):
        """km/s per Mpc/h at redshift z on the model's background."""
        return 100.0 * float(self.geom.E(z)) / (1.0 + z)

    def sigma_windowed(self, z, kc, kmax=50.0, n=4000):
        """rms linear contrast of the Gaussian-windowed standard pattern."""
        k = np.geomspace(1e-4, kmax, n)
        P = self.PL(z, k)
        W2 = np.exp(-2.0 * (k / kc) ** 2)
        return math.sqrt(float(np.trapezoid(k ** 3 * P / (2.0 * math.pi ** 2) * W2, np.log(k))))

    def kc_of_contrast(self, z, cap, kmax=50.0, lo=0.05, hi=30.0):
        if self.sigma_windowed(z, hi, kmax) < cap:
            return float('inf')
        for _ in range(60):
            mid = math.sqrt(lo * hi)
            if self.sigma_windowed(z, mid, kmax) > cap:
                hi = mid
            else:
                lo = mid
        return math.sqrt(lo * hi)


def remnant(z, zi, fb=FB):
    """R(z; z_i): the share of a gas contrast set at z_i that survives, relative to the standard growth,
    when only the baryons' own gravity acts on it (matter era, Einstein-de Sitter growth)."""
    if zi is None or zi <= z:
        return 0.0 if zi is None else 1.0
    s = math.sqrt(1.0 + 24.0 * fb)
    pp, pm = (-1.0 + s) / 4.0, (-1.0 - s) / 4.0
    cp = (1.0 - pm) / (pp - pm)
    cm = 1.0 - cp
    x = (1.0 + zi) / (1.0 + z)
    return cp * x ** (pp - 1.0) + cm * x ** (pm - 1.0)


def field_factor(treatment, k, kc, A, R=0.0):
    """(X, X_v): the density that the forest traces and the field whose velocities enter its redshift-space
    term, in units of the standard linear contrast."""
    if treatment == 'std':
        one = np.ones_like(k)
        return one, one
    W = np.exp(-(k / kc) ** 2) if np.isfinite(kc) else np.ones_like(k)
    matter = FB + (1.0 - FB) * A * W
    if treatment == 'B1':
        return matter, matter
    if treatment == 'B2':
        X = A * W + (1.0 - A * W) * R
        return X, X
    if treatment == 'B0v':
        return np.ones_like(k), matter
    raise ValueError(treatment)


# ------------------------------------------------------------------------------------------------
# the one-dimensional integral and the flux model
# ------------------------------------------------------------------------------------------------
class Bins:
    """The sub-bin points of one redshift's selected k bins and the grid of the k integral."""

    def __init__(self, cosmo, z, k1, k2):
        self.z = z
        frac = (np.arange(NSUB) + 0.5) / NSUB
        self.kv = k1[:, None] + frac[None, :] * (k2 - k1)[:, None]            # s/km, (nbin, NSUB)
        self.q = cosmo.q(z)
        self.kpar = self.kv.ravel() * self.q                                   # h/Mpc
        umax = np.log(K_INT_MAX / self.kpar)
        t = np.linspace(0.0, 1.0, NU)
        self.u = umax[:, None] * t[None, :]
        self.k = self.kpar[:, None] * np.exp(self.u)
        du = umax / (NU - 1)
        w = np.ones(NU)
        w[0] = w[-1] = 0.5
        self.w = du[:, None] * w[None, :]
        self.mu2 = np.exp(-2.0 * self.u)
        self.PL = cosmo.PL(z, self.k)
        del self.u

    def spline(self, XX):
        """ln of the integrals I_0 = int k^2 P X^2 S du, I_2 = int k^2 P X X_v mu^2 S du and
        I_4 = int k^2 P X_v^2 mu^4 S du, with S = exp(-k^2/k_s^2), on the k_s grid, as a cubic spline in
        ln k_s. XX = (X, X_v)."""
        X, Xv = XX
        base = self.k ** 2 * self.PL * self.w
        b0 = base * X * X
        b2 = base * X * Xv * self.mu2
        b4 = base * Xv * Xv * self.mu2 * self.mu2
        I = np.empty((3, KS_GRID.size, self.kpar.size))
        for j, ks in enumerate(KS_GRID):
            S = np.exp(-(self.k / ks) ** 2)
            I[0, j] = (b0 * S).sum(1)
            I[1, j] = (b2 * S).sum(1)
            I[2, j] = (b4 * S).sum(1)
        return CubicSpline(np.log(KS_GRID), np.log(np.maximum(I, 1e-300)), axis=1)


def p1d_shape(theta, spl, bins):
    """P1D per unit b_F^2, km/s, averaged over each bin."""
    beta, lks, sig, a3, a2 = theta
    I = np.exp(spl(lks))
    p = (I[0] + 2.0 * beta * I[1] + beta * beta * I[2]) * (bins.q / (2.0 * math.pi))
    kv = bins.kv.ravel()
    p = p * np.exp(-(kv * sig) ** 2) * (1.0 + a3 * a3 + 2.0 * a3 * np.cos(kv * V_SI3)) \
        * (1.0 + a2 * a2 + 2.0 * a2 * np.cos(kv * V_SI2))
    return p.reshape(bins.kv.shape).mean(1)


def fit_one(spl, bins, d, Linv, hold=None):
    """Fit the nuisance parameters of one redshift, b_F^2 profiled; hold maps a parameter's index to a
    value held fixed (1: ln k_s, 2: sigma_th)."""
    hold = hold or {}
    free = [i for i in range(5) if i not in hold]
    wd = Linv @ d

    def full(x):
        th = np.empty(5)
        th[free] = x
        for i, v in hold.items():
            th[i] = v
        return th

    def resid(x):
        wT = Linv @ p1d_shape(full(x), spl, bins)
        b2 = max(float(wT @ wd) / float(wT @ wT), 0.0)
        return wd - b2 * wT

    starts = []
    for s in STARTS:
        x0 = s[free]
        if not any(np.allclose(x0, y) for y in starts):
            starts.append(x0)
    scale = np.array([0.5, 0.5, 5.0, 0.05, 0.05])[free]
    best = None
    for x0 in starts:
        try:
            r = least_squares(resid, x0, bounds=(LO[free], HI[free]), x_scale=scale,
                              method='trf', xtol=1e-10, ftol=1e-10, max_nfev=400)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    th = full(best.x)
    T = p1d_shape(th, spl, bins)
    wT = Linv @ T
    b2 = max(float(wT @ wd) / float(wT @ wT), 0.0)
    return dict(theta=th, b2=b2, model=b2 * T, shape=T, chi2=2.0 * best.cost)


# ------------------------------------------------------------------------------------------------
# a whole configuration: every redshift fitted, the full chi^2
# ------------------------------------------------------------------------------------------------
class Analysis:
    def __init__(self, cosmo, meas, inflate, bins=None):
        self.cosmo = cosmo
        self.meas = meas
        self.inflate = inflate
        self.zs = [float(z) for z in meas.zs]
        self.bins, self.d, self.Linv = {}, {}, {}
        for z in self.zs:
            i = meas.sel[z]
            if (bins is not None and z in bins and bins[z].kv.shape[0] == i.size
                    and np.allclose(bins[z].kv[:, 0], meas.k1[i] + 0.5 / NSUB * (meas.k2[i] - meas.k1[i]))):
                self.bins[z] = bins[z]
            else:
                self.bins[z] = Bins(cosmo, z, meas.k1[i], meas.k2[i])
            self.d[z] = meas.p[i]
            L = np.linalg.cholesky(meas.block(z, inflate))
            self.Linv[z] = np.linalg.inv(L)
        self.Cfull_inv = np.linalg.inv(meas.full(inflate))
        self.Lfull_inv = np.linalg.inv(np.linalg.cholesky(meas.full(inflate)))
        self.data = np.concatenate([self.d[z] for z in self.zs])
        self.off = np.concatenate([[0], np.cumsum([self.d[z].size for z in self.zs])])
        self.wd = self.Lfull_inv @ self.data
        self.n = int(meas.all_idx.size)

    def joint(self, res, free):
        """Refine every redshift's nuisance parameters together on the full covariance, whose terms between
        redshifts the per-redshift fits ignore; the b_F^2 of all redshifts are profiled by non-negative
        least squares. Starts from the per-redshift fits."""
        nz, nf = len(self.zs), len(free)
        base = {z: res[z]['theta'].copy() for z in self.zs}
        lo, hi = np.tile(LO[free], nz), np.tile(HI[free], nz)
        x0 = np.clip(np.concatenate([base[z][free] for z in self.zs]), lo, hi)
        cols = [self.Lfull_inv[:, self.off[j]:self.off[j + 1]] for j in range(nz)]

        def thetas(x):
            out_ = []
            for j, z in enumerate(self.zs):
                th = base[z].copy()
                th[free] = x[j * nf:(j + 1) * nf]
                out_.append(th)
            return out_

        def wdesign(x):
            WM = np.empty((self.n, nz))
            for j, (z, th) in enumerate(zip(self.zs, thetas(x))):
                WM[:, j] = cols[j] @ p1d_shape(th, res[z]['spl'], self.bins[z])
            return WM

        def resid(x):
            WM = wdesign(x)
            b2, _ = nnls(WM, self.wd)
            return self.wd - WM @ b2

        r = least_squares(resid, x0, bounds=(lo, hi), x_scale=np.tile(np.array([0.5, 0.5, 5.0, 0.05, 0.05])[free], nz),
                          method='trf', xtol=1e-8, ftol=1e-8, max_nfev=JOINT_NFEV)
        WM = wdesign(r.x)
        b2, _ = nnls(WM, self.wd)
        for j, (z, th) in enumerate(zip(self.zs, thetas(r.x))):
            T = p1d_shape(th, res[z]['spl'], self.bins[z])
            res[z]['theta'], res[z]['b2'], res[z]['model'] = th, float(b2[j]), float(b2[j]) * T
        return 2.0 * r.cost

    def run(self, treatment, kc_of_z, A=A_CENTRAL, zi=None, hold_from=None):
        """kc_of_z: dict z -> k_c (h/Mpc) or inf; zi: the starting epoch of B2's remnant (None: no remnant);
        hold_from: a result whose pressure smoothing and thermal broadening are held at each redshift."""
        res = {}
        for z in self.zs:
            b = self.bins[z]
            R = remnant(z, zi) if treatment == 'B2' else 0.0
            X = field_factor(treatment, b.k, kc_of_z[z], A, R)
            spl = b.spline(X)
            hold = None
            if hold_from is not None:
                th = hold_from['per_z'][z]['theta']
                hold = {1: float(th[1]), 2: float(th[2])}
            f = fit_one(spl, b, self.d[z], self.Linv[z], hold)
            f['spl'] = spl
            f['R'] = R
            res[z] = f
        model = np.concatenate([res[z]['model'] for z in self.zs])
        r = self.data - model
        chi2_perz_full = float(r @ self.Cfull_inv @ r)
        chi2_blocks = sum(res[z]['chi2'] for z in self.zs)
        free = [0, 3, 4] if hold_from is not None else [0, 1, 2, 3, 4]
        chi2_full = self.joint(res, free)
        return dict(per_z=res, chi2_full=chi2_full, chi2_blocks=chi2_blocks, chi2_perz_full=chi2_perz_full)


def nsigma(dchi2):
    """Gaussian-equivalent significance of a chi^2 difference for one parameter (the cutoff)."""
    if dchi2 <= 0:
        return 0.0
    return math.sqrt(dchi2)


def fmt_params(f, z):
    th = f['theta']
    return (f"b_F = {-math.sqrt(f['b2']):7.4f}  beta_F = {th[0]:5.2f}  k_s = {math.exp(th[1]):7.2f} h/Mpc  "
            f"sigma_th = {th[2]:5.1f} km/s  a_SiIII = {th[3]:+.4f}  a_SiII = {th[4]:+.4f}")


# ------------------------------------------------------------------------------------------------
# worker processes: each builds what its jobs need once and fits one configuration per job
# ------------------------------------------------------------------------------------------------
_WK = {}


def _worker_analysis(tag):
    """tag: 'inflated' or 'published' (the baseline file, with or without the authors' diagonal term),
    'snr3' (the SNR > 3 file, z <= 4.0, as published) or 'planck' (baseline, inflated, with the template's
    own background for the conversion of k)."""
    if tag in _WK:
        return _WK[tag]
    if 'raw' not in _WK:
        _WK['raw'] = tar_members([BASELINE, SNR3, INFLATION])
        _WK['meas'] = Measurement(_WK['raw'][BASELINE], _WK['raw'][INFLATION])
    meas = _WK['meas']
    if tag == 'planck':
        if 'cosmoP' not in _WK:
            c = Cosmo(meas.zs)
            c.geom = rb.PlanckGeometry(c.tpl)
            _WK['cosmoP'] = c
        ana = Analysis(_WK['cosmoP'], meas, True)
    else:
        if 'cosmo' not in _WK:
            _WK['cosmo'] = Cosmo(meas.zs)
        shared = _WK.get('bins')
        if tag == 'snr3':
            ana = Analysis(_WK['cosmo'], Measurement(_WK['raw'][SNR3], None, zmax=4.0), False, shared)
        else:
            ana = Analysis(_WK['cosmo'], meas, tag == 'inflated', shared)
        if shared is None:
            _WK['bins'] = ana.bins
    _WK[tag] = ana
    return ana


def _job(args):
    tag, treatment, kc_items, A, zi, hold = args
    ana = _worker_analysis(tag)
    hold_from = None if hold is None else {'per_z': {z: {'theta': np.array(th)} for z, th in hold}}
    r = ana.run(treatment, dict(kc_items), A, zi, hold_from)
    per = {z: dict(theta=f['theta'], b2=f['b2'], model=f['model'], chi2=f['chi2'], R=f['R'])
           for z, f in r['per_z'].items()}
    return dict(per_z=per, chi2_full=r['chi2_full'], chi2_blocks=r['chi2_blocks'],
                chi2_perz_full=r['chi2_perz_full'])


def run_jobs(jobs, workers):
    """jobs: dict key -> argument tuple of _job; returns key -> result, in parallel processes."""
    from concurrent.futures import ProcessPoolExecutor
    keys = list(jobs)
    if workers <= 1:
        return {k: _job(jobs[k]) for k in keys}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_job, [jobs[k] for k in keys]))
    return dict(zip(keys, res))


# ------------------------------------------------------------------------------------------------
def main():
    global _LOG
    t0 = time.time()
    _LOG = open(RESULTS, 'w', encoding='utf-8', newline='\n')
    out("The Lyman-alpha forest's one-dimensional flux power against a pattern smooth below a comoving cutoff")
    out(f'data: {os.path.basename(os.path.normpath(DATA))}/{FOLDER}/data_points.tar')
    got = sha256(TAR)
    out(f'  SHA-256 {got} ({"matches the dataset\'s README" if got == TAR_SHA256 else "DOES NOT MATCH the dataset\'s README"})')
    if got != TAR_SHA256:
        raise SystemExit('the archive is not the one that its README gives')
    raw = tar_members([BASELINE, SNR3, INFLATION, ARINYO])
    for n in (BASELINE, SNR3, INFLATION, ARINYO):
        out(f'  member {n}: {len(raw[n])} bytes, SHA-256 {hashlib.sha256(raw[n]).hexdigest()}')
    meas = Measurement(raw[BASELINE], raw[INFLATION])
    out(f"  the baseline measurement: {len(meas.zs)} redshift bins, {meas.zs[0]:.1f} to {meas.zs[-1]:.1f}; "
        f"{meas.all_idx.size} points after the cuts 0.001 < k < 0.5 pi/R_z s/km; "
        f"FITS keyword BLINDING = '{meas.blinding}' (the paper describes no transformation of the released values)")

    # ------------------------------------------------------------------ validation
    out('\n0. Validation')
    from astropy.io import fits
    ar = fits.open(io.BytesIO(raw[ARINYO]))
    same = True
    arinyo_chi2 = {}
    for h in ar[1:]:
        zz = float(h.header['Z'])
        kk = np.array(h.data['k'], float)
        same &= np.allclose(kk, meas.k[meas.sel[zz]])
        r = np.array(h.data['p1d'], float) - np.array(h.data['model'], float)
        arinyo_chi2[zz] = (float(r @ np.linalg.solve(np.array(h.data['cov_init'], float), r)),
                           float(r @ np.linalg.solve(np.array(h.data['cov_inf'], float), r)), kk.size)
    out(f"  the k cuts reproduce the selection of the authors' own fit (best_fit_arinyo.fits) at every redshift: {same}")
    out('  the authors\' fit (the 3D fitting function of Arinyo-i-Prats et al. with Planck 2018 fixed), chi2 per redshift'
        ' with the covariance as published | with the diagonal inflation:')
    out('    ' + ';  '.join(f'z {z:.1f}: {a:.1f} | {b:.1f} ({n})' for z, (a, b, n) in arinyo_chi2.items()))
    out(f"    total {sum(v[0] for v in arinyo_chi2.values()):.1f} | {sum(v[1] for v in arinyo_chi2.values()):.1f} on "
        f"{sum(v[2] for v in arinyo_chi2.values())} points")

    cosmo = Cosmo(meas.zs)
    out(f'  template: CAMB {rb.camb.__version__}, Planck 2018 TT,TE,EE+lowE+lensing (lensing_common.P18), sigma8 = {cosmo.tpl.sigma8:.4f};'
        f' background Omega_m = {rb.OM_MODEL}, f_b = {FB:.4f}; the pattern\'s amplitude A = {A_CENTRAL:.2f}')
    out('  conversion q(z) = 100 E(z)/(1+z), km/s per Mpc/h: ' + ', '.join(f'{z:.1f}: {cosmo.q(z):.1f}' for z in meas.zs))
    # the one-dimensional integral against two closed forms
    zt = 3.0
    bt = Bins(cosmo, zt, np.array([0.004, 0.019]), np.array([0.0045, 0.0195]))
    a = 3.0
    G = np.exp(-(bt.k / a) ** 2)
    I0 = (bt.k ** 2 * G * bt.w).sum(1)
    I2 = (bt.k ** 2 * G * bt.mu2 * bt.w).sum(1)
    ex0 = 0.5 * a * a * np.exp(-(bt.kpar / a) ** 2)
    ex2 = 0.5 * bt.kpar ** 2 * special.exp1((bt.kpar / a) ** 2)
    out(f'  the integral of k P over k > k_par against closed forms for P = exp(-k^2/9): max relative error '
        f'{np.max(np.abs(I0 / ex0 - 1)):.1e} (mu^0) and {np.max(np.abs(I2 / ex2 - 1)):.1e} (mu^2)')
    # the cutoff at which the windowed pattern's rms contrast reaches each cap
    chk = [(z, cap, cosmo.kc_of_contrast(z, cap)) for z in (0.2, 2.0) for cap in CAPS]
    out('  the cutoff of the contrast cap (k to 50 h/Mpc): '
        + ', '.join(f'z {z}, cap {c}: {v:.2f}' for z, c, v in chk) + ' h/Mpc')
    kcz = {}
    out('  the moving cutoff at the forest\'s redshifts, h/Mpc, by contrast cap 0.8 | 1.0 | 1.2, on a grid to 50 h/Mpc'
        ' and (in brackets) with the contrast integral extended to 1000 h/Mpc:')
    for cap in CAPS:
        kcz[cap] = {}
        row = []
        for z in meas.zs:
            v = cosmo.kc_of_contrast(float(z), cap, kmax=50.0, hi=1000.0)
            v2 = cosmo.kc_of_contrast(float(z), cap, kmax=1000.0, hi=1000.0)
            kcz[cap][float(z)] = v2
            row.append(f'{v:.2f} ({v2:.2f})')
        out(f'    cap {cap}: ' + ', '.join(f'z {z:.1f}: {s}' for z, s in zip(meas.zs, row)))
    out(f'  B2\'s remnant R(z; z_i), the surviving share of a standard gas contrast set at z_i (f_b = {FB:.3f}):')
    for zi in ZI_START:
        out(f'    z_i = {zi:6.0f}: ' + ', '.join(f'{z:.1f}: {remnant(float(z), zi):.3f}' for z in meas.zs))
    W_at = {kc: math.exp(-(1.0 / kc) ** 2) for kc in KC_FIXED}
    out('  the window at k = 1 h/Mpc: ' + ', '.join(f'k_c {kc}: {w:.3f}' for kc, w in W_at.items())
        + f'; B1\'s floor of power at k >> k_c, f_b^2 = {FB * FB:.4f}')

    # ------------------------------------------------------------------ the configurations
    fixed = {kc: {float(z): kc for z in meas.zs} for kc in KC_FIXED}
    moving = {cap: kcz[cap] for cap in CAPS}
    inf = {float(z): float('inf') for z in meas.zs}
    configs = [('std', 'the standard model', 'std', inf, None)]
    for kc in KC_FIXED:
        configs.append((f'B1 fixed {kc}', f'B1, k_c = {kc} h/Mpc comoving', 'B1', fixed[kc], None))
    for cap in CAPS:
        configs.append((f'B1 moving {cap}', f'B1, moving cutoff, contrast {cap}', 'B1', moving[cap], None))
    for kc in KC_FIXED:
        configs.append((f'B2 fixed {kc}', f'B2 (z_i = 1100), k_c = {kc} h/Mpc comoving', 'B2', fixed[kc], 1100.0))
    for cap in CAPS:
        configs.append((f'B2 moving {cap}', f'B2 (z_i = 1100), moving cutoff, contrast {cap}', 'B2', moving[cap], 1100.0))
    for zi in ZI_START[1:]:
        configs.append((f'B2 fixed 0.61 zi {zi:.0f}', f'B2 (z_i = {zi:.0f}), k_c = 0.61 h/Mpc comoving', 'B2', fixed[0.61], zi))
        configs.append((f'B2 moving 1.0 zi {zi:.0f}', f'B2 (z_i = {zi:.0f}), moving cutoff, contrast 1.0', 'B2', moving[1.0], zi))
    for kc in KC_FIXED:
        configs.append((f'B0v fixed {kc}', f'B0v (gas density standard, velocities of the matter), k_c = {kc}', 'B0v', fixed[kc], None))
    for cap in CAPS:
        configs.append((f'B0v moving {cap}', f'B0v, moving cutoff, contrast {cap}', 'B0v', moving[cap], None))
    bykey = {c[0]: c for c in configs}

    def items(d):
        return tuple(sorted(d.items()))

    def job(tag, cfg, A=A_CENTRAL, hold=None):
        return (tag, cfg[2], items(cfg[3]), A, cfg[4], hold)

    t1 = time.time()
    std_jobs = {tag: (tag, 'std', items(inf), A_CENTRAL, None, None) for tag in ('inflated', 'published', 'snr3', 'planck')}
    STD = run_jobs(std_jobs, min(WORKERS, 4))
    hold_std = tuple((z, tuple(float(v) for v in STD['inflated']['per_z'][z]['theta'])) for z in sorted(STD['inflated']['per_z']))
    scan = np.geomspace(0.5, 64.0, 15)
    HELD = ('B1 fixed 0.61', 'B2 fixed 0.61', 'B1 moving 0.8', 'B1 moving 1.0', 'B1 moving 1.2',
            'B2 moving 0.8', 'B2 moving 1.0', 'B2 moving 1.2', 'B0v fixed 0.61', 'B0v moving 1.0')
    SNRK = ('B1 fixed 0.61', 'B1 moving 0.8', 'B1 moving 1.0', 'B1 moving 1.2', 'B2 fixed 0.61',
            'B2 moving 0.8', 'B2 moving 1.0', 'B2 moving 1.2', 'B0v fixed 0.61', 'B0v moving 1.0')
    PLK = ('B1 fixed 0.61', 'B2 fixed 0.61', 'B1 moving 1.0', 'B2 moving 1.0', 'B1 moving 1.2', 'B2 moving 1.2',
           'B0v fixed 0.61', 'B1 fixed 0.5', 'B1 fixed 0.76', 'B2 fixed 0.5', 'B2 fixed 0.76')
    jobs = {}
    for tag in ('inflated', 'published'):
        for cfg in configs[1:]:
            jobs[(tag, cfg[0])] = job(tag, cfg)
    for tr, zi in (('B1', None), ('B2', 1100.0), ('B0v', None)):
        for kc in scan:
            jobs[('scan', tr, float(kc))] = ('inflated', tr, items({z: float(kc) for z in inf}), A_CENTRAL, zi, None)
    for key in HELD:
        jobs[('held', key)] = job('inflated', bykey[key], A_CENTRAL, hold_std)
    for key in SNRK:
        jobs[('snr3', key)] = job('snr3', bykey[key])
    for key in PLK:
        jobs[('planck', key)] = job('planck', bykey[key])
    R = run_jobs(jobs, WORKERS)
    for tag in ('inflated', 'published'):
        R[(tag, 'std')] = STD[tag]
    out(f'\n  {len(jobs) + len(std_jobs)} fits in {time.time() - t1:.0f} s on {WORKERS} worker processes;'
        f' each fits every redshift alone from {len(STARTS)} starting points, then all redshifts together on the full covariance')

    ana = Analysis(cosmo, meas, True)
    for tag in ('inflated', 'published'):
        std = R[(tag, 'std')]
        head = ('1. The fits with the covariance plus the authors\' diagonal term (baseline)' if tag == 'inflated'
                else '2. The fits with the covariance as published (statistical plus systematic)')
        out(f'\n{head}: {ana.n} points, 6 nuisance parameters per redshift, {ana.n - 6 * len(ana.zs)} degrees of freedom')
        out(f"  the standard model: chi2 = {std['chi2_full']:.1f} (all redshifts fitted together on the full covariance);"
            f" {std['chi2_perz_full']:.1f} with each redshift's own fit on the full covariance; {std['chi2_blocks']:.1f} on the"
            f" per-redshift blocks alone")
        for z in ana.zs:
            f = std['per_z'][z]
            out(f"    z {z:.1f} ({len(ana.d[z])} pts): chi2 {f['chi2']:6.1f} (own fit, block);  " + fmt_params(f, z))
        for key, label, tr, kcd, zi in configs[1:]:
            r = R[(tag, key)]
            dch = r['chi2_full'] - std['chi2_full']
            out(f"  {label}: chi2 = {r['chi2_full']:.1f}, Delta chi2 = {dch:+.1f} against the standard model"
                f" ({nsigma(dch):.1f} sigma for one parameter)")
            out('    Delta chi2 per redshift (each redshift fitted alone on its block): '
                + ', '.join(f"{z:.1f}: {r['per_z'][z]['chi2'] - std['per_z'][z]['chi2']:+.1f}" for z in ana.zs))
            if tag == 'inflated':
                for z in ana.zs:
                    out(f"    z {z:.1f}: " + fmt_params(r['per_z'][z], z))
    std = R[('inflated', 'std')]

    # ------------------------------------------------------------------ the ratios
    kshow = (0.00125, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04)
    out('\n3. The ratio of the model\'s P1D to the standard model\'s, (a) at the standard model\'s best-fit nuisance parameters'
        ' (the physical suppression), (b) each at its own best fit (what the data see), at k (s/km) = '
        + ', '.join(str(k) for k in kshow) + '; a dash where the bin lies outside the cuts')
    for key, label, tr, kcd, zi in configs[1:]:
        r = R[('inflated', key)]
        out(f'  {label}')
        for z in ana.zs:
            b = ana.bins[z]
            f0 = std['per_z'][z]
            X = field_factor(tr, b.k, kcd[z], A_CENTRAL, r['per_z'][z]['R'])
            Ta = f0['b2'] * p1d_shape(f0['theta'], b.spline(X), b)
            ratio_a = Ta / f0['model']
            ratio_b = r['per_z'][z]['model'] / f0['model']
            kc = meas.k[meas.sel[z]]
            sa, sb = [], []
            for kk in kshow:
                j = int(np.argmin(np.abs(kc - kk)))
                if abs(kc[j] - kk) > 0.0008:
                    sa.append('   -  ')
                    sb.append('   -  ')
                else:
                    sa.append(f'{ratio_a[j]:6.3g}')
                    sb.append(f'{ratio_b[j]:6.3f}')
            out(f'    z {z:.1f}  (a) ' + ' '.join(sa) + '   (b) ' + ' '.join(sb))

    # ------------------------------------------------------------------ the forest's bound on a fixed cutoff
    out('\n4. The forest\'s bound on a cutoff fixed in comoving units: Delta chi2 against the standard model (baseline covariance)')
    bounds = {}
    for tr, zi in (('B1', None), ('B2', 1100.0), ('B0v', None)):
        vals = np.array([R[('scan', tr, float(kc))]['chi2_full'] - std['chi2_full'] for kc in scan])
        bounds[tr] = vals
        out(f'  {tr}: ' + ', '.join(f'{kc:.2f}: {v:+.1f}' for kc, v in zip(scan, vals)))
        for lev in (4.0, 25.0):
            above = np.where(vals > lev)[0]
            if above.size == 0:
                out(f'    Delta chi2 never exceeds {lev:.0f} on the scan')
                continue
            j = above.max()
            if j + 1 < scan.size:
                x0, x1 = math.log(scan[j]), math.log(scan[j + 1])
                y0, y1 = vals[j], vals[j + 1]
                xb = x0 + (lev - y0) * (x1 - x0) / (y1 - y0) if y1 != y0 else x1
                out(f'    Delta chi2 = {lev:.0f} ({math.sqrt(lev):.0f} sigma) at k_c = {math.exp(xb):.2f} h/Mpc comoving;'
                    f' the forest admits only larger k_c, a smoothing length 1/k_c below {1.0 / math.exp(xb):.3f} Mpc/h')
            else:
                out(f'    Delta chi2 exceeds {lev:.0f} up to the end of the scan, {scan[-1]:.0f} h/Mpc')

    # ------------------------------------------------------------------ variants
    out('\n5. Variants of the baseline (baseline covariance unless stated)')
    out('  the pressure smoothing and the thermal broadening held at the standard model\'s best-fit values at each redshift'
        ' (one gas physics for both; b_F, beta_F and the silicon amplitudes free):')
    for key in HELD:
        r = R[('held', key)]
        out(f'    {bykey[key][1]}: Delta chi2 = {r["chi2_full"] - std["chi2_full"]:+.1f}; per redshift '
            + ', '.join(f"{z:.1f}: {r['per_z'][z]['chi2'] - std['per_z'][z]['chi2']:+.1f}" for z in ana.zs))
    s3 = STD['snr3']
    n3 = sum(v['model'].size for v in s3['per_z'].values())
    out(f'  the SNR > 3 sample (redshifts 2.2 to 4.0; the authors advise against its 4.2 and 4.4 bins), covariance as published:'
        f' {n3} points; the standard model chi2 = {s3["chi2_full"]:.1f}')
    for key in SNRK:
        r = R[('snr3', key)]
        out(f'    {bykey[key][1]}: Delta chi2 = {r["chi2_full"] - s3["chi2_full"]:+.1f}')
    sP = STD['planck']
    out(f'  the template\'s own (Planck 2018) background for q(z), baseline covariance: the standard model chi2 = {sP["chi2_full"]:.1f}')
    for key in PLK:
        r = R[('planck', key)]
        out(f'    {bykey[key][1]}: Delta chi2 = {r["chi2_full"] - sP["chi2_full"]:+.1f}'
            f' (baseline {R[("inflated", key)]["chi2_full"] - std["chi2_full"]:+.1f})')
    zlo = [z for z in ana.zs if z < 2.9]
    zhi = [z for z in ana.zs if z > 2.9]
    out('  the moving cutoffs split by redshift (baseline covariance, each redshift fitted alone on its block):'
        f' Delta chi2 at z = 2.2 to 2.8 | at z = 3.0 to 4.4')
    for key in ('B1 moving 0.8', 'B1 moving 1.0', 'B1 moving 1.2', 'B2 moving 0.8', 'B2 moving 1.0', 'B2 moving 1.2',
                'B2 moving 1.0 zi 30', 'B2 moving 1.0 zi 10', 'B0v moving 0.8', 'B0v moving 1.0', 'B0v moving 1.2'):
        r = R[('inflated', key)]
        a = sum(r['per_z'][z]['chi2'] - std['per_z'][z]['chi2'] for z in zlo)
        b = sum(r['per_z'][z]['chi2'] - std['per_z'][z]['chi2'] for z in zhi)
        out(f'    {bykey[key][1]}: {a:+.1f} | {b:+.1f}')

    # ------------------------------------------------------------------ summary
    out('\n6. Summary: Delta chi2 against the standard model (baseline covariance | as published), and the significance')
    for key, label, tr, kcd, zi in configs[1:]:
        a = R[('inflated', key)]['chi2_full'] - R[('inflated', 'std')]['chi2_full']
        b = R[('published', key)]['chi2_full'] - R[('published', 'std')]['chi2_full']
        out(f'  {label:72s} {a:+10.1f} | {b:+10.1f}   {nsigma(a):6.1f} sigma | {nsigma(b):6.1f} sigma')
    out(f"  the standard model's chi2: {R[('inflated', 'std')]['chi2_full']:.1f} | {R[('published', 'std')]['chi2_full']:.1f}"
        f' on {ana.n} points, {ana.n - 6 * len(ana.zs)} degrees of freedom')
    out('  B0, the gas holding the standard field, gives the standard model\'s forest exactly: Delta chi2 = 0.')
    out(f'\nrun time {time.time() - t0:.0f} s')
    _LOG.close()


if __name__ == '__main__':
    main()
