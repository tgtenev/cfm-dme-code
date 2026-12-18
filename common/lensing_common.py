r"""The CAMB template of the Planck 2018 fit and the Limber machinery for the lensing of the web.

Template is a CAMB run of the Planck 2018 TT,TE,EE+lowE+lensing parameters (Planck Collaboration 2020, A&A 641, A6,
Table 2): H0 = 67.36, omega_b = 0.02237, omega_c = 0.1200, tau = 0.0544, ln(1e10 A_s) = 3.044, n_s = 0.9649, one
massive neutrino of 0.06 eV, with the nonlinear power of HMcode-2020 (Mead et al. 2021) unless stated. It gives the
nonlinear and linear matter power P(k, z) in h units, sigma8 and the linear growth. ModelGeometry is the flat
background of matter and a cosmological constant at the Planck fit's matter density, without radiation, and
PlanckGeometry CAMB's own background of the template. LimberGrid evaluates Limber integrals on an (ell, z) grid, for the
lensing convergence of the microwave background (cmb_lensing_z, cmb_kernel_sq) and for cosmic shear (ShearModel, the
xi+ and xi- of a survey from its n(z), with the Hankel transform and an optional intrinsic alignment); load_shear reads
the KiDS-1000 data vector with the survey's cuts. The Limber integrals were validated against CAMB's own C_L^phiphi.

Data files are read from paths given by the caller, in the data folder: the KiDS-1000 cosmic-shear release
(Asgari et al. 2021, kids.strw.leidenuniv.nl/DR4), kids1000/xipm_k1000.fits.
"""
import math
import os
import sys

import numpy as np
import camb
from scipy import special

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import planck2018_background as bg  # noqa: E402

C_KMS = 299792.458
C_H0 = C_KMS / 100.0          # c/H0 in Mpc/h
MPC_M = 3.0856775814913673e22  # m
A_MOND = 1.2e-10              # m/s^2, the unit of the ambient fields

# Planck 2018 TT,TE,EE+lowE+lensing (A&A 641, A6, Table 2)
P18 = dict(H0=67.36, ombh2=0.02237, omch2=0.1200, mnu=0.06, tau=0.0544, ln10As=3.044, ns=0.9649)

# the matter, the baryons and the dark mass beyond the baryons on the Planck 2018 background
OM_MODEL, OB_MODEL = bg.OM_P18, bg.OB_P18
OS_MODEL = OM_MODEL - OB_MODEL
FB = OB_MODEL / OM_MODEL
Z_STAR = 1089.92               # Planck 2018 z_* (A&A 641, A6, Table 2)

ARCMIN = math.pi / 180.0 / 60.0


# ----------------------------------------------------------------------------------------------
# CAMB templates
# ----------------------------------------------------------------------------------------------
def camb_params(As=None, halofit='mead2020', logT=None, Abary=None, want_cls=False, lmax=4000,
                lens_acc=4, kmax=100.0, zs=None):
    if As is None:
        As = math.exp(P18['ln10As']) * 1e-10
    pars = camb.set_params(H0=P18['H0'], ombh2=P18['ombh2'], omch2=P18['omch2'], mnu=P18['mnu'],
                           omk=0.0, tau=P18['tau'], As=As, ns=P18['ns'], WantCls=want_cls,
                           lmax=lmax, lens_potential_accuracy=lens_acc if want_cls else 0)
    kw = dict(halofit_version=halofit)
    if logT is not None:
        kw['HMCode_logT_AGN'] = logT
    if Abary is not None:
        kw['HMCode_A_baryon'] = Abary
    pars.NonLinearModel.set_params(**kw)
    if want_cls:
        pars.NonLinear = camb.model.NonLinear_both
    if zs is not None:
        pars.set_matter_power(redshifts=np.sort(np.asarray(zs))[::-1], kmax=kmax, nonlinear=True)
    return pars


def default_z_cmb():
    return np.unique(np.concatenate([np.linspace(0.0, 4.0, 81), np.geomspace(4.25, 1100.0, 60)]))


def default_z_shear():
    return np.unique(np.concatenate([np.linspace(0.0, 3.0, 61), np.linspace(3.1, 6.2, 21)]))


class Template:
    """A CAMB LCDM run: P_NL(k,z), P_lin(k,z) in h units, sigma8, Planck geometry."""

    def __init__(self, As=None, halofit='mead2020', logT=None, Abary=None, zs=None, kmax=100.0,
                 want_cls=False):
        if zs is None:
            zs = default_z_cmb()
        self.pars = camb_params(As=As, halofit=halofit, logT=logT, Abary=Abary, want_cls=want_cls,
                                kmax=kmax, zs=zs)
        self.res = camb.get_results(self.pars)
        self.PK = self.res.get_matter_power_interpolator(nonlinear=True, var1='delta_tot',
                                                         var2='delta_tot', hubble_units=True,
                                                         k_hunit=True, extrap_kmax=1e4)
        self.PL = self.res.get_matter_power_interpolator(nonlinear=False, var1='delta_tot',
                                                         var2='delta_tot', hubble_units=True,
                                                         k_hunit=True, extrap_kmax=1e4)
        self.sigma8 = float(self.res.get_sigma8_0())
        self.h = self.pars.H0 / 100.0
        self.om = (self.pars.ombh2 + self.pars.omch2 + self.pars.omnuh2) / self.h ** 2
        self.zmax = float(np.max(zs))

    def P(self, z, k, nonlinear=True):
        """P(k,z) for paired arrays, (Mpc/h)^3; k clipped into the interpolator's range."""
        PK = self.PK if nonlinear else self.PL
        z = np.asarray(z, float)
        k = np.asarray(k, float)
        shape = np.broadcast(z, k).shape
        zz = np.broadcast_to(z, shape).ravel()
        kk = np.broadcast_to(k, shape).ravel()
        kc = np.clip(kk, PK.kmin * 1.0001, 9.9e3)
        out = PK.P(np.minimum(zz, self.zmax), kc, grid=False)
        lo = kk < PK.kmin * 1.0001          # below kmin: P ~ k^n_s
        out[lo] *= (kk[lo] / kc[lo]) ** P18['ns']
        out[kk > 9.9e3] = 0.0
        return out.reshape(shape)

    def growth(self, z):
        """Linear growth D(z)/D(0) at k = 0.02 h/Mpc."""
        z = np.atleast_1d(np.asarray(z, float))
        k = np.full_like(z, 0.02)
        return np.sqrt(self.P(z, k, nonlinear=False) / self.P(np.zeros_like(z), k, nonlinear=False))


# ----------------------------------------------------------------------------------------------
# Geometries (distances in Mpc/h)
# ----------------------------------------------------------------------------------------------
class ModelGeometry:
    """The flat background of matter and a cosmological constant, E^2 = (1 - Om) + Om (1+z)^3, without radiation."""

    def __init__(self, om=OM_MODEL, zmax=1200.0, n=20000):
        self.om = om
        x = np.linspace(0.0, math.log1p(zmax), n)
        z = np.expm1(x)
        integrand = (1.0 + z) / self.E(z)            # dchi/dx = C_H0 (1+z)/E
        chi = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(x))])
        self._x, self._chi = x, C_H0 * chi
        self.chi_star = float(self.chi(Z_STAR))

    def E(self, z):
        return np.sqrt((1.0 - self.om) + self.om * (1.0 + np.asarray(z)) ** 3)

    def chi(self, z):
        return np.interp(np.log1p(np.asarray(z, float)), self._x, self._chi)

    def dchidz(self, z):
        return C_H0 / self.E(z)


class PlanckGeometry:
    """CAMB background of the template (radiation and neutrinos included)."""

    def __init__(self, tpl, zmax=1200.0, n=4000):
        self.om = tpl.om
        self.h = tpl.h
        x = np.linspace(0.0, math.log1p(zmax), n)
        z = np.expm1(x)
        self._x = x
        self._chi = tpl.res.comoving_radial_distance(z) * self.h
        self._hz = tpl.res.hubble_parameter(z) / (100.0 * self.h)   # E(z)
        d = tpl.res.get_derived_params()
        self.chi_star = d['DAstar'] * 1000.0 * self.h                  # flat: D_M = chi
        self.z_star = d['zstar']

    def E(self, z):
        return np.interp(np.log1p(np.asarray(z, float)), self._x, self._hz)

    def chi(self, z):
        return np.interp(np.log1p(np.asarray(z, float)), self._x, self._chi)

    def dchidz(self, z):
        return C_H0 / self.E(z)


# ----------------------------------------------------------------------------------------------
# windows on a pattern
# ----------------------------------------------------------------------------------------------
def window(x, kind):
    """A window W(x) on a pattern at x = k/k_c: sharp, Gaussian exp(-x^2) or Lorentzian 1/(1 + x^2)."""
    x = np.asarray(x, float)
    if kind == 'sharp':
        return (x < 1.0).astype(float)
    if kind == 'gauss':
        return np.exp(-x * x)
    if kind == 'lorentz':
        return 1.0 / (1.0 + x * x)
    raise ValueError(kind)


# ----------------------------------------------------------------------------------------------
# Limber engine
# ----------------------------------------------------------------------------------------------
def trapz_weights(x):
    w = np.zeros_like(x)
    d = np.diff(x)
    w[:-1] += 0.5 * d
    w[1:] += 0.5 * d
    return w


class LimberGrid:
    """Precomputed (ell, z) grid: k = (ell + 1/2)/chi(z)."""

    def __init__(self, geom, ells, z):
        self.geom = geom
        self.ells = np.asarray(ells, float)
        self.z = np.asarray(z, float)
        self.chi = geom.chi(self.z)
        self.k = (self.ells[:, None] + 0.5) / self.chi[None, :]
        self.wz = trapz_weights(self.z) * geom.dchidz(self.z)

    def arrays(self, tpl, nonlinear=True):
        zz = np.broadcast_to(self.z[None, :], self.k.shape)
        Pz = tpl.P(zz, self.k, nonlinear=nonlinear)
        P0 = tpl.P(np.zeros_like(zz), self.k, nonlinear=nonlinear)
        return Pz, P0

    def cl(self, P, kern):
        """kern: [nz] or [nz, npairs] product of kernels divided by chi^2."""
        kern = np.asarray(kern)
        if kern.ndim == 1:
            return P @ (kern * self.wz)
        return P @ (kern * self.wz[:, None])


def cmb_lensing_z(geom, n=1400):
    zs = Z_STAR
    x = np.linspace(math.log1p(1e-4), math.log1p(zs * 0.99999), n)
    return np.expm1(x)


def cmb_kernel_sq(geom, z):
    """[W_kappa(chi)]^2 / chi^2, with W = 1.5 Om (H0/c)^2 chi (1+z) (chi* - chi)/chi*."""
    chi = geom.chi(z)
    W = 1.5 * geom.om / C_H0 ** 2 * chi * (1.0 + z) * (geom.chi_star - chi) / geom.chi_star
    return W * W / (chi * chi)


def nz_normalize(zmid, nz):
    nz = np.clip(np.asarray(nz, float), 0.0, None)
    width = np.gradient(zmid)
    return nz / np.sum(nz * width), width


def shear_q(geom, z, zmid, nz, sub=5):
    """Lensing efficiency q(chi) for a histogram n(z) at zmid with uniform sub-sampling."""
    n, width = nz_normalize(zmid, nz)
    off = (np.arange(sub) + 0.5) / sub - 0.5
    zs = (zmid[:, None] + off[None, :] * width[:, None]).ravel()
    ws = (np.repeat(n * width, sub) / sub)
    keep = zs > 0
    zs, ws = zs[keep], ws[keep]
    chis = geom.chi(zs)
    chi = geom.chi(z)
    frac = np.clip(1.0 - chi[:, None] / chis[None, :], 0.0, None)
    eff = frac @ ws
    return 1.5 * geom.om / C_H0 ** 2 * chi * (1.0 + z) * eff


def nz_on_grid(geom, z, zmid, nz):
    """n(chi) = n(z) dz/dchi on the grid z, from the histogram (piecewise constant)."""
    n, width = nz_normalize(zmid, nz)
    lo = zmid - 0.5 * width
    idx = np.searchsorted(lo, z, side='right') - 1
    ok = (idx >= 0) & (idx < len(zmid)) & (z < zmid[-1] + 0.5 * width[-1])
    out = np.zeros_like(z)
    out[ok] = n[idx[ok]]
    return out / geom.dchidz(z)


# ----------------------------------------------------------------------------------------------
# Hankel transform for xi_+ and xi_-
# ----------------------------------------------------------------------------------------------
class Hankel:
    """xi_+/-(theta) = int dl l/(2 pi) J_0/4(l theta) C_l on a log grid. The integrand is tapered by
    exp(-(l theta/150)^4), which removes the under-sampled oscillating tail; against a grid of 300,000
    points the transform agrees to 4e-5 (KiDS-1000 angles)."""

    def __init__(self, theta_arcmin, lmin=1.0, lmax=3.0e5, n=12000, ell_nodes=None, taper=150.0):
        self.theta = np.asarray(theta_arcmin, float) * ARCMIN
        self.lf = np.geomspace(lmin, lmax, n)
        dln = math.log(self.lf[1] / self.lf[0])
        x = self.lf[None, :] * self.theta[:, None]
        base = self.lf ** 2 / (2.0 * math.pi) * dln
        tap = np.exp(-(x / taper) ** 4) if taper else 1.0
        self.J0 = special.j0(x) * base[None, :] * tap
        self.J4 = special.jv(4, x) * base[None, :] * tap
        self.ell_nodes = ell_nodes
        if ell_nodes is not None:
            lnn = np.log(ell_nodes)
            t = np.interp(np.log(self.lf), lnn, np.arange(len(lnn)))
            self.i0 = np.clip(np.floor(t).astype(int), 0, len(lnn) - 2)
            self.w1 = t - self.i0

    def fine(self, cl_nodes):
        """Log-log linear interpolation of C_ell from the nodes to the fine grid; cl_nodes [nl, np]."""
        lc = np.log(np.clip(cl_nodes, 1e-300, None))
        v = (1.0 - self.w1)[:, None] * lc[self.i0] + self.w1[:, None] * lc[self.i0 + 1]
        return np.exp(v)

    def xi(self, cl_nodes):
        cf = self.fine(cl_nodes)
        return self.J0 @ cf, self.J4 @ cf


# ----------------------------------------------------------------------------------------------
# the KiDS-1000 cosmic shear (the file is untrusted public data)
# ----------------------------------------------------------------------------------------------
def load_shear(path, survey='kids1000'):
    """Read xi_+/xi_- with covariance and n(z) from a 2pt FITS file and apply the scale cuts of KiDS-1000 (Asgari et
    al. 2021): xi+ at 0.5 to 300 arcmin, xi- at 4 to 300 arcmin."""
    from astropy.io import fits
    with fits.open(path) as f:
        xp = f['xip'].data
        xm = f['xim'].data
        cov_full = np.array(f['COVMAT'].data, float)
        nzt = f['nz_source'].data
        nb = len([c for c in nzt.columns.names if c.startswith('BIN')])
        zmid = np.array(nzt['Z_MID'], float)
        nzs = [np.array(nzt[f'BIN{i}'], float) for i in range(1, nb + 1)]
        h = f['COVMAT'].header
        starts = {h[f'NAME_{i}'].lower(): int(h[f'STRT_{i}']) for i in range(10) if f'NAME_{i}' in h}
        rows = []
        for tag, tab in (('xip', xp), ('xim', xm)):
            s0 = starts[tag]
            for j, r in enumerate(tab):
                rows.append((tag, int(r['BIN1']), int(r['BIN2']), float(r['ANG']), float(r['VALUE']), s0 + j))
    keep = []
    for (tag, b1, b2, ang, val, ic) in rows:
        pair = (min(b1, b2), max(b1, b2))
        if survey == 'kids1000':
            ok = (0.5 <= ang <= 300.0) if tag == 'xip' else (4.0 <= ang <= 300.0)
        else:
            raise ValueError(survey)
        if ok:
            keep.append((tag, pair, ang, val, ic))
    idx = np.array([k[4] for k in keep])
    cov = cov_full[np.ix_(idx, idx)]
    pairs = sorted({k[1] for k in keep})
    thetas = np.array(sorted({k[2] for k in keep}))
    return dict(survey=survey, rows=keep, cov=cov, data=np.array([k[3] for k in keep]),
                zmid=zmid, nzs=nzs, pairs=pairs, thetas=thetas,
                L=np.linalg.cholesky(cov))


class ShearModel:
    """Theory xi_+/xi_- data vector for one survey on a fixed (ell, z) grid."""

    def __init__(self, sd, geom, ells=None, z=None, use_bins=None):
        self.sd = sd
        self.geom = geom
        self.ells = np.geomspace(1.0, 3.0e5, 150) if ells is None else ells
        self.z = np.linspace(1e-3, 6.0, 500) if z is None else z
        self.grid = LimberGrid(geom, self.ells, self.z)
        nb = len(sd['nzs'])
        self.q = [shear_q(geom, self.z, sd['zmid'], sd['nzs'][i]) for i in range(nb)]
        self.n = [nz_on_grid(geom, self.z, sd['zmid'], sd['nzs'][i]) for i in range(nb)]
        chi2 = self.grid.chi ** 2
        self.pairs = sd['pairs']
        self.kGG = np.stack([self.q[a - 1] * self.q[b - 1] / chi2 for (a, b) in self.pairs], axis=1)
        self.kGI = np.stack([(self.q[a - 1] * self.n[b - 1] + self.n[a - 1] * self.q[b - 1]) / chi2
                             for (a, b) in self.pairs], axis=1)
        self.kII = np.stack([self.n[a - 1] * self.n[b - 1] / chi2 for (a, b) in self.pairs], axis=1)
        self.hank = Hankel(sd['thetas'], ell_nodes=self.ells)
        pindex = {p: i for i, p in enumerate(self.pairs)}
        tindex = {t: i for i, t in enumerate(sd['thetas'])}
        self.sel = [(0 if r[0] == 'xip' else 1, tindex[r[2]], pindex[r[1]]) for r in sd['rows']]

    def vector(self, P, P_ia=None, A_ia=0.0, growth=None, om_ia=None):
        cl = self.grid.cl(P, self.kGG)
        if A_ia != 0.0:
            # NLA: F(z) = -A C1 rho_crit Om / D(z), C1 rho_crit = 0.0134
            om_ia = self.geom.om if om_ia is None else om_ia
            F = -A_ia * 0.0134 * om_ia / growth
            cl = cl + self.grid.cl(P_ia * F[None, :], self.kGI) + self.grid.cl(P_ia * (F * F)[None, :], self.kII)
        cl = np.clip(cl, 1e-300, None)
        xp, xm = self.hank.xi(cl)
        out = np.empty(len(self.sel))
        for i, (t, it, ip) in enumerate(self.sel):
            out[i] = xp[it, ip] if t == 0 else xm[it, ip]
        return out

