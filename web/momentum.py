r"""The momentum of the dark sessile mass, read from the microwave background's temperature.

Paper II §2.3 derives that the dark sessile mass, at rest in the fabric's material, grows as the standard growing mode
and has its momentum, and §4.3 tests that momentum with the correlation of the microwave background's temperature with
galaxies (the integrated Sachs-Wolfe effect).

What it computes
    1. The growth that an unevenness Xi of the inherent curvature gives the dark sessile mass at rest in the fabric.
       The open-system model (Tenev et al., Appendix B, Eqs. B.5 to B.9) finds that a bend of fractional amplitude Xi
       changes the intrinsic curvature by 4 k^2 Xi and the trace of the rate of strain by dK = -(c k / H)^2 H Xi
       at uniform density, so that mass at rest in the fabric gains contrast at the rate (c k / H)^2 H Xi
       (k physical). With the mass's own contrast kept in the Hamiltonian constraint,
           4 k^2 Xi + (4 H / c^2) dK = (16 pi G / c^2) rho delta,      d(delta)/dt = -dK,
       the contrast obeys  d(delta)/dln a = (c k / (a H))^2 Xi - (3/2) Omega_m(a) delta  (k comoving), Paper II's
       Eq. (9). The script integrates it and compares the result with the standard growing mode.
    2. The path integral of the potential's rate of change along a light ray (the integrated Sachs-Wolfe
       term) when the lensing potential on the light cone is the standard one and the gravitating matter
       carries the share mu of the standard momentum. The momentum constraint at linear order,
           d(Phi)/d(eta) + aH Phi = mu f aH Phi,     f = dln(delta)/dln(a),
       gives the rate -aH Phi (1 - mu f), against -aH Phi (1 - f) for mu = 1. A mass held at rest in the
       frame of the uniform expansion has mu = 0, and with the baryons moving mu = f_b.
       (a) The amplitude of the cross-correlation of the temperature with galaxies, relative to mu = 1,
           for narrow and broad redshift distributions, and the bound on mu from a measured amplitude.
       (b) The temperature power of the path integral at multipoles 10 to 100 in the Limber
           approximation, for paths that end at redshift 3, 10 and 1090, against the total power.
       The same Limber code gives the lensing power, which is checked against CAMB's own, so that the
       potential's normalization is the measured one.
    3. The lensing power against the distance of the source surface: the amplitude that a fitted pattern takes if
       the microwave background's source lies nearer than redshift 1090.
It supports Paper II §4.3: a mass at rest in the frame of the uniform expansion would raise the correlation to 3.7
times its standard amplitude at redshift 0.5, or 4.2 with the baryons at rest as well; the growth rate is 0.76 at
redshift 0.5; and the four analyses give the dark sessile mass 1.03, 1.00, 0.88 and 0.84 of the standard momentum.

Inputs and their standing
    The background and the linear field are a CAMB run at the Planck 2018 parameters (flat,
    H0 = 67.36 km/s/Mpc, Omega_b h^2 = 0.02237, Omega_c h^2 = 0.1200, n_s = 0.9649, A_s = 2.1e-9). The
    template is a model fit, so every result is stated as a ratio of two runs of this code or beside a
    measured band power, and the sensitivity to the matter density is printed.

Inputs: none. Output: web/momentum-results.txt.
Command, from the repository root (about a minute):
    python -I -B web/momentum.py
Needs numpy, scipy and camb.
"""
import math
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.interpolate import CubicSpline

import camb

sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
import planck2018_background as bg  # noqa: E402

RESULTS = os.path.join(HERE, 'momentum-results.txt')
H_TPL = bg.H_P18
OUT = []


def out(s=''):
    OUT.append(s)
    print(s, flush=True)


C_KMS = 299792.458
T0_MUK = 2.7255e6
FB_SHARE = bg.OB_P18 / bg.OM_P18     # the baryons' share of the matter, Planck 2018 values


def make_pars(h=H_TPL, ombh2=0.02237, omch2=0.1200):
    p = camb.CAMBparams()
    p.set_cosmology(H0=100 * h, ombh2=ombh2, omch2=omch2, mnu=0.06, tau=0.0544)
    p.InitPower.set_params(As=2.1e-9, ns=0.9649)
    p.set_for_lmax(2500, lens_potential_accuracy=1)
    return p


class Model:
    def __init__(self, pars):
        self.pars = pars
        self.res = camb.get_results(pars)
        self.h = pars.H0 / 100.0
        self.H0 = pars.H0 / C_KMS                               # 1/Mpc
        self.om = (pars.ombh2 + pars.omch2 + pars.omnuh2) / self.h ** 2
        self.chi_star = self.res.conformal_time(0) - self.res.tau_maxvis
        self.z_star = float(self.res.get_derived_params()['zstar'])
        self.PW = camb.get_matter_power_interpolator(pars, zmax=1100, kmax=20, nonlinear=False, hubble_units=False,
                                                     k_hunit=False, var1='Weyl', var2='Weyl')
        self.PWnl = camb.get_matter_power_interpolator(pars, zmax=1100, kmax=20, nonlinear=True, hubble_units=False,
                                                       k_hunit=False, var1='Weyl', var2='Weyl')
        self.Pm = camb.get_matter_power_interpolator(pars, zmax=1100, kmax=20, nonlinear=False, hubble_units=False,
                                                     k_hunit=False)
        # tables in redshift
        self.zt = np.concatenate([np.linspace(0.0, 6.0, 241), np.geomspace(6.05, 1100.0, 260)])
        self.chit = self.res.comoving_radial_distance(self.zt)
        self.Ht = self.res.hubble_parameter(self.zt) / C_KMS    # 1/Mpc
        self.chi_of_z = CubicSpline(self.zt, self.chit)
        self.z_of_chi = CubicSpline(self.chit, self.zt)
        # growth rate of the matter contrast from the linear power at k = 0.02 / Mpc
        lna = -np.log1p(self.zt)[::-1]
        D = np.sqrt(np.array([self.Pm.P(z, 0.02) for z in self.zt]))[::-1]
        self.f_of_lna = CubicSpline(lna, np.log(D)).derivative()

    def f(self, z):
        return self.f_of_lna(-np.log1p(z))

    def H(self, z):
        return np.interp(z, self.zt, self.Ht)

    def omega_m(self, z):
        return self.om * (1 + z) ** 3 * self.H0 ** 2 / self.H(z) ** 2

    def P_phi(self, z, k, nonlinear=False):
        """Power of the Weyl potential (phi + psi) / 2, Mpc^3, c = 1."""
        PK = self.PWnl if nonlinear else self.PW
        return PK.P(z, k, grid=False) / k ** 4

    # ---------------------------------------------------------------- Limber integrals
    def _grid(self, zmax, n=900, zmin=1e-3):
        chi = np.linspace(self.chi_of_z(zmin), self.chi_of_z(zmax), n)
        z = self.z_of_chi(chi)
        return chi, z

    def cl_lens(self, L, chi_s, zmax=None, nonlinear=True):
        zmax = float(self.z_of_chi(chi_s)) if zmax is None else zmax
        chi, z = self._grid(min(zmax, float(self.z_of_chi(chi_s * 0.9999))))
        k = (L + 0.5) / chi
        ok = k < 19.0
        W = 2.0 * (chi_s - chi) / (chi_s * chi)
        y = np.where(ok, W ** 2 / chi ** 2 * self.P_phi(z, np.minimum(k, 19.0), nonlinear), 0.0)
        return float(np.trapezoid(y, chi))

    def cl_isw(self, ell, mu, zmax):
        """Temperature power of the path integral, (dT/T)^2, for matter that carries the share mu of the
        standard momentum on a potential of standard amplitude."""
        chi, z = self._grid(zmax)
        k = (ell + 0.5) / chi
        ok = k < 19.0
        aH = self.H(z) / (1 + z)
        W = 2.0 * aH * (1.0 - mu * self.f(z))
        y = np.where(ok, W ** 2 / chi ** 2 * self.P_phi(z, np.minimum(k, 19.0)), 0.0)
        return float(np.trapezoid(y, chi))

    def a_cross(self, mu, nz, ell=20.0):
        """The amplitude of the temperature-galaxy cross-correlation relative to mu = 1 for a redshift
        distribution nz(z) with constant bias, at one multipole."""
        z = np.linspace(0.005, 4.0, 1600)
        chi = self.chi_of_z(z)
        k = (ell + 0.5) / chi
        ok = k < 19.0
        aH = self.H(z) / (1 + z)
        # P_{delta Phi} = -(3/2) Om H0^2 (1+z) P_delta / k^2, and n(z) dz carries the galaxies' kernel
        base = np.where(ok, nz(z) * aH * (1 + z) * self.Pm.P(z, np.minimum(k, 19.0), grid=False)
                        / np.minimum(k, 19.0) ** 2 / chi ** 2, 0.0)
        num = np.trapezoid(base * (1.0 - mu * self.f(z)), z)
        den = np.trapezoid(base * (1.0 - self.f(z)), z)
        return float(num / den)


def gauss_nz(zm, sig):
    return lambda z: np.exp(-0.5 * ((z - zm) / sig) ** 2)


def broad_nz(z0, alpha=1.0, beta=1.5):
    return lambda z: z ** alpha * np.exp(-(z / z0) ** beta)


def bend_growth(m, kc=0.01):
    """Integrate d(delta)/dln a = (c k / (a H))^2 Xi - (3/2) Om(a) delta for Xi = 1 from a = 1e-2, in the
    template's background, and return delta(a)/Xi with the matter-era form (2/5) (k / aH)^2."""
    def H(a):
        return float(m.H(1.0 / a - 1.0))

    def rhs(lna, y):
        a = math.exp(lna)
        z = 1.0 / a - 1.0
        return [(kc / (a * H(a))) ** 2 - 1.5 * float(m.omega_m(z)) * y[0]]

    a0 = 0.01
    y0 = [0.4 * (kc / (a0 * H(a0))) ** 2]
    sol = solve_ivp(rhs, [math.log(a0), 0.0], y0, dense_output=True, rtol=1e-9, atol=1e-12)
    return sol


def main():
    out('The momentum of the dark sessile mass, read from the microwave background')
    out(f'CAMB {camb.__version__}; template: flat, H0 = {100 * H_TPL:.4g} km/s/Mpc, Omega_b h^2 = 0.02237, Omega_c h^2 = 0.1200')
    m = Model(make_pars())
    RH = 1.0 / m.H0
    out(f'matter density {m.om:.4f} of the critical density; Hubble radius c/H0 = {RH:.1f} Mpc; baryons\' share of the matter '
        f'{FB_SHARE:.4f}')
    out(f'distance to the surface of last scattering {m.chi_star:.1f} Mpc = {m.chi_star / RH:.4f} c/H0, at redshift {m.z_star:.1f}')

    # ------------------------------------------------------------------ 1. growth from a bend
    out('\n1. The growth of mass at rest in the fabric under an unevenness of the inherent curvature of fractional amplitude Xi')
    out('   d(delta)/dln a = (c k / (a H))^2 Xi - (3/2) Omega_m(a) delta, integrated from a = 0.01 at k = 0.01 / Mpc')
    sol = bend_growth(m)
    out('   z       delta/Xi      (2/5)(ck/aH)^2    ratio     standard growth D(z)/D(0), from this equation | from the template')
    D_tpl0 = math.sqrt(float(m.Pm.P(0.0, 0.01)))
    d0 = float(sol.sol(0.0)[0])
    for z in (99.0, 20.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.0):
        a = 1.0 / (1 + z)
        d = float(sol.sol(math.log(a))[0])
        ref = 0.4 * (0.01 / (a * float(m.H(z)))) ** 2
        Dt = math.sqrt(float(m.Pm.P(z, 0.01))) / D_tpl0
        out(f'   {z:5.1f}   {d:11.4e}   {ref:11.4e}      {d / ref:6.3f}     {d / d0:7.4f} | {Dt:7.4f}')
    out('   In the matter era the solution is (2/5) (c k / aH)^2 Xi, the growing mode of a curvature perturbation Xi, and its')
    out('   later course follows the template\'s growth to the precision of the last two columns.')
    As = 2.1e-9
    out(f'   The template\'s curvature amplitude, A_s = {As:.2e}, is a bend of rms {math.sqrt(As):.2e} per logarithmic interval of')
    out('   wavenumber, against the bound of about 1e-5 that the open-system paper takes from the observed isotropy.')
    kk = 0.01
    # the speed with which the fabric's irrotational motion carries the mass at rest in it, v = f aH delta / k
    for z in (0.0, 1.0):
        a = 1.0 / (1 + z)
        d = float(sol.sol(math.log(a))[0])
        vel = float(m.f(z)) * a * float(m.H(z)) * d / kk * C_KMS
        out(f'   At z = {z:.0f} a bend of 1e-5 at a wavelength of {2 * math.pi / kk:.0f} Mpc carries the mass at rest in it at {vel * 1e-5:.0f} km/s'
            f' and holds a contrast of {d * 1e-5:.3f}.')

    # ------------------------------------------------------------------ check of the Limber code on lensing
    out('\n2. Check of the projection: the lensing power of the template, this code against CAMB')
    cl_camb = m.res.get_lens_potential_cls(lmax=2000)[:, 0]          # [L(L+1)]^2 C_L / 2 pi
    out('   L      [L(L+1)]^2 C_L / 2pi x 1e7: this code   CAMB    ratio')
    for L in (30, 60, 100, 200, 400, 800):
        c = m.cl_lens(L, m.chi_star)
        v = (L * (L + 1)) ** 2 * c / (2 * math.pi)
        out(f'   {L:4d}   {v * 1e7:8.4f}   {cl_camb[L] * 1e7:8.4f}   {v / cl_camb[L]:6.3f}')
    out('   The Planck 2018 and ACT DR6 band powers lie within 1 percent of the standard model in the machinery of samples.Web (Paper II §4.2),')
    out('   so the potential on the light cone is fixed by a measurement to a few percent.')

    # ------------------------------------------------------------------ 2a. cross-correlation amplitude
    out('\n3. The amplitude of the temperature-galaxy cross-correlation, relative to matter with the standard momentum (mu = 1)')
    out('   pointwise: A(z; mu) = (1 - mu f) / (1 - f)')
    out('   z      f(z)     Omega_m(z)   A(mu = 0)   A(mu = f_b)   A(mu = 0.5)   A(mu = 0.9)')
    for z in (0.1, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0):
        f = float(m.f(z))
        row = [(1 - mu * f) / (1 - f) for mu in (0.0, FB_SHARE, 0.5, 0.9)]
        out(f'   {z:4.1f}   {f:6.4f}   {float(m.omega_m(z)):6.4f}     ' + '     '.join(f'{x:7.2f}' for x in row))
    samples = [('2MASS photometric, z = 0.08 +/- 0.04', gauss_nz(0.08, 0.04)),
               ('WISE x SuperCOSMOS, z = 0.2 +/- 0.07', gauss_nz(0.20, 0.07)),
               ('luminous red galaxies, z = 0.5 +/- 0.1', gauss_nz(0.50, 0.10)),
               ('radio sources, broad, median near 1', broad_nz(0.8, 1.0, 1.3)),
               ('quasars, z = 1.5 +/- 0.5', gauss_nz(1.5, 0.5))]
    out('   for redshift distributions, at multipole 20:')
    out('   sample                                      A(mu = 0)   A(mu = f_b)   A(mu = 0.5)   A(mu = 0.9)')
    table = {}
    for name, nz in samples:
        row = [m.a_cross(mu, nz) for mu in (0.0, FB_SHARE, 0.5, 0.9)]
        table[name] = row
        out(f'   {name:42s}  ' + '     '.join(f'{x:7.2f}' for x in row))
    out('   The share of the standard momentum that a measured amplitude A +/- s admits, mu = [1 - A (1 - f)] / f at the')
    out('   effective redshift, for the combined measurements in the literature:')
    for label, A, s, zeff in (('A = 0.89 +/- 0.31 (Planck 2015 XXI, three catalogues)', 0.89, 0.31, 0.5),
                              ('A = 1.00 +/- 0.25 (Planck 2015 XXI, with the lensing map)', 1.00, 0.25, 0.5),
                              ('A = 1.38 +/- 0.32 (Giannantonio et al. 2012)', 1.38, 0.32, 0.5),
                              ('A = 1.51 +/- 0.30 (Stolzner et al. 2018)', 1.51, 0.30, 0.4)):
        f = float(m.f(zeff))
        mu0 = (1 - A * (1 - f)) / f
        dmu = s * (1 - f) / f
        A_held = (1 - FB_SHARE * f) / (1 - f)
        out(f'   {label} at z = {zeff}: mu = {mu0:.2f} +/- {dmu:.2f}; a dark mass held at rest with the baryons moving predicts'
            f' A = {A_held:.2f}, {(A_held - A) / s:.1f} standard deviations away')

    # ------------------------------------------------------------------ 2b. temperature power of the path integral
    out('\n4. The temperature power of the path integral, l(l+1) C_l / 2 pi in microkelvin squared (Limber)')
    tot = m.res.get_cmb_power_spectra(m.pars, CMB_unit='muK')['total'][:, 0]
    ells = (10, 20, 30, 50, 100)
    out('   multipole                               ' + '   '.join(f'{l:8d}' for l in ells))
    out('   total power of the template             ' + '   '.join(f'{tot[l]:8.0f}' for l in ells))
    for zmax in (3.0, 10.0, 1090.0):
        for mu, lab in ((1.0, 'mu = 1, standard'), (0.9, 'mu = 0.9'), (0.5, 'mu = 0.5'), (FB_SHARE, 'mu = f_b, dark mass held'),
                        (0.0, 'mu = 0')):
            vals = [l * (l + 1) / (2 * math.pi) * m.cl_isw(float(l), mu, zmax) * T0_MUK ** 2 for l in ells]
            out(f'   path to z = {zmax:6.0f}, {lab:22s}  ' + '   '.join(f'{x:8.1f}' for x in vals))
    out('   A potential of the measured amplitude whose matter stays at rest gives, on the path to redshift 3 alone, a power')
    out('   comparable with the whole measured power at these multipoles, and far more on a path to redshift 1090.')

    # ------------------------------------------------------------------ 3. lensing against the source distance
    out('\n5. The lensing power against the distance of the source surface, at a fixed pattern (ratio to the surface of the template)')
    out('   source distance (c/H0)   redshift on the template\'s history   L = 60    L = 200    L = 400   amplitude a fit would return')
    ref = {L: m.cl_lens(L, m.chi_star) for L in (60, 200, 400)}
    for d in (1.80, 2.20, 2.40, 2.65, 2.90, 3.05, 3.12, 3.18, 3.25):
        chi_s = d * RH
        zs = float(m.z_of_chi(min(chi_s, m.chit[-1]))) if chi_s <= m.chit[-1] else float('nan')
        r = [m.cl_lens(L, chi_s, zmax=min(zs, 1090.0) if zs == zs else 1090.0) / ref[L] for L in (60, 200, 400)]
        amp = 1.0 / math.sqrt(np.mean(r))
        out(f'   {d:6.2f}                   {zs:9.1f}                           {r[0]:6.3f}    {r[1]:6.3f}    {r[2]:6.3f}    {amp:6.3f}')
    out('   share of the lensing power at L = 200 that comes from beyond a given redshift, for the template\'s surface:')
    for zc in (1.0, 2.3, 5.0, 10.0):
        c_all = m.cl_lens(200, m.chi_star)
        c_lo = m.cl_lens(200, m.chi_star, zmax=zc)
        out(f'   beyond z = {zc:4.1f}: {1 - c_lo / c_all:.3f}')

    # ------------------------------------------------------------------ sensitivity to the matter density
    out('\n6. Sensitivity to the matter density (Omega_b h^2 held): the pointwise amplitude for a dark mass held at rest at z = 0.5')
    for omch2 in (0.105, 0.1200, 0.135):
        mm = Model(make_pars(omch2=omch2))
        f = float(mm.f(0.5))
        out(f'   matter density {mm.om:.3f}: f(0.5) = {f:.3f}, A(mu = f_b) = {(1 - FB_SHARE * f) / (1 - f):.2f}')

    with open(RESULTS, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
