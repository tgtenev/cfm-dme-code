"""The lensing window of the web: the lensing of the microwave background and cosmic shear in a cosmology whose
gravitating mass beyond the baryons is smooth, with a boost nu of the baryons' lensing.

Paper II §1 states that the web's lensing needs a boost of 6.36 +- 0.07 over the baryons' field on the background of the
Planck 2018 fit, and §4.2 that the law as written boosts the baryons' field 12 to 38 times where the data need 6.4, and
that MOND's simple function gives 4.3 to 12 times the Planck lensing power (Table 2). This script computes those
numbers. With the mass beyond the baryons smooth, the lensing potential is sourced by the baryons alone, which trace the
matter field of the Planck 2018 best fit (PBF); a boost nu multiplies their lensing. It computes:
  0. the data files and their SHA-256;
  1. the standard model at the Planck 2018 best fit (TT,TE,EE+lowE+lensing, Plik): the Limber integrals against CAMB,
     the bandpower fits of the lensing amplitude and the cosmic shear's S8 against the measurements;
  2. the model's flat background and the baryons' share;
  3. the smooth dark mass with no boost: the deficit of the lensing of the microwave background and of the shear;
  4a. the constant boost nu that each measurement requires, and one nu for both;
  4b. a boost nu(k, z) set by the baryons' own linear field, per scale or as an external field, with MOND's simple and
      standard functions at a0 = 1.2e-10 m/s^2, and its predictions;
  5. the field of a linear component clustered like the PBF field, boosted by the simple function, against the ambient
     ceilings of Paper II §3.1 (0.024 and 0.011 a_MOND);
  6. the sensitivity of the required constant nu to the baryon density, a bias, feedback, a faint pattern of the dark
     mass, the field and the source plane.

Inputs, under the data folder given as the first argument (default data/ at the repository root), read only with
numpy.loadtxt:
  planck2018-lensing/   the Planck 2018 lensing bandpowers (consext8, CMB-marginalized), with the windows in win/ and
                        lensdelta/
  act-dr6/v1.2/         the ACT DR6 lensing likelihood data v1.2 (LAMBDA)
Output: web/lensing_window-results.txt, also printed.
Command, from the repository root (about a minute; up to six worker processes for the CAMB runs):
    python -I -B web/lensing_window.py data
Needs numpy, scipy and camb (tested with CAMB 2.0.5).
"""
import builtins
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))

import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.interpolate import CubicSpline, interp1d
from scipy.optimize import minimize_scalar, brentq
from scipy.stats import chi2 as chi2dist, norm

import web_lensing_core as rc
import runs

RESULTS = os.path.join(HERE, 'lensing_window-results.txt')
_OUT = []


def print(*args):
    """Print a line and keep it for the results file."""
    s = ' '.join(str(a) for a in args)
    _OUT.append(s)
    builtins.print(s, flush=True)

NWORK = 6
TEMPLATE_S8 = [0.08, 0.10, 0.13, 0.16, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
               0.55, 0.60, 0.65, 0.70, 0.74, 0.78, 0.812, 0.85, 0.90, 0.95,
               1.00, 1.10, 1.20, 1.35, 1.50, 1.75, 2.00, 2.50, 3.00]

# Published amplitudes and S8 values
CMB_PUBLISHED = [
    ('Planck 2018 MV, 8-400, CMB-marg. (Planck VIII Eq. 23)', 1.011, 0.028),
    ('ACT DR6 baseline (Qu et al. 2024)', 1.013, 0.023),
]
SHEAR = [  # name, S8, +err, -err
    ('KiDS-1000 COSEBIs (Asgari+2021)', 0.759, 0.024, 0.021),
    ('DES Y3 fiducial (Secco/Amon+2022)', 0.759, 0.025, 0.023),
    ('DES Y3 LCDM-optimized (Amon+2022)', 0.772, 0.018, 0.017),
    ('HSC Y3 real space (Li+2023)', 0.769, 0.031, 0.034),
    ('HSC Y3 Fourier (Dalal+2023)', 0.776, 0.032, 0.033),
    ('KiDS-Legacy (Wright+2025)', 0.815, 0.016, 0.021),
    ('DES Y6 NLA (DES Collab. 2026)', 0.798, 0.014, 0.015),
    ('DES Y6 TATT (DES Collab. 2026)', 0.783, 0.019, 0.015),
]

MPC_KPC = 3.0856775814913673e19   # metres per kiloparsec


def hdr(s):
    print()
    print('=' * 78)
    print(s)
    print('=' * 78)


def omch2_for(Om, base=rc.PBF):
    h = base['H0'] / 100.0
    omnu = base['mnu'] / 93.14
    return Om * h * h - base['ombh2'] - omnu


# ----------------------------------------------------------------------------
# helpers on spectra
# ----------------------------------------------------------------------------
L_NODES = np.unique(np.round(np.geomspace(2, 3000, 170)).astype(int))
L_FULL = np.arange(3001)


def full_from_nodes(vals_nodes):
    """interpolate a smooth ratio given at L_NODES onto L = 0..3000"""
    f = interp1d(np.log(L_NODES), vals_nodes, kind='cubic', fill_value='extrapolate')
    out = np.zeros(L_FULL.size)
    out[2:] = f(np.log(L_FULL[2:]))
    return out


class Shear:
    """S8-equivalent machinery: templates of the standard model at the model's Omega_m (the twin)."""

    def __init__(self, bg, templates, zmean=0.7, ell=(30.0, 2000.0), nell=60,
                 sig_e=0.27, neff_arcmin=7.0):
        self.bg = bg
        self.zmean = zmean
        self.ell = np.geomspace(ell[0], ell[1], nell)
        self.dell = np.gradient(self.ell)
        self.s8fac = np.sqrt(rc.OM_MODEL / 0.3)
        self.sig8 = np.array([t[0] for t in templates])
        Om = rc.OM_MODEL
        self.T = np.array([rc.shear_limber(self.ell, bg, t[1], lambda k, z: Om * np.ones_like(k),
                                           zmean) for t in templates])
        self.spl = CubicSpline(np.log(self.sig8), np.log(self.T), axis=0)
        # Gaussian weights for a generic stage-III survey, fiducial at S8 ~ 0.78
        nsr = neff_arcmin * (180.0 * 60.0 / np.pi) ** 2
        N = sig_e ** 2 / nsr
        Cfid = np.exp(self.spl(np.log(0.78 / self.s8fac)))
        self.w = self.dell * (2 * self.ell + 1) / (2.0 * (Cfid + N) ** 2)

    def C(self, P, omega_eff, bg=None):
        return rc.shear_limber(self.ell, bg or self.bg, P, omega_eff, self.zmean)

    def s8_eq(self, Cm, sel=None):
        w = self.w if sel is None else self.w * sel
        lo, hi = np.log(self.sig8[0]), np.log(self.sig8[-1])

        def f(ls8):
            Ct = np.exp(self.spl(ls8))
            return np.sum(w * (Ct - Cm) ** 2)
        r = minimize_scalar(f, bounds=(lo, hi), method='bounded',
                            options=dict(xatol=1e-7))
        s8 = np.exp(r.x) * self.s8fac
        edge = (r.x - lo < 1e-3) or (hi - r.x < 1e-3)
        return s8, edge

    def amp_vs(self, Cm, S8ref, sel=None):
        """least-squares power ratio of Cm to the template at S8ref"""
        w = self.w if sel is None else self.w * sel
        Ct = np.exp(self.spl(np.log(S8ref / self.s8fac)))
        return np.sum(w * Cm * Ct) / np.sum(w * Ct * Ct)


def nu_of_s8_target(sh, Cm1, s8_target, nu_lo=0.5, nu_hi=40.0):
    """constant nu that maps the unboosted model shear Cm1 onto s8_target"""
    def g(nu):
        s8, _ = sh.s8_eq(nu * nu * Cm1)
        return s8 - s8_target
    return brentq(g, nu_lo, nu_hi, xtol=1e-6)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main(datadir):
    t0 = time.time()
    pdir = os.path.join(datadir, 'planck2018-lensing')
    adir = os.path.join(datadir, 'act-dr6', 'v1.2')
    np.set_printoptions(linewidth=120, precision=4)

    hdr('0. Data files and their SHA-256 (untrusted downloads, read with numpy.loadtxt)')
    planck = rc.PlanckPR3Lensing(pdir)
    act = rc.ACTDR6Lensing(adir)
    actpl = rc.ACTDR6Lensing(adir, with_planck=True)
    for d, files in ((pdir, planck.files), (adir, sorted(set(act.files + actpl.files)))):
        for f in files:
            print('  %-66s %s' % (f, rc.sha256(os.path.join(d, f))[:16]))
    print('  Planck windows: win/window1-9.dat and lensdelta/window1-9.dat')
    print('  CAMB version:', __import__('camb').__version__)

    # ------------------------------------------------------------------ CAMB runs
    pbf = rc.PBF
    twin = dict(pbf)
    twin['omch2'] = omch2_for(rc.OM_MODEL)
    specs = [dict(name='pbf', cosmo=pbf, halofit='takahashi', lmax=3000, want_weyl=True, want_tot=True),
             dict(name='pbf_hm', cosmo=pbf, halofit='mead2020'),
             dict(name='pbf_fb78', cosmo=pbf, halofit='mead2020_feedback', logT_AGN=7.8),
             dict(name='pbf_fb83', cosmo=pbf, halofit='mead2020_feedback', logT_AGN=8.3),
             dict(name='twin_As', cosmo=twin, halofit='takahashi'),
             dict(name='twin_hm_s8', cosmo=twin, halofit='mead2020', sigma8=0.8120)]
    specs += [dict(name='tmpl_%.3f' % s, cosmo=twin, halofit='takahashi', sigma8=s) for s in TEMPLATE_S8]
    with ProcessPoolExecutor(max_workers=NWORK) as ex:
        camb_runs = {r['name']: r for r in ex.map(rc.camb_worker, specs)}
    R = camb_runs['pbf']
    zs, ks = R['zs'], R['ks']
    PG = {n: rc.PowerGrid(zs, ks, camb_runs[n]['Pnl_nonu']) for n in camb_runs}
    PGlin = rc.PowerGrid(zs, ks, R['Plin_nonu'])
    Pweyl = rc.PowerGrid(zs, ks, R['Pnl_weyl'])
    Ptot = rc.PowerGrid(zs, ks, R['Pnl_tot'])
    Om_pbf, Ob = R['Om'], R['Ob']

    # ------------------------------------------------------------------ 1. baseline
    hdr('1. LCDM baseline: Planck 2018 best fit (TT,TE,EE+lowE+lensing, Plik)')
    print('  CAMB: sigma8 = %.4f (table 0.8120), S8 = %.4f (0.8331), Om = %.4f (0.3158), Ob = %.5f'
          % (R['sigma8'], R['sigma8'] * np.sqrt(Om_pbf / 0.3), Om_pbf, Ob))
    print('  chi* = %.1f Mpc = %.4f c/H0, z* = %.2f' % (R['chistar'], R['chistar'] / (rc.C_KMS / pbf['H0']), R['zstar']))
    bg_pbf = rc.Background(np.r_[0.0, R['bg_z']], np.r_[0.0, R['bg_chi']], pbf['H0'], 'PBF')
    chi_n = rc._chi_nodes(R['chistar'])
    ckk_camb = R['clpp_camb'] * 2 * np.pi / 4.0
    lim_w = rc.cmb_kappa_limber_weyl(L_NODES, chi_n, bg_pbf.z_of_chi(chi_n), R['chistar'], Pweyl)
    lim_d = rc.cmb_kappa_limber(L_NODES, bg_pbf, R['chistar'], Ptot, lambda k, z: Om_pbf * np.ones_like(k))
    print('  Limber validation, ratio to CAMB full C_L^kk (nonlinear, Takahashi halofit):')
    print('     L    CAMB [L(L+1)]^2C^pp/2pi   Limber(Weyl)/CAMB   Limber(Om*delta_tot)/CAMB')
    for L in (8, 10, 20, 40, 100, 200, 400, 763, 1000, 2000, 3000):
        i = np.argmin(abs(L_NODES - L))
        LL = L_NODES[i]
        print('  %5d   %.4e            %.5f             %.5f' % (LL, R['clpp_camb'][LL], lim_w[i] / ckk_camb[LL], lim_d[i] / ckk_camb[LL]))

    print()
    print('  Bandpower fits of the amplitude A of the PBF spectrum (this computation):')
    rows = [('Planck 2018 PR3 MV 8-400 (CMB-marginalized cov.)', planck),
            ('ACT DR6 baseline 40-763 (CMB-marginalized cov., lens-only)', act),
            ('ACT DR6 + Planck PR4 baseline (CMB-marginalized cov.)', actpl)]
    Ameas = {}
    for name, lk in rows:
        A, s = lk.amplitude(ckk_camb)
        c2 = lk.chi2(ckk_camb)
        Ameas[name] = (A, s)
        print('    %-60s A = %.4f +- %.4f   chi2(PBF) = %.2f for %d bins' % (name, A, s, c2, lk.data.size))
    print('  Published: Planck 2018 1.011 +- 0.028 (Planck VIII Eq. 23); ACT DR6 1.013 +- 0.023 (Qu et al. 2024).')
    print()
    print('  Shear Limber validation against CAMB source windows (PBF, Smail n(z), raw C_l of the convergence):')
    import camb
    from camb import model as cmodel
    from camb.sources import SplinedSourceWindow
    Ptot_pbf = Ptot
    for zm in (0.6, 1.0):
        ells_v = np.array([30, 100, 300, 1000, 2000])
        mine = rc.shear_limber(ells_v, bg_pbf, Ptot_pbf, lambda k, z: Om_pbf * np.ones_like(k), zm)
        p = camb.CAMBparams()
        p.set_cosmology(H0=pbf['H0'], ombh2=pbf['ombh2'], omch2=pbf['omch2'], mnu=pbf['mnu'], omk=0, tau=pbf['tau'])
        p.InitPower.set_params(As=np.exp(pbf['lnAs']) * 1e-10, ns=pbf['ns'])
        p.set_for_lmax(2500, lens_potential_accuracy=1)
        p.NonLinear = cmodel.NonLinear_both
        p.NonLinearModel.set_params(halofit_version='takahashi')
        zz = np.linspace(0.001, 4.0, 800)
        p.SourceWindows = [SplinedSourceWindow(z=zz, W=rc.smail_nz(zz, zm), source_type='lensing')]
        p.SourceTerms.limber_windows = True
        cw = camb.get_results(p).get_source_cls_dict(raw_cl=True)['W1xW1']
        print('    z_mean %.1f: ratio this/CAMB at l = 30, 100, 300, 1000, 2000: %s'
              % (zm, ' '.join('%.4f' % (mine[i] / cw[l]) for i, l in enumerate(ells_v))))
    print()
    print('  Baseline S8 = %.4f against the cosmic-shear measurements (tension with Planck S8 = 0.832 +- 0.013,'
          % (R['sigma8'] * np.sqrt(Om_pbf / 0.3)))
    print('  Planck VI Table 1, errors combined in quadrature):')
    for name, s8, ep, em in SHEAR:
        print('    %-40s S8 = %.3f +%.3f -%.3f   difference %.1f sigma' % (name, s8, ep, em, (0.832 - s8) / np.hypot(ep, 0.013)))

    # ------------------------------------------------------------------ model background
    hdr('2. The model: the flat background, a smooth dark mass beyond the baryons, baryons tracing the PBF matter field')
    RH = rc.C_KMS / pbf['H0']
    bgm = rc.model_background(rc.OM_MODEL, pbf['H0'])
    chistar_m = float(bgm.chi_of_z(1090.0))
    print('  Background %s, H0 = %.2f, c/H0 = %.1f Mpc' % (bgm.label, pbf['H0'], RH))
    print('  chi(z=1090) on this background without radiation = %.1f Mpc = %.4f c/H0'
          % (chistar_m, chistar_m / RH))
    print('  chi(z = 3e5) = %.4f c/H0'
          % (bgm.chi[-1] / RH))
    Of = rc.OM_MODEL - Ob
    print('  Omega_b = %.5f (PBF omega_b / h^2), the dark mass Omega_d = Om - Omega_b = %.5f' % (Ob, Of))

    lim_pbf_ref = lim_w     # PBF Limber reference (Weyl), PBF geometry

    def cmb_model(omega_eff, P=None, bg=None, chistar=None, field_z=None):
        """model C_L^kk on 0..3000 by the ratio method against CAMB's PBF spectrum"""
        P = P or PG['pbf']
        bg = bg or bgm
        chistar = chistar or chistar_m
        lim = rc.cmb_kappa_limber(L_NODES, bg, chistar, P, omega_eff, field_z_of_chi=field_z)
        return ckk_camb * full_from_nodes(lim / lim_pbf_ref)

    def const(v):
        return lambda k, z: v * np.ones_like(k)

    ck_nb = cmb_model(const(Ob))
    ck_lcdm_m = cmb_model(const(Om_pbf), P=Ptot)   # PBF field with Om, in the model geometry
    print('  Geometry check: PBF field with Om*delta_tot in the model geometry / PBF:',
          ' L=40: %.4f  L=200: %.4f  L=600: %.4f' % tuple(ck_lcdm_m[[40, 200, 600]] / ckk_camb[[40, 200, 600]]))

    # shear machinery
    templates = [(camb_runs['tmpl_%.3f' % s]['sigma8'], PG['tmpl_%.3f' % s]) for s in TEMPLATE_S8]
    sh = {zm: Shear(bgm, templates, zmean=zm) for zm in (0.6, 0.8, 1.0)}
    shb = sh[0.8]
    sel_lin = (shb.ell < 300).astype(float)
    sel_nl = (shb.ell >= 300).astype(float)

    def shear_report(omega_eff, P=None, label='', zm=0.8):
        s = sh[zm]
        Cm = s.C(P or PG['pbf'], omega_eff)
        out = []
        for sel in (None, s.ell < 300, s.ell >= 300):
            s8, edge = s.s8_eq(Cm, None if sel is None else sel.astype(float))
            out.append((s8, edge))
        return Cm, out

    # PBF field itself in the model geometry, shear S8-equivalent
    Cpbf_m, s8pbf = shear_report(const(Om_pbf), P=Ptot)
    print('  Shear S8-equivalent of the PBF field with Om (model geometry, templates of the twin): %.4f'
          ' (l<300: %.4f, l>=300: %.4f); PBF S8 = 0.8331' % (s8pbf[0][0], s8pbf[1][0], s8pbf[2][0]))

    # ------------------------------------------------------------------ no boost
    hdr('3. A smooth dark mass, no boost')
    print('  [L(L+1)]^2 C_L^pp/2pi:     L     PBF (CAMB)      model       ratio')
    for L in (20, 60, 100, 200, 400, 700, 1500):
        pp_p = R['clpp_camb'][L]
        pp_m = ck_nb[L] * 4 / (2 * np.pi)
        print('                          %5d   %.4e   %.4e   %.5f' % (L, pp_p, pp_m, pp_m / pp_p))
    print('  (Omega_b/Omega_m,PBF)^2 = %.5f' % ((Ob / Om_pbf) ** 2))
    print()
    print('  CMB lensing deficit:')
    Amodel = {}
    for name, lk in rows:
        T_p = lk.template(ckk_camb) if lk is planck else lk.binned(ckk_camb)
        T_m = lk.template(ck_nb) if lk is planck else lk.binned(ck_nb)
        Ci = lk.cinv
        Am = (T_p @ Ci @ T_m) / (T_p @ Ci @ T_p)          # model amplitude in units of PBF
        Amodel[name] = Am
        A, s = Ameas[name]
        c2m, c2p = lk.chi2(ck_nb), lk.chi2(A * ckk_camb)
        dchi = c2m - c2p
        print('    %-58s A_model = %.4f (PBF units), A_model/A_meas = %.4f,' % (name, Am, Am / A))
        print('    %-58s (A_meas-A_model)/sigma = %.1f, chi2 model = %.1f vs %.1f -> sqrt(dchi2) = %.1f'
              % ('', (A - Am) / s, c2m, c2p, np.sqrt(max(dchi, 0))))
    for (name, Apub, spub), (rn, _) in zip(CMB_PUBLISHED, rows[:2]):
        Am = Amodel[rn]
        print('    published %-48s A = %.3f +- %.3f -> deficit %.1f sigma' % (name, Apub, spub, (Apub - Am) / spub))
    Cnb, s8nb = shear_report(const(Ob))
    print()
    print('  Cosmic shear (source mean z = 0.8, l = 30-2000): S8-equivalent = %.4f%s'
          % (s8nb[0][0], ' (template edge)' if s8nb[0][1] else ''))
    print('     l < 300: %.4f, l >= 300: %.4f; z_mean 0.6: %.4f, 1.0: %.4f'
          % (s8nb[1][0], s8nb[2][0], shear_report(const(Ob), zm=0.6)[1][0][0], shear_report(const(Ob), zm=1.0)[1][0][0]))
    print('     shear power relative to the PBF field (same geometry): %.4f'
          % (np.sum(shb.w * Cnb * Cpbf_m) / np.sum(shb.w * Cpbf_m ** 2)))
    for name, s8, ep, em in SHEAR:
        print('    %-40s S8 = %.3f +%.3f -%.3f -> formal deficit %.1f sigma' % (name, s8, ep, em, (s8 - s8nb[0][0]) / em))
    print('    (DES Y6 measures the shear at signal-to-noise 83, which bounds any meaningful sigma.)')

    # ------------------------------------------------------------------ 4a. a constant boost
    hdr('4a. The lensing window, constant nu: the boost required by each measurement')
    nu_cmb = {}
    for name, lk in rows:
        T_m = lk.template(ck_nb) if lk is planck else lk.binned(ck_nb)
        Ci = lk.cinv
        y = lk.data + (lk.fidcorr if lk is planck else 0.0)
        F = T_m @ Ci @ T_m
        nu2 = (T_m @ Ci @ y) / F
        snu2 = 1 / np.sqrt(F)
        nu = np.sqrt(nu2)
        nu_cmb[name] = (nu, snu2 / (2 * nu), nu2, snu2)
        print('  %-62s nu = %.3f +- %.3f  (nu^2 = %.2f +- %.2f)' % (name, nu, snu2 / (2 * nu), nu2, snu2))
    for (name, Apub, spub), (rn, _) in zip(CMB_PUBLISHED, rows[:2]):
        nu = np.sqrt(Apub / Amodel[rn])
        print('  from published %-47s nu = %.3f +- %.3f' % (name, nu, nu * spub / (2 * Apub)))
    print('  For reference Omega_m,PBF/Omega_b = %.3f and Om_model/Omega_b = %.3f' % (Om_pbf / Ob, rc.OM_MODEL / Ob))
    print()
    print('  Cosmic shear (constant nu that gives each measured S8, source mean z = 0.8):')
    nu_sh = {}
    for name, s8, ep, em in SHEAR:
        nu0 = nu_of_s8_target(shb, Cnb, s8)
        nup = nu_of_s8_target(shb, Cnb, s8 + ep)
        num = nu_of_s8_target(shb, Cnb, s8 - em)
        nu_sh[name] = (nu0, nup - nu0, nu0 - num)
        print('    %-40s nu = %.3f +%.3f -%.3f' % (name, nu0, nup - nu0, nu0 - num))
    s8_at = {}
    for nu in (5.0, 5.5, 6.0, 6.2, 6.4, 6.6, 7.0):
        s8_at[nu] = shb.s8_eq(nu * nu * Cnb)[0]
    print('  S8-equivalent at constant nu: ' + ', '.join('nu=%.1f: %.4f' % (k, v) for k, v in s8_at.items()))
    print('  dependence on the source mean redshift, nu for S8 = 0.776: z 0.6: %.3f, 0.8: %.3f, 1.0: %.3f'
          % tuple(nu_of_s8_target(sh[zm], sh[zm].C(PG['pbf'], const(Ob)), 0.776) for zm in (0.6, 0.8, 1.0)))
    print('  dependence on scales, nu for S8 = 0.776: l < 300: %.3f, l >= 300: %.3f' % (
        brentq(lambda nu: shb.s8_eq(nu * nu * Cnb, sel_lin)[0] - 0.776, 1, 40),
        brentq(lambda nu: shb.s8_eq(nu * nu * Cnb, sel_nl)[0] - 0.776, 1, 40)))
    print()
    print('  One nu for both? Joint fits of CMB lensing (ACT DR6 + Planck PR4 bandpowers) with each shear S8:')
    cname = rows[2][0]
    nuC, snuC, nu2C, snu2C = nu_cmb[cname]

    def s8_of_nu(nu):
        return shb.s8_eq(nu * nu * Cnb)[0]
    for name, s8, ep, em in SHEAR:
        def c2(nu):
            a = ((nu * nu - nu2C) / snu2C) ** 2
            s = s8_of_nu(nu)
            b = ((s - s8) / (em if s < s8 else ep)) ** 2
            return a + b
        r = minimize_scalar(c2, bounds=(3, 10), method='bounded')
        p = chi2dist.sf(r.fun, 1)
        print('    with %-40s nu = %.3f, chi2 = %.2f (1 dof), p = %.3f, %.1f sigma; nu_CMB - nu_shear = %.3f'
              % (name, r.x, r.fun, p, norm.isf(p / 2), nuC - nu_sh[name][0]))
    Cnb_at_nuC = nuC ** 2 * Cnb
    print('  At the CMB-lensing nu = %.3f the shear S8-equivalent is %.4f (all l), %.4f (l<300), %.4f (l>=300)'
          % (nuC, shb.s8_eq(Cnb_at_nuC)[0], shb.s8_eq(Cnb_at_nuC, sel_lin)[0], shb.s8_eq(Cnb_at_nuC, sel_nl)[0]))
    print('  and its shear power relative to the S8 = 0.776 template is %.3f' % shb.amp_vs(Cnb_at_nuC, 0.776))

    # ------------------------------------------------------------------ 4b. a boost set by the baryons' field
    hdr('4b. The lensing window, MOND-motivated nu(k, z) from the linear field of the baryons')
    zz = zs[zs <= 30.0]
    plin = R['Plin_nonu']
    H0 = pbf['H0']
    # per-ln-k Newtonian acceleration of the baryons' linear field and its rms
    g_lnk = np.array([rc.accel_per_lnk(Ob, z, ks, plin[i], H0) for i, z in enumerate(zs)])
    print('  Newtonian peculiar acceleration of the linear baryon field, units of a0 = 1.2e-10 m/s^2:')
    print('     z     per ln k at k = 0.01, 0.03, 0.1, 0.3, 1 /Mpc            3D rms (unsmoothed, R=1, 2, 4 Mpc)')
    for z in (0.0, 0.5, 1.0, 2.0, 5.0):
        i = np.argmin(abs(zs - z))
        per = [np.interp(np.log(kk), np.log(ks), g_lnk[i]) / rc.A_MOND for kk in (0.01, 0.03, 0.1, 0.3, 1.0)]
        rms = [rc.accel_rms(Ob, zs[i], ks, plin[i], H0, R=Rs) / rc.A_MOND for Rs in (None, 1.0, 2.0, 4.0)]
        print('  %5.1f   ' % zs[i] + ' '.join('%.2e' % v for v in per) + '     ' + ' '.join('%.2e' % v for v in rms))
    yrms = np.array([rc.accel_rms(Ob, z, ks, plin[i], H0, R=2.0) / rc.A_MOND for i, z in enumerate(zs)])
    _yr = interp1d(zs, np.log(yrms), kind='cubic')

    def yrms_f(z):
        z = np.asarray(z, float)
        zc = np.minimum(z, zs[-1])
        return np.exp(_yr(zc)) * (1.0 + z) / (1.0 + zc)
    lg = rc.PowerGrid(zs, ks, np.maximum(g_lnk, 1e-300), zpow=1.0)

    def y_scale(k, z):
        return lg(z, k) / rc.A_MOND

    nufun = dict(simple=rc.nu_simple, standard=rc.nu_standard)

    def nu_scale(kind):
        f = nufun[kind]

        def nu(k, z):
            y = np.maximum(y_scale(k, z), 1e-12)
            return f(y)
        return nu

    def nu_efe(kind, aniso=True):
        f = nufun[kind]

        def nu(k, z):
            ye = yrms_f(np.maximum(z, 0.0))
            v = f(ye)
            if aniso:
                L = rc.log_slope(f, ye)
                v = v * np.sqrt(rc.efe_power_factor(L))
            return v * np.ones_like(k)
        return nu

    variants = [('per-scale field, simple nu', nu_scale('simple')),
                ('per-scale field, standard nu', nu_scale('standard')),
                ('external field (rms, R=2 Mpc), simple nu, QUMOND response', nu_efe('simple')),
                ('external field (rms, R=2 Mpc), standard nu, QUMOND response', nu_efe('standard')),
                ('external field (rms, R=2 Mpc), simple nu, isotropic', nu_efe('simple', False))]
    print()
    print('  Effective nu at sample points (k in 1/Mpc):')
    print('  %-62s %s' % ('variant', '  '.join('k=%.2g,z=%g' % (k, z) for k, z in ((0.03, 0.5), (0.3, 0.5), (0.03, 2.0), (0.3, 2.0)))))
    for name, nu in variants:
        vals = [float(nu(np.array([k]), np.array([z]))[0]) for k, z in ((0.03, 0.5), (0.3, 0.5), (0.03, 2.0), (0.3, 2.0))]
        print('  %-62s %s' % (name, '  '.join('%10.2f' % v for v in vals)))
    print()
    print('  Predictions (CMB amplitude relative to PBF from the bandpower fit; shear S8-equivalent):')
    print('  %-62s %9s %9s %9s %10s %10s' % ('variant', 'A_Planck', 'A_ACT', 'A_ACT+Pl', 'S8eq all', 'S8eq l>300'))
    preds = {}
    for name, nu in variants:
        oe = lambda k, z, nu=nu: nu(k, z) * Ob
        ck = cmb_model(oe)
        As = []
        for nm, lk in rows:
            T_p = lk.template(ckk_camb) if lk is planck else lk.binned(ckk_camb)
            T_m = lk.template(ck) if lk is planck else lk.binned(ck)
            As.append((T_p @ lk.cinv @ T_m) / (T_p @ lk.cinv @ T_p))
        Cm = shb.C(PG['pbf'], oe)
        s8a, ea = shb.s8_eq(Cm)
        s8n, en = shb.s8_eq(Cm, sel_nl)
        pa = shb.amp_vs(Cm, 0.776)
        preds[name] = (As, s8a, pa)
        print('  %-62s %9.3f %9.3f %9.3f %9.3f%s %9.3f%s   shear power / S8=0.776: %.2f'
              % (name, As[0], As[1], As[2], s8a, '+' if ea else ' ', s8n, '+' if en else ' ', pa))
    print('  (+ marks an S8-equivalent at the edge of the template range, sigma8 = 3.0, so a lower bound.)')
    print('  Measured: A = 1.010 +- 0.026 (Planck), 1.016 +- 0.026 (ACT), 1.008 +- 0.021 (ACT+Planck PR4).')

    # external field needed to bring MOND's boost down to the required nu
    nreq = nuC
    rM = np.sqrt(6.674e-11 * 1.0e11 * 1.989e30 / rc.A_MOND) / (MPC_KPC)
    for kind in ('simple', 'standard'):
        f = nufun[kind]
        y_need = brentq(lambda y: f(y) - nreq, 1e-6, 10)
        print('  %s nu equals the required %.2f at g_N = %.4f a0 (total field e = %.3f a0);'
              ' r_M/e for 1e11 Msun = %.1f kpc / %.3f = %.0f kpc'
              % (kind, nreq, y_need, y_need * nreq, rM, y_need * nreq, rM / (y_need * nreq)))

    # ------------------------------------------------------------------ ambient field
    hdr('5. The ambient ceiling and the factor 3.5-4')
    i0 = 0
    print('  3D rms Newtonian peculiar acceleration at z = 0 of a linear component clustered like the PBF field,')
    print('  boosted by the simple function in the total field, against the ambient ceilings (units of a0 = 1.2e-10 m/s^2):')
    print('  %-44s %8s %8s %8s %9s %9s %9s' % ('component (top-hat R = 2 Mpc)', 'g_N', 'nu', 'g_tot', '/0.024', '/0.011', '/0.038'))
    comps = [('the dark mass clustered like CDM (Omega = %.3f)' % Of, Of),
             ('all matter clustered (Omega = %.4f)' % rc.OM_MODEL, rc.OM_MODEL),
             ('PBF matter (Omega = %.4f)' % Om_pbf, Om_pbf),
             ('baryons alone (Omega = %.4f)' % Ob, Ob),
             ('baryons + the dark mass at 5% contrast', Ob + 0.05 * Of),
             ('the dark mass at 5% contrast alone', 0.05 * Of)]
    for name, Om_c in comps:
        for Rs in (2.0,):
            gN = rc.accel_rms(Om_c, 0.0, ks, plin[i0], H0, R=Rs) / rc.A_MOND
            nu = float(rc.nu_simple(gN))
            gt = nu * gN
            print('  %-44s %8.5f %8.2f %8.4f %9.2f %9.2f %9.2f' % (name, gN, nu, gt, gt / 0.024, gt / 0.011, gt / 0.038))
    for Rs in (1.0, 4.0):
        gN = rc.accel_rms(Of, 0.0, ks, plin[i0], H0, R=Rs) / rc.A_MOND
        gt = float(rc.nu_simple(gN)) * gN
        print('  the dark mass clustered like CDM, R = %.0f Mpc: g_N = %.5f, g_tot = %.4f, /0.024 = %.2f' % (Rs, gN, gt, gt / 0.024))
    gNb = rc.accel_rms(Ob, 0.0, ks, plin[i0], H0, R=2.0) / rc.A_MOND
    print('  the lensing window, constant nu = %.2f on the baryons: g_tot = %.4f a0, /0.024 = %.2f, /0.011 = %.2f'
          % (nuC, nuC * gNb, nuC * gNb / 0.024, nuC * gNb / 0.011))
    gNbp = rc.accel_rms(Ob + 0.05 * Of, 0.0, ks, plin[i0], H0, R=2.0) / rc.A_MOND
    nu5 = nuC * Ob / (Ob + 0.05 * Of)
    print('  the lensing window with a 5%% correlated pattern boosted alike: nu = %.2f, g_tot = %.4f a0 (the lensing pins the total field)'
          % (nu5, nu5 * gNbp))
    gNf = rc.accel_rms(Of, 0.0, ks, plin[i0], H0, R=2.0) / rc.A_MOND
    gts = float(rc.nu_standard(gNf)) * gNf
    print('  the dark mass clustered like CDM under the standard function: g_tot = %.4f a0, /0.024 = %.2f' % (gts, gts / 0.024))
    print('  The boost itself at that field: simple %.2f, standard %.2f'
          % (float(rc.nu_simple(gNf)), float(rc.nu_standard(gNf))))
    for z in (0.5, 1.0, 2.0):
        iz = np.argmin(abs(zs - z))
        gz = rc.accel_rms(Ob, zs[iz], ks, plin[iz], H0, R=2.0) / rc.A_MOND
        print('  baryons alone at z = %.1f: g_N = %.5f a0, simple nu = %.2f, MOND g_tot = %.4f a0, the lensing window g_tot = %.4f a0'
              % (zs[iz], gz, float(rc.nu_simple(gz)), float(rc.nu_simple(gz)) * gz, nuC * gz))
    # largest pattern contrast that keeps the boosted field of the dark mass and the baryons inside each ceiling
    for ceil in (0.024, 0.011):
        def gt_of_eps(eps):
            gN = rc.accel_rms(Ob + eps * Of, 0.0, ks, plin[i0], H0, R=2.0) / rc.A_MOND
            return float(rc.nu_simple(gN)) * gN - ceil

        def gt_f_only(eps):
            gN = rc.accel_rms(eps * Of, 0.0, ks, plin[i0], H0, R=2.0) / rc.A_MOND
            return float(rc.nu_simple(gN)) * gN - ceil
        e1 = brentq(gt_f_only, 1e-6, 1.0) if gt_f_only(1.0) > 0 else np.nan
        try:
            e2 = brentq(gt_of_eps, 0.0, 1.0)
        except ValueError:
            e2 = np.nan
        print('  ceiling %.3f a0: the pattern of the dark mass alone passes for contrast <= %.3f; with the baryons for <= %s'
              % (ceil, e1, ('%.3f' % e2) if np.isfinite(e2) else 'none (baryons alone exceed it)'))

    # ------------------------------------------------------------------ sensitivities
    hdr('6. Sensitivity of the required constant nu')
    nm_c = rows[2][0]

    def req_nu(omega_eff_unit, P=None, bg=None, chistar=None, field_z=None, shear_s8=0.776, zm=0.8):
        """nu^2 from ACT+Planck bandpowers and nu for a shear S8, for Omega_eff = nu * omega_eff_unit"""
        ck = cmb_model(omega_eff_unit, P=P, bg=bg, chistar=chistar, field_z=field_z)
        T_m = actpl.binned(ck)
        F = T_m @ actpl.cinv @ T_m
        nu2 = (T_m @ actpl.cinv @ actpl.data) / F
        Cm = sh[zm].C(P or PG['pbf'], omega_eff_unit, bg=bg)
        nus = nu_of_s8_target(sh[zm], Cm, shear_s8)
        return np.sqrt(nu2), (1 / np.sqrt(F)) / (2 * np.sqrt(nu2)), nus

    base = req_nu(const(Ob))
    print('  nu_CMB from the ACT DR6 + Planck PR4 bandpowers; nu_shear for S8 = 0.776 (HSC Y3 Fourier, mid-set);')
    print('  A0 is the unboosted CMB amplitude (PBF units), with its deficit against ACT+Planck;')
    print('  A_MOND is the CMB amplitude predicted by the external-field simple-nu variant of 4b.')
    print('  %-66s %8s %8s %10s %8s %8s %8s' % ('case', 'nu_CMB', '+-', 'nu_shear', 'A0', 'deficit', 'A_MOND'))
    Aact, sact = Ameas[nm_c]

    def extras(unit_omega, Ob_eff):
        ck0 = cmb_model(unit_omega)
        Tp = actpl.binned(ckk_camb)
        T0 = actpl.binned(ck0)
        A0 = (Tp @ actpl.cinv @ T0) / (Tp @ actpl.cinv @ Tp)
        # MOND external-field variant for this baryon density / bias
        yr = np.array([rc.accel_rms(Ob_eff, z, ks, plin[i], H0, R=2.0) / rc.A_MOND for i, z in enumerate(zs)])
        ylog = interp1d(zs, np.log(yr), kind='cubic')

        def nu_m(k, z):
            zc = np.minimum(np.maximum(z, 0.0), zs[-1])
            ye = np.exp(ylog(zc)) * (1.0 + np.maximum(z, 0.0)) / (1.0 + zc)
            L = rc.log_slope(rc.nu_simple, ye)
            return rc.nu_simple(ye) * np.sqrt(rc.efe_power_factor(L)) * np.ones_like(k)
        ckm = cmb_model(lambda k, z: nu_m(k, z) * unit_omega(k, z))
        Tm = actpl.binned(ckm)
        Am = (Tp @ actpl.cinv @ Tm) / (Tp @ actpl.cinv @ Tp)
        return A0, (Aact - A0) / sact, Am

    print('  %-66s %8.3f %8.3f %10.3f %8.4f %8.1f %8.2f' % (('baseline (PBF field, b = 1, eps = 0, chi* at z=1090)',) + tuple(base) + extras(const(Ob), Ob)))
    cases = []
    H0_sh = 73.04
    for lab, ob in (('Omega_b = %.4f (omega_b of PBF with H0 = 73.04)' % (pbf['ombh2'] / (H0_sh / 100) ** 2), pbf['ombh2'] / (H0_sh / 100) ** 2),
                    ('Omega_b = 0.0450', 0.0450),
                    ('Omega_b = 0.0530 (FRB census, 0.051/h70 at h70 = 0.962)', 0.051 / (pbf['H0'] / 70.0))):
        cases.append((lab, const(ob), ob))
    for b in (0.8, 1.2, 1.5, 2.0):
        cases.append(('bias b = %.1f' % b, const(b * Ob), b * Ob))
    # scale-dependent bias from HMcode-2020 feedback relative to its dark-matter-only run
    for nm, lab in (('pbf_fb78', '7.8'), ('pbf_fb83', '8.3')):
        ratio = np.sqrt(camb_runs[nm]['Pnl_nonu'] / camb_runs['pbf_hm']['Pnl_nonu'])
        bk = rc.PowerGrid(zs, ks, ratio, zpow=0.0)
        cases.append(('feedback-suppressed baryon field, HMcode-2020 logT_AGN = %s' % lab,
                      lambda k, z, bk=bk: Ob * bk(z, k), Ob))
    cases.append(('dark-mass pattern eps = 0.05, correlated, boosted with the baryons',
                  const(Ob + 0.05 * Of), Ob + 0.05 * Of))
    for lab, oe, obe in cases:
        print('  %-66s %8.3f %8.3f %10.3f %8.4f %8.1f %8.2f' % ((lab,) + tuple(req_nu(oe)) + extras(oe, obe)))
    print('  Faint pattern of the dark mass, delta_d = eps * delta_matter:')
    for eps in (0.01, 0.02, 0.05):
        for mode in ('correlated, boosted with the baryons', 'correlated, not boosted', 'uncorrelated, boosted'):
            if mode.startswith('correlated, boosted'):
                # nu multiplies (Ob + eps Of)
                r_ = req_nu(const(Ob + eps * Of))
                print('    eps = %.2f, %-40s nu_CMB = %.3f +- %.3f, nu_shear = %.3f' % (eps, mode, *r_))
            elif mode.startswith('correlated, not'):
                # Omega_eff = nu Ob + eps Of: solve CMB by scanning nu
                def ckf(nu, eps=eps):
                    return cmb_model(const(nu * Ob + eps * Of))
                def c2nu(nu):
                    return actpl.chi2(ckf(nu))
                r = minimize_scalar(c2nu, bounds=(1.0, 12.0), method='bounded')
                nus = brentq(lambda nu: shb.s8_eq(shb.C(PG['pbf'], const(nu * Ob + eps * Of)))[0] - 0.776, 1.0, 20.0)
                print('    eps = %.2f, %-40s nu_CMB = %.3f,          nu_shear = %.3f' % (eps, mode, r.x, nus))
            else:
                r_ = req_nu(const(np.sqrt(Ob ** 2 + (eps * Of) ** 2)))
                print('    eps = %.2f, %-40s nu_CMB = %.3f +- %.3f, nu_shear = %.3f' % (eps, mode, *r_))
    ck5 = cmb_model(const(Ob + 0.05 * Of))
    T_p = actpl.binned(ckk_camb)
    T_m = actpl.binned(ck5)
    print('  No boost with a 5%% correlated pattern: A_model = %.4f (PBF units), deficit %.1f sigma (ACT+Planck)'
          % ((T_p @ actpl.cinv @ T_m) / (T_p @ actpl.cinv @ T_p),
             (Ameas[nm_c][0] - (T_p @ actpl.cinv @ T_m) / (T_p @ actpl.cinv @ T_p)) / Ameas[nm_c][1]))
    print('  Field and geometry:')
    for lab, kw in (('field of the twin at PBF A_s (sigma8 = %.4f)' % camb_runs['twin_As']['sigma8'], dict(P=PG['twin_As'])),
                    ('field of the twin at sigma8 = 0.812 (HMcode-2020)', dict(P=PG['twin_hm_s8'])),
                    ('PBF field with HMcode-2020 instead of Takahashi halofit', dict(P=PG['pbf_hm'])),
                    ('source plane at %.3f c/H0 (the LCDM chi*)' % (R['chistar'] / RH), dict(chistar=R['chistar']))):
        print('  %-66s %8.3f %8.3f %10.3f' % ((lab,) + req_nu(const(Ob), **kw)))
    # halo-scale shortfall toy
    print('  Halo-scale toy: nu = nu_req on linear scales, nu_req/f above k = 1 h/Mpc (cluster shortfall f):')
    for f in (1.5, 2.0):
        kcut = 1.0 * pbf['H0'] / 100.0
        def oe(k, z, f=f):
            return Ob * np.where(k < kcut, 1.0, 1.0 / f)
        Cm = shb.C(PG['pbf'], oe)
        s8a = shb.s8_eq(base[0] ** 2 * Cm)[0]
        s8n = shb.s8_eq(base[0] ** 2 * Cm, sel_nl)[0]
        print('    f = %.1f: shear S8-equivalent at nu_CMB = %.3f: %.3f (all l), %.3f (l >= 300)' % (f, base[0], s8a, s8n))
    print()
    print('Total run time %.1f s' % (time.time() - t0))
    with open(RESULTS, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(_OUT) + '\n')


if __name__ == '__main__':
    main(runs.data_folder(sys.argv))
