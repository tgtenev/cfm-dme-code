r"""The acoustic peaks under the rule of gathered mass, refitted to the Planck 2018 spectra.

The question. Paper II §4.1 states that no linear offset holds together before redshift 30, so by the binding clause
the law boosts nothing at linear order and the acoustic peaks are those of the standard model's equations. This script
computes how far the peaks would move if the law boosted the baryons' offset from the dark sessile mass, under each
drive, once the peaks are computed in the fabric's own equations and each model is refitted to the Planck 2018
spectra.

The models.
  (i)    no boost, the standard equations;
  (ii)   the drive on the whole field: the law adds (<l> - 1) times the field of the baryons' offset from the dark
         sessile mass, with <l> set by the whole field at a place;
  (iii)  the drive on gathered mass: the same addition with <l> set by the boosted field of the offset alone;
  (iii-a) as (iii) with deficits left unboosted, approximated by half the coefficient;
  (iii-b) as (iii) with the light's offsets gathered as well, in the source and in the drive;
  (iii-r) as (iii) with the mean linear response, <l - 1 + (1/3) x dl/dx>, in place of the mean stretch less one.
The coefficient is a function of time computed by peaks_stretch.py, first from CAMB's transfer functions and then
again from the solver's own evolved modes in the model, once within the fits and twice for the reported chi^2. Two
variants of (iii) test the window that confines the law inside the horizon, k^4 / (k^4 + (aH)^4) and
k^2 / (k^2 + (2 aH)^2) against k^2 / (k^2 + (aH)^2), and two more switch the boost off below redshift 200 under each
drive, (iii-z200) and (ii-z200). The variants are fitted with the prior on tau only.

The method. For each model the solver of peaks_solver.py gives the ratio of the unlensed spectra to its own
spectra without the boost at the same parameters (a difference over sqrt(TT EE) for TE). The ratio multiplies CAMB's
unlensed spectra, which CAMB's own lensing routine (camb.correlations.lensed_cls) then lenses with CAMB's lensing
potential, unchanged by the boost. The lensed spectra are binned and compared with the 613 band powers of Plik lite
(peaks_likelihood.py). The free parameters are omega_b, omega_c (the dark sessile mass), 100 theta_MC, n_s,
ln(10^10 A_s), tau and A_planck, with A_planck's prior 1 +- 0.0025 and, in the main fits, tau's prior 0.054 +- 0.007
from the low-multipole polarization; the fits with tau free drop that prior. The sum of neutrino masses is 0.06 eV and
N_eff is 3.046. Each fit holds the ratio fixed and minimizes chi^2 by Levenberg-Marquardt steps with CAMB; the ratio
is then recomputed at the new best fit and the fit repeated, until chi^2 changes by less than 0.1. Within a fit the
ratio is carried to first order in ln(10^10 A_s): every linear field scales as A_s^(1/2), so A_s changes the ratio
only through the coefficient, and one more run of the solver gives that derivative. Without it the fits with tau free,
which move A_s along its degeneracy with tau, settle at a fixed point of the iteration that is not the minimum. The
chi^2 reported for each model is evaluated with the ratio recomputed at its final best fit, with the coefficient
iterated twice. The fits with tau free start both from the model's own fit with the prior and from the standard fit
with tau free, and the lower result is reported.

It supports Paper II §4.1 with peaks_refit.py, which refits the closures that the paper states.

Known answers. They are those of peaks_solver.py, peaks_stretch.py and peaks_likelihood.py, which this script imports;
it repeats the likelihood's known answer at the start.

Inputs, under the data folder given as the first argument (default data/ at the repository root):
planck2018-plik-lite-2026-11-30/ (peaks_likelihood.py). Output: web/peaks_fit-results.txt.
Command, from the repository root (about three hours):
    python -I -B web/peaks_fit.py data
Needs numpy, scipy and camb.
"""
import math
import os
import sys
import time

import numpy as np

import camb
from camb import correlations

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import peaks_likelihood as plk  # noqa: E402
import peaks_solver as ps  # noqa: E402
import peaks_stretch as pst  # noqa: E402

PNAMES = ['ombh2', 'omch2', 'theta', 'ns', 'logA', 'tau']
LABEL = {'ombh2': 'omega_b', 'omch2': 'omega_c', 'theta': '100theta_MC', 'ns': 'n_s', 'logA': 'ln10^10A_s', 'tau': 'tau',
         'A': 'A_planck', 'H0': 'H0'}
START = dict(ombh2=0.02237, omch2=0.1200, theta=1.04092, ns=0.9649, logA=3.044, tau=0.0544)
DSTEP = dict(ombh2=1.0e-4, omch2=1.0e-3, theta=2.0e-4, ns=3.0e-3, logA=1.0e-2, tau=5.0e-3)
TAU_PRIOR = (0.054, 0.007)
LMAX_CAMB = 3500
LSOLVER = 3000
MODELS = {
    'ii': dict(name='drive on the whole field', coef='whole', variant='baryon', factor=1.0),
    'iii': dict(name='drive on gathered mass', coef='gathered', variant='baryon', factor=1.0),
    'iii-a': dict(name='gathered mass, deficits unboosted (half the coefficient)', coef='gathered', variant='baryon', factor=0.5),
    'iii-b': dict(name='gathered mass, the light gathered as well', coef='gathered_light', variant='light', factor=1.0),
    'iii-r': dict(name='gathered mass, the mean linear response', coef='gathered_response', variant='baryon', factor=1.0),
    'iii-w4': dict(name='gathered mass, window k^4/(k^4 + (aH)^4)', coef='gathered', variant='baryon', factor=1.0, window=(4, 1.0)),
    'iii-w2h': dict(name='gathered mass, window k^2/(k^2 + (2aH)^2)', coef='gathered', variant='baryon', factor=1.0, window=(2, 2.0)),
    'iii-z200': dict(name='gathered mass, boost off below redshift 200', coef='gathered', variant='baryon', factor=1.0, z_off=200.0),
    'ii-z200': dict(name='whole field, boost off below redshift 200', coef='whole', variant='baryon', factor=1.0, z_off=200.0),
}
LINES = []


def P(s=''):
    LINES.append(s)
    print(s, flush=True)


def save():
    with open(os.path.join(HERE, 'peaks_fit-results.txt'), 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(LINES) + '\n')


def As_of(p):
    return math.exp(p['logA']) * 1e-10


# ---- theory: CAMB, the solver's ratio, CAMB's lensing, the binning --------------------------------------------------
class Theory:
    def __init__(self, lk):
        self.lk = lk
        self.ncalls = 0

    def camb(self, p):
        cp = camb.CAMBparams()
        cp.set_cosmology(cosmomc_theta=p['theta'] / 100.0, ombh2=p['ombh2'], omch2=p['omch2'], mnu=0.06, nnu=3.046,
                         tau=p['tau'])
        cp.InitPower.set_params(As=As_of(p), ns=p['ns'])
        cp.set_for_lmax(LMAX_CAMB, lens_potential_accuracy=1)
        r = camb.get_results(cp)
        unl = r.get_unlensed_scalar_cls(lmax=LMAX_CAMB, CMB_unit='muK')        # D_l, columns TT, EE, BB, TE
        pp = r.get_lens_potential_cls(lmax=LMAX_CAMB)[:, 0]                    # [L(L+1)]^2 C_L^pp / 2 pi
        self.ncalls += 1
        return unl, pp, cp.H0

    @staticmethod
    def apply(unl, mod, p):
        """The solver's ratio on CAMB's unlensed D_l: TT and EE multiplied, TE shifted by the difference over
        sqrt(TT EE); above the solver's last multipole the values at that multipole are held. The ratio is carried
        to first order in ln(10^10 A_s), which changes it only through the coefficient, since every linear field
        scales as A_s^(1/2)."""
        out = unl.copy()
        L = np.arange(out.shape[0])
        idx = np.clip(L, 2, LSOLVER) - 2
        rTT, rEE, dTE = mod['rTT'][idx], mod['rEE'][idx], mod['dTE'][idx]
        if 'dr' in mod:
            dl = p['logA'] - mod['logA0']
            rTT = rTT + dl * mod['dr']['rTT'][idx]
            rEE = rEE + dl * mod['dr']['rEE'][idx]
            dTE = dTE + dl * mod['dr']['dTE'][idx]
        out[2:, 0] = unl[2:, 0] * rTT[2:]
        out[2:, 1] = unl[2:, 1] * rEE[2:]
        out[2:, 3] = unl[2:, 3] + dTE[2:] * np.sqrt(np.abs(unl[2:, 0] * unl[2:, 1]))
        return out

    def spectra(self, p, mod=None, lensed_ratio=False):
        unl, pp, H0 = self.camb(p)
        if mod is not None and not lensed_ratio:
            unl = self.apply(unl, mod, p)
        lensed = correlations.lensed_cls(unl, pp)
        if mod is not None and lensed_ratio:
            lensed = self.apply(lensed[:unl.shape[0]], mod, p)
        return lensed, H0

    def binned(self, p, mod=None, lensed_ratio=False):
        lensed, _ = self.spectra(p, mod, lensed_ratio)
        L = np.arange(lensed.shape[0])
        fac = np.zeros(L.size)
        fac[2:] = 2 * math.pi / (L[2:] * (L[2:] + 1.0))
        cl = lensed * fac[:, None]
        return self.lk.bin(cl[:, 0], cl[:, 3], cl[:, 1], lmin_of_arrays=0)


def chi2_terms(lk, m, p, A, tau_prior):
    c = lk.chi2(m, A)
    pa = ((A - 1.0) / plk.APL_SIGMA) ** 2
    pt = ((p['tau'] - TAU_PRIOR[0]) / TAU_PRIOR[1]) ** 2 if tau_prior else 0.0
    return c + pa + pt, c, pa, pt


def fit(th, lk, start, A0, mod, tau_prior, tol=0.005, maxit=20, verbose=False):
    """Levenberg-Marquardt on (omega_b, omega_c, 100 theta, n_s, ln 10^10 A_s, tau, A_planck) with the ratio fixed."""
    p, A = dict(start), A0
    m = th.binned(p, mod)
    tot = chi2_terms(lk, m, p, A, tau_prior)[0]
    lam = 1e-3
    icov = lk.icov
    F = None
    for it in range(maxit):
        J = np.zeros((plk.NBIN, 7))
        for i, n in enumerate(PNAMES):
            h = DSTEP[n]
            pp_, pm_ = dict(p), dict(p)
            pp_[n] += h
            pm_[n] -= h
            J[:, i] = (th.binned(pp_, mod) - th.binned(pm_, mod)) / (2 * h) / A ** 2
        J[:, 6] = -2.0 * m / A ** 3
        r = lk.X - m / A ** 2
        F = J.T @ icov @ J
        g = J.T @ icov @ r
        F[6, 6] += 1.0 / plk.APL_SIGMA ** 2
        g[6] += -(A - 1.0) / plk.APL_SIGMA ** 2
        if tau_prior:
            F[5, 5] += 1.0 / TAU_PRIOR[1] ** 2
            g[5] += -(p['tau'] - TAU_PRIOR[0]) / TAU_PRIOR[1] ** 2
        improved = False
        for _ in range(10):
            M = F + lam * np.diag(np.diag(F))
            dp = np.linalg.solve(M, g)
            pn = {n: p[n] + dp[i] for i, n in enumerate(PNAMES)}
            pn['tau'] = min(max(pn['tau'], 0.01), 0.30)
            An = A + dp[6]
            mn = th.binned(pn, mod)
            totn = chi2_terms(lk, mn, pn, An, tau_prior)[0]
            if totn < tot:
                gain = tot - totn
                p, A, m, tot = pn, An, mn, totn
                lam = max(lam / 4.0, 1e-6)
                improved = True
                break
            lam *= 6.0
        if verbose:
            print(f'      iteration {it}: chi^2 total {tot:.4f}, lambda {lam:.1e}', flush=True)
        if not improved or gain < tol:
            break
    cov = np.linalg.inv(F) if F is not None else None
    return p, A, tot, m, cov


# ---- the solver's ratio for a model at given parameters ------------------------------------------------------------
class Ratios:
    def __init__(self):
        self.lvals = ps.default_lvals(LSOLVER)
        self.bes = ps.BesselTables(self.lvals)
        self.cache = {}

    def background(self, p):
        return ps.Background(ombh2=p['ombh2'], omch2=p['omch2'], theta=p['theta'], ns=p['ns'], As=As_of(p), tau=p['tau'])

    def standard(self, p):
        key = tuple(round(p[n], 9) for n in PNAMES)
        if key not in self.cache:
            bg = self.background(p)
            L, C, sol = ps.spectra(bg, lvals=self.lvals, bessel=self.bes, record_from=15.0)
            cf = pst.camb_fields(theta=p['theta'], ombh2=p['ombh2'], omch2=p['omch2'], As=As_of(p), ns=p['ns'],
                                 tau=p['tau'], nnu=3.046)
            rms0 = {z: pst.rms_from_camb(cf, z) for z in pst.Z_GRID}
            self.cache = {key: (bg, L, C, sol, cf, rms0)}
        return self.cache[key]

    def model(self, spec, p, iterations=1, deriv=True, h=0.05):
        """Ratios of the model's unlensed spectra to the solver's own without the boost, at the parameters p.

        The coefficient starts from CAMB's fields and is recomputed `iterations` times from the solver's evolved modes
        in the model. With deriv, the ratio's derivative in ln(10^10 A_s) is added: every linear field scales as
        A_s^(1/2), so only the coefficient changes, and one more run with the fields scaled by exp(h/2) gives it."""
        bg, L, Cs, sol_s, cf, rms0 = self.standard(p)
        rms = dict(rms0)
        zs, tab = pst.lbar_table(rms)
        coef = tab[spec['coef']]
        hist = []

        def boost(c):
            return ps.Boost((zs, c), variant=spec['variant'], factor=spec['factor'], window=spec.get('window', (2, 1.0)),
                            z_off=spec.get('z_off'))

        for it in range(iterations + 1):
            _, Cm, sol_m = ps.spectra(bg, boost=boost(coef), lvals=self.lvals, bessel=self.bes, record_from=15.0)
            if it == iterations:
                break
            rms = dict(rms0)
            rms.update({z: {n: v[n] for n in ('all', 'off', 'rad')} for z, v in pst.rms_model(cf, sol_s, sol_m).items()})
            zs1, tab1 = pst.lbar_table(rms)
            assert np.allclose(zs1, zs)
            new = tab1[spec['coef']]
            sel = (zs1 >= 500) & (zs1 <= 3000)
            change = float(np.max(np.abs(new[sel] / coef[sel] - 1)))
            i1090 = int(np.argmin(np.abs(zs1 - 1090.0)))
            hist.append((coef[i1090], new[i1090], change))
            coef = new
        norm = np.sqrt(Cs[:, 0] * Cs[:, 1])
        mod = dict(rTT=Cm[:, 0] / Cs[:, 0], rEE=Cm[:, 1] / Cs[:, 1], dTE=(Cm[:, 2] - Cs[:, 2]) / norm,
                   L=L, Cm=Cm, Cs=Cs, coef=(zs, coef), hist=hist, sol_m=sol_m, sol_s=sol_s, logA0=p['logA'])
        if deriv:
            rms_h = {z: {n: v[n] * math.exp(h / 2.0) for n in ('all', 'off', 'rad')} for z, v in rms.items()}
            _, tab_h = pst.lbar_table(rms_h)
            _, Ch, _ = ps.spectra(bg, boost=boost(tab_h[spec['coef']]), lvals=self.lvals, bessel=self.bes, record_from=15.0)
            mod['dr'] = dict(rTT=(Ch[:, 0] / Cs[:, 0] - mod['rTT']) / h, rEE=(Ch[:, 1] / Cs[:, 1] - mod['rEE']) / h,
                             dTE=((Ch[:, 2] - Cs[:, 2]) / norm - mod['dTE']) / h)
        return mod


def describe_ratio(mod, P_):
    L, r1, r2, d = mod['L'], mod['rTT'], mod['rEE'], mod['dTE']
    for lo, hi in ((30, 100), (100, 300), (300, 600), (600, 1000), (1000, 1500), (1500, 2000), (2000, 2508)):
        s = (L >= lo) & (L < hi)
        iTT = np.argmax(np.abs(r1[s] - 1))
        iEE = np.argmax(np.abs(r2[s] - 1))
        P_(f'      l {lo:4d} to {hi:4d}: TT {r1[s].min():.4f} to {r1[s].max():.4f} (largest at l {L[s][iTT]}), '
           f'EE {r2[s].min():.4f} to {r2[s].max():.4f} (at l {L[s][iEE]}), TE shift {d[s].min():+.4f} to {d[s].max():+.4f} of sqrt(TT EE)')


def weyl_ratio(mod, P_):
    """The ratio of the Weyl potential (phi + psi) / 2 in the model to the standard one, as a pointer to lensing."""
    s_m, s_s = mod['sol_m'], mod['sol_s']
    bg = s_s.bg
    for zz in (1090.0, 200.0, 10.0, 2.0, 1.0):
        t = float(bg.tau_of_z(zz))
        i_m = int(np.argmin(np.abs(s_m.trec - t)))
        i_s = int(np.argmin(np.abs(s_s.trec - t)))
        cells = []
        for kk in (0.01, 0.03, 0.1, 0.3):
            j = int(np.argmin(np.abs(s_s.k - kk)))
            wm = s_m.R['phi'][i_m, j] + s_m.R['psi'][i_m, j]
            ws = s_s.R['phi'][i_s, j] + s_s.R['psi'][i_s, j]
            cells.append(f'{wm / ws:.4f} at k {s_s.k[j]:.3f}')
        P_(f'      z = {zz:6.0f}: ' + ', '.join(cells))


def main():
    T0 = time.time()
    sys.stdout.reconfigure(encoding='utf-8')
    P('The acoustic peaks under the rule of gathered mass, refitted to the Planck 2018 spectra (peaks_fit.py)')
    lk = plk.PlikLite()
    d = np.loadtxt(os.path.join(plk.DATA, 'Dl_planck2015fit.dat'))
    fac = d[:, 0] * (d[:, 0] + 1) / (2 * math.pi)
    c2 = lk.chi2(lk.bin(d[:, 1] / fac, d[:, 2] / fac, d[:, 3] / fac, lmin_of_arrays=2), 1.0)
    P(f'known answer (d): Plik lite at the release\'s reference spectrum gives chi^2 = {c2:.4f} against {-2 * plk.REF_LNL:.4f}')
    th = Theory(lk)
    rat = Ratios()
    # the lensing routine reproduces CAMB's lensed spectra
    cp = camb.CAMBparams()
    cp.set_cosmology(cosmomc_theta=START['theta'] / 100, ombh2=START['ombh2'], omch2=START['omch2'], mnu=0.06, nnu=3.046, tau=START['tau'])
    cp.InitPower.set_params(As=As_of(START), ns=START['ns'])
    cp.set_for_lmax(LMAX_CAMB, lens_potential_accuracy=1)
    r = camb.get_results(cp)
    lens_camb = r.get_lensed_scalar_cls(lmax=2508, CMB_unit='muK')
    mine, _ = th.spectra(START)
    dev = np.max(np.abs(mine[30:2509, [0, 1]] / lens_camb[30:2509, [0, 1]] - 1))
    P(f'the lensing routine on CAMB\'s unlensed spectra returns CAMB\'s lensed TT and EE within {dev:.1e} over l 30 to 2508')
    P('')

    results = {}

    def report_fit(key, label, p, A, tot, m, cov, tau_prior, mod=None):
        _, c, pa, pt = chi2_terms(lk, m, p, A, tau_prior)
        parts = lk.chi2_parts(m, A)
        _, H0 = th.spectra(p, None)
        results[(key, tau_prior)] = dict(p=dict(p), A=A, tot=tot, c=c, pa=pa, pt=pt, cov=cov, H0=H0, parts=parts, m=m)
        P(f"   {label}: chi^2 = {c:.2f} on {plk.NBIN} band powers (TT {parts['TT']:.1f}, TE {parts['TE']:.1f}, EE "
          f"{parts['EE']:.1f}, each with its own block), priors {pa:.2f} (A_planck) + {pt:.2f} (tau), total {tot:.2f}")
        P('      ' + ', '.join(f'{LABEL[n]} {p[n]:.5f}' for n in PNAMES) + f', A_planck {A:.5f}, H0 {H0:.2f} km/s/Mpc')

    # (i) the standard model
    P('(i) The standard model, no boost')
    for tau_prior in (True, False):
        p, A, tot, m, cov = fit(th, lk, START, 1.0, None, tau_prior)
        report_fit('i', 'tau prior' if tau_prior else 'tau free', p, A, tot, m, cov, tau_prior)
    sig = {n: math.sqrt(results[('i', True)]['cov'][i, i]) for i, n in enumerate(PNAMES)}
    P('   the standard fit\'s 1-sigma errors (from the curvature of chi^2): '
      + ', '.join(f'{LABEL[n]} {sig[n]:.5f}' for n in PNAMES))
    P(f'   run time so far {time.time() - T0:.0f} s')
    save()

    def run_model(key, tau_prior, start, A0, outer_max=6):
        spec = MODELS[key]
        p, A = dict(start), A0
        prev = None
        hist = []
        for outer in range(outer_max):
            mod = rat.model(spec, p)
            p, A, tot, m, cov = fit(th, lk, p, A, mod, tau_prior)
            hist.append(tot)
            if prev is not None and abs(tot - prev) < 0.1:
                break
            prev = tot
        # the ratio recomputed at the final best fit with the coefficient iterated twice, and chi^2 evaluated with it
        mod = rat.model(spec, p, iterations=2, deriv=False)
        m = th.binned(p, mod)
        tot_final = chi2_terms(lk, m, p, A, tau_prior)[0]
        return p, A, tot_final, m, cov, mod, hist

    for key in ('ii', 'iii', 'iii-a', 'iii-b', 'iii-r', 'iii-w4', 'iii-w2h', 'iii-z200', 'ii-z200'):
        spec = MODELS[key]
        P('')
        P(f"({key}) {spec['name']}")
        for tau_prior in ((True, False) if key in ('ii', 'iii', 'iii-a', 'iii-b') else (True,)):
            base = results[('i', tau_prior)]
            if tau_prior:
                # reference: the model at the standard fit's parameters, not refitted
                mod0 = rat.model(spec, base['p'], iterations=2, deriv=False)
                m0 = th.binned(base['p'], mod0)
                ref_tot = chi2_terms(lk, m0, base['p'], base['A'], tau_prior)[0]
                P(f"   reference, at the standard fit's parameters without refitting: total chi^2 {ref_tot:.2f}, "
                  f"{ref_tot - base['tot']:+.2f} from the standard model")
                h = mod0['hist']
                P('   the coefficient at redshift 1090: ' + ', then '.join(f'{a:.4f} -> {b:.4f} (largest change at z 500 to 3000: {c:.4f})' for a, b, c in h))
                P('   the ratio to the standard spectra at the standard fit\'s parameters:')
                describe_ratio(mod0, P)
                p, A, tot, m, cov, mod, hist = run_model(key, tau_prior, base['p'], base['A'])
                note = ''
            else:
                # tau free: from the model's own fit with the prior and from the standard fit with tau free
                runs = [run_model(key, tau_prior, results[(key, True)]['p'], results[(key, True)]['A']),
                        run_model(key, tau_prior, base['p'], base['A'])]
                totals = [x[2] for x in runs]
                p, A, tot, m, cov, mod, hist = runs[int(np.argmin(totals))]
                note = (f"; the start at the model's fit with the prior reaches {totals[0]:.2f}, the start at the standard "
                        f"fit with tau free {totals[1]:.2f}")
            report_fit(key, ('tau prior' if tau_prior else 'tau free') + ', refitted', p, A, tot, m, cov, tau_prior)
            dchi = tot - base['tot']
            P(f"      Delta chi^2 from the standard model {dchi:+.2f}, that is {math.sqrt(abs(dchi)):.1f} sigma "
              f"{'against' if dchi > 0 else 'for'} the model at equal numbers of parameters; outer iterations "
              + ', '.join(f'{x:.2f}' for x in hist) + note)
            if tau_prior:
                P('      shifts from the standard fit, in its 1-sigma errors: '
                  + ', '.join(f'{LABEL[n]} {(p[n] - base["p"][n]) / sig[n]:+.2f}' for n in PNAMES))
                m_l = th.binned(p, mod, lensed_ratio=True)
                P(f"      with the ratio applied to the lensed spectra instead: chi^2 total "
                  f"{chi2_terms(lk, m_l, p, A, tau_prior)[0]:.2f}")
                P('      the ratio at the refitted parameters:')
                describe_ratio(mod, P)
                if key in ('ii', 'iii', 'iii-b'):
                    P('      the Weyl potential over the standard one, a pointer to the lensing that the fit keeps standard:')
                    weyl_ratio(mod, P)
            P(f'   run time so far {time.time() - T0:.0f} s')
            save()

    # summary
    P('')
    P('Summary: refitted chi^2 on the 613 band powers plus the priors, and the difference from the standard model')
    for tau_prior in (True, False):
        base = results[('i', tau_prior)]['tot']
        P(f"   {'tau prior 0.054 +- 0.007' if tau_prior else 'tau free'}:")
        for key in ('i', 'ii', 'iii', 'iii-a', 'iii-b', 'iii-r', 'iii-w4', 'iii-w2h', 'iii-z200', 'ii-z200'):
            if (key, tau_prior) not in results:
                continue
            rr = results[(key, tau_prior)]
            dchi = rr['tot'] - base
            name = 'standard' if key == 'i' else MODELS[key]['name']
            P(f"      ({key}) {name}: total {rr['tot']:.2f} (Plik lite {rr['c']:.2f}), Delta {dchi:+.2f}, "
              f"{math.sqrt(abs(dchi)):.1f} sigma; tau {rr['p']['tau']:.4f}")
    P('')
    P(f'Run time {time.time() - T0:.0f} s.')
    save()


if __name__ == '__main__':
    main()
