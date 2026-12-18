r"""The acoustic peaks refitted under further closures of the boost on the baryons' offset, and the chi^2 of the two
drives at the standard fit's parameters.

Paper II §4.1 states that a boost on every positive offset of the baryons, which the binding clause excludes, would
leave the acoustic peaks 8.5 to 10.8 standard deviations behind the standard model under the rule's drive and 1.8
under a drive on the whole field. Those boosts leave the deficits of the offset unboosted, as the floor of Paper II's
Eq. (6) does. This script computes them with the fit, the ratios, the lensing and the likelihood of peaks_fit.py
(Theory, Ratios, fit, chi2_terms), whose outer iteration it repeats (run_model of peaks_fit.main), with coefficient
tables of its own. With the deficits unboosted the boosted source is the positive part of the offset, max(offset, 0),
whose part coherent with the offset is half of it and whose field has an rms of S_PLUS = 0.512 times the offset
field's; under the rule's drive that field sets the stretch.

S_PLUS (s_plus()). For a Gaussian offset contrast delta of variance sigma^2, max(delta, 0) = delta/2 + |delta|/2. The
part delta/2 carries 1/4 of the offset field's variance. The leading term of |delta|/2 beyond its mean, its second
Hermite term, has the correlation function xi^2 / (4 pi sigma^2), with xi that of the offset, and so adds the share
int r xi^2 dr / (4 pi sigma^2) / int Delta^2 / k^2 dln k of the offset field's variance; higher terms are not counted.
The share is computed from CAMB's spectrum of the offset (Planck 2018, N_eff = 3.046) at redshifts 1090, 500 and 200,
with k up to 30 and to 3 /Mpc, and the largest, 0.0121 at redshift 1090 with k up to 3 /Mpc, gives
S_PLUS = sqrt(1/4 + 0.0121) = 0.5120; the coefficients take it to three decimals. It takes about two seconds.

VARIANTS, each written to web/peaks_refit-<variant>-results.txt:
  ref       the chi^2 of the drives on gathered mass (iii) and on the whole field (ii) at the standard fit's parameters,
            without refitting; peaks_fit.py gives +637.90 and +19.11 (known answer).
  iii-msc   the rule's drive, deficits unboosted, self-consistently: the coefficient 0.5 <l - 1> with the stretch set by
            the field of max(offset, 0); 10.8 standard deviations.
  iii-rsc   as iii-msc with the mean linear response in place of the mean stretch less one; 8.5 standard deviations.
  ii-msc    the drive on the whole field with the deficits unboosted: the coefficient 0.5 <l - 1> at the whole field's
            rms; 1.8 standard deviations.

Inputs, under the data folder given as the first argument (default data/ at the repository root):
planck2018-plik-lite-2026-11-30/ (peaks_likelihood.py).
Commands, from the repository root (11 to 24 minutes each, run in parallel):
    python -I -B web/peaks_refit.py data ref
    python -I -B web/peaks_refit.py data iii-msc
    python -I -B web/peaks_refit.py data iii-rsc
    python -I -B web/peaks_refit.py data ii-msc
Needs numpy, scipy and camb.
"""
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import peaks_fit as pf  # noqa: E402
import peaks_likelihood as plk  # noqa: E402
import peaks_stretch as pst  # noqa: E402

S_PLUS = None       # rms of the field of max(offset, 0) over the offset field's, set by s_plus() in main


def s_plus(zs=(1090.0, 500.0, 200.0), kmaxes=(30.0, 3.0)):
    """The rms of the field of max(offset, 0) over the offset field's, for a Gaussian offset field: sqrt(1/4 + the
    largest share of the second Hermite term), and the shares by redshift and largest k (see the docstring)."""
    cf = pst.camb_fields(nnu=3.046, zs=list(zs), kmax=max(kmaxes))
    rgrid = np.geomspace(1e-3, 3e3, 3000)            # Mpc
    shares = {}
    for z in zs:
        k = cf[z]['k']
        delta = cf[z]['off'] * k                     # the offset's contrast per ln k, up to a constant factor
        for kmax in kmaxes:
            sel = k <= kmax
            kq, dq = k[sel], delta[sel]
            lnk = np.log(kq)
            xi = np.array([np.trapezoid(dq ** 2 * np.sinc(kq * r / math.pi), lnk) for r in rgrid])
            sig2 = float(np.trapezoid(dq ** 2, lnk))
            field = float(np.trapezoid(dq ** 2 / kq ** 2, lnk))
            shares[(z, kmax)] = float(np.trapezoid(rgrid * xi ** 2, rgrid)) / (4.0 * math.pi * sig2) / field
    return math.sqrt(0.25 + max(shares.values())), shares


EXTRA = {
    'mean_sc': lambda r: 0.5 * pst.maxwell_mean(lambda u: pst.gathered_stretch(u / pst.A0) - 1.0, S_PLUS * r['off']),
    'resp_sc': lambda r: 0.5 * pst.maxwell_mean(lambda u: pst.gathered_response(u / pst.A0), S_PLUS * r['off']),
    'whole_unb': lambda r: 0.5 * pst.maxwell_mean(lambda u: pst.stretch(u / pst.A0) - 1.0, r['all']),
}
NEEDED = set()
_orig_coefficients = pst.coefficients


def lbar_table(rms_by_z):
    """As peaks_stretch.lbar_table, computing only the coefficients that the run needs, plus the extra tables."""
    zs = np.array(sorted(rms_by_z.keys(), reverse=True))
    names = ('whole', 'gathered', 'gathered_light', 'gathered_response') + tuple(sorted(EXTRA))
    tab = {n: np.full(zs.size, np.nan) for n in names}
    for i, z in enumerate(zs):
        r = rms_by_z[float(z)]
        if NEEDED & {'whole', 'gathered', 'gathered_light', 'gathered_response'}:
            c = _orig_coefficients(r['all'], r['off'], r['rad'])
            for n in ('whole', 'gathered', 'gathered_light', 'gathered_response'):
                tab[n][i] = c[n]
        for n in EXTRA:
            if n in NEEDED:
                tab[n][i] = EXTRA[n](r)
    return zs, tab


pst.lbar_table = lbar_table

VARIANTS = {
    'iii-msc': dict(name='gathered mass, deficits unboosted, self-consistent drive, mean stretch less one', coef='mean_sc',
                    variant='baryon', factor=1.0),
    'iii-rsc': dict(name='gathered mass, deficits unboosted, self-consistent drive, mean linear response', coef='resp_sc',
                    variant='baryon', factor=1.0),
    'ii-msc': dict(name='drive on the whole field, deficits unboosted, half the mean stretch less one at the whole field', coef='whole_unb',
                   variant='baryon', factor=1.0),
}


def main(variant):
    global S_PLUS
    T0 = time.time()
    lines = []

    def P(s=''):
        lines.append(s)
        print(s, flush=True)
        with open(os.path.join(HERE, f'peaks_refit-{variant}-results.txt'), 'w', encoding='utf-8', newline='\n') as fh:
            fh.write('\n'.join(lines) + '\n')

    lk = plk.PlikLite()
    th = pf.Theory(lk)
    rat = pf.Ratios()
    P(f'The acoustic peaks refitted, variant {variant} (peaks_refit.py)')
    # the standard model with the tau prior, as peaks_fit.main does it
    p_s, A_s, tot_s, m_s, cov_s = pf.fit(th, lk, pf.START, 1.0, None, True)
    sig = {n: math.sqrt(cov_s[i, i]) for i, n in enumerate(pf.PNAMES)}
    P(f"standard, tau prior: total chi^2 {tot_s:.2f} (peaks_fit.py: 583.01); " + ', '.join(f'{pf.LABEL[n]} {p_s[n]:.5f}' for n in pf.PNAMES)
      + f', A_planck {A_s:.5f}')

    if variant == 'ref':
        for key, rec in (('iii', 637.90), ('ii', 19.11)):
            spec = pf.MODELS[key]
            NEEDED.clear()
            NEEDED.add(spec['coef'])
            mod0 = rat.model(spec, p_s, iterations=2, deriv=False)
            m0 = th.binned(p_s, mod0)
            ref_tot = pf.chi2_terms(lk, m0, p_s, A_s, True)[0]
            i1090 = int(np.argmin(np.abs(mod0['coef'][0] - 1090.0)))
            P(f"({key}) {spec['name']}: at the standard fit's parameters, total {ref_tot:.2f}, {ref_tot - tot_s:+.2f} from the standard "
              f"model (peaks_fit.py: {rec:+.2f}); coefficient at z 1090 {mod0['coef'][1][i1090]:.4f}; "
              f"TT ratio at l 100, 220, 300, 540: " + ', '.join(f"{mod0['rTT'][l - 2]:.4f}" for l in (100, 220, 300, 540))
              + f'; run time {time.time() - T0:.0f} s')
        return

    spec = VARIANTS[variant]
    pf.MODELS[variant] = spec
    NEEDED.clear()
    NEEDED.add(spec['coef'])
    P(f"variant: {spec['name']}")
    if spec['coef'] in ('mean_sc', 'resp_sc'):
        s, shares = s_plus()
        S_PLUS = round(s, 3)
        P('   the field of max(offset, 0): the second Hermite term\'s share of the offset field\'s variance, by redshift and largest k: '
          + ', '.join(f'z {z:.0f}, k to {km:.0f}/Mpc: {v:.2e}' for (z, km), v in shares.items()))
        P(f'   S_PLUS = sqrt(1/4 + the largest share) = {s:.4f}, taken as {S_PLUS:.3f}')
    # reference without refitting
    mod0 = rat.model(spec, p_s, iterations=2, deriv=False)
    m0 = th.binned(p_s, mod0)
    ref_tot = pf.chi2_terms(lk, m0, p_s, A_s, True)[0]
    zs, cz = mod0['coef']
    P(f"   at the standard fit's parameters, without refitting: total {ref_tot:.2f}, {ref_tot - tot_s:+.2f} from the standard model")
    P('   coefficient: ' + ', '.join(f'z {zs[np.argmin(np.abs(zs - z))]:.0f}: {cz[np.argmin(np.abs(zs - z))]:.4f}'
                                     for z in (3000.0, 1500.0, 1090.0, 789.0, 490.0, 305.0, 100.0, 10.0)))
    P('   TT ratio at l 100, 220, 300, 400, 540, 800: ' + ', '.join(f"{mod0['rTT'][l - 2]:.4f}" for l in (100, 220, 300, 400, 540, 800)))
    P(f'   run time so far {time.time() - T0:.0f} s')

    # the outer iteration of peaks_fit.main (run_model), with the tau prior
    p, A = dict(p_s), A_s
    prev = None
    hist = []
    for outer in range(6):
        mod = rat.model(spec, p)
        p, A, tot, m, cov = pf.fit(th, lk, p, A, mod, True)
        hist.append(tot)
        P(f'   outer iteration {outer}: total {tot:.2f}; run time {time.time() - T0:.0f} s')
        if prev is not None and abs(tot - prev) < 0.1:
            break
        prev = tot
    mod = rat.model(spec, p, iterations=2, deriv=False)
    m = th.binned(p, mod)
    tot_final, c, pa, pt = pf.chi2_terms(lk, m, p, A, True)
    parts = lk.chi2_parts(m, A)
    d = tot_final - tot_s
    P(f"   refitted, tau prior: chi^2 {c:.2f} (TT {parts['TT']:.1f}, TE {parts['TE']:.1f}, EE {parts['EE']:.1f}), priors {pa:.2f} + {pt:.2f}, "
      f"total {tot_final:.2f}; Delta {d:+.2f} from the standard model, {math.sqrt(abs(d)):.1f} sigma")
    P('      ' + ', '.join(f'{pf.LABEL[n]} {p[n]:.5f}' for n in pf.PNAMES) + f', A_planck {A:.5f}')
    P('      shifts in the standard fit\'s sigma: ' + ', '.join(f'{pf.LABEL[n]} {(p[n] - p_s[n]) / sig[n]:+.2f}' for n in pf.PNAMES))
    P('      outer iterations ' + ', '.join(f'{x:.2f}' for x in hist))
    P(f'Run time {time.time() - T0:.0f} s.')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    for v in [a for a in sys.argv[2:] if not a.startswith('-')]:
        main(v)
