r"""The test of the frozen scale on the RC100 disks at redshift 0.6 to 2.5: a scale that tracks the expansion rate
against the frozen one, with a common shift of the baryonic masses.

RESULTS SUPPORTED
  Paper I, Sect. 4.3 and Table 2. With RC100's decomposition and the masses as given, a scale that tracks the
  expansion rate (n = 1) gives chi2 413 against 156 for the frozen scale, and the two other decompositions disfavor it
  by 47 and 64; the cost is 252 in the 67 disks beyond z = 1.2 against 4 in the 33 below. With the masses as given the
  index is 0.03 (bootstrap -0.08 to 0.14); with both parameters free the fit takes n = -0.80 and a shift of 0.07 dex,
  at 132 against 147 with the shift alone, and the other decompositions take -1.20 and -1.15, gaining 4.9 and 4.4.
  With the masses as given those two take -0.53 (-0.88 to -0.24) and -0.15 (-0.42 to 0.07), while the 33 disks at
  lower redshift prefer 0.43 in RC100's decomposition. Over the whole sample the remaining offset equals a shift of
  0.03 dex in the weighted fit and 0.06 dex in the mean (0.04 and 0.10 dex in the 33 disks).

WHAT IT COMPUTES
  The law as a relation between the total field and the baryons' field, g_N = mu(g/a0) g. At the effective radius
  R_e it reads
      V_b^2 / V_c^2 = mu(X),    X = V_c^2 / (R_e a0),    mu(X) = (e^{lambda X} - 1) / (e^{lambda X} - 1 + delta),
  with V_c the measured circular velocity and V_b the baryons' own; the right side needs the kinematics alone. A
  common factor 10^D on the baryonic masses multiplies the left side, and a scale a0 (H(z)/H0)^n divides X by E(z)^n.
  The residual of a disk is
      rho = log10(V_b^2 / V_c^2) + D - log10 mu(X / E(z)^n).
  D is the same at every redshift, and n acts through E(z), which runs from 1.4 to 4.0 over the sample (flat
  background, Omega_m = 0.3152, Planck 2018). Three forms of V_b^2: the paper's own decomposition, (1 - f_DM) V_c^2,
  and a thin and a thick exponential disk with a bulge from the tabulated baryonic mass (disks_high_z.vb2_model). The
  fits minimize the sum of rho^2 / sigma^2 with the errors propagated from the table, and their ranges are the 16th to
  84th percentiles of 2,000 bootstrap resamples of the disks. The lines "a constant factor on the scale" and "all but
  the two odd rows" are checks: the two rows that the table's own column of the dark-matter surface density does not
  reproduce change none of the results.

INPUTS
  The data folder (default data): nestorshachar2023-rc100-journal-tables-2026-11-07/tableB1_as_pasted.tsv.

OUTPUTS AND COMMANDS, from the repository root (about 1 min)
  python high-redshift/frozen_scale.py data
  writes high-redshift/frozen_scale-results.txt. Needs numpy and scipy.
"""
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import disks_high_z as hd  # noqa: E402

DELTA, A0 = hd.DELTA, hd.A0                        # the working pair of Papers I and II
LAM = math.log1p(DELTA)
OM = 0.3152                                        # the Planck 2018 background
OUTFILE = os.path.join(HERE, 'frozen_scale-results.txt')
ODD = ('zC 405501', 'K20 ID5')                     # the two rows that the table's surface densities do not reproduce
NBOOT = 2000


def mu(X):
    t = np.expm1(np.minimum(LAM * np.asarray(X, float), 700.0))
    return t / (t + DELTA)


def slope(X):
    """d log mu / d log X."""
    h = 1e-4
    return (np.log(mu(X * (1 + h))) - np.log(mu(X * (1 - h)))) / (2 * h)


def E(z):
    return np.sqrt(OM * (1.0 + z) ** 3 + 1.0 - OM)


def load(data):
    hd.DATA = data
    rows = hd.parse_rc100_journal()
    g = {k: np.array([r[k] for r in rows], float) for k in ('z', 'logMbar', 'e_logMbar', 'logMbulge', 'Re', 'e_Re', 'fDM', 'e_fDM', 'Vc', 'e_Vc')}
    g['name'] = [r['galaxy'] for r in rows]
    g['BT'] = np.clip(10 ** (g['logMbulge'] - g['logMbar']), 0.0, 1.0)
    g['X'] = g['Vc'] ** 2 * hd.CONV / (g['Re'] * A0)
    g['E'] = E(g['z'])
    elv = g['e_Vc'] / g['Vc'] / math.log(10)
    elr = g['e_Re'] / g['Re'] / math.log(10)
    s = slope(g['X'])
    forms = {}
    f = np.clip(g['fDM'], 0.0, 0.98)
    forms['the paper\'s decomposition'] = (np.log10(1.0 - f),
                                            np.sqrt((np.maximum(g['e_fDM'], 1e-3) / ((1.0 - f) * math.log(10))) ** 2
                                                    + (2 * s * elv) ** 2 + (s * elr) ** 2))
    for model, lab in (('thin', 'a thin disk with a bulge'), ('thick', 'a thick disk with a bulge')):
        v2b = np.array([float(hd.vb2_model(model, lm, bt, re_)) for lm, bt, re_ in zip(g['logMbar'], g['BT'], g['Re'])])
        forms[lab] = (np.log10(v2b / g['Vc'] ** 2),
                      np.sqrt(np.maximum(g['e_logMbar'], 1e-3) ** 2 + ((2 + 2 * s) * elv) ** 2 + ((1 - s) * elr) ** 2))
    return g, forms


def rho(y, g, D, n, sel):
    return y[sel] + D - np.log10(mu(g['X'][sel] / g['E'][sel] ** n))


def fit(y, sig, g, sel, mode):
    """mode 'D' (n = 0), 'n' (D = 0), 'Dn' (both), 's' (a constant factor on the scale, D = 0). Returns the values and chi2."""
    w = 1.0 / sig[sel] ** 2
    c2 = lambda D, n: float(np.sum(w * rho(y, g, D, n, sel) ** 2))
    if mode == 'D':
        D = -float(np.sum(w * rho(y, g, 0.0, 0.0, sel)) / np.sum(w))
        return dict(D=D, n=0.0, chi2=c2(D, 0.0))
    if mode == 'n':
        r = minimize(lambda p: c2(0.0, p[0]), [0.3], method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-6))
        return dict(D=0.0, n=float(r.x[0]), chi2=float(r.fun))
    if mode == 's':
        def c2s(ls):
            return float(np.sum(w * (y[sel] - np.log10(mu(g['X'][sel] / 10 ** ls))) ** 2))
        r = minimize(lambda p: c2s(p[0]), [0.1], method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-6))
        return dict(s=float(10 ** r.x[0]), chi2=float(r.fun))
    r = minimize(lambda p: c2(p[0], p[1]), [0.05, 0.1], method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-6))
    return dict(D=float(r.x[0]), n=float(r.x[1]), chi2=float(r.fun))


def boot(y, sig, g, sel, mode, keys, rng):
    idx = np.where(sel)[0]
    out = {k: [] for k in keys}
    for _ in range(NBOOT):
        pick = rng.choice(idx, idx.size, replace=True)
        yy, ss = y[pick], sig[pick]
        gg = dict(X=g['X'][pick], E=g['E'][pick])
        r = fit(yy, ss, gg, np.ones(pick.size, bool), mode)
        for k in keys:
            out[k].append(r[k])
    return {k: (float(np.percentile(v, 16)), float(np.percentile(v, 84))) for k, v in out.items()}


def main():
    data = sys.argv[1] if len(sys.argv) > 1 else 'data'
    g, forms = load(data)
    rng = np.random.default_rng(20261127)
    L = []

    def P(s=''):
        L.append(s)
        print(s, flush=True)

    z = g['z']
    allsel = np.ones(z.size, bool)
    lo, hi = z <= 1.2, z > 1.2
    odd = np.array([n in ODD for n in g['name']])
    P('The RC100 disks with the shift of the baryonic masses and the redshift index of the law\'s scale free')
    P(f'law: delta_fv = {DELTA}, a0 = {A0:.3e} m/s^2; background: flat, Omega_m = {OM}; {z.size} disks, {int(lo.sum())} at z <= 1.2 and {int(hi.sum())} beyond;'
      f' E(z) from {g["E"].min():.2f} to {g["E"].max():.2f}')
    P(f'the total field at R_e in units of a0: median {np.median(g["X"]):.2f} (16 to 84 percent {np.percentile(g["X"], 16):.2f} to {np.percentile(g["X"], 84):.2f});'
      f' the law\'s baryonic share mu(X): median {np.median(mu(g["X"])):.3f}; the paper\'s 1 - f_DM: median {np.median(1 - g["fDM"]):.3f}')
    P('rho = log10(V_b^2/V_c^2) + D - log10 mu(X/E^n), in dex. D is the shift of the baryonic masses, n the index of the scale, a0 (H(z)/H0)^n.')
    for lab, (y, sig) in forms.items():
        P(f'\nV_b^2 from {lab} (median error of rho {np.median(sig):.3f} dex)')
        for name, sel in (('all 100', allsel), ('z <= 1.2', lo), ('z > 1.2', hi), ('all but the two odd rows', ~odd)):
            n_ = int(sel.sum())
            r0 = rho(y, g, 0.0, 0.0, sel)
            w = 1.0 / sig[sel] ** 2
            c0 = float(np.sum(w * r0 ** 2))
            P(f'  {name} ({n_} disks): the law as it stands: mean rho {np.mean(r0):+.3f} +- {np.std(r0, ddof=1) / math.sqrt(n_):.3f} dex (scatter {np.std(r0, ddof=1):.3f}), chi2 {c0:.1f}')
            fD = fit(y, sig, g, sel, 'D')
            bD = boot(y, sig, g, sel, 'D', ('D',), rng)
            fn = fit(y, sig, g, sel, 'n')
            bn = boot(y, sig, g, sel, 'n', ('n',), rng)
            fs = fit(y, sig, g, sel, 's')
            bs = boot(y, sig, g, sel, 's', ('s',), rng)
            f1 = float(np.sum(w * rho(y, g, 0.0, 1.0, sel) ** 2))
            P(f"      masses shifted, scale frozen:   D = {fD['D']:+.3f} ({bD['D'][0]:+.3f} to {bD['D'][1]:+.3f}) dex, chi2 {fD['chi2']:.1f}")
            P(f"      scale indexed, masses as given: n = {fn['n']:+.2f} ({bn['n'][0]:+.2f} to {bn['n'][1]:+.2f}), chi2 {fn['chi2']:.1f};  n = 1 (a scale that tracks H): chi2 {f1:.1f}")
            P(f"      a constant factor on the scale: {fs['s']:.2f} ({bs['s'][0]:.2f} to {bs['s'][1]:.2f}), chi2 {fs['chi2']:.1f}")
            if name in ('all 100', 'all but the two odd rows'):
                fb = fit(y, sig, g, sel, 'Dn')
                bb = boot(y, sig, g, sel, 'Dn', ('D', 'n'), rng)
                P(f"      both free:                      D = {fb['D']:+.3f} ({bb['D'][0]:+.3f} to {bb['D'][1]:+.3f}) dex, n = {fb['n']:+.2f} ({bb['n'][0]:+.2f} to {bb['n'][1]:+.2f}), chi2 {fb['chi2']:.1f}")
    with open(OUTFILE, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
