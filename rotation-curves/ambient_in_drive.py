r"""The SPARC rotation curves with a background field in the law's drive.

What it computes. Paper I fits the 153 SPARC galaxies as isolated, with each galaxy's own field alone in the law's
drive. Under a drive on the whole field a galaxy's drive also holds the field of the sessile mass around it, the
baryons' field of structure and that of the dark sessile mass, 0.0100 a_MOND at the isolated KiDS-1000 lenses (Paper II
§3.1), 0.0123 in units of the law's scale. This script refits every galaxy at the working pair with a background field
of none, a half, one and two times that field, in the algebraic relation of Paper I:

    X mu(sqrt(X^2 + e^2)) = y,     nu_e(y) = X / y,

with X the total field and y the baryons' Newtonian field in units of a0, e the background field taken as
perpendicular to the galaxy's own field, and mu the law's function of the fit machinery of Paper I
(refit_core.mu_boost). Each galaxy's mass-to-light ratios and its distance and inclination are refitted under the
priors of Paper I's constrained fit (constrained_core.py).

It supports Paper II §3: the field of the sessile mass at a galaxy, about 0.010 a_MOND, would move the fit by 0.16 in
chi2 if it entered the drive, so rotation curves do not test the drive.

Known answers. The table at e = 0 must return the machinery's own table, and the fit at the two-constant minimum of
Paper I §5.1 (delta = 0.2953, a0 = 0.92459e-10 m/s^2) must return its chi2, 4319.22 (constrained_fit-results.txt).

Inputs: data/sparc/ at the repository root, which the fit machinery of Paper I reads (refit_core.py and
aqual-refit-fit.py, with their tables beside this script). Output: rotation-curves/ambient_in_drive-results.txt, also
printed.
Command, from the repository root (a few seconds):
    python -I -B rotation-curves/ambient_in_drive.py
Needs numpy and scipy.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np  # noqa: E402
import constrained_core as core  # noqa: E402

RC, AF = core.RC, core.AF
DELTA, A0 = 0.19, 0.976e-10
FIELDS = ((0.0, 'none, as Paper I fits'),
          (0.0062, 'half the field of sessile mass'),
          (0.0123, 'the drive on the whole field: 0.0100 of 1.2e-10 m/s^2'), (0.0246, 'twice that'))
LINES = []


def P(s=''):
    LINES.append(s)
    print(s, flush=True)


class NuTableE(RC.NuTable):
    """The machinery's table of nu for the law, with a background field e in the drive."""

    def __init__(self, mu, e):
        y = 10.0 ** (self.LY0 + np.arange(self.NT + 1) * self.STEP)
        lo = np.full_like(y, 1e-10)
        hi = np.full_like(y, 1e10)
        for _ in range(70):
            m = np.sqrt(lo * hi)
            low = m * mu(np.hypot(m, e)) < y
            lo = np.where(low, m, lo)
            hi = np.where(low, hi, m)
        self.t = np.log10(np.sqrt(lo * hi) / y)


def main():
    P('The rotation curves of SPARC with a background field in the law\'s drive (ambient_in_drive.py)')
    P(f'the working pair: free volume {DELTA}, scale {A0:g} m/s^2; the algebraic relation; background fields in units of the scale')
    T1, gals = AF.load()
    ds = core.XDataset(gals)
    mu = RC.mu_boost(DELTA)
    base = RC.law_nu('T3', DELTA)
    t0 = NuTableE(mu, 0.0)
    dev = float(np.max(np.abs(t0.t - base.t)))
    P(f'known answer: the table at e = 0 against the machinery\'s, largest difference in log10 nu {dev:.1e}')
    assert dev < 1e-9
    rec = ds.fit(core.ctx('sparc', 'T3', delta=0.2953, a0=0.92459e-10))['F'].sum()
    P(f'known answer: the two-constant minimum of Paper I, chi2 {rec:.2f} (4319.22)')
    assert abs(rec - 4319.22) < 0.05
    P('')
    P('chi2 over the 153 galaxies with every galaxy\'s nuisances refitted, its change from no background field, and the')
    P('mean residual log10(g_obs / g_pred) over the points with g_bar below 1e-11 m/s^2 and below 3e-12 m/s^2')
    ref = None
    for e, lab in FIELDS:
        c = core.ctx('sparc', 'T3', delta=DELTA, a0=A0)
        c['nu'] = NuTableE(mu, e) if e > 0 else base
        res = ds.fit(c)
        chi = float(res['F'].sum())
        ref = chi if ref is None else ref
        pts = ds.points(c, res)
        r = np.concatenate([p['r'][p['valid']] for p in pts.values()])
        gb = np.concatenate([p['gbar'][p['valid']] for p in pts.values()])
        lo1, lo2 = gb < 1e-11, gb < 3e-12
        P(f'  e = {e:6.4f}  {lab:62s} chi2 {chi:8.2f}  change {chi - ref:+7.2f}   residual {np.nanmean(r[lo1]):+.3f} dex ({int(lo1.sum())} points), '
          f'{np.nanmean(r[lo2]):+.3f} dex ({int(lo2.sum())} points)')
    with open(os.path.join(HERE, 'ambient_in_drive-results.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
