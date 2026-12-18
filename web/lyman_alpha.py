r"""A pattern of the dark sessile mass that grows with the standard field and stops at a cap on its contrast, against the
Lyman-alpha forest.

What it computes
    The forest test of lyman_alpha_cutoff.py, run for the dark sessile mass of Paper II §2.3, whose pattern follows
    the standard growth until its contrast reaches a cap and holds that contrast afterwards, Eq. (10),
    X(k, z) = min(1, cap / sigma_W(z, k)), at the amplitude A = 1 of the Planck 2018 fit's field. The measurement, the
    flux model, the nuisance parameters and the fit are those of lyman_alpha_cutoff.py, imported unchanged. Two
    treatments of the gas are run, as there:
      S1  the forest traces the total matter, the baryons' share at the standard field and the dark sessile mass's
          share under X:  f_b + (1 - f_b) A X   (the analogue of B1);
      S2  the gas holds the pattern of the dark sessile mass, A X, the gas outside bodies in the cosmic proportion to
          it (the analogue of B2 without a remnant).
    The standard model is refitted in the same run as the reference. It supports Paper II §4.3 and Table 3 (F-II.7):
    with the cap at one the flux power fits at a chi2 of 927.8 on 755 points, within 2.5 of the standard model's 925.3;
    a cap of 0.8 gives 954.7 and a cap of 1.2 gives 925.7.

Inputs, under the data folder given as the first argument (default data/ at the repository root):
desi-dr1-p1d-qmle-2026-11-22/data_points.tar (lyman_alpha_cutoff.py). Output: web/lyman_alpha-results.txt.
Command, from the repository root (about ten minutes on one process):
    python -I -B web/lyman_alpha.py data
Needs numpy, scipy, astropy and camb.
"""
import math
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lyman_alpha_cutoff as lya  # noqa: E402

RESULTS = os.path.join(HERE, 'lyman_alpha-results.txt')
A_RUN = 1.00                         # the pattern's amplitude, in units of the Planck 2018 fit's field
OUT = []


def out(s=''):
    OUT.append(s)
    print(s, flush=True)
    with open(RESULTS, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(OUT) + '\n')


class Sat:
    def __init__(self, cosmo):
        self.cosmo = cosmo
        self.kgrid = np.geomspace(0.01, 400.0, 220)
        self.s0 = np.array([cosmo.sigma_windowed(0.0, kc) for kc in self.kgrid])

    def X(self, z, k, cap):
        g = float(self.cosmo.tpl.growth(np.array([z]))[0])
        s = np.interp(np.log(np.clip(k, self.kgrid[0], self.kgrid[-1])), np.log(self.kgrid), self.s0) * g
        return np.minimum(1.0, cap / np.maximum(s, 1e-30))


def main():
    t0 = time.time()
    out('The forest against a pattern that follows the standard growth and holds the contrast it has at a cap')
    got = lya.sha256(lya.TAR)
    out(f'data: {os.path.basename(os.path.normpath(lya.DATA))}/{lya.FOLDER}/data_points.tar; SHA-256 {"matches" if got == lya.TAR_SHA256 else "DOES NOT MATCH"} the dataset\'s README')
    if got != lya.TAR_SHA256:
        raise SystemExit('the archive is not the one that its README gives')
    raw = lya.tar_members([lya.BASELINE, lya.INFLATION])
    meas = lya.Measurement(raw[lya.BASELINE], raw[lya.INFLATION])
    cosmo = lya.Cosmo(meas.zs)
    sat = Sat(cosmo)
    ana = lya.Analysis(cosmo, meas, True)
    out(f'{len(meas.zs)} redshift bins, {meas.zs[0]:.1f} to {meas.zs[-1]:.1f}; {meas.all_idx.size} points; covariance with the'
        f" authors' diagonal term; amplitude A = {A_RUN}; baryons' share {lya.FB:.4f}")

    orig = lya.field_factor

    def field_factor(treatment, k, kc, A, R=0.0):
        if treatment in ('S1', 'S2'):
            z, cap = kc
            X = sat.X(z, k, cap)
            if treatment == 'S1':
                m = lya.FB + (1.0 - lya.FB) * A * X
                return m, m
            return A * X, A * X
        return orig(treatment, k, kc, A, R)

    lya.field_factor = field_factor

    out('\nThe transfer X at the forest\'s redshifts, cap 1.0: k = 1, 3, 10, 30 h/Mpc')
    for z in meas.zs:
        out(f'   z {float(z):.1f}: ' + ', '.join(f'{float(sat.X(float(z), np.array([k]), 1.0)[0]):.3f}' for k in (1.0, 3.0, 10.0, 30.0)))

    inf = {float(z): float('inf') for z in meas.zs}
    std = ana.run('std', inf)
    out(f"\nthe standard model: chi2 = {std['chi2_full']:.1f} on {ana.n} points (lyman_alpha_cutoff-results.txt: 925.3)   [{time.time() - t0:.0f} s]")
    for treatment, cap in (('S2', 1.0), ('S1', 1.0), ('S2', 0.8), ('S2', 1.2), ('S2', 1.69), ('S1', 0.8)):
        kcz = {float(z): (float(z), cap) for z in meas.zs}
        r = ana.run(treatment, kcz, A_RUN)
        d = r['chi2_full'] - std['chi2_full']
        per = ', '.join(f"{z:.1f}: {r['per_z'][z]['chi2'] - std['per_z'][z]['chi2']:+.1f}" for z in ana.zs)
        out(f"{treatment}, held at the cap {cap}: chi2 = {r['chi2_full']:.1f}, Delta chi2 = {d:+.1f} against the standard model "
            f"({lya.nsigma(d):.1f} sigma for one parameter)   [{time.time() - t0:.0f} s]")
        out(f'   Delta chi2 per redshift (each fitted alone on its block): {per}')


if __name__ == '__main__':
    main()
