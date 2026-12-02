r"""The test of the frozen scale of frozen_scale.py, restricted to the disks that the standard stellar-to-halo relation
places below the mass threshold.

RESULTS SUPPORTED
  Paper I, Sect. 4.3. By RC100's own halo masses every disk lies below the mass threshold of about 1e13 solar masses;
  the relation of Moster, Naab and White (2013) places 5 of the 33 disks at z <= 1.2 and 16 of the 67 beyond above it.
  Without those 21 disks a scale that tracks the expansion rate still costs 165, 46 and 32 in chi2 in the three
  decompositions.

WHAT IT COMPUTES
  As frozen_scale.py: rho = log10(V_b^2/V_c^2) + D - log10 mu(X/E(z)^n), with the three forms of V_b^2. A disk is kept
  when M200c = disks_high_z.moster_halo(10^logMstar, z) lies below 1e13 solar masses. With the selection switched off
  (environment variable DISKS_ALL=1) the 'all 100' lines reproduce frozen_scale-results.txt, since the fits and the
  bootstrap seed are the same.

INPUTS
  The data folder (default data): nestorshachar2023-rc100-journal-tables-2026-11-07/tableB1_as_pasted.tsv.

OUTPUTS AND COMMANDS, from the repository root (under 1 min)
  python high-redshift/frozen_scale_below_threshold.py data
  writes high-redshift/frozen_scale_below_threshold-results.txt. Needs numpy and scipy.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import frozen_scale as df  # noqa: E402
import disks_high_z as hd  # noqa: E402

TH = 1e13
OUT = os.path.join(HERE, 'frozen_scale_below_threshold-results.txt')


def main():
    data = sys.argv[1] if len(sys.argv) > 1 else 'data'
    g, forms = df.load(data)
    hd.DATA = data
    rows = hd.parse_rc100_journal()
    mh = np.array([hd.moster_halo(10 ** r['logMstar'], r['z']) for r in rows])
    below = mh < TH
    if os.environ.get('DISKS_ALL'):
        below = np.ones_like(below)
    z = g['z']
    rng = np.random.default_rng(20261127)
    L = []

    def P(s=''):
        L.append(s)
        print(s, flush=True)

    P('The RC100 test of the frozen scale restricted to the disks below the mass threshold in the standard relation')
    P(f'kept: {int(below.sum())} of {z.size} disks; at z <= 1.2 {int((below & (z <= 1.2)).sum())} of {int((z <= 1.2).sum())},'
      f' beyond {int((below & (z > 1.2)).sum())} of {int((z > 1.2).sum())} (M200c from Moster et al. 2013 below {TH:.0e} Msun)')
    for lab, (y, sig) in forms.items():
        P(f'\nV_b^2 from {lab}')
        for name, sel in (('kept, all z', below), ('kept, z <= 1.2', below & (z <= 1.2)), ('kept, z > 1.2', below & (z > 1.2))):
            n_ = int(sel.sum())
            w = 1.0 / sig[sel] ** 2
            r0 = df.rho(y, g, 0.0, 0.0, sel)
            c0 = float(np.sum(w * r0 ** 2))
            fD = df.fit(y, sig, g, sel, 'D')
            fn = df.fit(y, sig, g, sel, 'n')
            bn = df.boot(y, sig, g, sel, 'n', ('n',), rng)
            f1 = float(np.sum(w * df.rho(y, g, 0.0, 1.0, sel) ** 2))
            P(f'  {name} ({n_} disks): the law as it stands: mean rho {np.mean(r0):+.3f} dex, chi2 {c0:.1f}')
            P(f"      masses shifted, scale frozen:   D = {fD['D']:+.3f} dex, chi2 {fD['chi2']:.1f}")
            P(f"      scale indexed, masses as given: n = {fn['n']:+.2f} ({bn['n'][0]:+.2f} to {bn['n'][1]:+.2f}), chi2 {fn['chi2']:.1f};"
              f"  n = 1 (a scale that tracks H): chi2 {f1:.1f}, against {c0:.1f} frozen")
            if name == 'kept, all z':
                fb = df.fit(y, sig, g, sel, 'Dn')
                P(f"      both free:                      D = {fb['D']:+.3f} dex, n = {fb['n']:+.2f}, chi2 {fb['chi2']:.1f}")
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
