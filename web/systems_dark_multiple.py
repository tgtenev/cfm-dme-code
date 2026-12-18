r"""The standard halo of the systems above the mass threshold as a multiple of their baryons, in the web's halo model,
and the web's own ambient field at its fixed point.

Paper II §4.2 (Table 1) and Appendix A compare the systems above the mass threshold at 7.6 times their baryons with
standard halos on them, which hold M_200c, or 1 + d times their baryons with d the dark mass over the baryons. The
script prints M_200c / M_bar and M_200c / M_bar - 1 over the mass grid above the threshold, from 10^13 to 10^15.5
solar masses, at redshifts 0.2 and 0.25, from the stored stage-1 arrays of the run web-model (web_model.py). The
baryons of a body are its central's stars and cold gas, its satellites' stars and its hot gas (stage 1 of
common/halo_model.py). It supports Table 1's standard halos above the threshold, with dark mass at 5.4 to 9.3 times
the baryons, and Appendix A's 6.4 to 10.3 times the baryons for the standard halo.

It also prints the ambient field of the bodies' gathered mass at the web's fixed point, at every redshift of the halo
model, from the stored stage-4 fields of the run edges (web_edges.py, the bodies below the threshold ended at one
binding radius, under the rule's drive on the extended grid), which the lens computations take at redshift 0.2,
4.05e-5 of 1.2e-10 m/s^2 (Paper II §§3.1 and 3.2).

Known answer. At 10^13, 10^14 and 10^15 solar masses and redshift 0.25 the baryons must equal those that halo_model.py
prints in its results, 9.683e11, 1.152e13 and 1.475e14 solar masses.

Inputs: the runs web-model (stage 1) and edges (stage 4). Output: web/systems_dark_multiple-results.txt.
Command, from the repository root (under a second):
    python -I -B web/systems_dark_multiple.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
import runs  # noqa: E402

RUN = 'web-model'
CK = os.path.join(runs.checkpoints('halos', RUN), 'stage1.npz')
OUT = os.path.join(HERE, 'systems_dark_multiple-results.txt')
EDGE_S4 = os.path.join(runs.checkpoints('halos', 'edges'), 'stage4.json')
KNOWN = {13.0: 9.683e11, 14.0: 1.152e13, 15.0: 1.475e14}


def main():
    d = np.load(CK)
    z, lm, mbar = d['ztab'], d['logm'], d['mbar']
    L = ['The standard halo of the systems above the mass threshold over their baryons, in the halo model of the web (systems_dark_multiple.py)',
         f'the stage-1 arrays of the run {RUN}', '']
    iz25 = int(np.argmin(np.abs(z - 0.25)))
    for m, v in KNOWN.items():
        i = int(np.argmin(np.abs(lm - m)))
        assert abs(mbar[iz25, i] / v - 1.0) < 1e-3, (m, mbar[iz25, i], v)
    L.append('known answer: the baryons at 10^13, 10^14 and 10^15 solar masses, redshift 0.25, equal the halo model\'s printed table')
    above = lm >= 13.0 - 1e-9
    for zz in (0.2, 0.25):
        iz = int(np.argmin(np.abs(z - zz)))
        tot = 10.0 ** lm[above] / mbar[iz, above]
        L.append(f'redshift {z[iz]:g}: log M200c from {lm[above][0]:.1f} to {lm[above][-1]:.1f}')
        L.append('   log M200c  ' + ' '.join(f'{x:6.1f}' for x in lm[above][::5]))
        L.append('   M/M_bar    ' + ' '.join(f'{x:6.2f}' for x in tot[::5]))
        L.append(f'   M_200c / M_bar from {tot.min():.2f} to {tot.max():.2f}; the dark mass over the baryons, M_200c / M_bar - 1, '
                 f'from {tot.min() - 1:.2f} to {tot.max() - 1:.2f}')
    with open(EDGE_S4, encoding='utf-8') as f:
        e = json.load(f)['fixed']['gal13:continuous|0.5']['e']
    L.append('')
    L.append("the web's own ambient field at its fixed point, in units of 1.2e-10 m/s^2 (the run edges, the rule's drive):")
    L.append('   ' + '; '.join(f'z {zz:g}: {v:.3e}' for zz, v in zip(z, e)))
    text = '\n'.join(L) + '\n'
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
