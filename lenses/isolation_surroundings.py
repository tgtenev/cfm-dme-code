r"""The share of the mean surroundings that isolated lenses keep on two boxes of the web: Paper II §3.2.

The lens model gives every lens the mean surroundings of a galaxy of its halo mass. isolation_box.py applies the
surveys' isolation criterion to the bodies of a box and gives, for each stellar-mass bin, the excess of the dark
sessile mass and of the other baryons round the lenses that pass it, and round all lenses. This script averages the
ratio of the two over the boxes of the seeds 1 and 2, radius by radius, and prints it at 1 and 3 Mpc for the
photometric selection, the same with neighbours counted only above 10^10 solar masses of stars (the survey's flux
limit), and the selection on true positions. It supports Paper II §3.2: "On a realization of the pattern the
survey's criterion of isolation leaves 0.65 to 1.0 of those mean surroundings at 1 to 3 Mpc, a reduction that the
stack does not apply" (the selection with neighbours above 10^10).

Inputs: the tables of isolation_box.py, runs/boxes/isolation-z0.2-L96-N384-s1.npz and -s2.npz. Output:
lenses/isolation_surroundings-results.txt, also printed.
Command, from the repository root, after isolation_box.py (a second):
    python -I -B lenses/isolation_surroundings.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8')
import lens_model as lm  # noqa: E402
import numpy as np  # noqa: E402

lc = lm.lc
import runs  # noqa: E402

R = lm.R
OUTFILE = os.path.join(HERE, 'isolation_surroundings-results.txt')
NPZ = [os.path.join(runs.RUNS, 'boxes', f'isolation-z0.2-L96-N384-s{s}.npz') for s in (1, 2)]
SELS = ('photometric', 'photometric_neighbours_above_1010', 'true')
SEL_LABEL = {'photometric': 'photometric', 'photometric_neighbours_above_1010': 'photometric, neighbours above 10^10', 'true': 'true'}


def ratios(sel):
    """Per stellar-mass bin, the dark sessile mass's and the baryons' ratio to all lenses on R, averaged over the boxes."""
    out = []
    for b in range(1, 5):
        rd, rb = [], []
        for path in NPZ:
            d = np.load(path)
            c, cb = d[f'{sel}|bin{b}|dark'], d[f'{sel}|bin{b}|baryons']
            a, ab = d[f'all|bin{b}|dark'], d[f'all|bin{b}|baryons']
            rd.append(c / a)
            rb.append(cb / ab)
            radii = d['radii']
        rd, rb = np.mean(rd, axis=0), np.mean(rb, axis=0)
        lr = np.log(np.clip(R, radii[0], radii[-1]))
        out.append((np.interp(lr, np.log(radii), rd), np.interp(lr, np.log(radii), rb)))
    return out


def main():
    L = []

    def P(s=''):
        L.append(s)
        print(s, flush=True)

    P('The share of the mean surroundings that isolated lenses keep on two boxes of the web (isolation_surroundings.py)')
    P(lc.banner())
    P(f'setup: {lc.bg.label()}; {lc.pattern_label()}; the box\'s ratios from ' + ', '.join(os.path.basename(p) for p in NPZ))
    for s in SELS:
        rat = ratios(s)
        P(f'   {SEL_LABEL[s]}: the dark sessile mass\'s ratio at 1 and 3 Mpc by bin ' + '; '.join(f'{float(np.interp(1.0, R, rd)):.2f}, {float(np.interp(3.0, R, rd)):.2f}' for rd, _ in rat)
          + ' | the baryons\' ' + '; '.join(f'{float(np.interp(1.0, R, rb)):.2f}, {float(np.interp(3.0, R, rb)):.2f}' for _, rb in rat))
    with open(OUTFILE, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
