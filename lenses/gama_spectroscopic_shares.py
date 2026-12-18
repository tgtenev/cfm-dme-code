r"""The share of satellites in the two GAMA lens samples isolated with spectroscopic redshifts: Paper II §3.2.

Paper II §3.2 fits two samples of GAMA lenses isolated with spectroscopic redshifts: the relation of Brouwer et al.
(2021), isolated within 3 Mpc, and the wide bin of Mistele et al. (2024), isolated within 4 Mpc. Its catalogue of
satellites admits a few percent of satellites into them ("Their few percent of satellites move the adopted edge's fits
by 0.8 or less"). These samples are GAMA galaxies, so G3C says which of their lenses are satellites. This script gives
that share for each sample, as lens_stacks_drives.py imposes it on the catalogue.

The method. The G3C galaxies of satellite_shares.py (G09, G12, G15, with the stellar masses that script gives them)
at their spectroscopic redshifts, isolated as the papers' published counts require (gama_groups.py: each galaxy at its
angular-diameter distance, a fixed radius, every GAMA galaxy a possible neighbour, more than 0.1 of the lens's stellar
mass). Lenses lie at redshifts 0.1 to 0.5: for Brouwer et al. those of 10^8.5 to 10^11 solar masses of stars, for
Mistele et al. those of 10^9 solar masses and more. The samples are taken as the papers took them, with no cut at the
survey's edges, and again with every lens whose sphere crosses an edge left out. A satellite is a G3C member that is
not its group's iterative central; the share counting only hosts of three or more members is given beside it.

Known answer. Mistele et al. state that 13,957 GAMA lenses, 9 percent, are isolated within 4 Mpc; the run must
return a count within a few percent of that, as satellite_shares-results.txt does (13,810).

Inputs: those of gama_groups.py. Output: lenses/gama_spectroscopic_shares-results.txt, also printed.
Command, from the repository root (seconds):
    python -I -B lenses/gama_spectroscopic_shares.py data
Needs numpy, scipy and astropy.
"""
import os
import sys

os.environ['ISOLATION_FRAME'] = 'da'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np  # noqa: E402
import gama_groups as gc  # noqa: E402
import satellite_shares as shares  # noqa: E402

SAMPLES = (('Brouwer et al., GAMA, 3 Mpc', 3.0, 8.5, 11.0), ('Mistele et al., GAMA, 4 Mpc', 4.0, 9.0, 99.0))


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), 'data')
    lines = []

    def say(s):
        lines.append(s)
        print(s, flush=True)

    say('The share of satellites in the GAMA lens samples isolated with spectroscopic redshifts (gama_spectroscopic_shares.py)')
    cat, _ = shares.build(data_dir, say)
    z, lm = cat['z'], cat['logm']
    dist = gc.place(z)
    pos = gc.xyz(cat['ra'], cat['dec'], dist)
    out = {}
    for name, r_isol, lo, hi in SAMPLES:
        for cut in (False, True):
            cand = np.where((z >= 0.1) & (z < 0.5) & (lm >= lo) & (lm < hi))[0]
            rc = gc.sphere_radius(r_isol, z[cand])
            if cut:
                keep = cat['edge'][cand] > np.degrees(rc / dist[cand])
                cand, rc = cand[keep], rc[keep]
            iso = gc.isolated(pos, lm, cand, rc, None)
            i = cand[iso]
            k, k3 = int(cat['sat_iter'][i].sum()), int((cat['sat_iter'][i] & (cat['nfof'][i] >= 3)).sum())
            p, e = gc.share(k, i.size)
            p3, e3 = gc.share(k3, i.size)
            say(f'   {name}, {"edges cut" if cut else "no edge cut, as published"}: {i.size:,} isolated of {cand.size:,} ({iso.mean():.3f}); '
                f'satellites {p:.4f} +- {e:.4f}, in hosts of 3 or more members {p3:.4f} +- {e3:.4f}')
            out[(name, cut)] = (p, p3)
    say('')
    say('The shares that lens_stacks_drives.py imposes (no edge cut, as the samples were published): '
        + '; '.join(f'{name}: every satellite {out[(name, False)][0]:.4f}, hosts of 3+ {out[(name, False)][1]:.4f}' for name, *_ in SAMPLES))
    with open(os.path.join(HERE, 'gama_spectroscopic_shares-results.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
