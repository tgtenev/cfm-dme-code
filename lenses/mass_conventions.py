r"""The baryonic masses of the two lens releases on the same lenses: the offset between the convention of Brouwer et al.
(2021) and that of Mistele et al. (2024), Paper II §3.2.

Paper II §3.2: "One share would serve both samples if the two releases' masses each moved 0.10 dex toward the other's,
but measured lens by lens they do not. The masses of Mistele et al. lie 0.06 to 0.18 dex higher in the three upper bins
of Brouwer et al. and 0.04 dex lower in the lowest." This script compares the two conventions lens by lens; its
offsets at a common H0 of 70 and with Mistele et al.'s H0 of 73 are the shifts that lens_stacks_measured_shares.py
applies.

The conventions, read from the papers:
- Brouwer et al. (2021), Sect. 4.3, Eq. (23): M_gal = M* (1 + f_cold), log f_cold = -0.69 log M* + 6.63, for every
  lens, with M* the KiDS-bright stellar mass normalised to GAMA (h70^-2 Msun, H0 = 70);
- Mistele et al. (2024), Sect. 2: the same stellar masses for late types, times 1.4 for early types (observed GAaP
  u - r above 2.5), all corrected for H0 = 73 km/s/Mpc (a factor (70/73)^2); early types add the hot gas of Eq. (1),
  M_hot/M* = 10^-5.414 (M*/Msun)^0.47; late types add the cold gas of Eqs. (2) and (3).
The offset is given twice: as published, with Mistele et al.'s H0 of 73, and at a common H0 of 70, which keeps only the
difference of the conventions.

The method. The KiDS-bright lenses that kids_bright_isolation.py isolates with each paper's criterion (frame 'da',
neighbours from the whole catalogue, the choice that reproduces the papers' counts), with their stellar masses rebuilt
as gama_groups.py states and the type from the rebuilt u - r shifted by the amount that reproduces Mistele et al.'s
early-type shares (kids_bright_isolation-results.txt); the unshifted colour and a shift of +0.14 mag (the GAaP colour
as catalogued, gama_groups.py) bound the type split. For each paper's own isolated sample and bins
the script gives both masses of the same lenses as the bin's mean (log <M>, as Brouwer et al. label their bins) and as
the square of the mean square root (Mistele et al.'s average, their Sect. 3.2, without the lensing weights), the mean
of the per-lens offset, and the share of early types.

Known answers. Brouwer et al.'s bins carry log <M_gal> = 10.14, 10.57, 10.78 and 10.96 (the values the lens scripts
take from their Fig. 9, galaxies.LOGMGAL) and the whole isolated sample log <M*> = 10.61 and log <M_gal> = 10.69; Mistele et al.'s
Table 2 gives the averaged log Mb of their four bins as 10.10, 10.66, 10.96 and 11.29 (all lenses), 10.08, 10.66, 10.95
and 11.23 (late types) and 10.68, 10.97 and 11.30 (early types). Mistele et al. state that their weighted average
differs from the plain one by less than 4 percent except in the lowest bin, where it is about 20 percent smaller.

Inputs: those of gama_groups.py, and the table of kids_bright_isolation.py in runs/base/gama-groups/.
Output: lenses/mass_conventions-results.txt, also printed.
Command, from the repository root, after kids_bright_isolation.py (a minute):
    python -I -B lenses/mass_conventions.py data
Needs numpy, scipy and astropy.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np  # noqa: E402
import gama_groups as gc  # noqa: E402
from kids_bright_isolation import B_BINS, M_BINS, RED_CUT, TABLE, brouwer_mgal, mistele_mb, runs  # noqa: E402

PUB_B_BINS = (10.14, 10.57, 10.78, 10.96)
PUB_M_ALL = (10.10, 10.66, 10.96, 11.29)
PUB_M_LTG = (10.08, 10.66, 10.95, 11.23)
PUB_M_ETG = (None, 10.68, 10.97, 11.30)


def log_mean(lm):
    return float(np.log10(np.mean(10.0 ** lm))) if lm.size else float('nan')


def log_sqrt_mean(lm):
    return float(2.0 * np.log10(np.mean(10.0 ** (0.5 * lm)))) if lm.size else float('nan')


def main():
    data_dir = runs.data_folder(sys.argv)
    lines = []

    def say(s):
        lines.append(s)
        print(s, flush=True)

    with np.load(TABLE) as d:
        lens_b, lens_m = d['lens_b'], d['lens_m']
        iso_b, iso_m = d['iso_B_da_whole'], d['iso_M_da_whole']
        best = float(d['best_shift'])
    kb = gc.read_kids_bright(data_dir)
    lm = kb['logm_b']
    ur = kb['u_r']
    say('The baryonic masses of the two lens releases on the same lenses (mass_conventions.py)')
    say(f'   lenses isolated as in kids_bright_isolation.py (frame da, neighbours from the whole catalogue): {int(iso_b.sum()):,} within 3 Mpc '
        f'with M* < 10^11, {int(iso_m.sum()):,} within 4 Mpc; the type split from the rebuilt u - r shifted by {best:+.2f} mag, '
        f'with +0.00 and +0.14 as bounds')

    summary = []
    for shift in dict.fromkeys((best, 0.0, 0.14)):
        red = (ur + shift) > RED_CUT
        mg_b = brouwer_mgal(lm)
        mb_73 = mistele_mb(lm, red)
        mb_70 = mistele_mb(lm, red, h=0.70)
        say('')
        say(f'== u - r shifted by {shift:+.2f} mag')
        li = lens_b[iso_b]
        say(f'   Brouwer et al.\'s isolated sample: log <M*> {log_mean(lm[li]):.3f} (published 10.61), log <M_gal> {log_mean(mg_b[li]):.3f} (published 10.69)')
        say('   in Brouwer et al.\'s bins of log M* (8.5, 10.3, 10.6, 10.8, 11.0), the same lenses under both conventions:')
        jb = np.digitize(lm[li], B_BINS) - 1
        off_b = []
        for b in range(4):
            s = li[jb == b]
            if not s.size:
                continue
            fe = float(red[s].mean())
            lb, l73, l70 = log_mean(mg_b[s]), log_mean(mb_73[s]), log_mean(mb_70[s])
            off_b.append((l73 - lb, l70 - lb))
            d73 = float(np.mean(mb_73[s] - mg_b[s]))
            d70 = float(np.mean(mb_70[s] - mg_b[s]))
            say(f'      bin {b + 1}: {s.size:7,d} lenses, early types {fe:.3f}; log <M_gal> of Brouwer et al. {lb:.3f} (published {PUB_B_BINS[b]:.2f}); '
                f'log <Mb> of Mistele et al. {l73:.3f} (H0 73) and {l70:.3f} (H0 70); offset of the means {l73 - lb:+.3f} and {l70 - lb:+.3f} dex, '
                f'mean of the per-lens offsets {d73:+.3f} and {d70:+.3f} dex; late types {float(np.mean(mb_70[s][~red[s]] - mg_b[s][~red[s]])) if (~red[s]).any() else float("nan"):+.3f}, '
                f'early types {float(np.mean(mb_70[s][red[s]] - mg_b[s][red[s]])) if red[s].any() else float("nan"):+.3f} dex at H0 70')
        li = lens_m[iso_m]
        say('   in Mistele et al.\'s bins of log Mb (9.0, 10.5, 10.8, 11.1, 11.5; their masses, H0 73), the same lenses under both conventions:')
        jm = np.digitize(mb_73[li], M_BINS) - 1
        off_m = []
        for b in range(4):
            s = li[jm == b]
            if not s.size:
                continue
            fe = float(red[s].mean())
            q73, qb = log_sqrt_mean(mb_73[s]), log_sqrt_mean(mg_b[s])
            q70 = log_sqrt_mean(mb_70[s])
            off_m.append((q73 - qb, q70 - qb))
            sl, se = s[~red[s]], s[red[s]]
            pub_e = PUB_M_ETG[b]
            say(f'      bin {b + 1}: {s.size:7,d} lenses, early types {fe:.3f}; averaged log Mb of Mistele et al. {q73:.3f} (published {PUB_M_ALL[b]:.2f}), '
                f'late {log_sqrt_mean(mb_73[sl]):.3f} (published {PUB_M_LTG[b]:.2f}), early {log_sqrt_mean(mb_73[se]):.3f} '
                f'(published {"-" if pub_e is None else f"{pub_e:.2f}"}); the same lenses under Brouwer et al. {qb:.3f}; '
                f'offset {q73 - qb:+.3f} dex as published and {q70 - qb:+.3f} dex at H0 70; mean of the per-lens offsets '
                f'{float(np.mean(mb_73[s] - mg_b[s])):+.3f} and {float(np.mean(mb_70[s] - mg_b[s])):+.3f} dex')
        summary.append(f'   u - r shifted by {shift:+.2f}: Mistele et al. minus Brouwer et al. on the same lenses, as published (H0 73 / common H0 70): '
                       f'Brouwer et al.\'s bins ' + ', '.join(f'{a:+.2f}/{c:+.2f}' for a, c in off_b)
                       + '; Mistele et al.\'s bins ' + ', '.join(f'{a:+.2f}/{c:+.2f}' for a, c in off_m) + ' dex')
    say('')
    say('Summary: one share of satellites would serve both samples if Mistele et al.\'s masses lay 0.20 dex above Brouwer et al.\'s on the same '
        'lenses (each release moving 0.10 dex toward the other); Paper II fits Brouwer et al.\'s four bins and Mistele et al.\'s first three.')
    for line in summary:
        say(line)
    with open(os.path.join(HERE, 'mass_conventions-results.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
