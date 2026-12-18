r"""The two photometric lens samples under the rule of gathered mass, with the catalogue's satellites matched to the
shares measured on the GAMA groups: Paper II §3.2.

Paper II §3.2 fits the photometric lenses of Brouwer et al. (2021) and of Mistele et al. (2024) with the satellites of a
catalogue of the model's own bodies, whose one free number, the share of the subhalos kept, the lens data select: an
eighth to a quarter. satellite_shares.py measures the satellite share among photometrically isolated lenses on the
GAMA groups, and satellite_catalogue_measured.py sets the kept share bin by bin of the satellites' stars so that the
catalogue returns those shares under its own isolation. This script gives how the two samples then fit: "At the
satellite fractions measured on the GAMA groups, 15 to 26 percent by bin, the stack of Brouwer et al. gives 134.6 to
184.5, at 1.10 and 1.24 of the signal beyond 0.3 Mpc", and the rule lies "40 to 59 percent above [the sample of
Mistele et al.] beyond 0.3 Mpc, at 87.1 to 120.7 on its 42 bins, which the measured masses do not lower".

What it computes. lens_stacks.py under the rule's drive, with these settings:
- the catalogues: besides those of satellite_hosts.py (every lens a central; an eighth, 0.18 and a quarter kept), the two
  of satellite_catalogue_measured.py whose shares match the GAMA measurement: every G3C satellite counted (kept shares
  0.38, 0.58, 0.76, 1 within 3 Mpc; 0.37, 0.62, 1, 1 within 4 Mpc) and only those in hosts of three or more members
  (0.193, 0.323, 0.41, 0.6; 0.181, 0.334, 0.486, 1); each sample takes its own criterion's catalogue, 3 Mpc for
  Brouwer et al. and 4 Mpc for Mistele et al.;
- only the adopted edge, the binding radius, is computed, with the standard halo, the turnaround row with no sphere
  and the points beyond the edges; the other edges, the sources, the other drive and the figure data are left out;
- the shifts of the lens masses are the two that Paper II §3.2 states, +0.10 dex for Brouwer et al. and -0.10 dex for
  Mistele et al., and for Brouwer et al. two rows more: each bin's mass moved to the convention of Mistele et al., by
  the offsets that mass_conventions.py measures on the same lenses (the bin means of Brouwer et al.'s isolated
  sample): -0.002, +0.100, +0.161, +0.218 dex at a common H0 of 70 km/s/Mpc, and -0.035, +0.063, +0.122, +0.178 dex
  with Mistele et al.'s H0 of 73; Mistele et al.'s masses are left as published. Each lens keeps its halo.

Known answers. Before the matched catalogues enter, the catalogues of satellite_hosts.py must return the values of
lens_stacks-<sample>-results.txt beside this script at the adopted edge, chi2 and the model over the data beyond 0.3
Mpc for every share kept, and chi2 at the shift with an eighth kept. The run stops if any differs by more than its last
digit.

Inputs: those of lens_stacks.py; the four matched catalogues of satellite_catalogue_measured.py under the rule's drive,
runs/boxes/satellites-z0.2-L300-N384-s1-thin1-g3c-every-gathered.npz, -thin0.6-g3c-3plus-gathered.npz,
-thin1-mistele-g3c-every-gathered.npz and -thin1-mistele-g3c-3plus-gathered.npz; and lens_stacks-<sample>-results.txt.
Output: lenses/lens_stacks_measured_shares-<sample>-results.txt, also printed.
Commands, from the repository root, after lens_stacks.py and satellite_catalogue_measured.py (about 12 minutes for
brouwer and 5 for mistele):
    python -I -B lenses/lens_stacks_measured_shares.py data brouwer
    python -I -B lenses/lens_stacks_measured_shares.py data mistele
The section on the sources stays empty by design.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lens_stacks as ls  # noqa: E402
import numpy as np  # noqa: E402

LAB_A, LAB_B = 'G3C, every satellite', 'G3C, hosts of 3+ only'
PHOT = ls.PHOT


def matched(name):
    return os.path.join(ls.BOXES, f'satellites-{ls.CATALOGUE}-{name}-{ls.DRIVE}.npz')


CATALOGUES = {LAB_A: {'': matched('thin1-g3c-every'), '-mistele': matched('thin1-mistele-g3c-every')},
              LAB_B: {'': matched('thin0.6-g3c-3plus'), '-mistele': matched('thin1-mistele-g3c-3plus')}}
KEPT = {LAB_A: {'': (0.38, 0.58, 0.76, 1.0), '-mistele': (0.37, 0.62, 1.0, 1.0)},
        LAB_B: {'': (0.193, 0.323, 0.41, 0.6), '-mistele': (0.181, 0.334, 0.486, 1.0)}}
TARGET = {LAB_A: {'': (0.245, 0.263, 0.255, 0.238), '-mistele': (0.223, 0.240, 0.222, 0.180)},
          LAB_B: {'': (0.148, 0.173, 0.170, 0.162), '-mistele': (0.130, 0.151, 0.140, 0.114)}}
# mass_conventions-results.txt, u - r shifted by +0.14: the offsets of the bin means of Brouwer et al.'s isolated
# sample, Mistele et al.'s convention minus Brouwer et al.'s, at a common H0 of 70 and as published (H0 73)
OFFSETS = {'brouwer': (('masses moved to Mistele et al.\'s convention, H0 70', (-0.002, 0.100, 0.161, 0.218)),
                       ('the same with Mistele et al.\'s H0 of 73', (-0.035, 0.063, 0.122, 0.178)))}
SHIFT_CHECKED = {'brouwer': (0.1, 0.125), 'mistele': (-0.1, 0.125)}     # the shift and the share kept that the check reads
ROW_ADOPTED = ls.EDGES[0][1]


def _base_lines(sample):
    with open(os.path.join(HERE, f'lens_stacks-{sample}-results.txt'), encoding='utf-8') as f:
        return f.read().splitlines()


def known(sample):
    """chi2 and the model over the data beyond 0.3 Mpc at the adopted edge, by the share of satellites kept, from
    lens_stacks-<sample>-results.txt."""
    row = [ln for ln in _base_lines(sample) if ln.startswith(ROW_ADOPTED)][0]
    v = [float(x) for x in row[len(ROW_ADOPTED):].split()]
    return {t: (v[4 * i], v[4 * i + 3]) for i, t in enumerate((None, 0.125, 0.18, 0.25))}


def known_shift(sample):
    """The shift of the lenses' masses that the check reads, the share kept and chi2 there, from the same file."""
    sh, t = SHIFT_CHECKED[sample]
    lines = _base_lines(sample)
    i0 = [i for i, ln in enumerate(lines) if ln.startswith('A common shift')][0]
    lab = f'{sh:+.2f}'
    row = [ln for ln in lines[i0:] if ln.startswith(lab)][0]
    v = [float(x) for x in row[len(lab):].split()]
    return sh, t, v[4 * (None, 0.125, 0.18, 0.25).index(t)]


def check_cells(sample, grid, kn, P, source):
    for t, (c2, ratio) in kn.items():
        got = grid[(ls.RECORD, t)]
        if abs(got[0] - c2) > 0.051 or abs(got[3] - ratio) > 0.0006:
            raise SystemExit(f'known answer missed for {sample}, {ls.column(t)}: {got[0]:.2f} and {got[3]:.4f} against {c2} and {ratio}')
    P('Known answers returned: ' + '; '.join(f'{ls.column(t)} {grid[(ls.RECORD, t)][0]:.1f} and {grid[(ls.RECORD, t)][3]:.3f}' for t in kn)
      + f', as {source} gives them.')


def check_shift_cell(sample, dm, row, P, known_shift_, source):
    sh, t, c2 = known_shift_
    if abs(dm - sh) < 1e-9:
        if abs(row[t][0] - c2) > 0.051:
            raise SystemExit(f'known answer missed for {sample}, shift {dm:+.2f}: {row[t][0]:.2f} against {c2}')
        P(f'Known answer returned: a shift of {dm:+.2f} dex with {ls.column(t)} kept gives {row[t][0]:.1f}, as {source} gives it.')


class Measured(ls.Variant):
    title = 'under the rule of gathered mass (lens_stacks.py, through lens_stacks_measured_shares.py)'
    catalogues = CATALOGUES
    edges = ls.EDGES[:1]
    standard_sats = ()
    sources = ()
    other_drive = False
    turnaround = ()
    shifts = dict(brouwer=(0.1,), mistele=(-0.1,))
    offsets = OFFSETS
    figdata = False

    def results(self, sample):
        return os.path.join(HERE, f'lens_stacks_measured_shares-{sample}-results.txt')

    def preamble(self, P, sample):
        tag = '-mistele' if sample == 'mistele' else ''
        P('lens_stacks_measured_shares.py: the catalogues matched to the satellite shares measured on the GAMA groups '
          '(satellite_shares-proper-results.txt, neighbours above 10^10, photometric, 10 seeds)')
        for t in (LAB_A, LAB_B):
            with np.load(CATALOGUES[t][tag]) as d:
                got = []
                for b in range(1, 5):
                    n = d[f'{PHOT}|bin{b}|n']
                    got.append(n[2] / n[0])
            P(f'   {t}: kept shares by bin {", ".join(f"{x:g}" for x in KEPT[t][tag])}; satellite share among the photometrically isolated '
              + ', '.join(f'{g:.3f} (measured {m:.3f})' for g, m in zip(got, TARGET[t][tag])))
        P('')

    def check(self, sample, grid, P):
        check_cells(sample, grid, known(sample), P, f'lens_stacks-{sample}-results.txt')

    def check_shift(self, sample, dm, row, P):
        check_shift_cell(sample, dm, row, P, known_shift(sample), f'lens_stacks-{sample}-results.txt')


def main():
    if len(sys.argv) != 3 or sys.argv[2] not in ('brouwer', 'mistele'):
        raise SystemExit('usage: lens_stacks_measured_shares.py <data> brouwer|mistele')
    if not ls.GATHERED:
        raise SystemExit("this script runs under the rule's drive; unset DRIVE")
    ls.main(sys.argv[2], Measured())


if __name__ == '__main__':
    main()
