r"""The lens samples with the satellite shares measured on the GAMA groups, under the rule's drive and under the drive on
the whole field: Paper II §3.2, the paragraph on the two drives.

Paper II §3.2 weighs the rule's drive, the drive on the field of gathered mass, against a drive on the whole field:
"With all lenses central Brouwer et al.'s photometric stack favors the rule's drive by 54.5, and by 7.5 at a share of
0.18, while the bins of Mistele et al. favor the whole field by 10.3. At the satellite fractions measured on GAMA's
groups both photometric samples favor the whole field, by 17.8 to 40.4 and 35.6 to 43.9. The spectroscopic lenses of
Mistele et al. favor the rule's drive by 4.0 to 4.8, and those of Brouwer et al. by 1.2 with all lenses central and
neither with the satellites." lens_stacks_measured_shares.py gives the photometric samples under the rule's drive
with the catalogue's satellites matched to the GAMA shares; this script gives the same under the drive on the whole
field, and the two samples of GAMA lenses isolated with spectroscopic redshifts under both drives.

What it computes. lens_stacks.py with the settings of lens_stacks_measured_shares.py and these besides:
- the drive, from the environment variable DRIVE: the rule's drive (the default) or, with DRIVE=whole, the drive on
  the whole field at its ambient field of 0.0100 a_MOND. The satellites' hosts follow the same drive: the catalogues of
  satellite_hosts.py and satellite_catalogue_measured.py made with the same --drive, at the same kept shares (the drive
  changes the hosts' profiles, not the shares);
- the samples brouwer and mistele (photometric) and gama and wide-gama (spectroscopic). For the spectroscopic samples
  the matched catalogues enter twice: with their own share of satellites in the spectroscopic selection, and with
  that share set to the one G3C gives the sample itself (gama_spectroscopic_shares-results.txt: 0.0532 for the GAMA
  lenses of Brouwer et al. and 0.0367 for those of Mistele et al. counting every satellite, 0.0328 and 0.0194 counting
  hosts of three or more members), the hosts' profiles kept from the catalogue's own satellites of that selection;
- the edge at one Lagrangian radius is computed beside the binding radius, since lens_stacks.py checks its own values
  there under the drive on the whole field (269.9 for Brouwer et al. and 54.7 for Mistele et al.).

Known answers. Before the matched catalogues enter, the catalogues of satellite_hosts.py must return lens_stacks.py's
values at the adopted edge: under the rule's drive those of lens_stacks-<sample>-results.txt; under the whole field the
values that lens_stacks.py gives with DRIVE=whole, Brouwer et al. 264.3, 166.8, 154.6 and 147.3 with 0.645, 0.805,
0.861 and 0.927 of the signal beyond 0.3 Mpc, and 124.2 with the masses raised by 0.10 dex at an eighth; Mistele et al.
53.3, 43.2, 43.6 and 48.0 with 0.791, 0.975, 1.030 and 1.112, and 47.7 with the masses lowered by 0.10 dex at an
eighth; the GAMA lenses of Brouwer et al. 21.0, 20.3, 20.2 and 20.2 with 0.928, 1.054, 1.072 and 1.097; those of
Mistele et al. 25.8, 24.9, 25.0 and 24.8 with 0.849, 0.902, 0.904 and 0.914.

Inputs: those of lens_stacks.py and of lens_stacks_measured_shares.py, under the same drive.
Output: lenses/lens_stacks_drives-<sample>-<drive>-results.txt, with <drive> gathered or whole, also printed.
Commands, from the repository root, after the catalogues of both drives (about 12 minutes for brouwer under the whole
field, 5 for mistele, 2 for each spectroscopic sample):
    DRIVE=whole python -I -B lenses/lens_stacks_drives.py data brouwer
and likewise mistele, gama and wide-gama; and without DRIVE for gama and wide-gama (the rule's drive).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lens_stacks as ls  # noqa: E402
import lens_stacks_measured_shares as lms  # noqa: E402
import numpy as np  # noqa: E402

DRIVE = ls.DRIVE
PHOT, SPEC = ls.PHOT, ls.SPEC_SEL
LAB_3, LAB_ALL = lms.LAB_B, lms.LAB_A
LAB_3S, LAB_ALLS = 'hosts of 3+, the sample\'s share', 'every satellite, sample\'s share'
FILES = {LAB_3: lms.CATALOGUES[LAB_3], LAB_ALL: lms.CATALOGUES[LAB_ALL]}
FILES[LAB_3S], FILES[LAB_ALLS] = FILES[LAB_3], FILES[LAB_ALL]
# gama_spectroscopic_shares-results.txt, no edge cut, as the samples were published
SAMPLE_SHARE = {'gama': {LAB_3S: 0.0328, LAB_ALLS: 0.0532}, 'wide-gama': {LAB_3S: 0.0194, LAB_ALLS: 0.0367}}
KNOWN_WHOLE = {'brouwer': {None: (264.3, 0.645), 0.125: (166.8, 0.805), 0.18: (154.6, 0.861), 0.25: (147.3, 0.927)},
               'mistele': {None: (53.3, 0.791), 0.125: (43.2, 0.975), 0.18: (43.6, 1.030), 0.25: (48.0, 1.112)},
               'gama': {None: (21.0, 0.928), 0.125: (20.3, 1.054), 0.18: (20.2, 1.072), 0.25: (20.2, 1.097)},
               'wide-gama': {None: (25.8, 0.849), 0.125: (24.9, 0.902), 0.18: (25.0, 0.904), 0.25: (24.8, 0.914)}}
KNOWN_SHIFT_WHOLE = {'brouwer': (0.1, 0.125, 124.2), 'mistele': (-0.1, 0.125, 47.7)}


class SampleShare:
    """A catalogue's table with the satellite share of one selection set to a given value in every bin; the hosts'
    profiles, bias and split at the mass threshold stay those of the catalogue's own satellites of that selection."""

    def __init__(self, path, sel, share):
        self.d = np.load(path)
        self.files = self.d.files
        self.sel, self.share = sel, share

    def __getitem__(self, key):
        v = self.d[key]
        if key.startswith(self.sel + '|bin') and key.endswith('|n'):
            n = np.asarray(v, float)
            if n[2] <= 0:
                raise SystemExit(f'{key}: the catalogue holds no satellite whose host could carry the share')
            return np.array([n[0], n[0] * (1.0 - self.share), n[0] * self.share])
        return v


class Drives(lms.Measured):
    title = 'under the rule of gathered mass (lens_stacks.py, through lens_stacks_drives.py)'
    edges = (ls.EDGES[0], ls.EDGES[3])

    def __init__(self, sample):
        self.sample = sample
        self.catalogues = {LAB_3: FILES[LAB_3], LAB_ALL: FILES[LAB_ALL]}
        if sample in SAMPLE_SHARE:
            self.catalogues.update({LAB_3S: FILES[LAB_3S], LAB_ALLS: FILES[LAB_ALLS]})

    def results(self, sample):
        return os.path.join(HERE, f'lens_stacks_drives-{sample}-{DRIVE}-results.txt')

    def load(self, t, tag, path):
        if t in (LAB_3S, LAB_ALLS):
            return SampleShare(path, SPEC, SAMPLE_SHARE[self.sample][t])
        return np.load(path)

    def preamble(self, P, sample):
        tag = '-mistele' if sample in ('mistele', 'wide-gama') else ''
        sel = SPEC if sample in ('gama', 'wide-gama') else PHOT
        bins = (2,) if sample == 'gama' else (1, 2, 3, 4)
        P(f'lens_stacks_drives.py: {"the drive on the whole field" if DRIVE == "whole" else "the rule's drive, the drive on gathered mass"}; '
          f'the satellites\' hosts under the same drive (catalogues -{DRIVE}); the catalogues\' kept shares match the GAMA shares of '
          'photometrically isolated lenses')
        for t in (LAB_3, LAB_ALL):
            with np.load(FILES[t][tag]) as d:
                got = []
                for b in bins:
                    n = d[f'{sel}|bin{b}|n']
                    got.append(f'bin {b} {n[2] / n[0]:.3f} of {int(n[0])}')
            P(f'   {t}: kept shares by bin {", ".join(f"{x:g}" for x in lms.KEPT[t][tag])}; '
              f'satellite share in the {sel.split(",")[0]} selection: ' + ', '.join(got))
        if sample in SAMPLE_SHARE:
            P('   the columns "the sample\'s share" set that share to the one G3C gives the sample itself (gama_spectroscopic_shares.py): '
              + ', '.join(f'{k} {v:.4f}' for k, v in SAMPLE_SHARE[sample].items()))
        P('')

    def check(self, sample, grid, P):
        if DRIVE == 'whole':
            lms.check_cells(sample, grid, KNOWN_WHOLE[sample], P, 'lens_stacks.py under DRIVE=whole')
        else:
            lms.check_cells(sample, grid, lms.known(sample), P, f'lens_stacks-{sample}-results.txt')

    def check_shift(self, sample, dm, row, P):
        if DRIVE == 'whole':
            lms.check_shift_cell(sample, dm, row, P, KNOWN_SHIFT_WHOLE[sample], 'lens_stacks.py under DRIVE=whole')
        else:
            lms.check_shift_cell(sample, dm, row, P, lms.known_shift(sample), f'lens_stacks-{sample}-results.txt')


def main():
    if len(sys.argv) != 3 or sys.argv[2] not in ('brouwer', 'mistele', 'gama', 'wide-gama'):
        raise SystemExit('usage: [DRIVE=whole] lens_stacks_drives.py <data> brouwer|mistele|gama|wide-gama')
    ls.main(sys.argv[2], Drives(sys.argv[2]))


if __name__ == '__main__':
    main()
