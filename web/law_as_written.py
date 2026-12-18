"""The derived quantities that Paper II quotes for the law as written and for the run base, from the deposited outputs.

Paper II compares the law as written, Paper I's boost law applied to every field, with the data in each class. This
script collects the quantities that the paper derives from other outputs and prints each with the formula that
gives it:
  1. the web under the run base of common/halo_model.py (the law on the baryons of every body, with the field of the
     whole effective power in the drive), from the run's stage 5: model over data as the inverse of the amplitude;
  2. the law applied to the baryons' field of structure, from common/structure-figdata.json: the lensing power of the
     microwave background and of the shear relative to the data, and the amplitude, its square root (Paper II §4.2:
     3.9 to 11 times the measured lensing power of the microwave background and 13 to 220 times that of the shear);
  3. the law on every baryon of the six validated GAMA group bins, from groups-clusters/group_stack-figdata.json and
     group_stack-results.txt: the median over L2 to L4 and M2 to M4 of the model over the data in three bands of
     radius (Paper II §5.1: 0.58, 0.91 and 1.21 at 0.1 to 0.3, 0.3 to 1 and 1 to 3 Mpc), with the binding radius of
     each bin;
  4. MOND over the law as written, from the accounts of ../accounts/: for the KiDS-1000 lenses beyond 0.3 Mpc and for
     the web (Paper II §6.1: MOND tracks the law as written to within 13 percent).

Inputs: the run base (runs/base/halos/checkpoints/stage5.json); common/structure-figdata.json;
groups-clusters/group_stack-figdata.json and group_stack-results.txt;
accounts/mond_lenses_groups_clusters-results.txt. Output: web/law_as_written-results.txt.
Command, from the repository root (a second):
    python -I -B web/law_as_written.py
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'common'))
import runs  # noqa: E402

OUT = os.path.join(HERE, 'law_as_written-results.txt')
BASE5 = os.path.join(runs.checkpoints('halos', 'base'), 'stage5.json')
STRUCTURE = os.path.join(ROOT, 'common', 'structure-figdata.json')
GROUPS_FIG = os.path.join(ROOT, 'groups-clusters', 'group_stack-figdata.json')
GROUPS_RES = os.path.join(ROOT, 'groups-clusters', 'group_stack-results.txt')
ACCOUNTS = os.path.join(ROOT, 'accounts', 'mond_lenses_groups_clusters-results.txt')
L = []


def P(s=''):
    L.append(s)
    print(s, flush=True)


def load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def lines(path):
    with open(path, encoding='utf-8') as f:
        return f.read().splitlines()


def main():
    P('Derived quantities of the law as written and of the run base, from the deposited outputs (law_as_written.py)')

    P('\n1. The web under the run base (common/halo_model.py, section 5, the pattern at A = 1): model over data = 1 / alpha')
    s5 = load(BASE5)
    fx = {k.split('|')[0]: v for k, v in s5['fixed'].items() if k.count('|') == 1 and k.endswith('|0.5')}
    # halo_model.py prints the amplitudes to four decimals, and the quantities are formed from the printed values
    r4 = lambda d: {k: float(f'{v:.4f}') if k.endswith('alpha') else v for k, v in d.items()}
    g, c, p, gc = (r4(fx[k]) for k in ('gal13:point-wise', 'continuous', 'point-wise', 'gal13:continuous'))
    s = r4(s5['record']['LCDM'])
    P(f'  the law below 1e13 ended at the binding radius: Planck {1 / g["pl_alpha"]:.3f}, ACT {1 / g["act_alpha"]:.3f}, '
      f'shear {1 / g["sh_alpha"]:.3f} (chi2 {g["sh_chi2"]:.1f}); the law on every body, held beyond the binding radius: '
      f'Planck {1 / c["pl_alpha"]:.3f}, shear {1 / c["sh_alpha"]:.2f}; ended there: Planck {1 / p["pl_alpha"]:.3f}, '
      f'ACT {1 / p["act_alpha"]:.3f}, shear {1 / p["sh_alpha"]:.2f}; the law below 1e13, held: shear {1 / gc["sh_alpha"]:.3f}; '
      f'standard model: Planck {1 / s["pl_alpha"]:.3f}, shear {1 / s["sh_alpha"]:.3f}')

    P('\n2. The law applied to the baryons\' field of structure (common/structure-figdata.json): model over data, power and amplitude')
    x = load(STRUCTURE)
    cm, sh = x['cmb'], x['shear']
    lo, hi = 'as written, rms field', 'as written, per scale'
    P(f'  Planck power {1 / cm[lo]["pl_alpha"]:.2f} to {1 / cm[hi]["pl_alpha"]:.2f}, amplitude {(1 / cm[lo]["pl_alpha"]) ** 0.5:.2f} to'
      f' {(1 / cm[hi]["pl_alpha"]) ** 0.5:.2f}; shear power {1 / sh[lo]["alpha"]:.1f} to {1 / sh[hi]["alpha"]:.1f}')

    P('\n3. The law on the six validated GAMA group bins (groups-clusters/group_stack-figdata.json): the median over L2 to L4 and M2 to M4,'
      ' and the binding radius of each bin')
    g = load(GROUPS_FIG)['models']
    bins = [b for b in g if not b.startswith('_') and g[b].get('in_range')]
    cells = []
    for band in ('0.1-0.3', '0.3-1', '1-3'):
        v = sorted(g[b]['law']['fgas1|stars1|r200c']['modes']['none']['bands'][band]['ratio'] for b in bins)
        med = 0.5 * (v[2] + v[3])
        cells.append(f'{band} Mpc {med:.3f}')
    rb, cur = {}, None
    for ln in lines(GROUPS_RES):
        m = re.match(r'\s+([LM]\d): \d+ groups', ln)
        if m:
            cur = m.group(1)
        m = re.search(r'binding radius ([0-9.]+) Mpc \(at the floor', ln)
        if m and cur:
            rb[cur] = float(m.group(1))
    rv = [rb[b] for b in bins]
    P(f'  bins {", ".join(bins)}: ' + '; '.join(cells) + f'; binding radius {min(rv):.1f} to {max(rv):.1f} Mpc over these bins'
      f' ({", ".join(f"{b} {rb[b]:.1f}" for b in sorted(rb))})')

    P('\n4. MOND over the law as written (the accounts by class): the isolated lenses of KiDS and the web')
    A = lines(ACCOUNTS)
    i = next(k for k, ln in enumerate(A) if ln.strip().startswith('model ') and ln.rstrip().endswith('model/data'))
    table = []
    for ln in A[i + 1:]:
        if not ln.strip():
            break
        table.append(ln)
    # the law as written, and MOND with its own external field of 0.040 a_MOND, the neighbours' baryons boosted
    law = float(next(ln for ln in table if ln.strip().startswith('the law as written')).split()[-3])
    mond = float(next(ln for ln in table if ln.strip().startswith('MOND, its own external field')).split()[-3])
    web = [float(v) for v in re.findall(r'(?:rms field|per scale): ([0-9.]+)',
                                        next(ln for ln in A if 'MOND over the law in the lensing power' in ln))]
    P(f'  KiDS lenses beyond 0.3 Mpc: MOND {mond:.3f} over the law as written {law:.3f} = {mond / law:.3f}; web {min(web):.3f} to {max(web):.3f}')
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
