r"""The bounds that the lens samples set on the gas inside a body's edge departing from the cosmic proportion: Paper II
§3.2 and Appendix B.

Paper II §3.2 states that "at a cost of 4 in chi2 the lens samples allow the gas inside an edge a deficit of about 0.005
and an excess of about 0.004 of its amount in the cosmic proportion", from the rows of its Table B2, which
gas_departures.py prints at shares of 0.003, 0.01, 0.03, 0.1 and 0.3. This script reads those rows and gives, for each
sample and each share of satellites kept, the share at which the chi2 on every point rises by 4 above the adopted
model: the root of a quadratic through zero, chi2(s) - chi2(0) = a s + b s^2, fitted to the rows at 0.003 and 0.01 (the
rise is not linear there, since at 0.003 it is near zero), and the linear interpolation as a check.

Inputs: gas_departures-<sample>-results.txt beside this script, for the samples brouwer, gama, mistele, wide-gama and
wide-all. Output: lenses/gas_departure_bounds-results.txt, also printed.
Command, from the repository root, after gas_departures.py (under a second):
    python -I -B lenses/gas_departure_bounds.py
"""
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding='utf-8')
SAMPLES = ('brouwer', 'gama', 'mistele', 'wide-gama', 'wide-all')
COLS = ('none', '0.125', '0.18', '0.25')
OUT = os.path.join(HERE, 'gas_departure_bounds-results.txt')
ADOPTED = 'the binding radius, the adopted edge'
GAS = 'of the gas in the cosmic proportion'


def rows(sample):
    """chi2 by share of satellites kept on the row of the adopted edge and on the rows of a deficit and an excess."""
    path = os.path.join(HERE, f'gas_departures-{sample}-results.txt')
    out = {}
    with open(path, encoding='utf-8') as f:
        for ln in f:
            m = re.match(r'(' + ADOPTED + r'|a deficit of ([\d.]+)|an excess of ([\d.]+))\b.*?\s{2,}([-\d.].*)$', ln.rstrip())
            if not m or GAS not in ln and ADOPTED not in ln:
                continue
            cells = [float(x) for x in m.group(4).split()]
            chi = cells[0::4]
            if m.group(2):
                out[('deficit', float(m.group(2)))] = chi
            elif m.group(3):
                out[('excess', float(m.group(3)))] = chi
            elif 'adopted' not in out:
                out['adopted'] = chi
    return out


def bound(d1, d2, s1=0.003, s2=0.01, target=4.0):
    """The share at which a s + b s^2 = target, with the quadratic through (s1, d1) and (s2, d2)."""
    det = s1 * s2 ** 2 - s2 * s1 ** 2
    a = (d1 * s2 ** 2 - d2 * s1 ** 2) / det
    b = (s1 * d2 - s2 * d1) / det
    if b == 0:
        return target / a
    disc = a * a + 4 * b * target
    return (-a + math.sqrt(disc)) / (2 * b) if disc >= 0 else float('nan')


def linear(d1, d2, s1=0.003, s2=0.01, target=4.0):
    if d2 <= target:
        return float('nan')
    if d1 >= target:
        return s1 * target / d1
    return s1 + (target - d1) * (s2 - s1) / (d2 - d1)


def main():
    L = ['The share of the gas in the cosmic proportion inside the edge that a cost of 4 in chi2 allows to depart (gas_departure_bounds.py)',
         'from the rows of gas_departures.py; for each satellite share kept: the quadratic root, then the',
         'linear interpolation in parentheses; "-" where the rise stays below 4 at 0.01', '']
    for sample in SAMPLES:
        r = rows(sample)
        base = r['adopted']
        ncol = len(base)
        L.append(f'{sample}: the adopted model\'s chi2 ' + ', '.join(f'{x:.1f}' for x in base))
        for kind in ('deficit', 'excess'):
            d1 = [r[(kind, 0.003)][j] - base[j] for j in range(ncol)]
            d2 = [r[(kind, 0.01)][j] - base[j] for j in range(ncol)]
            cells = []
            for j in range(ncol):
                q = bound(d1[j], d2[j]) if d2[j] > 4.0 else float('nan')
                li = linear(d1[j], d2[j])
                cells.append('-' if math.isnan(q) else f'{q:.4f} ({li:.4f})')
            L.append(f'   {kind:8s} rise at 0.003 and 0.01: ' + '; '.join(f'{a:+.1f}, {b:+.1f}' for a, b in zip(d1, d2))
                     + '   bound by column ' + ', '.join(f'{c}: {v}' for c, v in zip(COLS[:ncol], cells)))
    text = '\n'.join(L) + '\n'
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
