r"""The lens samples with the gas inside a body's edge departing from the cosmic proportion: Paper II §3.2 and
Appendix B, Table B2.

Under the Inherent Curvature postulate, mass in the cosmic proportion acts on the fabric's material as no inclusion,
and only a departure from that proportion does (Paper II §2.2). Inside a body's edge the stretch of the body's own
field reaches 210 to 320 at the lenses' binding radii (mass_round_lenses.py), so a small departure of the gas there
from the cosmic proportion adds or removes a boosted field. This script puts three forms of departure to the lens
samples of Table B1:
    def:d     a deficit: the share d of the baryons in the cosmic proportion inside the edge is absent and stands
              beyond the edge. The gathered mass within r is then M_gal - dep(<r) - d G(<r), with G the baryons in the
              cosmic proportion within r, the mean's part and the pattern's part together. Where that falls below zero
              nothing is gathered, by Paper II Eq. (6), and the negative remainder adds its field unboosted;
    exc:x     an excess: gas beyond the cosmic proportion, the share x of those baryons, present inside the edge and
              gathered, its field ended at the edge;
    wloss     the loss of the lens's own baryons drawn in proportion to the baryons in the cosmic proportion inside
              the edge, dep(<r) = M_gal G(<r) / G(<r_e), in place of the uniform loss of Eq. (7).
The rows kept beside them are the binding radius, 0.75 binding radii and the boost with no loss ended abruptly at the
binding radius, the form in which a deficit is not boosted at all, with the row of a share of 0.1 of the baryons round
the lens in the law's source and the row of the drive on the whole field. lens_stacks.py computes every row (its
lens() holds the three forms); this script selects them. Two tables close the output: each lens's median edge with the
baryons in the cosmic proportion inside it, over the lens's baryons (Paper II Appendix B: 25 to 36 times the lens's
own), and the median radius at which the gathered mass falls to zero, over the edge, by the deficit (0.97 to 0.98,
0.90 to 0.93 and 0.77 to 0.82 of the edge for 0.003, 0.01 and 0.03). gas_departure_bounds.py reads the rows.

Inputs: those of lens_stacks.py. Output: lenses/gas_departures-<sample>-results.txt, also printed.
Commands, from the repository root, after satellite_hosts.py (ten to seventy minutes each):
    python -I -B lenses/gas_departures.py data brouwer
and likewise gama, mistele, wide-gama and wide-all.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lens_stacks as ls  # noqa: E402

DEFICITS = (0.003, 0.01, 0.03, 0.1, 0.3)
EXCESSES = (0.003, 0.01, 0.03, 0.1)
EDGES = ((('bind', 1.0), ls.EDGES[0][1]),
         (('bind', 0.75), '0.75 binding radii'),
         (('abrupt', 1.0), ls.EDGES[9][1]),
         (('wloss', 1.0), 'the loss in proportion to the gas in the cosmic proportion'))
EDGES += tuple((('def', d_), f'a deficit of {d_:g} of the gas in the cosmic proportion') for d_ in DEFICITS)
EDGES += tuple((('exc', x_), f'an excess of {x_:g} of the gas in the cosmic proportion') for x_ in EXCESSES)


class Departures(ls.Variant):
    title = 'with the gas inside the edge departing from the cosmic proportion (gas_departures.py, on lens_stacks.py)'
    edges = EDGES
    standard_sats = ()
    sources = ((('gas', 0.1), 'a share of 0.1 of those baryons in the source'),)
    turnaround = ()
    shifts = {}
    figdata = False

    def results(self, sample):
        return os.path.join(HERE, f'gas_departures-{sample}-results.txt')

    def closing(self, L, base, lens):
        n0 = len(L)
        L.append('')
        L.append("Each lens: the median edge in physical Mpc, and inside it, over the lens's baryons, the baryons in the cosmic proportion that follow the "
                 'pattern and all the baryons in the cosmic proportion')
        for Mgal, Mh in base:
            lr = lens(Mgal, Mh, ls.RECORD)
            L.append(f'   10^{math.log10(Mgal):5.2f}   edge {lr["edge"]:5.2f}   pattern {lr["pat_edge"] / Mgal:6.2f}   all {lr["pool_edge"] / Mgal:6.2f}')
        L.append('')
        L.append('The median radius at which the gathered mass falls to zero, over the edge, by the deficit')
        L.append('   lens       ' + ''.join(f'{d_:>9g}' for d_ in DEFICITS))
        for Mgal, Mh in base:
            edge_ = lens(Mgal, Mh, ls.RECORD)['edge']
            L.append(f'   10^{math.log10(Mgal):5.2f}   ' + ''.join(f'{lens(Mgal, Mh, ("def", d_))["zero"] / edge_:9.3f}' for d_ in DEFICITS))
        print('\n'.join(L[n0:]), flush=True)


if __name__ == '__main__':
    if len(sys.argv) < 3 or sys.argv[2] not in ('brouwer', 'gama', 'mistele', 'wide-gama', 'wide-all'):
        raise SystemExit('usage: gas_departures.py <data> brouwer|gama|mistele|wide-gama|wide-all')
    ls.main(sys.argv[2], Departures())
