r"""The constructions of the halo model and the spread of the ambient fields under each drive, as costs of the bodies
to the KiDS-1000 shear at the Planck amplitude and at the fitted amplitude.

Paper II's Appendix A gives the cost to the shear of the bodies below the mass threshold against standard halos on
them, and how the construction of the halo model and a spread of the ambient fields move it. The default construction
corrects a reference by the halo model's ratio to its standard analog; the two others are the ratio to the standard
halo model's own power and the direct halo model at 200 times the mean density (common/halo_model.py, stage 3). The
spread evaluates the bodies at 0.724 of the ambient field, the harmonic mean of a Maxwell distribution over its rms.

What it computes. For two runs of web_edges.py, edges-whole-field (the drive on the whole field) and
edges-constructions (the rule's drive, on the grid of ambient fields extended to 1e-5 a_MOND), and for each
construction: the shear's chi2 of the bodies below 10^13 solar masses ended at one binding radius and of standard
halos on every body, each at its own fixed point of the ambient field, with the baryons outside bodies on the linear
field, at the Planck amplitude (the stored chi2) and at the best amplitude (the minimum of the parabola chi2(a),
computed exactly from the run's own model vector by shear_fitted_amplitude.readings). The cost is the difference of
the two. The spread is the reading with the spread of fields less the default one.

It supports Paper II Appendix A: under the rule's drive the default construction puts the cost at 163, the ratio to
the standard halo model's power at 129 and the direct halo model at 68, the cost lying between 6.3 and 14.2 with the
amplitude fitted, and the spread leaves it unchanged; under the whole field the same three give 53, 41 and 21, or
4.9, 3.2 and 1.8, and the spread adds 35, or 2.5.

Checks. Every rebuilt vector returns its run's stored chi2 and statistics. The last line compares the rows with the
numbers that Appendix A gives, at the precision it gives them; it checks the transcription of the results into the
paper and is no independent known answer.

Inputs: the stored stages of the runs edges-whole-field and edges-constructions; under the data folder given as the
first argument (default data/ at the repository root) those of samples.Web (planck2018-lensing/, act-dr6/v1.2/,
kids1000/xipm_k1000.fits).
Output: web/construction_spread-results.txt.
Command, from the repository root (under a minute):
    python -I -B web/construction_spread.py data
Needs numpy, scipy, astropy and camb.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import shear_fitted_amplitude as sfa  # noqa: E402

OUT = os.path.join(HERE, 'construction_spread-results.txt')
RUNS = (('the drive on the whole field', 'edges-whole-field'),
        ("the rule's drive, on the grid extended to 1e-5 a_MOND", 'edges-constructions'))
CONSTRUCTIONS = (('the default construction', 'gal13:continuous', 'std-bodies'),
                 ("the ratio to the standard halo model's power", 'lit:gal13:continuous', 'lit:std-bodies'),
                 ('the direct halo model at 200 times the mean density', 'm200:gal13:continuous', 'm200:std-bodies'))
SPREAD = ('spread:gal13:continuous', 'gal13:continuous')
# Paper II Appendix A, per run: the three constructions' costs at the Planck amplitude and with the amplitude fitted
# (None where the appendix gives no number), then the spread's; the rule's drive with the spread leaves the cost unchanged
APPENDIX_A = {'edges-whole-field': dict(costs=((53, 4.9), (41, 3.2), (21, 1.8)), spread=(35, 2.5)),
              'edges-constructions': dict(costs=((163, 14.2), (129, None), (68, 6.3)), spread=(0, 0.0))}


def main():
    L = []

    def P(s=''):
        L.append(s)
        print(s, flush=True)

    web = sfa.smp.Web()
    P('The constructions of the halo model and the spread of the ambient fields under each drive (construction_spread.py)')
    P('The cost of the bodies below 10^13 solar masses, ended at one binding radius, against standard halos on every body, as the')
    P('KiDS-1000 shear\'s chi2 on 225 points at the Planck amplitude and at the best amplitude (computed exactly), each reading at')
    P('its own fixed point of the ambient field, with the baryons outside bodies on the linear field.')
    keys = [k for _, a, b in CONSTRUCTIONS for k in (a, b)] + [SPREAD[0]]
    got = {}
    for title, run in RUNS:
        x = sfa.readings(web, run, keys)
        r = {}
        for k, v in x.items():
            assert v['dev'] < 1e-6 and v['dev_chi1'] < 1e-6, (run, k, v['dev'], v['dev_chi1'])
            r[k] = (v['chi1'], v['best'], v['a'])
        got[run] = r
        P('')
        P(f'{title}: run {run}')
        P(f'   {"construction":62s} {"bodies":>8s} {"standard":>9s} {"cost":>7s}   {"bodies":>8s} {"standard":>9s} {"cost":>6s}   best amplitude of the bodies')
        P(f'   {"":62s} {"at the Planck amplitude":^27s}   {"at the best amplitude":^26s}')
        for name, a, b in CONSTRUCTIONS:
            P(f'   {name:62s} {r[a][0]:8.1f} {r[b][0]:9.1f} {r[a][0] - r[b][0]:7.1f}   {r[a][1]:8.1f} {r[b][1]:9.1f} {r[a][1] - r[b][1]:6.1f}   {r[a][2]:.3f}')
        s, g = SPREAD
        P(f'   {"the spread of the ambient fields, added to the default":62s} {r[s][0]:8.1f} {r[g][0]:9.1f} {r[s][0] - r[g][0]:7.1f}   {r[s][1]:8.1f} {r[g][1]:9.1f} {r[s][1] - r[g][1]:6.1f}')
    P('')
    P("Paper II's Appendix A against these rows, at the precision it gives (a check of the transcription, no independent known answer):")
    for title, run in RUNS:
        w, ref = got[run], APPENDIX_A[run]
        pairs = [((w[a][0] - w[b][0], w[a][1] - w[b][1]), c) for (_, a, b), c in zip(CONSTRUCTIONS, ref['costs'])]
        pairs.append(((w[SPREAD[0]][0] - w[SPREAD[1]][0], w[SPREAD[0]][1] - w[SPREAD[1]][1]), ref['spread']))
        ok = all(round(x0) == c0 and (c1 is None or round(x1, 1) == c1) for (x0, x1), (c0, c1) in pairs)
        fitted = [c1 for _, (c0, c1) in pairs[:3]]
        text = (f"the costs {', '.join(str(c0) for _, (c0, _c1) in pairs[:2])} and {pairs[2][1][0]}, "
                + (f"or {fitted[0]}, {fitted[1]} and {fitted[2]} with the amplitude fitted" if None not in fitted
                   else f"between {min(c for c in fitted if c is not None)} and {max(c for c in fitted if c is not None)} with the amplitude fitted")
                + (f"; the spread adds {ref['spread'][0]}, or {ref['spread'][1]}" if ref['spread'][0] else '; the spread leaves the cost unchanged'))
        P(f"  {title.split(',')[0]}: {text}: {'yes' if ok else 'no'}")
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
