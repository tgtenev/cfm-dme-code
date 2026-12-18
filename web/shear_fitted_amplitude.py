r"""The KiDS-1000 shear's chi2 at the best amplitude, computed from each web run's own model vector.

The question. The web's results files give, for every reading, the shear's amplitude a = v W d / v W v (the data over
the model) and its chi2 at unit amplitude, the Planck fit's amplitude. Paper II §4.2, Table 1 and Appendix A also give
the chi2 with the amplitude fitted, the measure of the shear's shape. This script computes it exactly for every row of
the deposited results files of the web runs, each on its own grid of ambient fields (under the rule's drive the grid
extended to 1e-5 a_MOND), and gives the best amplitude of each row. It ends with the cost of the bodies below the mass
threshold to the shear under each drive, against standard halos on them.

The method. Each run is rebuilt at its stored fixed point of the ambient field: the halo-model tables of its stage 3
and the fields of its stage 4 are read from its run folder (common/runs.py), and halo_model.WebGrid gives the power on
the grids of samples.Web, with the run's own cap on the pattern, its baryons outside bodies on the linear field or on
the capped pattern (web_bodies.capped_baryons), and its grid of ambient fields. With v the shear vector of the model
and W the inverse covariance, the chi2 as a function of the amplitude a,

    chi2(a) = (d - a v) W (d - a v) = D - a (v W d + d W v) + a^2 v W v,     D = d W d,

is a parabola, so its minimum lies exactly at a* = (v W d + d W v) / (2 v W v), and chi2(a*) is computed from the
residual d - a* v. a* is the best amplitude, the factor on the model's shear that fits the data best, and 1/a* the
model over the data there. Beside it stands an approximation from the two printed numbers alone, the relation

    V = (D - chi2(1)) / ((2 + kappa) a - 1),        chi2(a*) = D - (2 + kappa)^2 a^2 V / 4,

with kappa = d W v / v W d - 1 measured on the standard model. W is not symmetric, kappa differs from shape to shape,
and where the model lies near twice the data the denominator (2 + kappa) a - 1 nears zero, so the relation's error
grows there; the column of its error shows where. Nothing is written into any run folder.

It supports Paper II §4.2 and Table 1 (the model of record at 279.5 with the amplitude fitted, the standard model at
274.6, standard halos on every body at 273.7; standard halos above the threshold 287.3, the cosmic proportion 272.7;
the edges at 0.75 and 1.25 binding radii -5.0 and +5.9, at one and 1.5 Lagrangian radii -5.2 and +2.7; the caps of 0.8,
one and 1.2 at 278.1, 279.5 and 281.0; the baryons outside bodies on the linear field 280.1; the threshold at 10^12.5,
10^13 and 10^13.5 solar masses 282.0, 287.3 and 315.3; every system a body 370.5; a drive on the whole field 272.1)
and Appendix A (under the rule's drive the bodies below the threshold cost the shear 158 against standard halos on them,
or 13.6 with the amplitude fitted, and under a drive on the whole field 51 and 4.7). construction_spread.py takes its
readings from readings().

Known answers.
- The standard model in the same machinery gives 274.59 at the best amplitude.
- At a = 1 every rebuilt vector returns the run's stored chi2, and every rebuilt power the six stored statistics, to
  1e-9 or better (relative).
- The closed form agrees with a numerical minimization over the amplitude (Brent's method) to 1e-6 in chi2.
- The relation, given each shape's own kappa in place of the standard model's, returns the exact value, so its error
  comes from the asymmetry of W alone.
- Every row that a results file prints, its model over the data and its chi2 at the Planck amplitude, is returned by
  the run it is taken from, to the rounding of the print.

Inputs: the stored stages of the runs edges, edges-whole-field, lagrangian-edges, web-model and its seven variants and
web-threshold-mass and -contrast; the results files of web_edges.py, web_model.py and web_threshold.py beside this script; under the data
folder given as the first argument (default data/ at the repository root) those of samples.Web (planck2018-lensing/,
act-dr6/v1.2/, kids1000/xipm_k1000.fits).
Output: web/shear_fitted_amplitude-results.txt.
Command, from the repository root (about a minute):
    python -I -B web/shear_fitted_amplitude.py data
Needs numpy, scipy, astropy and camb.
"""
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import web_bodies as wb  # noqa: E402
import samples as smp  # noqa: E402

np, lc, hm = wb.np, wb.lc, wb.hm
RESULTS = os.path.join(HERE, 'shear_fitted_amplitude-results.txt')
STAT_KEYS = ('pl_alpha', 'pl_chi2', 'act_alpha', 'act_chi2', 'sh_alpha', 'sh_chi2')
# the row format of the web's results files
ROW = re.compile(r'^\s+(?P<label>\S.*?)\s+Planck\s+(?P<pl>[\d.]+) \(\s*(?P<plc>[\d.]+)\)\s+ACT\s+(?P<act>[\d.]+) \(\s*(?P<actc>[\d.]+)\)'
                 r'\s+shear\s+(?P<sh>[\d.]+) \(\s*(?P<shc>[\d.]+)\)')
EDGES = [('edges', 'gal13:none'), ('edges', 'gal13:continuous'), ('edges', 'gal13:point-wise'),
         ('lagrangian-edges', 'gal13:continuous'), ('lagrangian-edges', 'gal13:point-wise'),
         ('edges', 'none'), ('edges', 'continuous'), ('edges', 'point-wise'), ('edges', 'std-bodies'), ('edges', 'faults')]


def model_rows(run):
    below = 'edges-whole-field' if run.endswith('-whole-field') else 'edges'
    return [(below, 'gal13:continuous')] + [(run, k) for k in ('gal13:none', 'gal13:continuous', 'gal13:point-wise', 'std-bodies', 'faults')]


def threshold_rows(run):
    return [(run, k) for k in ('gal12.5:continuous', 'gal13:continuous', 'gal13.5:continuous', 'std-bodies', 'faults')]


# the sections: a deposited results file whose rows are parsed in order, and the run and reading of each row
SECTIONS = [('web_edges-results.txt', EDGES)] + [
    (f'web_model{s}-results.txt', model_rows('web-model' + s)) for s in ('', '-standard', '-cosmic', '-cap0.8', '-cap1.2', '-linear-baryons')] + [
    (f'web_threshold-{s}-results.txt', threshold_rows(f'web-threshold-{s}')) for s in ('mass', 'contrast')] + [
    (f'web_model{s}-results.txt', model_rows('web-model' + s)) for s in ('-whole-field', '-standard-whole-field')]
# the cost of the bodies below the threshold to the shear, against standard halos on them, with standard halos above it
COSTS = (("the rule's drive", 'web-model-standard'), ('the drive on the whole field', 'web-model-standard-whole-field'))
# web_bodies.py prints its rows as 'the run base -> this run', so the run lagrangian-edges is read from its stages alone
LAGRANGIAN = ('web_bodies-lagrangian-results.txt', [
    ('law below 1e13, standard halos above, edge at 1.5 Lagrangian radii', 'lagrangian-edges', 'gal13:point-wise'),
    ('law below 1e13, standard halos above, edge at 1 Lagrangian radius', 'lagrangian-edges', 'gal13:continuous'),
    ('law on every body, edge at 1.5 Lagrangian radii', 'lagrangian-edges', 'point-wise'),
    ('law on every body, edge at 1 Lagrangian radius', 'lagrangian-edges', 'continuous'),
    ('law on every body, edge at 0.75 Lagrangian radii', 'lagrangian-edges', 'none'),
    ('the pattern alone, no bodies', 'lagrangian-edges', 'faults'),
    ('standard halos on every body', 'lagrangian-edges', 'std-bodies')])


def read_results(path):
    """The rows of a web results file: [(label, model over data, chi2 at unit amplitude)]."""
    rows = []
    with open(path, encoding='utf-8') as f:
        for ln in f:
            m = ROW.match(ln)
            if m:
                rows.append((m['label'], float(m['sh']), float(m['shc'])))
    return rows


def setting(run):
    """The cap on the pattern and whether the baryons outside bodies follow the capped pattern, for a run."""
    m = re.search(r'-cap(0\.8|1\.2)$', run)
    cap = float(m[1]) if m else 1.0
    capped = run.startswith(('web-model', 'web-threshold')) and not run.endswith('-linear-baryons')
    return cap, capped


def exact(web, Ps):
    """The best amplitude and the chi2 there, from the residual; the chi2 at a = 1; the shape's own kappa; and the
    minimum found numerically over the amplitude."""
    from scipy.optimize import minimize_scalar
    v = web.sm.vector(Ps)
    d, W = web.d, web.Cinv
    s, t, V = float(v @ W @ d), float(d @ W @ v), float(v @ W @ v)
    a = (s + t) / (2.0 * V)
    r = d - a * v
    best = float(r @ W @ r)
    r1 = d - v
    f = lambda x: float((d - x * v) @ W @ (d - x * v))
    num = minimize_scalar(f, bracket=(0.5 * a, a, 1.5 * a), method='brent', options=dict(xtol=1e-12))
    return dict(a=a, best=best, chi1=float(r1 @ W @ r1), kappa=t / s - 1.0, a_num=float(num.x), best_num=float(num.fun))


def readings(web, run, keys):
    """Rebuild the run at its stored fixed point and give, for each reading key of its stages, the exact values and
    their deviation from the stored statistics."""
    cap, capped = setting(run)
    hm.use_run(run)
    lc.CAP = cap
    hm.lc = lc
    if capped:
        wb.capped_baryons()
    m = hm.Model()
    wg = hm.WebGrid(web, m)
    s4, s5 = wb.load(hm.CK, 'stage4.json'), wb.load(hm.CK, 'stage5.json')
    out = {}
    for var in keys:
        fkey = f'{var}|{hm.KEY}'
        e = np.array(s4['fixed'][fkey]['e'])
        Pc, Ps = wg.power(var, e, hm.A_REC)
        rec = s5['fixed'][fkey]
        st = web.stats(Pc, Ps)
        x = exact(web, Ps)
        x.update(dev=max(abs(st[k] - rec[k]) / abs(rec[k]) for k in STAT_KEYS), stats={k: rec[k] for k in STAT_KEYS},
                 dev_chi1=abs(x['chi1'] - rec['sh_chi2']) / rec['sh_chi2'])
        out[var] = x
    lc.CAP, hm.lc = 1.0, lc
    return out


def relation(D, kappa, a, c1):
    V = (D - c1) / ((2.0 + kappa) * a - 1.0)
    return D - (2.0 + kappa) ** 2 * a * a * V / 4.0


def main():
    t0 = time.time()
    web = smp.Web()
    sections = []                                         # (file, [(label, printed ratio, printed chi2(1), run, key)])
    for name, jobs in SECTIONS:
        rows = read_results(os.path.join(HERE, name))
        assert len(rows) == len(jobs), (name, len(rows), len(jobs))
        sections.append((name, [(lab, ra, c1, run, key) for (lab, ra, c1), (run, key) in zip(rows, jobs)]))
    name, jobs = LAGRANGIAN
    sections.append((name, [(lab, None, None, run, key) for lab, run, key in jobs]))
    want = {}
    for _, rows in sections:
        for *_, run, key in rows:
            keys = want.setdefault(run, [])
            if key not in keys:
                keys.append(key)
    results = {}
    for run, keys in want.items():
        for key, x in readings(web, run, keys).items():
            results[(run, key)] = x
        print(f'done: {run}', flush=True)
    d, W = web.d, web.Cinv
    write(sections, results, exact(web, web.Ps), float(d @ W @ d), time.time() - t0)


def write(sections, results, std, D, secs):
    xs = list(results.values())
    dev = max(x['dev'] for x in xs)
    dev1 = max(x['dev_chi1'] for x in xs)
    dnum = max(abs(x['best'] - x['best_num']) for x in xs)
    own = max(abs(relation(D, x['kappa'], x['stats']['sh_alpha'], x['stats']['sh_chi2']) - x['best']) for x in xs)
    # every printed row against the run that it is taken from, to the rounding of the print
    nrow, bad = 0, []
    for name, rows in sections:
        for lab, ratio, c1, run, key in rows:
            if ratio is None:
                continue
            s = results[(run, key)]['stats']
            nrow += 1
            if abs(1.0 / s['sh_alpha'] - ratio) > 0.00051 + 0.00005 * ratio ** 2 or abs(s['sh_chi2'] - c1) > 0.051:
                bad.append(f'{name}: {lab} prints {ratio:.3f} ({c1:.1f}), the run {run} gives {1.0 / s["sh_alpha"]:.3f} ({s["sh_chi2"]:.1f})')
    ok = abs(std['best'] - 274.59) < 0.005 and dev < 1e-9 and dev1 < 1e-9 and dnum < 1e-6 and own < 1e-6 and not bad
    L = ["The KiDS-1000 shear's chi2 at the best amplitude, from each run's own model vector (shear_fitted_amplitude.py)",
         f'setup: {lc.bg.label()}; every run rebuilt at its stored fixed point with its own cap, baryons and grid of ambient fields '
         f'(under the rule\'s drive the extended grid); KiDS-1000, 225 points, intrinsic alignment off; {len(xs)} readings, {secs / 60:.1f} min',
         '',
         'Known answers',
         f"  the standard model in the same machinery: {std['best']:.2f} at the best amplitude a* = {std['a']:.4f} (the value expected: 274.59): "
         f"{'yes' if abs(std['best'] - 274.59) < 0.005 else 'NO'}",
         f'  every rebuilt power against the stored statistics: the six within {dev:.1e} (relative), and the chi2 at a = 1 within {dev1:.1e}: '
         f"{'yes' if dev < 1e-9 and dev1 < 1e-9 else 'NO'}",
         f"  the closed form against Brent's minimization over the amplitude: largest difference {dnum:.1e} in chi2: {'yes' if dnum < 1e-6 else 'NO'}",
         f'  the relation with each shape\'s own kappa against the exact value: largest difference {own:.1e}, so its error is the asymmetry of W '
         f"alone: {'yes' if own < 1e-6 else 'NO'}",
         f"  every printed row returned by the run it is taken from, to the rounding of the print: {nrow - len(bad)} of {nrow}: {'yes' if not bad else 'NO'}"]
    L += [f'    {b}' for b in bad]
    L += [f"  every known answer met: {'yes' if ok else 'NO'}",
          '',
          f'd W d = {D:.2f}; the standard model\'s kappa = {std["kappa"]:+.5f}.',
          'Columns: model over data and chi2 at the Planck amplitude as printed; the chi2 at the best amplitude by the relation on the printed',
          'numbers, with the standard model\'s kappa; the exact value; the relation\'s error, relation less exact; the best amplitude a*,',
          'the factor on the model\'s shear that fits the data best; the shape\'s own kappa; the run (common/runs.py).']
    kappa_std = std['kappa']
    for name, rows in sections:
        L += ['', 'web/' + name]
        for lab, ratio, c1, run, key in rows:
            x = results[(run, key)]
            s = x['stats']
            ratio = 1.0 / s['sh_alpha'] if ratio is None else ratio
            c1 = s['sh_chi2'] if c1 is None else c1
            fit = relation(D, kappa_std, 1.0 / round(ratio, 3), round(c1, 1))
            L.append(f"  {lab[:66]:66s} {ratio:6.3f} {c1:9.1f}  {fit:7.1f}  {x['best']:8.3f}  {fit - x['best']:+7.2f}  a* {x['a']:.5f}  "
                     f"kappa {x['kappa']:+.5f}  {run}")
    L += ['', 'The cost of the bodies below 10^13 solar masses, ended at one binding radius, to the shear: the chi2 with standard halos above the',
          'threshold and no boost in them, less that of standard halos on every body, at the Planck amplitude and at the best amplitude']
    for title, run in COSTS:
        b, s = results[(run, 'gal13:none')], results[(run, 'std-bodies')]
        L.append(f"  {title + ' (run ' + run + ')':66s} {b['stats']['sh_chi2'] - s['stats']['sh_chi2']:7.1f}  {b['best'] - s['best']:7.2f}")
    with open(RESULTS, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L[:12]))
    print('written', os.path.basename(RESULTS))


if __name__ == '__main__':
    main()
