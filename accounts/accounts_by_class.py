r"""The three accounts by class: every value that Paper II's Figure 6 draws, gathered from the deposited outputs.

What it computes. Paper II's Figure 6 (§6.1, with Table 2) draws this model, MOND and the standard model class by
class as the model over the data, so that 1 is a fit. This script computes no model. It reads each value that the
figure draws from the outputs of the other scripts of the deposit, row by row and account by account: the marker,
the thin bar of one standard deviation and the thick bar over a free input or over the group bins. It writes them
with the output and the line, or the key, that each comes from, and draws nothing.

The rows, from the top. The small systems are Paper I's globular-cluster test, the dynamical mass-to-light ratio of
the 133 clusters with rich kinematics. The galaxies are the SPARC rotation curves below a baryonic field of
10^-11 m/s^2 and the KiDS-1000 and GAMA isolated lenses beyond 0.3 Mpc. The groups and clusters are the six
validated GAMA group stacks in the KiDS-1000 shear, in the bands 0.1 to 0.3, 0.3 to 1 and 1 to 3 Mpc, and the seven
relaxed Chandra clusters at 0.1 r500 and at r500. The large-scale structure is the lensing of the microwave
background by Planck 2018 and ACT DR6 and the KiDS-1000 cosmic shear.

The accounts. This model is the boost law under the rule of gathered mass, with the capped pattern of the dark
sessile mass on the web, and above the mass threshold the baryons' Newtonian field with an unboosted dark mass of 6.6
times the baryons. In the row of the KiDS-1000 lenses its marker keeps 0.18 of the satellites that the photometric
isolation admits, and its thick bar spans none of them to a quarter; in the GAMA row every lens is a central. MOND is
the simple function at a_MOND = 1.2e-10 m/s^2 with its own ambient field of 0.040 a_MOND at the isolated lenses.
The standard model is the halos with mean halo relations, the standard profile of the groups, the hydrostatic mass
of the clusters and the Planck 2018 template of the web.

The figure data. Each row holds its class, its label and one entry per account, null where the account is not
drawn: MOND's globular clusters, a slope rather than a level, and its rotation curves, which it describes by
construction, and the standard model's globular clusters and rotation curves. An entry holds 'value' (the marker),
'range' (the thick bar, or null), 'error' (the thin bar, one standard deviation on either side, or null) and
'hollow' (a fit or a value true by construction, drawn hollow and without a thin bar). Where the figure draws a
range alone, the marker stands at the geometric mean of the range. A value that no deposited output holds is null,
and the results say so.

Where the figure data depart from the drawn figure. The figure drew the rotation curves at 0.9975 with a thin bar,
from a computation that the deposit does not hold; the figure data take the law at the constrained fit, 0.998 of the
binned relation (Paper II's Table 2 gives 1.00), with no thin bar. The figure drew this model's web from the slot of
web_model.py with the drive on the whole field; the figure data take the rule's drive, the model of record, and the two
are equal at three decimals (Planck 1.001, ACT 0.995, shear 1.683). The standard model's marker in the row of the GAMA
lenses is, as drawn, the band of log g_bar from -15 to -13, where the row's other markers take the lenses beyond
0.3 Mpc; the band 0.3 to 2 Mpc gives 0.435.

Inputs, all of them outputs of the deposit:
    globular-clusters/gc_dynamical-figdata.tsv            the 133 clusters with rich kinematics
    rotation-curves/constrained_fit-results.txt            the binned relation below 10^-11 m/s^2
    lenses/lens_stacks-brouwer-results.txt                 the KiDS-1000 isolated lenses under the rule
    lenses/lens_stacks-gama-results.txt                    the GAMA isolated lenses under the rule
    groups-clusters/dark_mass_proportion-figdata.json      the groups and clusters at the dark mass of 6.6 times the
    groups-clusters/dark_mass_proportion-results.txt       baryons, and the bands and radii that it prints
    accounts/mond_lenses_groups_clusters-figdata.json      MOND and the standard model on the lenses, the groups, the
    accounts/mond_lenses_groups_clusters-results.txt       clusters and the web, the lines that print them, and the
                                                           error of the shear amplitude (section 4)
    web/web_model-figdata.json, web/web_model-results.txt  this model on the web
    runs/base/halos/checkpoints/stage5.json                this model's thin bars on the web: the fits of the halo
                                                           model (common/halo_model.py) with the law below 10^13
                                                           solar masses ended at the binding radius
    globular-clusters/gc_dynamical-results.txt             the count of the clusters with rich kinematics
Where a results file prints a value that the script reads from a figure-data file, the script finds that line,
checks the value at the line's rounding and names the line.

Outputs: accounts/accounts_by_class-figdata.json and accounts/accounts_by_class-results.txt (one line per drawn
value, with the output and the line or key it comes from), also printed.
Command, from the repository root (under a second):
    python -I -B accounts/accounts_by_class.py
Needs numpy.
"""
import json
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_JSON = os.path.join(HERE, 'accounts_by_class-figdata.json')
OUT_TXT = os.path.join(HERE, 'accounts_by_class-results.txt')

GC_FIG = os.path.join(ROOT, 'globular-clusters', 'gc_dynamical-figdata.tsv')
GC_RES = os.path.join(ROOT, 'globular-clusters', 'gc_dynamical-results.txt')
GC_LC = '58.254'                       # the adopted floor of the catchment length, in pc; Y is the same at every one
RC_RES = os.path.join(ROOT, 'rotation-curves', 'constrained_fit-results.txt')
LENS_RES = {s: os.path.join(ROOT, 'lenses', f'lens_stacks-{s}-results.txt') for s in ('brouwer', 'gama')}
LENS_EDGE = 'the binding radius, the adopted edge'
LENS_DATA_OVER = 'the data over the model beyond 0.3 Mpc, the adopted edge, every lens a central:'
DMP_FIG = os.path.join(ROOT, 'groups-clusters', 'dark_mass_proportion-figdata.json')
DMP_RES = os.path.join(ROOT, 'groups-clusters', 'dark_mass_proportion-results.txt')
ACC_FIG = os.path.join(HERE, 'mond_lenses_groups_clusters-figdata.json')
ACC_RES = os.path.join(HERE, 'mond_lenses_groups_clusters-results.txt')
WEB_FIG = os.path.join(ROOT, 'web', 'web_model-figdata.json')
WEB_RES = os.path.join(ROOT, 'web', 'web_model-results.txt')
WEB_SLOT = 'point-wise'                # web_model.py's slot: the excess boosted, the rule's drive
HALO_CK = os.path.join(ROOT, 'runs', 'base', 'halos', 'checkpoints', 'stage5.json')
HALO_KEY = 'gal13:point-wise|0.5'      # the law below 10^13 solar masses, ended at the binding radius
MOND_KIDS = 'MOND, its own external field, neighbours boosted'
MOND_GROUPS = 'MOND, its own external field (0.040 a_MOND)'
STD_GROUPS = 'standard (group_stack.py)'
GAMA_STD_BAND = 0                      # the band of log g_bar from -15 to -13 of the standard model's GAMA relation
BANDS = ('0.1-0.3', '0.3-1', '1-3')
MEDIAN_ERROR = 1.2533                  # the error of a median over that of a mean, sqrt(pi/2) rounded
ACCOUNTS = ('this model', 'the standard model', 'MOND')         # the figure's order, top to bottom in a row


def rel(path):
    return os.path.relpath(path, ROOT).replace(os.sep, '/')


def load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def line(path, *needles):
    """The one line of an output that holds every needle: its number, counted from 1, and its text."""
    hits = []
    with open(path, encoding='utf-8') as f:
        for i, ln in enumerate(f, 1):
            if all(n in ln for n in needles):
                hits.append((i, ln.rstrip('\n')))
    assert len(hits) == 1, (rel(path), needles, len(hits))
    return hits[0]


def printed(path, needles, values, fmt):
    """The one line with the needles that prints every value at the rounding fmt; stops if there is none."""
    hits = []
    with open(path, encoding='utf-8') as f:
        for i, ln in enumerate(f, 1):
            if all(n in ln for n in needles) and all(format(v, fmt) in ln for v in values):
                hits.append(i)
    assert len(hits) == 1, (rel(path), needles, [format(v, fmt) for v in values], hits)
    return f'{rel(path)} line {hits[0]}'


def entry(v=None, rng=None, err=None, hollow=False, **src):
    """An account's entry in a row; src names the output and the line or key of each part."""
    if v is None and rng is not None:
        v = math.sqrt(rng[0] * rng[1])
    return {'value': v, 'range': list(rng) if rng is not None else None, 'error': err, 'hollow': hollow,
            'sources': src}


# ---------------------------------------------------------------------------------------------- the rows
rows = []


def row(cls, label, model=None, standard_model=None, MOND=None):
    rows.append({'class': cls, 'label': label, 'this model': model, 'the standard model': standard_model, 'MOND': MOND})


# the small systems: the model's dynamical ratio over the median of the 133 clusters with rich kinematics
gc_lines = [ln.rstrip('\n').split('\t') for ln in open(GC_FIG, encoding='utf-8') if not ln.startswith('#')]
Y = np.array([float(r[4]) for r in gc_lines if r[0] == 'rich' and r[1] == GC_LC])
for lc_ in {r[1] for r in gc_lines if r[0] == 'rich'}:
    assert [float(r[4]) for r in gc_lines if r[0] == 'rich' and r[1] == lc_] == Y.tolist()
n_y0, _ = line(GC_FIG, f'line\t{GC_LC}\trich_Y0\t')
y0 = float([r for r in gc_lines if r[0] == 'line' and r[1] == GC_LC and r[2] == 'rich_Y0'][0][4])
med = float(np.median(Y))
e_med = MEDIAN_ERROR * float(np.std(Y, ddof=1)) / math.sqrt(Y.size)
n_gc, _ = line(GC_RES, f'all {Y.size} clusters with rich kinematics')
row('Small systems', f'Globular clusters, {Y.size} with rich kinematics: mass-to-light ratio',
    model=entry(y0 / med, err=y0 / med ** 2 * e_med,
                value=f"{rel(GC_FIG)} line {n_y0}: the model's ratio rich_Y0 at {GC_LC} pc, {y0}, over the median "
                      f"ratio Y of the {Y.size} rows 'rich' at {GC_LC} pc, {med}",
                error=f"{rel(GC_FIG)}: the error of that median, {MEDIAN_ERROR} times the standard deviation of Y "
                      f"over the square root of {Y.size}, carried to the ratio",
                label=f'{rel(GC_RES)} line {n_gc}'))

# the galaxies: the rotation curves below 10^-11 m/s^2, the law at the constrained fit
n_rc, t_rc = line(RC_RES, 'binned relation below 1e-11', 'the constrained fit (')
v_rc = float(t_rc.split('10^-(mean) =')[1])
row('Galaxies', 'Rotation curves, SPARC: below g_bar = 10^-11 m/s^2',
    model=entry(v_rc, value=f'{rel(RC_RES)} line {n_rc}: the law over the data, 10^-(mean residual)',
                error='no deposited output holds the error of this value'))


def lens(sample):
    """The model over the data beyond 0.3 Mpc by the share of the satellites kept, and the data over the model
    with its error for every lens a central, from the lens stack's results."""
    path = LENS_RES[sample]
    n_e, t_e = line(path, LENS_EDGE + ' ')
    v = [float(x) for x in t_e[len(LENS_EDGE):].split()]
    n_h, t_h = line(path, 'edge ', ' none ', ' 0.18 ', ' 0.25')
    shares = t_h.split()[1:]
    out = dict(zip(shares, v[3::4]), edge=n_e)
    n_d, t_d = line(path, LENS_DATA_OVER)
    a, _, e = t_d[len(LENS_DATA_OVER):].split()
    out.update(data_over=float(a), data_over_err=float(e), data_line=n_d)
    return out


kids = lens('brouwer')
acc = load(ACC_FIG)
st_std = acc['galaxies']['stats']['standard model']
st_mond = acc['galaxies']['stats'][MOND_KIDS]
p_std = printed(ACC_RES, ('  standard model  ', ' +/- '), (st_std['model_over_data'], st_std['model_over_data_err']), '.3f')
p_mond = printed(ACC_RES, (f'  {MOND_KIDS}  ', ' +/- '), (st_mond['model_over_data'], st_mond['model_over_data_err']), '.3f')
key_g = f'{rel(ACC_FIG)}: galaxies > stats >'
row('Galaxies', 'Isolated lenses, KiDS-1000: 0.3 to 2.6 Mpc',
    model=entry(kids['0.18'], rng=(kids['none'], kids['0.25']),
                value=f"{rel(LENS_RES['brouwer'])} line {kids['edge']}: the column 0.18 of the satellites kept",
                range=f"{rel(LENS_RES['brouwer'])} line {kids['edge']}: the columns none and 0.25"),
    standard_model=entry(st_std['model_over_data'], err=st_std['model_over_data_err'],
                         value=f'{key_g} standard model > model_over_data (printed: {p_std})',
                         error=f'{key_g} standard model > model_over_data_err (printed: {p_std})'),
    MOND=entry(st_mond['model_over_data'], err=st_mond['model_over_data_err'],
               value=f'{key_g} {MOND_KIDS} > model_over_data (printed: {p_mond})',
               error=f'{key_g} {MOND_KIDS} > model_over_data_err (printed: {p_mond})'))

gama = lens('gama')
rar = acc['galaxies']['rar']['GAMA']['models']
g_std = rar['standard model']['bands'][GAMA_STD_BAND]
g_std_03 = rar['standard model']['band_03_2']
g_mond = rar[MOND_KIDS]['band_03_2']
p_gstd = printed(ACC_RES, ('    standard model  ', '+-'), (g_std[0], g_std[1], g_std_03[0]), '.2f')
p_gmond = printed(ACC_RES, (f'    {MOND_KIDS}  ', '+-'), (g_mond[0], g_mond[1]), '.2f')
key_r = f'{rel(ACC_FIG)}: galaxies > rar > GAMA > models >'
row('Galaxies', 'Isolated lenses, GAMA, spectroscopic isolation: beyond 0.3 Mpc',
    model=entry(gama['none'], err=gama['data_over_err'] / gama['data_over'] ** 2,
                value=f"{rel(LENS_RES['gama'])} line {gama['edge']}: the column none, every lens a central",
                error=f"{rel(LENS_RES['gama'])} line {gama['data_line']}: the data over the model, "
                      f"{gama['data_over']} +- {gama['data_over_err']}, its error over its square"),
    standard_model=entry(1.0 / g_std[0], hollow=True,
                         value=f'{key_r} standard model > bands[{GAMA_STD_BAND}], the band of log g_bar from -15 to '
                               f'-13, the inverse of the data over the model (printed: {p_gstd}); the row\'s other '
                               f'markers take the lenses beyond 0.3 Mpc, and the band 0.3 to 2 Mpc gives '
                               f'{1.0 / g_std_03[0]:.3f} (band_03_2, printed on the same line)'),
    MOND=entry(1.0 / g_mond[0], err=g_mond[1] / g_mond[0] ** 2,
               value=f'{key_r} {MOND_KIDS} > band_03_2, the band 0.3 to 2 Mpc, the inverse of the data over the '
                     f'model (printed: {p_gmond})',
               error=f'{key_r} {MOND_KIDS} > band_03_2, its error over its square (printed: {p_gmond})'))

# the groups: this model at the dark mass of 6.6 times the baryons, the standard profile and MOND, band by band
dmp = load(DMP_FIG)
assert dmp['proportion'] == 6.6 and dmp['law'] == 'off', (dmp['proportion'], dmp['law'])
val = dmp['validated']
gb = acc['groups']['bins']
m500 = [gb[b]['M500c'] for b in val]
assert sorted(val) == sorted(b for b in gb if gb[b]['in_range'])
n_m500, _ = line(DMP_RES, f'({", ".join(val)}; M500c {min(m500):.2e} to {max(m500):.2e} Msun)')
lab_g = (f'GAMA groups, {min(m500) / 1e13:.1f} to {max(m500) / 1e13:.1f} x 10^13 solar masses, KiDS-1000 shear: '
         '0.1 to 0.3 Mpc')
gm = [dict(zip(('v', 'lo', 'hi'), (float(np.median(vb)), min(vb), max(vb))))
      for vb in ([dmp['groups'][b]['bands'][band] for b in val] for band in BANDS)]
p_gm = printed(DMP_RES, ('proportion 6.60: chi2',), [x[k] for x in gm for k in ('v', 'lo', 'hi')], '.2f')
summ = acc['groups']['summary']
p_gs = printed(ACC_RES, (f'  {STD_GROUPS}  ',), [summ[STD_GROUPS][b]['median'] for b in BANDS], '.2f')
mond_g = []
for band in BANDS:
    x = summ[MOND_GROUPS][band]
    mond_g.append(dict(v=x['median'], lo=min(v for v in (x['lo'], x.get('gas_lo')) if v is not None),
                       hi=max(v for v in (x['hi'], x.get('gas_hi')) if v is not None)))
p_mg = printed(ACC_RES, (f'  {MOND_GROUPS}  ', '; gas '), [x[k] for x in mond_g for k in ('v', 'lo', 'hi')], '.2f')
key_s = f'{rel(ACC_FIG)}: groups > summary >'
for j, band in enumerate(BANDS):
    lab = lab_g if j == 0 else f"the same groups: {band.replace('-', ' to ')} Mpc"
    row('Groups and clusters', lab,
        model=entry(gm[j]['v'], rng=(gm[j]['lo'], gm[j]['hi']),
                    value=f"{rel(DMP_FIG)}: groups > (the six validated bins) > bands > {band}, the median "
                          f"(printed: {p_gm})",
                    range=f'the same, the least and the greatest of the six bins (printed: {p_gm})',
                    label=f'{rel(DMP_RES)} line {n_m500}' if j == 0 else ''),
        standard_model=entry(summ[STD_GROUPS][band]['median'], hollow=True,
                             value=f'{key_s} {STD_GROUPS} > {band} > median (printed: {p_gs})'),
        MOND=entry(mond_g[j]['v'], rng=(mond_g[j]['lo'], mond_g[j]['hi']),
                   value=f'{key_s} {MOND_GROUPS} > {band} > median (printed: {p_mg})',
                   range=f'{key_s} {MOND_GROUPS} > {band}, the least of lo and gas_lo and the greatest of hi and '
                         f'gas_hi: the bins and the gas fractions from half to twice (printed: {p_mg})'))

# the clusters: this model at the dark mass of 6.6 times the baryons, the hydrostatic mass, MOND
cl = dmp['clusters']
xc, rc_ = np.array(cl['x']), np.array(cl['ratio'])
cm = []
for xq in (0.1, 1.0):
    vc = [float(np.interp(math.log(xq), np.log(xc), r)) for r in rc_]
    cm.append(dict(v=float(np.median(vc)), lo=min(vc), hi=max(vc)))
p_cm = printed(DMP_RES, ('proportion 6.60: groups chi2',), [x[k] for x in cm for k in ('v', 'lo', 'hi')], '.2f')
mc = acc['clusters']
mond_c = [float(np.interp(math.log(xq), np.log(mc['xs']), mc['median']['mond_efe'])) for xq in (0.1, 1.0)]
p_mc = printed(ACC_RES, ('  MOND with the external field 0.040 a_MOND  ',), mond_c, '.3f')
n_c = len(cl['names'])
for i, (xq, lab) in enumerate(((0.1, f'Cluster cores, {n_c} Chandra clusters: at 0.1 r500'),
                               (1.0, 'Cluster outskirts: at r500'))):
    row('Groups and clusters', lab,
        model=entry(cm[i]['v'], rng=(cm[i]['lo'], cm[i]['hi']),
                    value=f'{rel(DMP_FIG)}: clusters > ratio, each cluster at {xq:g} r500 (logarithmic '
                          f'interpolation in clusters > x), the median of the {n_c} (printed: {p_cm})',
                    range=f'the same, the least and the greatest of the {n_c} (printed: {p_cm})'),
        standard_model=entry(1.0, hollow=True,
                             value='1 by construction: the standard model takes the hydrostatic mass as the '
                                   "cluster's mass"),
        MOND=entry(mond_c[i], value=f'{rel(ACC_FIG)}: clusters > median > mond_efe at {xq:g} r500, a point of '
                                    f'clusters > xs (printed: {p_mc})'))

# the large-scale structure: this model's web, the standard model's template, MOND on the baryons' field
web = load(WEB_FIG)
ws = web['curves'][WEB_SLOT]['stats']
p_web = printed(WEB_RES, (f"  {web['slots'][WEB_SLOT]}  ", 'Planck'),
                (1.0 / ws['pl_alpha'], 1.0 / ws['act_alpha'], 1.0 / ws['sh_alpha']), '.3f')
halos = load(HALO_CK)
hk = halos['fixed'][HALO_KEY]
lss = acc['lss']
cmb_s, sh_s = lss['cmb']['standard'], lss['shear']['standard']
p_cs = printed(ACC_RES, ('  standard  ', ' +/- '), (cmb_s['pl_alpha'], cmb_s['pl_err'], cmb_s['act_alpha'],
                                                   cmb_s['act_err']), '.4f')
p_ss = printed(ACC_RES, ('  standard  ',), (sh_s['alpha'], 1.0 / sh_s['alpha']), '.2f')
MOND_LO, MOND_HI = 'MOND, rms field', 'MOND, per scale'
cmb_m = [lss['cmb'][k] for k in (MOND_LO, MOND_HI)]
sh_m = [lss['shear'][k] for k in (MOND_LO, MOND_HI)]
p_cmb_m = ', '.join(printed(ACC_RES, (f'  {k}  ', ' +/- '), (1.0 / c['pl_alpha'], 1.0 / c['act_alpha']), '.2f')
                    for k, c in zip((MOND_LO, MOND_HI), cmb_m))
p_sh_m = ', '.join(printed(ACC_RES, (f'  {k}  ',), (1.0 / s['alpha'],), '.2f')
                   for k, s in zip((MOND_LO, MOND_HI), sh_m))
n_se, t_se = line(ACC_RES, 'the error of alpha, 1/sqrt(v C^-1 v): standard ')
(e_std, a_std), (e_ref, a_ref) = [(float(e), float(a)) for e, a in re.findall(r'(\S+) at alpha (\S+?)(?:;|$)', t_se)]
assert a_std == sh_s['alpha'] and a_ref == halos['record']['0.5']['restored_1']['sh_alpha'], (a_std, a_ref)
rel_std = (e_std / a_std ** 2) / (1.0 / a_std)          # the relative error of the shear amplitude, as a value_err/value
rel_ref = (e_ref / a_ref ** 2) / (1.0 / a_ref)
sh_halo = 1.0 / hk['sh_alpha']
key_w = f'{rel(WEB_FIG)}: curves > {WEB_SLOT} > stats >'
key_l = f'{rel(ACC_FIG)}: lss >'
for lab, a, e in (('Lensing of the microwave background, Planck 2018', 'pl_alpha', 'pl_err'),
                  ('Lensing of the microwave background, ACT DR6', 'act_alpha', 'act_err')):
    row('Large-scale structure', lab,
        model=entry(1.0 / ws[a], err=hk[e] / hk[a] ** 2,
                    value=f'{key_w} {a}, its inverse (printed: {p_web})',
                    error=f'{rel(HALO_CK)}: fixed > {HALO_KEY} > {e} over the square of {a}'),
        standard_model=entry(1.0 / cmb_s[a], err=cmb_s[e] / cmb_s[a] ** 2,
                             value=f'{key_l} cmb > standard > {a}, its inverse (printed: {p_cs})',
                             error=f'{key_l} cmb > standard > {e} over the square of {a} (printed: {p_cs})'),
        MOND=entry(rng=tuple(1.0 / c[a] for c in cmb_m), err=float(np.mean([c[e] / c[a] ** 2 for c in cmb_m])),
                   range=f'{key_l} cmb > {MOND_LO} and {MOND_HI} > {a}, their inverses (printed: {p_cmb_m})',
                   value='the geometric mean of the range',
                   error=f'{key_l} cmb > {MOND_LO} and {MOND_HI}: the mean of {e} over the square of {a}'))
row('Large-scale structure', 'Cosmic shear, KiDS-1000',
    model=entry(1.0 / ws['sh_alpha'], err=rel_ref * sh_halo,
                value=f'{key_w} sh_alpha, its inverse (printed: {p_web})',
                error=f'{rel(ACC_RES)} line {n_se}: the relative error of the shear amplitude of the reference of '
                      f'halo_model.py, {rel_ref:.5f}, times the shear of the halo model\'s fit, {sh_halo:.4f} '
                      f'({rel(HALO_CK)}: fixed > {HALO_KEY} > sh_alpha, its inverse)'),
    standard_model=entry(1.0 / sh_s['alpha'], err=e_std / a_std ** 2,
                         value=f'{key_l} shear > standard > alpha, its inverse (printed: {p_ss})',
                         error=f'{rel(ACC_RES)} line {n_se}: the error of the standard template\'s amplitude over its '
                               f'square'),
    MOND=entry(rng=tuple(1.0 / s['alpha'] for s in sh_m),
               err=rel_std * math.sqrt((1.0 / sh_m[0]['alpha']) * (1.0 / sh_m[1]['alpha'])),
               range=f'{key_l} shear > {MOND_LO} and {MOND_HI} > alpha, their inverses (printed: {p_sh_m})',
               value='the geometric mean of the range',
               error=f'{rel(ACC_RES)} line {n_se}: the standard template\'s relative error of the shear amplitude, '
                     f'{rel_std:.5f}, times the geometric mean of the range'))

# ---------------------------------------------------------------------------------------------- the outputs
out = {'figure': "Paper II, Figure 6: the three accounts by class, as the model over the data (1 is a fit)",
       'accounts': {
           'this model': 'the boost law under the rule of gathered mass; the capped pattern of the dark sessile mass '
                         "on the web; above the mass threshold the baryons' Newtonian field with an unboosted dark "
                         'mass of 6.6 times the baryons',
           'the standard model': 'halos with mean halo relations, the standard profile of the groups, the '
                                 'hydrostatic mass of the clusters and the Planck 2018 template of the web',
           'MOND': 'the simple function at a_MOND = 1.2e-10 m/s^2 with its own ambient field of 0.040 a_MOND'},
       'entries': "value: the marker; range: the thick bar over a free input or the group bins; error: the thin bar, "
                  "one standard deviation on either side; hollow: a fit or a value true by construction, drawn "
                  "without a thin bar; a range drawn alone puts the marker at its geometric mean; null: not drawn, "
                  "or not held in the deposit (see sources)",
       'rows': rows}

lines = ['The three accounts by class: the values that Paper II\'s Figure 6 draws, from the deposited outputs '
         '(accounts_by_class.py)',
         'model over data; marker, thick bar (range) and thin bar (one standard deviation) of each account, with '
         'the output and the line or key it comes from',
         '']
for i, r in enumerate(rows):
    lines.append(f"{i + 1:2d}. {r['class']}: {r['label']}")
    for a in ACCOUNTS:
        e = r[a]
        if e is None:
            lines.append(f'    {a}: not drawn')
            continue
        src = e['sources']
        mark = f"{e['value']:.4f}" + (' (hollow)' if e['hollow'] else '')
        lines.append(f"    {a}, marker {mark}: {src.get('value')}")
        if e['range'] is not None:
            lines.append(f"    {a}, thick bar {e['range'][0]:.4f} to {e['range'][1]:.4f}: {src.get('range')}")
        if not e['hollow']:
            if e['error'] is not None:
                lines.append(f"    {a}, thin bar +- {e['error']:.4f}: {src.get('error')}")
            elif 'error' in src:
                lines.append(f"    {a}, thin bar: {src['error']}")
        if src.get('label'):
            lines.append(f"    the label's numbers: {src['label']}")
lines += ['', f'figure data: {os.path.basename(OUT_JSON)}']

with open(OUT_JSON, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(out, f, indent=1)
    f.write('\n')
with open(OUT_TXT, 'w', encoding='utf-8', newline='\n') as f:
    f.write('\n'.join(lines) + '\n')
print('\n'.join(lines))
