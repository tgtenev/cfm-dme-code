r"""MOND on the six group stacks and the seven relaxed clusters, in the machinery of proportion_by_system.py.

What it computes. On the 72 points of the six validated GAMA group stacks in the KiDS-1000 shear
(../groups-clusters/group_stack.py) and on the seven relaxed Chandra clusters (../groups-clusters/chandra_clusters.py),
MOND scored as the groups-clusters scripts score the law: chi2 on the 72 points and the model over the data in the
bands 0.1 to 0.3, 0.3 to 1 and 1 to 3 Mpc, each band's ratio weighted over the six stacks, and for the clusters the
median over the seven of the rms of log10(predicted over hydrostatic mass) at 0.05 to 1 r500. MOND is the simple
interpolation function at a_MOND = 1.2e-10 m/s^2 acting on the baryons alone, with no dark mass, with no external
field and in MOND's own ambient field at isolated lenses, 0.040 a_MOND (Newtonian 0.00154), through the QUMOND
monopole. The groups keep the standard two-halo term that every model of the stacks carries.

It supports Paper II §6.1 and Table 2: the groups under MOND in its own ambient field at 125.5 on 72 points.

Known answers. The groups: the law on all the baryons 135.3, the law off with the halo's shape continued 63.5 at a
proportion of 6.59 (proportion_by_system-results.txt). The clusters: the law off 0.050 dex at its best proportion, the
law on at the cosmic proportion with the neutrinos counted, 5.39, 0.066 dex. MOND gives the clusters 0.25, 0.31 and
0.59 of the hydrostatic field at 0.1, 0.3 and 1 r500 (mond_lenses_groups_clusters-results.txt, section 1), which this
script must return.

Inputs: ../groups-clusters/group_stack-figdata.json and ../groups-clusters/chandra_clusters-figdata.json.
Output: accounts/mond_groups_clusters-results.txt, also printed.
Command, from the repository root (a few seconds):
    python -I -B accounts/mond_groups_clusters.py data
Needs numpy, scipy and camb.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'groups-clusters'))
import proportion_by_system as pbs  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

dmp = pbs.dmp
np, lc, gal, gs = dmp.np, dmp.lc, dmp.gal, dmp.gs
G, MSUN, MPC, A0, COSMIC = dmp.G, dmp.MSUN, dmp.MPC, dmp.A0, dmp.COSMIC
A0_M = 1.2e-10
BANDS = ((0.1, 0.3), (0.3, 1.0), (1.0, 3.0))
OUT = os.path.join(HERE, 'mond_groups_clusters-results.txt')


def nu_simple(y):
    y = np.maximum(np.asarray(y, float), 1e-300)
    return 0.5 + np.sqrt(0.25 + 1.0 / y)


def mond_monopole(gN, eN):
    gN = np.atleast_1d(np.asarray(gN, float))
    if eN <= 0:
        return nu_simple(np.maximum(gN, 1e-40) / A0_M) * gN
    out = np.zeros_like(gN)
    for x, w in zip(lc._XI, lc._WXI):
        mag = np.sqrt(gN * gN + eN * eN - 2.0 * gN * eN * x)
        out += w * nu_simple(np.maximum(mag, 1e-40) / A0_M) * (gN - eN * x)
    return 0.5 * out


EN_OWN = (0.040 * 1.2e-10) ** 2 / (A0_M + 0.040 * 1.2e-10)
FORMS = (('MOND, no external field', 0.0), ('MOND in its own ambient field, 0.040', EN_OWN))


def mond_total(r, Mb, eN):
    rm = r * MPC
    g = mond_monopole(G * np.maximum(Mb, 0.0) * MSUN / rm ** 2, eN)
    return g * rm ** 2 / G / MSUN


def main():
    L = []

    def P(s=''):
        L.append(s)
        print(s, flush=True)

    P('MOND on the six group stacks and the seven relaxed clusters (mond_groups_clusters.py)')
    P(lc.banner())
    gr = dmp.load_groups()
    cl = dmp.load_clusters()
    r = gal.R_GRID
    bins = sorted(((b, m) for b, m in gr['models'].items() if not b.startswith('_') and m['in_range']), key=lambda t: t[1]['M500c_single'])
    names = [b for b, _ in bins]
    prep = {}
    for bname, m in bins:
        b, halo = gs.halo_dict(m['M200m_single'], m['z'], m['Mc'], bname, m['Mstar_tot'])
        Mb = gs.grp.baryons(b, fgas=1.0, fstar=1.0, trunc='r200c')['M']
        Mn = np.asarray(halo.mass(r), float)
        Mh = np.where(r <= b['r200c'], Mn, float(np.interp(b['r200c'], r, Mn)))
        Mb200 = float(np.interp(b['r200c'], r, Mb))
        prep[bname] = dict(R=np.array(m['R']), d=np.array(m['esd']), err=np.array(m['err']), two=np.array(m['esd_standard_two']),
                           Mb=Mb, shapes={'halo': Mh / float(np.interp(b['r200c'], r, Mh)) * Mb200,
                                          'halo, continued': Mn / float(np.interp(b['r200c'], r, Mn)) * Mb200})
    npts = sum(len(prep[n]['R']) for n in names)

    def esd(p, Mtot):
        return lc.esd_from_mass(p['R'], r, Mtot) / 1e12 + p['two']

    def chi_of(models):
        return sum(float(np.sum(((prep[n]['d'] - esd(prep[n], models[n])) / prep[n]['err']) ** 2)) for n in names)

    def bands_of(models):
        out = []
        for lo, hi in BANDS:
            num = den = 0.0
            for n in names:
                p = prep[n]
                sel = (p['R'] >= lo) & (p['R'] < hi)
                mo = esd(p, models[n])[sel]
                num += float(np.sum(mo * p['d'][sel] / p['err'][sel] ** 2))
                den += float(np.sum(mo ** 2 / p['err'][sel] ** 2))
            out.append(den / num)
        return ', '.join(f'{x:.2f}' for x in out)

    law_all = {n: pbs.total(r, prep[n]['Mb'], 0.0 * prep[n]['Mb'], 'whole', None) for n in names}
    k1 = chi_of(law_all)
    off = lambda c: {n: pbs.total(r, prep[n]['Mb'], c * prep[n]['shapes']['halo, continued'], 'off', None) for n in names}
    b2 = minimize_scalar(lambda c: chi_of(off(c)), bounds=(0.0, 20.0), method='bounded')
    assert abs(k1 - 135.3) < 0.5 and abs(b2.fun - 63.5) < 0.5 and abs(b2.x - 6.59) < 0.02, (k1, b2.fun, b2.x)
    P(f'1. The six group stacks, {npts} points: chi2 and the model over the data in the bands 0.1 to 0.3, 0.3 to 1 and 1 to 3 Mpc')
    P(f"   {'the law off, one proportion in the halo shape continued, at ' + format(b2.x, '.2f'):66s} {b2.fun:7.1f}   {bands_of(off(b2.x))}")
    P(f"   {'the law on all the baryons, no dark mass':66s} {k1:7.1f}   {bands_of(law_all)}")
    P(f'   known answers returned: 135.3 and 63.5 at 6.59, as proportion_by_system.py gives them')
    bary = {n: prep[n]['Mb'] for n in names}
    P(f"   {'the baryons alone, Newtonian':66s} {chi_of(bary):7.1f}   {bands_of(bary)}")
    for lab, eN in FORMS:
        mo = {n: mond_total(r, prep[n]['Mb'], eN) for n in names}
        P(f'   {lab:66s} {chi_of(mo):7.1f}   {bands_of(mo)}')

    # the clusters, as proportion_by_system.py prepares them
    xg = np.array(cl['x'])
    XS = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
    mm = dmp.mm
    cprep = []
    for c in cl['clusters']:
        f = lambda key, x: float(np.interp(math.log(x), np.log(xg), c[key]))
        X = np.array([f('X_obs', x) for x in XS])
        fb = np.array([f('fb_obs', x) for x in XS])
        rr = XS * c['r500']
        Mobs = X * A0 * (rr * MPC) ** 2 / G / MSUN
        Mb = fb * Mobs
        r200, cc, rs = lc.nfw_params(c['M200'], c['z'], c=c['c200'], h=0.72, om=0.30)
        Mn = c['M200'] * mm(rr / rs) / mm(cc)
        cprep.append(dict(rr=rr, Mobs=Mobs, Mb=Mb, halo=Mn / Mn[-1] * Mb[-1], name=c['name']))

    def crms(pred):
        return float(np.median([np.sqrt(np.mean(np.log10(pred(p) / p['Mobs']) ** 2)) for p in cprep]))

    def ratios(pred):
        return ', '.join(f"{np.median([pred(p)[i] / p['Mobs'][i] for p in cprep]):.2f}" for i in (1, 3, 4, 6))

    k5 = crms(lambda p: pbs.total(p['rr'], p['Mb'], COSMIC * p['halo'], 'whole', None))
    b6 = minimize_scalar(lambda c: crms(lambda p: pbs.total(p['rr'], p['Mb'], c * p['halo'], 'off', None)), bounds=(0.0, 20.0), method='bounded')
    assert abs(k5 - 0.066) < 0.003 and abs(b6.fun - 0.050) < 0.003, (k5, b6.fun)
    P('')
    P('2. The seven clusters: the median over the seven of the rms of log10(predicted over hydrostatic mass) at 0.05 to 1 r500, in dex,')
    P('   and the median predicted over hydrostatic mass at 0.1, 0.3, 0.5 and 1 r500')
    offp = lambda p: pbs.total(p['rr'], p['Mb'], b6.x * p['halo'], 'off', None)
    P(f"   {'the law off at its best proportion, ' + format(b6.x, '.2f'):66s} {b6.fun:.3f} dex   ({ratios(offp)})")
    lawc = lambda p: pbs.total(p['rr'], p['Mb'], COSMIC * p['halo'], 'whole', None)
    P(f"   {'the law on at the cosmic proportion':66s} {k5:.3f} dex   ({ratios(lawc)})")
    P('   known answers returned: 0.050 and 0.066 dex, as proportion_by_system.py gives them')
    P(f"   {'the baryons alone, Newtonian':66s} {crms(lambda p: p['Mb']):.3f} dex   ({ratios(lambda p: p['Mb'])})")
    for lab, eN in FORMS:
        pred = lambda p, eN=eN: mond_total(p['rr'], p['Mb'], eN)
        P(f'   {lab:66s} {crms(pred):.3f} dex   ({ratios(pred)})')
    mo = [np.median([mond_total(p['rr'], p['Mb'], 0.0)[i] / p['Mobs'][i] for p in cprep]) for i in (1, 3, 6)]
    assert all(abs(a - b) < 0.006 for a, b in zip(mo, (0.253, 0.309, 0.587))), mo
    P('   known answer returned: MOND with no external field gives 0.25, 0.31 and 0.59 of the hydrostatic field at 0.1, 0.3 and 1 r500,')
    P('   as mond_lenses_groups_clusters-results.txt section 1 gives it; the median ratio of masses equals the median ratio of fields at a radius')
    with open(OUT, 'w', encoding='utf-8', newline='\n') as fo:
        fo.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
