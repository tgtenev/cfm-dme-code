r"""The groups and the clusters with a dark mass in one proportion to their baryons, with the boost law off and on.

What it computes. For the six validated stacks of the GAMA groups (group_stack.py) and the seven relaxed Chandra
clusters (chandra_clusters.py), a dark mass of c times the baryons within r200c (groups) or r500 (clusters), in two
shapes:
    halo     the shape of the system's fitted Navarro-Frenk-White halo, cut at r200c for the groups;
    baryons  the baryons' own profile, c times the baryons at every radius;
and two treatments of the law:
    off      the field is Newtonian, baryons plus dark mass, the dark mass unboosted and the baryons unboosted, as
             Paper II §5.1 has it above the mass threshold;
    on       the law boosts the baryons' field under a drive on the whole field, which holds the dark mass's field and
             the ambient field of 0.0100 a_MOND, and the dark mass stays unboosted: g = g_c + nu(sqrt(g^2 + e^2) / a0)
             g_b, solved at each radius.
The groups are scored by chi2 on their 72 points of excess surface density, with the standard two-halo term of
group_stack.py added, and the clusters by the rms of log10(predicted over hydrostatic mass) at seven radii from 0.05
to 1 r500, as a median over the seven. For each case the proportion is scanned, and the best common proportion and
the proportion that each system asks for are given. The cosmic proportion here is (1 - f_b)/f_b = 5.39, with the
neutrinos counted with the dark mass; cores.py and members.py take the dark sessile mass alone, 5.36. A last part
takes one proportion for all thirteen systems, in the halo's shape with the law off, and gives the groups' fit with
that shape cut at r200c and continued beyond it, as the fitted standard profile of group_stack.py continues its halo
under the same two-halo term. For both it gives the groups' bands (the amplitude fit with each bin's covariance and
its Hartlap factor, as a median over the six validated bins) and the clusters' medians at four radii.

It supports Paper II §§5.1 and 5.3 and Figures 4 and 5: the six stacks at 135.3 on 72 points with the law on every
baryon and no dark mass; at 6.6 times the baryons, unboosted, 63.5 with 1.09, 1.02 and 0.86 of the lensing in the three
bands, against 56.1 for the fitted standard profile; the proportions between 6.0 and 7.7 with the amount free in each
bin; the clusters at 0.050 dex at 6.57, the single clusters at 6.2 to 8.2, and 0.96, 0.95 and 1.01 of the hydrostatic
mass at 0.1, 0.3 and 1 r500 at 6.6; the two light bins L1 and M1 at 14.7 and 14.4 with the law on all their baryons and
4.5 and 8.6 with the dark mass at 6.6; and the six stacks at 316.5 with the baryons boosted beside a dark mass of 6.6.
Its functions serve proportion_by_system.py, cores.py, members.py, light_groups.py and
../accounts/mond_groups_clusters.py.

Inputs: groups-clusters/group_stack-figdata.json and groups-clusters/chandra_clusters-figdata.json, the outputs of
those scripts deposited beside this one; the data folder given as the first argument (default data/ at the repository
root) only through the common modules' defaults.
Outputs: groups-clusters/dark_mass_proportion-results.txt (also printed) and dark_mass_proportion-figdata.json, the
groups and the clusters at the proportion 6.6 in the halo's shape continued beyond r200c, the law off.
Command, from the repository root (a few seconds):
    python -I -B groups-clusters/dark_mass_proportion.py data
Needs numpy, scipy and camb.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
import law_common as lc  # noqa: E402
import galaxies as gal  # noqa: E402
import group_stack as gs  # noqa: E402

GROUPS = os.path.join(HERE, 'group_stack-figdata.json')
CLUSTERS = os.path.join(HERE, 'chandra_clusters-figdata.json')
OUTFILE = os.path.join(HERE, 'dark_mass_proportion-results.txt')
FIGDATA = os.path.join(HERE, 'dark_mass_proportion-figdata.json')
ONE = 6.6                                            # the one proportion of Paper II's figures
G, MSUN, MPC = lc.G, lc.MSUN, lc.MPC
A0, DELTA = lc.A0, lc.DELTA_FV
LAM = math.log1p(DELTA)
FB = lc.FB
COSMIC = (1.0 - FB) / FB                             # 5.39: the cosmic proportion with the neutrinos counted
COSMIC_SESSILE = lc.bg.P18['omch2'] / lc.bg.P18['ombh2']   # 5.36: the dark sessile mass alone, Paper II §2.2
E_AMB = lc.E_WHOLE_FIELD * lc.A_MOND                 # the ambient field of a drive on the whole field
CRS = (3.0, 4.0, 4.8, round(COSMIC, 2), 6.0, 7.0, 8.0, 9.0, 10.0, 12.0)
mm = lambda x: np.log1p(x) - x / (1.0 + x)


def nu_tot(X):
    """The boost at the total field X = g/a0."""
    return 1.0 + DELTA / np.expm1(np.minimum(LAM * np.maximum(X, 1e-12), 700.0))


def law_on(gb, gc):
    """The total field with the baryons boosted under a drive on the whole field and the dark mass unboosted."""
    gb, gc = np.asarray(gb, float), np.asarray(gc, float)
    drive = lambda g: np.sqrt(g * g + E_AMB * E_AMB) / A0
    lo = gb + gc
    hi = gc + gb * nu_tot(drive(lo))
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        f = mid - gc - gb * nu_tot(drive(mid))
        hi = np.where(f > 0, mid, hi)
        lo = np.where(f > 0, lo, mid)
    return 0.5 * (lo + hi)


def total_mass(r, Mb, Mc, law):
    if law == 'off':
        return Mb + Mc
    rm = r * MPC
    g = law_on(G * Mb * MSUN / rm ** 2, G * Mc * MSUN / rm ** 2)
    return g * rm ** 2 / G / MSUN


def load_groups():
    with open(GROUPS, encoding='utf-8') as f:
        return json.load(f)


def load_clusters():
    with open(CLUSTERS, encoding='utf-8') as f:
        return json.load(f)


def main():
    L = []

    def P(s=''):
        L.append(s)
        print(s, flush=True)

    P('The groups and the clusters with a dark mass in one proportion to the baryons, with the law off and on')
    P(lc.banner())
    P(f'setup: {lc.bg.label()}; cosmic proportion with the neutrinos counted, (1 - f_b) / f_b = {COSMIC:.2f}; ambient field {E_AMB / lc.A_MOND:g} of 1.2e-10 m/s^2')
    gr = load_groups()
    cl = load_clusters()
    r = gal.R_GRID

    # ---------------------------------------------------------------------------------------- 1. the groups
    bins = sorted(((b, m) for b, m in gr['models'].items() if not b.startswith('_') and m['in_range']), key=lambda t: t[1]['M500c_single'])
    light = [(b, gr['models'][b]) for b in ('M1', 'L1') if b in gr['models']]
    others = [(b, m) for b, m in gr['models'].items() if not b.startswith('_') and b not in dict(bins + light)]
    prep = {}
    for bname, m in bins + light + others:
        b, halo = gs.halo_dict(m['M200m_single'], m['z'], m['Mc'], bname, m['Mstar_tot'])
        Mb = gs.grp.baryons(b, fgas=1.0, fstar=1.0, trunc='r200c')['M']
        Mn = np.asarray(halo.mass(r), float)
        Mh = np.where(r <= b['r200c'], Mn, float(np.interp(b['r200c'], r, Mn)))
        Mb200 = float(np.interp(b['r200c'], r, Mb))
        shapes = dict(halo=Mh / float(np.interp(b['r200c'], r, Mh)) * Mb200, baryons=Mb.copy())     # per unit proportion
        shapes['halo, continued'] = Mn / float(np.interp(b['r200c'], r, Mn)) * Mb200                 # the same, not cut at r200c
        prep[bname] = dict(R=np.array(m['R']), d=np.array(m['esd']), err=np.array(m['err']), two=np.array(m['esd_standard_two']),
                           Mb=Mb, shapes=shapes, b=b, M500=m['M500c_single'])

    def esd(p, c, shape, law):
        return lc.esd_from_mass(p['R'], r, total_mass(r, p['Mb'], c * p['shapes'][shape], law)) / 1e12 + p['two']

    def chi(p, c, shape, law):
        return float(np.sum(((p['d'] - esd(p, c, shape, law)) / p['err']) ** 2))

    def band(names, c, shape, law, lo, hi):
        num = den = 0.0
        for nme in names:
            p = prep[nme]
            sel = (p['R'] >= lo) & (p['R'] < hi)
            mo = esd(p, c, shape, law)[sel]
            num += float(np.sum(mo * p['d'][sel] / p['err'][sel] ** 2))
            den += float(np.sum(mo ** 2 / p['err'][sel] ** 2))
        return den / num if num > 0 else float('nan')

    names = [b for b, _ in bins]
    P(f'\n1. The six validated group stacks ({", ".join(names)}; M500c {min(prep[n]["M500"] for n in names):.2e} to {max(prep[n]["M500"] for n in names):.2e} Msun): chi2 over 72 points')
    base = sum(chi(prep[n], 0.0, 'halo', 'off') for n in names)
    lawalone = sum(chi(prep[n], 0.0, 'halo', 'on') for n in names)
    P(f'   no dark mass: the baryons alone, Newtonian {base:.1f}; the baryons under the law {lawalone:.1f}')
    P(f'   model over data in the bands 0.1 to 0.3, 0.3 to 1 and 1 to 3 Mpc: baryons alone ' + ', '.join(f'{band(names, 0.0, "halo", "off", a, b_):.2f}' for a, b_ in ((0.1, 0.3), (0.3, 1.0), (1.0, 3.0)))
      + '; baryons under the law ' + ', '.join(f'{band(names, 0.0, "halo", "on", a, b_):.2f}' for a, b_ in ((0.1, 0.3), (0.3, 1.0), (1.0, 3.0))))
    res_g = {}
    for shape in ('halo', 'baryons'):
        for law in ('off', 'on'):
            tot = {c: sum(chi(prep[n], c, shape, law) for n in names) for c in CRS}
            best = minimize_scalar(lambda c: sum(chi(prep[n], c, shape, law) for n in names), bounds=(0.0, 20.0), method='bounded')
            each = [minimize_scalar(lambda c, n=n: chi(prep[n], c, shape, law), bounds=(0.0, 30.0), method='bounded') for n in names]
            res_g[(shape, law)] = dict(tot=tot, best=(float(best.x), float(best.fun)), each=[(float(e.x), float(e.fun)) for e in each])
            P(f'   dark mass in the shape of the {shape}, law {law}:')
            P('      one proportion for every stack: ' + ', '.join(f'{c:g}: {tot[c]:.1f}' for c in CRS))
            P(f'      best common proportion {best.x:.2f} at chi2 {best.fun:.1f}; the amount free in each stack: chi2 {sum(e.fun for e in each):.1f},'
              f' proportions {", ".join(f"{e.x:.1f}" for e in each)}')
            P(f'      at the cosmic proportion {COSMIC:.2f}: chi2 {sum(chi(prep[n], COSMIC, shape, law) for n in names):.1f}; model over data in the three bands: '
              + ', '.join(f'{band(names, COSMIC, shape, law, a, b_):.2f}' for a, b_ in ((0.1, 0.3), (0.3, 1.0), (1.0, 3.0))))
    if light:
        P('   the two light bins below the threshold (M1 and L1), 12 points each, at the cosmic proportion and with no dark mass:')
        for nme, _ in light:
            p = prep[nme]
            cells = [f'{sh}, law {lw}: {chi(p, COSMIC, sh, lw):.1f}' for sh in ('halo', 'baryons') for lw in ('off', 'on')]
            P(f'      {nme} (M500c {p["M500"]:.2e} Msun): no dark mass, law on {chi(p, 0.0, "halo", "on"):.1f}; no dark mass, law off {chi(p, 0.0, "halo", "off"):.1f}; ' + '; '.join(cells))

    # ---------------------------------------------------------------------------------------- 2. the clusters
    xg = np.array(cl['x'])
    XS = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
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
        cprep.append(dict(name=c['name'], rr=rr, Mobs=Mobs, Mb=Mb, Mn=Mn, shapes=dict(halo=Mn / Mn[-1] * Mb[-1], baryons=Mb.copy())))

    def cpred(p, c, shape, law):
        return total_mass(p['rr'], p['Mb'], c * p['shapes'][shape], law)

    def crms(p, c, shape, law):
        return float(np.sqrt(np.mean(np.log10(cpred(p, c, shape, law) / p['Mobs']) ** 2)))

    P(f'\n2. The seven clusters: the median over the seven of the rms of log10(predicted / hydrostatic mass) at 0.05 to 1 r500, in dex')
    P(f'   no dark mass: the baryons alone, Newtonian {np.median([crms(p, 0.0, "halo", "off") for p in cprep]):.3f}; the baryons under the law {np.median([crms(p, 0.0, "halo", "on") for p in cprep]):.3f}')
    P('   predicted over hydrostatic at 0.1, 0.3, 0.5 and 1 r500 (median of the seven): baryons alone '
      + ', '.join(f'{np.median([cpred(p, 0.0, "halo", "off")[i] / p["Mobs"][i] for p in cprep]):.2f}' for i in (1, 3, 4, 6))
      + '; baryons under the law ' + ', '.join(f'{np.median([cpred(p, 0.0, "halo", "on")[i] / p["Mobs"][i] for p in cprep]):.2f}' for i in (1, 3, 4, 6)))
    for shape in ('halo', 'baryons'):
        for law in ('off', 'on'):
            med = {c: float(np.median([crms(p, c, shape, law) for p in cprep])) for c in CRS}
            best = minimize_scalar(lambda c: float(np.median([crms(p, c, shape, law) for p in cprep])), bounds=(0.0, 20.0), method='bounded')
            each = [minimize_scalar(lambda c, p=p: crms(p, c, shape, law), bounds=(0.0, 30.0), method='bounded') for p in cprep]
            P(f'   dark mass in the shape of the {shape}, law {law}:')
            P('      one proportion for every cluster: ' + ', '.join(f'{c:g}: {med[c]:.3f}' for c in CRS))
            P(f'      best common proportion {best.x:.2f} at {best.fun:.3f} dex; the amount free in each cluster: median {np.median([e.fun for e in each]):.3f} dex,'
              f' proportions {", ".join(f"{e.x:.1f}" for e in sorted(each, key=lambda e: e.x))}')
            P(f'      at the cosmic proportion {COSMIC:.2f}: {float(np.median([crms(p, COSMIC, shape, law) for p in cprep])):.3f} dex; predicted over hydrostatic at 0.1, 0.3, 0.5 and 1 r500: '
              + ', '.join(f'{np.median([cpred(p, COSMIC, shape, law)[i] / p["Mobs"][i] for p in cprep]):.2f}' for i in (1, 3, 4, 6)))
    # ------------------------------------------------- 3. one proportion for the thirteen systems, and the figure data
    gp = gr['profiles']['bins']
    BANDS = ((0.1, 0.3), (0.3, 1.0), (1.0, 3.0))

    def ratio_cov(nme, mo, lo, hi):
        """Model over data in a band, the amplitude fit with the bin's covariance and its Hartlap factor."""
        q, R = gp[nme], prep[nme]['R']
        d, C = np.asarray(q['esd']), np.asarray(q['cov'])
        sel = (R >= lo) & (R < hi)
        Ci = np.linalg.inv(C[np.ix_(sel, sel)]) * (q['npatch'] - int(sel.sum()) - 2.0) / (q['npatch'] - 1.0)
        return float((mo[sel] @ Ci @ mo[sel]) / (mo[sel] @ Ci @ d[sel]))

    def cluster_ratio(c, prop):
        """Predicted over hydrostatic mass on the file's radial grid, for the dark mass in the halo's shape, law off."""
        X, fb, rr = np.array(c['X_obs']), np.array(c['fb_obs']), xg * c['r500']
        Mobs = X * A0 * (rr * MPC) ** 2 / G / MSUN
        Mb = fb * Mobs
        r200, cc, rs = lc.nfw_params(c['M200'], c['z'], c=c['c200'], h=0.72, om=0.30)
        Mn = c['M200'] * mm(rr / rs) / mm(cc)
        at = lambda a: float(np.interp(0.0, np.log(xg), a))
        return (Mb + prop * Mn / at(Mn) * at(Mb)) / Mobs

    P('\n3. One proportion for the thirteen systems, the dark mass in the shape of the halo with the law off')
    P('   groups: chi2 over 72 points, and the model over the data in the three bands with each bin\'s covariance (median of the six, with the range of the bins)')
    P('   clusters: the median rms in dex, and predicted over hydrostatic at 0.1, 0.3, 0.5 and 1 r500 (median of the seven, with the range)')
    for prop in (COSMIC, 6.57, ONE, 6.74):
        gb = [[ratio_cov(n, esd(prep[n], prop, 'halo', 'off'), a, b_) for n in names] for a, b_ in BANDS]
        cr = np.array([cluster_ratio(c, prop) for c in cl['clusters']])
        at4 = [np.array([float(np.interp(math.log(x), np.log(xg), row)) for row in cr]) for x in (0.1, 0.3, 0.5, 1.0)]
        P(f'   proportion {prop:.2f}: groups chi2 {sum(chi(prep[n], prop, "halo", "off") for n in names):.1f}, bands '
          + ', '.join(f'{np.median(v):.2f} ({min(v):.2f} to {max(v):.2f})' for v in gb)
          + f'; clusters {float(np.median([crms(q, prop, "halo", "off") for q in cprep])):.3f} dex, '
          + ', '.join(f'{np.median(v):.2f} ({v.min():.2f} to {v.max():.2f})' for v in at4))
    SH = 'halo, continued'
    bestc = minimize_scalar(lambda c: sum(chi(prep[n], c, SH, 'off') for n in names), bounds=(0.0, 20.0), method='bounded')
    eachc = [minimize_scalar(lambda c, n=n: chi(prep[n], c, SH, 'off'), bounds=(0.0, 30.0), method='bounded') for n in names]
    P(f'   groups with the halo\'s shape continued beyond r200c: best common proportion {bestc.x:.2f} at chi2 {bestc.fun:.1f}; the amount free in each stack: '
      f'chi2 {sum(e.fun for e in eachc):.1f}, proportions {", ".join(f"{e.x:.1f}" for e in eachc)}')
    for prop in (COSMIC, 6.0, ONE, float(bestc.x)):
        gb = [[ratio_cov(n, esd(prep[n], prop, SH, 'off'), a, b_) for n in names] for a, b_ in BANDS]
        P(f'      proportion {prop:.2f}: chi2 {sum(chi(prep[n], prop, SH, "off") for n in names):.1f}, bands '
          + ', '.join(f'{np.median(v):.2f} ({min(v):.2f} to {max(v):.2f})' for v in gb))
    beston = minimize_scalar(lambda c: sum(chi(prep[n], c, SH, 'on') for n in names), bounds=(0.0, 20.0), method='bounded')
    eachon = [minimize_scalar(lambda c, n=n: chi(prep[n], c, SH, 'on'), bounds=(0.0, 30.0), method='bounded') for n in names]
    P(f'   the same shape with the law on: best common proportion {beston.x:.2f} at chi2 {beston.fun:.1f}; the amount free in each stack: '
      f'chi2 {sum(e.fun for e in eachon):.1f}, proportions {", ".join(f"{e.x:.1f}" for e in eachon)}; at {ONE:g}: chi2 '
      f'{sum(chi(prep[n], ONE, SH, "on") for n in names):.1f}, bands '
      + ', '.join(f'{np.median([ratio_cov(n, esd(prep[n], ONE, SH, "on"), a, b_) for n in names]):.2f}' for a, b_ in BANDS))
    P(f'   the fitted standard profile of group_stack.py, one halo mass for each stack: chi2 '
      f'{sum(float(np.sum(((prep[n]["d"] - np.array(gr["models"][n]["esd_standard"])) / prep[n]["err"]) ** 2)) for n in names):.1f}')
    if light:
        P('   the two light bins below the threshold with the continued shape, 12 points each: '
          + '; '.join(f'{nme}: {ONE:g} times the baryons {chi(prep[nme], ONE, SH, "off"):.1f}, the cosmic proportion {chi(prep[nme], COSMIC, SH, "off"):.1f}, '
                      f'the law with no dark mass {chi(prep[nme], 0.0, SH, "on"):.1f}, the fitted standard profile '
                      f'{float(np.sum(((prep[nme]["d"] - np.array(gr["models"][nme]["esd_standard"])) / prep[nme]["err"]) ** 2)):.1f}'
                      for nme, _ in light))
    fit_rms = [float(np.sqrt(np.mean(np.log10(q['Mn'] / q['Mobs']) ** 2))) for q in cprep]
    P(f'   the clusters\' own fitted halos, the total mass of the file\'s M200 and c200 for each cluster: median rms {np.median(fit_rms):.3f} dex '
      f'({min(fit_rms):.3f} to {max(fit_rms):.3f})')
    one_rms = [crms(q, ONE, 'halo', 'off') for q in cprep]
    P(f'   the clusters at the proportion {ONE:g}: rms of each cluster {", ".join(f"{v:.3f}" for v in one_rms)} dex')
    gb0 = [[ratio_cov(n, esd(prep[n], 0.0, 'halo', 'off'), a, b_) for n in names] for a, b_ in BANDS]
    P('   the baryons alone in the same convention: ' + ', '.join(f'{np.median(v):.2f}' for v in gb0))
    std = [[ratio_cov(n, np.array(gr['models'][n]['esd_standard']), a, b_) for n in names] for a, b_ in BANDS]
    P('   the fitted standard profile of group_stack.py in the same convention: ' + ', '.join(f'{np.median(v):.2f}' for v in std))
    cr = np.array([cluster_ratio(c, ONE) for c in cl['clusters']])
    fig = dict(proportion=ONE, shape=SH, law='off', validated=names,
               groups={n: dict(R=[float(v) for v in prep[n]['R']], esd=[float(v) for v in esd(prep[n], ONE, SH, 'off')],
                               bands={f'{a:g}-{b_:g}': ratio_cov(n, esd(prep[n], ONE, SH, 'off'), a, b_) for a, b_ in BANDS})
                       for n in prep},
               clusters=dict(x=[float(v) for v in xg], names=[c['name'] for c in cl['clusters']],
                             ratio=[[float(v) for v in row] for row in cr]))
    with open(FIGDATA, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(fig, f, indent=1)
    P(f'   figure data at the proportion {ONE:g}: {os.path.basename(FIGDATA)}')
    with open(OUTFILE, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
