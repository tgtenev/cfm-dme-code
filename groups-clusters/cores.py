r"""The groups and the clusters under the rule of gathered mass: the baryons in excess of the cosmic proportion to the
dark mass, and the core that they form.

What it computes. Above the mass threshold Paper II §5.1 gives groups and clusters a dark mass in the shape of a halo.
If that mass is at rest in the fabric's material, it marks the material's shells as the dark sessile mass does, and
the gathered mass within the radius r is the bracket of Paper II's Eq. (6),

    M_g(<r) = max[M_b(<r) - M_c(<r) / p, 0],        p = 5.36, the cosmic proportion of the dark sessile mass,

the baryons in the cosmic proportion to the dark mass being sessile. The model of a system: a dark mass of c times
the baryons within r200c (groups) or r500 (clusters), in the shape of the system's fitted halo continued beyond
r200c, is not boosted; the baryons in the cosmic proportion to it, M_c/p, are not boosted; the gathered mass M_g is
boosted under either drive:
    whole     the drive on the whole field: g = g_rest + nu(sqrt(g^2 + e^2) / a0) g_g, with e the ambient field of
              0.0100 a_MOND;
    gathered  the rule's drive, on the field of gathered mass alone: g = g_rest + g', with g' = nu(g' / a0) g_g.
With p taken to infinity the rule is the law on all the baryons, and with the law off it is Paper II's fit of a dark
mass at a multiple of the baryons. The script gives the six validated stacks and all eleven bins of group_stack.py,
the radius at which a group's gathered core ends, each bin's own proportion, the passage from the law to the law off
as the dark mass grows, the hot gas that the stacks select, the seven clusters, and the clusters' cores inside 0.05
r500 with the central galaxy of 10^12 solar masses in a Hernquist profile.

It supports Paper II §5.1: a group's gathered core ending at 42 to 53 kpc at the proportion 6.6, the stacks at the
cosmic proportion of 5.36 selecting 1.27 times the adopted hot gas, and the clusters at that proportion at 0.78 to
0.85 of the field, at 0.112 dex. Known answers, returned first (proportion_by_system-results.txt): for the six
stacks, the law off with the halo's shape continued 63.5 at a proportion of 6.59, the law on all the baryons 135.3
with no dark mass and 120.5 at 1.69; for the clusters, the law off 0.050 dex at 6.57. The law off at the cosmic
proportion is printed beside them; at 5.36 it is 88.7 (87.5 at the 5.39 of dark_mass_proportion.py).

Inputs: groups-clusters/group_stack-figdata.json and groups-clusters/chandra_clusters-figdata.json.
Output: groups-clusters/cores-results.txt, also printed.
Command, from the repository root (about half a minute):
    python -I -B groups-clusters/cores.py data
Needs numpy, scipy and camb.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import proportion_by_system as pbs  # noqa: E402
from scipy.optimize import brentq, minimize_scalar  # noqa: E402

dmp = pbs.dmp
np, lc, gal, gs = dmp.np, dmp.lc, dmp.gal, dmp.gs
G, MSUN, MPC, A0 = dmp.G, dmp.MSUN, dmp.MPC, dmp.A0
COSMIC = dmp.COSMIC_SESSILE                           # 5.36, the cosmic proportion of the dark sessile mass
BANDS = pbs.BANDS
DRIVE = pbs.DRIVE
OUTFILE = os.path.join(HERE, 'cores-results.txt')
INF = 1e30


def source(Mb, Mc, p):
    """The gathered mass of Eq. (6): the baryons in excess of the proportion p to the dark mass."""
    return np.maximum(np.asarray(Mb, float) - np.asarray(Mc, float) / p, 0.0)


def gathered(rr, Mb, Mc, law, p=COSMIC):
    """The enclosed mass that gives the field: the dark mass and the baryons in the proportion p to it unboosted, the
    gathered mass boosted."""
    Mb, Mc = np.asarray(Mb, float), np.asarray(Mc, float)
    if law == 'off':
        return Mb + Mc
    src = source(Mb, Mc, p)
    rest = Mb + Mc - src
    rm = rr * MPC
    gb, gc = G * src * MSUN / rm ** 2, G * rest * MSUN / rm ** 2
    g = dmp.law_on(gb, gc) if law == 'whole' else gc + pbs.self_boost(gb)
    return g * rm ** 2 / G / MSUN


def main():
    L = []

    def P(s=''):
        L.append(s)
        print(s, flush=True)

    P('The groups and the clusters when the boost acts on the baryons in excess of the cosmic proportion to the dark mass (cores.py)')
    P(lc.banner())
    P(f'setup: {lc.bg.label()}; cosmic proportion of the dark sessile mass {COSMIC:.2f}; ambient field {dmp.E_AMB / lc.A_MOND:g} of 1.2e-10 m/s^2 '
      'in the drive on the whole field')
    gr = dmp.load_groups()
    cl = dmp.load_clusters()
    r = gal.R_GRID
    bins = sorted(((b, m) for b, m in gr['models'].items() if not b.startswith('_') and m['in_range']), key=lambda t: t[1]['M500c_single'])
    rest_bins = sorted(((b, m) for b, m in gr['models'].items() if not b.startswith('_') and not m['in_range']), key=lambda t: t[1]['M500c_single'])
    names = [b for b, _ in bins]
    allb = names + [b for b, _ in rest_bins]
    prep = {}
    for bname, m in bins + rest_bins:
        b, halo = gs.halo_dict(m['M200m_single'], m['z'], m['Mc'], bname, m['Mstar_tot'])
        bar = gs.grp.baryons(b, fgas=1.0, fstar=1.0, trunc='r200c')
        Mb = bar['M']
        Mn = np.asarray(halo.mass(r), float)
        Mb200 = float(np.interp(b['r200c'], r, Mb))
        prep[bname] = dict(R=np.array(m['R']), d=np.array(m['esd']), err=np.array(m['err']), two=np.array(m['esd_standard_two']),
                           Mb=Mb, stars=np.asarray(bar['stars'], float), gas=np.asarray(bar['gas'], float),
                           shape=Mn / float(np.interp(b['r200c'], r, Mn)) * Mb200, Mn=Mn, r200=b['r200c'], r500=b['r500c'],
                           M500=m['M500c_single'], z=m['z'])

    def chi_m(p, mass):
        return float(np.sum(((p['d'] - (lc.esd_from_mass(p['R'], r, mass) / 1e12 + p['two'])) / p['err']) ** 2))

    def chi(c, law, who, prop=COSMIC):
        return sum(chi_m(prep[n], gathered(r, prep[n]['Mb'], c * prep[n]['shape'], law, prop if prop is not None else max(c, 1e-9))) for n in who)

    def band(c, law, lo, hi, prop=COSMIC):
        num = den = 0.0
        for n in names:
            p = prep[n]
            sel = (p['R'] >= lo) & (p['R'] < hi)
            mo = (lc.esd_from_mass(p['R'], r, gathered(r, p['Mb'], c * p['shape'], law, prop)) / 1e12 + p['two'])[sel]
            num += float(np.sum(mo * p['d'][sel] / p['err'][sel] ** 2))
            den += float(np.sum(mo ** 2 / p['err'][sel] ** 2))
        return den / num if num > 0 else float('nan')

    def best(f, hi=20.0):
        b_ = minimize_scalar(f, bounds=(0.0, hi), method='bounded')
        return float(b_.x), float(b_.fun)

    def interval(f, cb, fm, d=1.0, top=30.0):
        lo = brentq(lambda c: f(c) - fm - d, 0.0, cb) if f(0.0) > fm + d else 0.0
        hi = brentq(lambda c: f(c) - fm - d, cb, top) if f(top) > fm + d else top
        return lo, hi

    # ------------------------------------------------------------------ known answers
    k_off = best(lambda c: chi(c, 'off', names))
    k_cos = chi(COSMIC, 'off', names)
    k_law0 = chi(0.0, 'whole', names, INF)
    k_law = best(lambda c: chi(c, 'whole', names, INF))
    P('')
    P(f'Known answers for the six stacks: the law off {k_off[1]:.1f} at {k_off[0]:.2f} and {k_cos:.1f} at the cosmic proportion; with the proportion p taken to infinity, '
      f'the law on all the baryons {k_law0:.1f} with no dark mass and {k_law[1]:.1f} at {k_law[0]:.2f}')
    assert abs(k_off[1] - 63.5) < 0.5 and abs(k_law0 - 135.3) < 0.5 and abs(k_law[1] - 120.5) < 0.5, (k_off, k_law0, k_law)

    # ------------------------------------------------------------------ 1. the six stacks and the eleven bins
    P('')
    P('1. The groups under the rule. Six validated stacks, 72 points, and all eleven bins, 132 points. The dark mass has the shape of each bin\'s')
    P('   fitted halo, continued beyond r200c, at c times the baryons within r200c.')
    for law in ('whole', 'gathered'):
        f6 = lambda c: chi(c, law, names)
        f11 = lambda c: chi(c, law, allb)
        b6, b11 = best(f6), best(f11)
        i6, i11 = interval(f6, *b6), interval(f11, *b11)
        P(f'   {DRIVE[law]}:')
        P(f'      six stacks: at the cosmic proportion {f6(COSMIC):.1f} (bands ' + ', '.join(f'{band(COSMIC, law, a, b_):.2f}' for a, b_ in BANDS)
          + f'); at 6.6 {f6(6.6):.1f}; best common proportion {b6[0]:.2f} ({i6[0]:.2f} to {i6[1]:.2f}) at {b6[1]:.1f} (bands '
          + ', '.join(f'{band(b6[0], law, a, b_):.2f}' for a, b_ in BANDS) + ')')
        P(f'      eleven bins: at the cosmic proportion {f11(COSMIC):.1f}; at 6.6 {f11(6.6):.1f}; best common proportion {b11[0]:.2f} ({i11[0]:.2f} to {i11[1]:.2f}) at {b11[1]:.1f}')
    P(f"   for comparison, the law off: six stacks {chi(COSMIC, 'off', names):.1f} at the cosmic proportion and {chi(6.6, 'off', names):.1f} at 6.6; "
      f"eleven bins {chi(COSMIC, 'off', allb):.1f} and {chi(6.6, 'off', allb):.1f}")

    # ------------------------------------------------------------------ 2. the gathered mass that the rule leaves
    P('')
    P('2. The gathered mass that the rule leaves in a group, at the cosmic proportion and at 6.6: the radius at which it ends, its largest')
    P('   amount over the baryons within r200c and over the stars there, and the mass that its boost adds within r200c over the baryons')
    for c in (COSMIC, 6.6):
        P(f'   the dark mass at {c:.2f} times the baryons')
        for n in allb:
            p = prep[n]
            src = source(p['Mb'], c * p['shape'], COSMIC)
            pos = np.where(src > 0)[0]
            r_end = float(r[pos[-1]]) if pos.size else 0.0
            at = lambda a: float(np.interp(p['r200'], r, a))
            add = {law: at(gathered(r, p['Mb'], c * p['shape'], law)) - at(p['Mb']) - c * at(p['shape']) for law in ('whole', 'gathered')}
            P(f"      {n:3s} (M500c {p['M500']:.2e} Msun, r200c {p['r200']:.2f} Mpc): the gathered mass ends at {r_end * 1e3:7.1f} kpc = {r_end / p['r200']:.2f} r200c; "
              f"its largest amount {src.max() / at(p['Mb']):.3f} of the baryons, {src.max() / at(p['stars']):.2f} of the stars; "
              f"boost adds {add['whole'] / at(p['Mb']):.3f} (whole field) and {add['gathered'] / at(p['Mb']):.3f} (rule's drive) of the baryons")

    # ------------------------------------------------------------------ 3. each bin's own proportion
    P('')
    P('3. The proportion that each bin asks for under the rule, the drive on the whole field, with its chi2 on 12 points; the law alone (no dark mass)')
    P('   and the law off at 6.6 beside it')
    for n in allb:
        p = prep[n]
        f1 = lambda c: chi_m(p, gathered(r, p['Mb'], c * p['shape'], 'whole'))
        b1 = best(f1, 30.0)
        i1 = interval(f1, *b1)
        P(f"      {n:3s} (M500c {p['M500']:.2e} Msun): asks for {b1[0]:5.2f} ({i1[0]:.2f} to {i1[1]:.2f}) at {b1[1]:5.1f}; the law alone {f1(0.0):5.1f}; "
          f"the law off at 6.6 {chi_m(p, p['Mb'] + 6.6 * p['shape']):5.1f}; under the rule at the cosmic proportion {f1(COSMIC):5.1f}")

    # ------------------------------------------------------------------ 4. a system that holds less than the cosmic proportion
    P('')
    P('4. The passage from the law to the law off as the dark mass grows, the drive on the whole field: chi2 of the six stacks, of the two lightest bins')
    P('   (24 points) and of the eleven bins against the proportion c, with the share of the baryons within r200c that is gathered')
    light = [b for b in ('M1', 'L1') if b in prep]
    for c in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, COSMIC, 6.0, 6.6, 8.0):
        sh = []
        for n in names:
            p = prep[n]
            at = lambda a: float(np.interp(p['r200'], r, a))
            sh.append(at(source(p['Mb'], c * p['shape'], COSMIC)) / at(p['Mb']))
        P(f"      c = {c:4.2f}: six stacks {chi(c, 'whole', names):6.1f}; two lightest bins {chi(c, 'whole', light):5.1f}; eleven bins {chi(c, 'whole', allb):6.1f}; "
          f"gathered {min(sh):.2f} to {max(sh):.2f} of the baryons within r200c")

    # ------------------------------------------------------------------ 5. the proportion of the rule taken as the system's own
    P('')
    P('5. The same with the proportion of the rule taken as the system\'s own, so that the gathered mass within r200c is zero whatever c is')
    for law in ('whole', 'gathered'):
        f6 = lambda c: chi(c, law, names, None)
        b6 = best(f6)
        P(f'   {DRIVE[law]}: six stacks at 6.6 {f6(6.6):.1f}; best {b6[0]:.2f} at {b6[1]:.1f}; eleven bins at 6.6 {chi(6.6, law, allb, None):.1f}')

    # ------------------------------------------------------------------ 6. the hot gas taken lighter or heavier
    P('')
    P('6. The hot gas taken lighter or heavier, the stars kept, with the dark mass at the cosmic proportion of the baryons so changed (six stacks)')

    def chi_scaled(sg, law):
        tot = 0.0
        for n in names:
            p = prep[n]
            mb = p['stars'] + sg * p['gas']
            mb2 = float(np.interp(p['r200'], r, mb))
            comp = COSMIC * p['Mn'] / float(np.interp(p['r200'], r, p['Mn'])) * mb2
            tot += chi_m(p, gathered(r, mb, comp, law))
        return tot

    for law in ('off', 'whole', 'gathered'):
        f = lambda s: chi_scaled(s, law)
        b_ = minimize_scalar(f, bounds=(0.2, 4.0), method='bounded')
        lo = brentq(lambda s: f(s) - b_.fun - 1.0, 0.2, b_.x)
        hi = brentq(lambda s: f(s) - b_.fun - 1.0, b_.x, 4.0)
        lab = 'the law off' if law == 'off' else f'the rule, {DRIVE[law]}'
        P(f'   {lab}: the gas scale that the stacks select {b_.x:.2f} ({lo:.2f} to {hi:.2f}) at {b_.fun:.1f}; at the adopted gas {f(1.0):.1f}')

    # ------------------------------------------------------------------ 7. the clusters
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
        mstar = c['fstar'] * c['M500'] * 1e14
        stars = np.minimum(1e12 + max(mstar - 1e12, 0.0) * mm(rr / rs) / mm(rr[-1] / rs), Mb)
        cprep.append(dict(rr=rr, Mobs=Mobs, Mb=Mb, halo=Mn / Mn[-1] * Mb[-1], name=c['name'], rs=rs, mstar=mstar, gas=Mb - stars))

    def crms(c, law, prop=COSMIC):
        return float(np.median([np.sqrt(np.mean(np.log10(gathered(p['rr'], p['Mb'], c * p['halo'], law, prop) / p['Mobs']) ** 2)) for p in cprep]))

    def cat(c, law, idx=(1, 3, 4, 6)):
        return ', '.join(f'{np.median([gathered(p["rr"], p["Mb"], c * p["halo"], law)[i] / p["Mobs"][i] for p in cprep]):.2f}' for i in idx)

    k6 = minimize_scalar(lambda c: crms(c, 'off'), bounds=(0.0, 20.0), method='bounded')
    assert abs(k6.fun - 0.050) < 0.003 and abs(k6.x - 6.57) < 0.1, (k6.x, k6.fun)
    P('')
    P('7. The seven clusters under the rule: the median rms of log10(predicted over hydrostatic mass) at 0.05 to 1 r500, in dex, with the predicted')
    P('   over the hydrostatic mass at 0.1, 0.3, 0.5 and 1 r500 in parentheses and at 0.05 and 0.1 r500 after them. The proportion is counted within r500.')
    P(f"   the law off: best proportion {k6.x:.2f} at {k6.fun:.3f} dex; at the cosmic proportion {crms(COSMIC, 'off'):.3f} dex ({cat(COSMIC, 'off')}); cores {cat(COSMIC, 'off', (0, 1))}")
    for law in ('whole', 'gathered'):
        b_ = minimize_scalar(lambda c: crms(c, law), bounds=(0.0, 20.0), method='bounded')
        P(f'   the rule, {DRIVE[law]}: at the cosmic proportion {crms(COSMIC, law):.3f} dex ({cat(COSMIC, law)}); cores {cat(COSMIC, law, (0, 1))}; '
          f'best proportion {b_.x:.2f} at {b_.fun:.3f} dex ({cat(float(b_.x), law)})')
    P('   the gathered mass that the rule leaves in a cluster at the cosmic proportion, as a share of the baryons within each radius (0.05, 0.1, 0.3, 1 r500), medians: '
      + ', '.join(f'{np.median([source(p["Mb"], COSMIC * p["halo"], COSMIC)[i] / p["Mb"][i] for p in cprep]):.2f}' for i in (0, 1, 3, 6)))

    # ------------------------------------------------------------------ 8. the cores of the clusters
    P('')
    P('8. The cores of the clusters, inside the smallest radius of the hydrostatic profiles, 0.05 r500. The central galaxy is the assumed')
    P('   10^12 solar masses of stars in a Hernquist profile with the half-mass radius given, the other stars follow the halo, and the gas')
    P('   continues inward as the power law that it has between 0.05 and 0.1 r500. Medians over the seven clusters, with the range in')
    P('   parentheses: the radius within which the baryons exceed the cosmic proportion to the dark mass, the largest gathered mass, the total')
    P('   field and the stretch at half that radius, and the mass that the boost of the gathered mass adds within 0.05 r500, over the mass there.')
    med = lambda v: f'{np.median(v):.3g} ({min(v):.3g} to {max(v):.3g})'
    for re_kpc in (20.0, 40.0):
        ah = re_kpc / 1.8153 / 1e3
        for c in (COSMIC, 6.57):
            rend, smax, field, stretch, gain = [], [], [], [], []
            for p in cprep:
                rin = np.geomspace(0.002, p['rr'][0], 600)
                g0, g1 = max(p['gas'][0], 1.0), max(p['gas'][1], 1.0)
                slope = math.log(g1 / g0) / math.log(p['rr'][1] / p['rr'][0])
                gas = g0 * (rin / p['rr'][0]) ** slope
                shape = mm(rin / p['rs']) / mm(p['rr'][-1] / p['rs'])
                mb_in = 1e12 * (rin / (rin + ah)) ** 2 + max(p['mstar'] - 1e12, 0.0) * shape + gas
                mc_in = c * p['Mb'][-1] * shape
                src = source(mb_in, mc_in, COSMIC)
                pos = np.where(src > 0)[0]
                r_e = float(rin[pos[-1]]) if pos.size else 0.0
                rend.append(r_e * 1e3)
                smax.append(float(src.max()) / 1e12)
                if r_e > 0:
                    ih = int(np.argmin(np.abs(rin - 0.5 * r_e)))
                    gtot = G * (mb_in[ih] + mc_in[ih]) * MSUN / (rin[ih] * MPC) ** 2
                    field.append(gtot / A0)
                    stretch.append(float(dmp.nu_tot(np.array([gtot / A0]))[0]))
                tot = gathered(rin, mb_in, mc_in, 'whole')
                gain.append(float(tot[-1] / (mb_in[-1] + mc_in[-1]) - 1.0))
            P(f'   half-mass radius {re_kpc:g} kpc, dark mass at {c:.2f}: the gathered mass ends at {med(rend)} kpc; its largest amount {med(smax)} x 10^12 solar masses; '
              f'field {med(field)} a0 and stretch {med(stretch)}; the boost adds {med([100 * x for x in gain])} percent at 0.05 r500')

    with open(OUTFILE, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
