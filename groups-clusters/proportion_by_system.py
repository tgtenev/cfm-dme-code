r"""The groups and the clusters with the boost on the field of gathered mass: the baryons less a uniform loss, and the
member galaxies as bodies.

What it computes. The six validated stacks of the GAMA groups and the seven relaxed Chandra clusters, with the
machinery of dark_mass_proportion.py, under the rule of Paper II §2.2 that the law boosts the field of gathered mass
alone.

The model of a system. A dark mass of c times the baryons within r200c (groups) or r500 (clusters), in the shape of
the system's fitted halo, is not boosted. The baryons are taken as gathered, so the law boosts their field. Their
gathered mass is the baryons less a uniform loss inside the radius R_c, as Paper II's Eq. (7) takes it for a body,

    M_b(<r) - M_b min(1, (r / R_c)^3),        R_c = s r200c,

and three treatments of the law are compared:
    off       the field is Newtonian, as Paper II §5.1 has it above the mass threshold;
    whole     the drive on the whole field: the drive holds the field of the dark mass, of the boosted baryons and the
              ambient field of 0.0100 a_MOND: g = g_c + nu(sqrt(g^2 + e^2) / a0) g_b;
    gathered  the rule's drive, on the field of gathered mass alone: g = g_c + g', with g' = nu(g' / a0) g_b.
A third shape of the dark mass is the uniform sphere of radius 2.6 r200c that holds c times the baryons, the region
that stopped growing at the system's turnaround if the material is not drawn inward afterwards.

A third part takes the hot gas as unboosted as well, so that only the member galaxies are bodies. Their stars are
boosted as one smooth source, which stands for members that each sense the gathered fields of the others, and the gas
and the dark mass are not boosted: g = g_c + g_gas + (boosted) g_stars, under either drive. For the clusters the stars
are a central galaxy of 10^12 solar masses and the rest of the stellar mass of chandra_clusters.py in the halo's shape
within r500.

A fourth part checks that account of the members: on the five bins of the stack outside the validated range, two
below 10^13 and three above 10^14 solar masses; with the dark mass boosted as well; with a drive that holds the
baryons' fields and not the dark mass's; with a share of the hot gas in the boosted source; with the stars and the gas
taken lighter or heavier; with the dark mass as the uniform sphere; with a uniform loss inside a system's own
Lagrangian radius; and with the proportion counted within r500 or r200c. It also gives the fields that a member's drive
would hold and the mass that the members' boost adds.

It supports Paper II §§5.1 and 5.3: the groups' proportion of 6.59 with its interval of 6.34 to 6.83 at a rise of one
in chi2, the clusters' fields and the stars over the baryons, the hot gas that the stacks select at the cosmic
proportion, and the stacks at 2,898 and 3,996 with the dark mass boosted beside the baryons at 5.39 times them. The
cosmic proportion here is 5.39, with the neutrinos counted with the dark mass (dark_mass_proportion.COSMIC). Known
answers, returned first (dark_mass_proportion-results.txt): for the groups, the baryons under the law with no dark
mass 135.3, the law off with the halo's shape continued 63.5 at a proportion of 6.59, the law on with that shape 120.5
at 1.69, and the law on at the cosmic proportion with the shape cut at r200c 184.8; for the clusters, the law on at
the cosmic proportion 0.066 dex and the law off 0.050 dex at 6.57.

Inputs: groups-clusters/group_stack-figdata.json and groups-clusters/chandra_clusters-figdata.json.
Output: groups-clusters/proportion_by_system-results.txt, also printed.
Command, from the repository root (about half a minute):
    python -I -B groups-clusters/proportion_by_system.py data
Needs numpy, scipy and camb.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dark_mass_proportion as dmp  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

np, lc, gal, gs = dmp.np, dmp.lc, dmp.gal, dmp.gs
G, MSUN, MPC, A0, COSMIC = dmp.G, dmp.MSUN, dmp.MPC, dmp.A0, dmp.COSMIC
DRIVE = {'whole': 'the drive on the whole field', 'gathered': "the rule's drive"}
SCALES = (None, 4.0, 2.6, 2.0, 1.5)
BANDS = ((0.1, 0.3), (0.3, 1.0), (1.0, 3.0))


def self_boost(gb):
    """The field of gathered mass boosted under the rule's drive, which holds that field alone."""
    gb = np.asarray(gb, float)
    lo, hi = gb.copy(), gb * 1e6 + 1e-300
    for _ in range(100):
        mid = np.sqrt(np.maximum(lo, 1e-300) * hi)
        up = dmp.nu_tot(mid / A0) * gb > mid
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    g = np.sqrt(np.maximum(lo, 1e-300) * hi)
    return g


def total(r, Mb, Mc, law, rc):
    if law == 'off':
        return Mb + Mc
    mt = Mb if rc is None else np.maximum(Mb - Mb[-1] * np.minimum(1.0, (r / rc) ** 3), 0.0)
    rm = r * MPC
    gb, gc = G * mt * MSUN / rm ** 2, G * Mc * MSUN / rm ** 2
    g = dmp.law_on(gb, gc) if law == 'whole' else gc + self_boost(gb)
    return g * rm ** 2 / G / MSUN


def main():
    L = []

    def P(s=''):
        L.append(s)
        print(s, flush=True)

    P('The groups and the clusters with the boost on the field of gathered mass (proportion_by_system.py)')
    P(lc.banner())
    P(f'setup: {lc.bg.label()}; cosmic proportion with the neutrinos counted {COSMIC:.2f}; ambient field {dmp.E_AMB / lc.A_MOND:g} of 1.2e-10 m/s^2 '
      'in the drive on the whole field')
    gr = dmp.load_groups()
    cl = dmp.load_clusters()
    r = gal.R_GRID
    bins = sorted(((b, m) for b, m in gr['models'].items() if not b.startswith('_') and m['in_range']), key=lambda t: t[1]['M500c_single'])
    names = [b for b, _ in bins]
    rest = sorted(((b, m) for b, m in gr['models'].items() if not b.startswith('_') and not m['in_range']), key=lambda t: t[1]['M500c_single'])
    prep = {}
    for bname, m in bins + rest:
        b, halo = gs.halo_dict(m['M200m_single'], m['z'], m['Mc'], bname, m['Mstar_tot'])
        bar = gs.grp.baryons(b, fgas=1.0, fstar=1.0, trunc='r200c')
        Mb = bar['M']
        Mn = np.asarray(halo.mass(r), float)
        Mh = np.where(r <= b['r200c'], Mn, float(np.interp(b['r200c'], r, Mn)))
        Mb200 = float(np.interp(b['r200c'], r, Mb))
        shapes = {'halo': Mh / float(np.interp(b['r200c'], r, Mh)) * Mb200,
                  'halo, continued': Mn / float(np.interp(b['r200c'], r, Mn)) * Mb200,
                  'sphere': Mb200 * np.minimum(1.0, (r / (2.6 * b['r200c'])) ** 3)}
        prep[bname] = dict(R=np.array(m['R']), d=np.array(m['esd']), err=np.array(m['err']), two=np.array(m['esd_standard_two']),
                           Mb=Mb, stars=np.asarray(bar['stars'], float), gas=np.asarray(bar['gas'], float), shapes=shapes, r200=b['r200c'],
                           r500=b['r500c'], M500=m['M500c_single'], Mn=Mn)

    def esd(p, c, shape, law, s):
        rc = None if s is None else s * p['r200']
        return lc.esd_from_mass(p['R'], r, total(r, p['Mb'], c * p['shapes'][shape], law, rc)) / 1e12 + p['two']

    def chi(c, shape, law, s):
        return sum(float(np.sum(((prep[n]['d'] - esd(prep[n], c, shape, law, s)) / prep[n]['err']) ** 2)) for n in names)

    def band(c, shape, law, s, lo, hi):
        num = den = 0.0
        for n in names:
            p = prep[n]
            sel = (p['R'] >= lo) & (p['R'] < hi)
            mo = esd(p, c, shape, law, s)[sel]
            num += float(np.sum(mo * p['d'][sel] / p['err'][sel] ** 2))
            den += float(np.sum(mo ** 2 / p['err'][sel] ** 2))
        return den / num if num > 0 else float('nan')

    def best(shape, law, s):
        b_ = minimize_scalar(lambda c: chi(c, shape, law, s), bounds=(0.0, 20.0), method='bounded')
        return float(b_.x), float(b_.fun)

    # known answers
    k1 = chi(0.0, 'halo', 'whole', None)
    k2 = best('halo, continued', 'off', None)
    k3 = best('halo, continued', 'whole', None)
    k4 = chi(COSMIC, 'halo', 'whole', None)
    P('')
    P(f'Known answers for the groups: the baryons under the law {k1:.1f}; the law off, the shape continued {k2[1]:.1f} at {k2[0]:.2f}; '
      f'the law on with that shape {k3[1]:.1f} at {k3[0]:.2f}; the law on at the cosmic proportion, the shape cut {k4:.1f}')
    assert abs(k1 - 135.3) < 0.5 and abs(k2[1] - 63.5) < 0.5 and abs(k3[1] - 120.5) < 0.5 and abs(k4 - 184.8) < 0.5, (k1, k2, k3, k4)

    P('')
    P('1. The six group stacks, 72 points. Each cell: the best common proportion of the dark mass and its chi2; chi2 at the cosmic')
    P('   proportion; and the model over the data at the best proportion in the bands 0.1 to 0.3, 0.3 to 1 and 1 to 3 Mpc.')
    for shape in ('halo', 'halo, continued', 'sphere'):
        P(f'   the dark mass in the shape: {shape}')
        c0, x0 = best(shape, 'off', None)
        P(f"      {'the law off':52s} {c0:5.2f} {x0:7.1f}   cosmic {chi(COSMIC, shape, 'off', None):7.1f}   bands "
          + ', '.join(f'{band(c0, shape, "off", None, a, b_):.2f}' for a, b_ in BANDS))
        for law in ('whole', 'gathered'):
            for s in SCALES:
                lab = f'{DRIVE[law]}, ' + ('no loss' if s is None else f'a uniform loss inside {s:g} r200c')
                c0, x0 = best(shape, law, s)
                P(f'      {lab:52s} {c0:5.2f} {x0:7.1f}   cosmic {chi(COSMIC, shape, law, s):7.1f}   bands '
                  + ', '.join(f'{band(c0, shape, law, s, a, b_):.2f}' for a, b_ in BANDS))
    P('   with no dark mass: the baryons under the law alone')
    for law in ('whole', 'gathered'):
        for s in SCALES:
            lab = f'{DRIVE[law]}, ' + ('no loss' if s is None else f'a uniform loss inside {s:g} r200c')
            P(f"      {lab:52s} {chi(0.0, 'halo', law, s):7.1f}   bands " + ', '.join(f'{band(0.0, "halo", law, s, a, b_):.2f}' for a, b_ in BANDS))

    # ---------------------------------------------------------------------------------------- the clusters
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
        cprep.append(dict(rr=rr, Mobs=Mobs, Mb=Mb, stars=stars, gas=Mb - stars, halo=Mn / Mn[-1] * Mb[-1],
                          sphere=Mb[-1] * (rr / rr[-1]) ** 3 * (rr[-1] / (2.6 * r200)) ** 3,
                          name=c['name'], X=X, r200=r200, grow=float(mm(cc) / mm(rr[-1] / rs))))

    def crms(c, law, shape='halo'):
        return float(np.median([np.sqrt(np.mean(np.log10(total(p['rr'], p['Mb'], c * p[shape], law, None) / p['Mobs']) ** 2)) for p in cprep]))

    def cat(c, law, shape='halo'):
        return ', '.join(f'{np.median([total(p["rr"], p["Mb"], c * p[shape], law, None)[i] / p["Mobs"][i] for p in cprep]):.2f}' for i in (1, 3, 4, 6))

    P('')
    P('2. The seven clusters: the median rms of log10(predicted over hydrostatic mass) at 0.05 to 1 r500, in dex, and the predicted over')
    P('   the hydrostatic mass at 0.1, 0.3, 0.5 and 1 r500. The profiles end at r500, where a uniform loss inside 1.5 r200c or more')
    P('   removes under a tenth of the baryons, so it is left out.')
    k5, k6 = crms(COSMIC, 'whole'), minimize_scalar(lambda c: crms(c, 'off'), bounds=(0.0, 20.0), method='bounded')
    assert abs(k5 - 0.066) < 0.003 and abs(k6.fun - 0.050) < 0.003, (k5, k6.fun)
    for law in ('off', 'whole', 'gathered'):
        b_ = minimize_scalar(lambda c: crms(c, law), bounds=(0.0, 20.0), method='bounded')
        lab = 'the law off' if law == 'off' else DRIVE[law]
        P(f'      {lab:28s} best proportion {b_.x:5.2f} at {b_.fun:.3f} dex ({cat(float(b_.x), law)}); at the cosmic proportion {crms(COSMIC, law):.3f} dex ({cat(COSMIC, law)})')
    for law in ('whole', 'gathered'):
        P(f'      the dark mass as the uniform sphere of 2.6 r200c, {DRIVE[law]}: at the cosmic proportion {crms(COSMIC, law, "sphere"):.3f} dex ({cat(COSMIC, law, "sphere")})')
    P('Known answers returned for the clusters: the law on at the cosmic proportion 0.066 dex, the law off 0.050 dex at its best proportion.')

    # ------------------------------------------------------------ 3. the members alone as bodies, the gas at rest
    def total3(rr_, Mst, Mrest, law):
        rm = rr_ * MPC
        gb, gc = G * Mst * MSUN / rm ** 2, G * Mrest * MSUN / rm ** 2
        g = dmp.law_on(gb, gc) if law == 'whole' else gc + self_boost(gb)
        return g * rm ** 2 / G / MSUN

    def esd3(p, c, shape, law):
        return lc.esd_from_mass(p['R'], r, total3(r, p['stars'], p['gas'] + c * p['shapes'][shape], law)) / 1e12 + p['two']

    def chi3(c, shape, law):
        return sum(float(np.sum(((prep[n]['d'] - esd3(prep[n], c, shape, law)) / prep[n]['err']) ** 2)) for n in names)

    def band3(c, shape, law, lo, hi):
        num = den = 0.0
        for n in names:
            p = prep[n]
            sel = (p['R'] >= lo) & (p['R'] < hi)
            mo = esd3(p, c, shape, law)[sel]
            num += float(np.sum(mo * p['d'][sel] / p['err'][sel] ** 2))
            den += float(np.sum(mo ** 2 / p['err'][sel] ** 2))
        return den / num if num > 0 else float('nan')

    def crms3(c, law):
        return float(np.median([np.sqrt(np.mean(np.log10(total3(p['rr'], p['stars'], p['gas'] + c * p['halo'], law) / p['Mobs']) ** 2)) for p in cprep]))

    def cat3(c, law):
        return ', '.join(f'{np.median([total3(p["rr"], p["stars"], p["gas"] + c * p["halo"], law)[i] / p["Mobs"][i] for p in cprep]):.2f}' for i in (1, 3, 4, 6))

    P('')
    P('3. The members alone as bodies: their stars boosted as one smooth source, the hot gas and the dark mass not boosted')
    P(f'   the stars over the baryons within r200c of the groups: ' + ', '.join(f'{float(np.interp(prep[n]["r200"], r, prep[n]["stars"]) / np.interp(prep[n]["r200"], r, prep[n]["Mb"])):.2f}' for n in names)
      + '; within r500 of the clusters: ' + ', '.join(f'{p["stars"][-1] / p["Mb"][-1]:.2f}' for p in cprep))
    for shape in ('halo', 'halo, continued'):
        for law in ('whole', 'gathered'):
            b_ = minimize_scalar(lambda c: chi3(c, shape, law), bounds=(0.0, 20.0), method='bounded')
            P(f'   groups, the dark mass in the shape {shape}, {DRIVE[law]}: best proportion {b_.x:.2f} at chi2 {b_.fun:.1f} (bands '
              + ', '.join(f'{band3(float(b_.x), shape, law, a, b2):.2f}' for a, b2 in BANDS) + f'); at the cosmic proportion {chi3(COSMIC, shape, law):.1f} (bands '
              + ', '.join(f'{band3(COSMIC, shape, law, a, b2):.2f}' for a, b2 in BANDS) + f'); with no dark mass {chi3(0.0, shape, law):.1f}')
    def chi3_one(n, c, shape, law):
        return float(np.sum(((prep[n]['d'] - esd3(prep[n], c, shape, law)) / prep[n]['err']) ** 2))

    for law in ('whole', 'gathered'):
        each = [minimize_scalar(lambda c, n=n: chi3_one(n, c, 'halo, continued', law), bounds=(0.0, 30.0), method='bounded') for n in names]
        P(f'   groups, the shape continued, {DRIVE[law]}: the proportion free in each stack ' + ', '.join(f'{e.x:.1f}' for e in each)
          + f' at a summed chi2 of {sum(e.fun for e in each):.1f}; chi2 of each stack at the cosmic proportion '
          + ', '.join(f'{chi3_one(n, COSMIC, "halo, continued", law):.1f}' for n in names))
        eachc = [minimize_scalar(lambda c, p=p: float(np.sqrt(np.mean(np.log10(total3(p['rr'], p['stars'], p['gas'] + c * p['halo'], law) / p['Mobs']) ** 2))),
                                 bounds=(0.0, 30.0), method='bounded') for p in cprep]
        P(f'   clusters, {DRIVE[law]}: the proportion free in each cluster ' + ', '.join(f'{e.x:.1f}' for e in sorted(eachc, key=lambda e: e.x))
          + f', median rms {np.median([e.fun for e in eachc]):.3f} dex')
    P('   for comparison, with the law off: groups at the cosmic proportion ' + f'{chi(COSMIC, "halo, continued", "off", None):.1f}'
      + f' and at the fitted 6.59 {chi(6.59, "halo, continued", "off", None):.1f}; clusters at the cosmic proportion {crms(COSMIC, "off"):.3f} dex')
    for law in ('whole', 'gathered'):
        b_ = minimize_scalar(lambda c: crms3(c, law), bounds=(0.0, 20.0), method='bounded')
        P(f'   clusters, {DRIVE[law]}: best proportion {b_.x:.2f} at {b_.fun:.3f} dex ({cat3(float(b_.x), law)}); at the cosmic proportion {crms3(COSMIC, law):.3f} dex ({cat3(COSMIC, law)}); '
          f'with no dark mass {crms3(0.0, law):.3f} dex ({cat3(0.0, law)})')
    # ------------------------------------------------------------ 4. further checks of the members' account
    sh = 'halo, continued'
    fmt = lambda v: ', '.join(f'{x:.2f}' for x in v)

    def chi_m(p, mass):
        return float(np.sum(((p['d'] - (lc.esd_from_mass(p['R'], r, mass) / 1e12 + p['two'])) / p['err']) ** 2))

    def m_sys(p, c, shape, law):
        return total(r, p['Mb'], c * p['shapes'][shape], law, None)

    def m_mem(p, c, shape, law):
        return total3(r, p['stars'], p['gas'] + c * p['shapes'][shape], law)

    def boost_with(gb, gext):
        """The field of gathered mass boosted when the drive holds it together with a further field gext."""
        gb, gext = np.asarray(gb, float), np.asarray(gext, float)
        lo, hi = gb.copy(), 1e6 * gb + 1e-300
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            nu_ = dmp.nu_tot((mid + gext) / A0)
            up = nu_ * gb > mid
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        return 0.5 * (lo + hi)

    def total_bar(rr_, Mst, Mgas, Mc, with_gas=True):
        """The members boosted under a drive that holds the baryons' fields, theirs and the gas's, and not the dark mass's."""
        rm = rr_ * MPC
        gs_, gg, gc = G * Mst * MSUN / rm ** 2, G * Mgas * MSUN / rm ** 2, G * Mc * MSUN / rm ** 2
        g = gc + gg + boost_with(gs_, gg if with_gas else np.zeros_like(gg))
        return g * rm ** 2 / G / MSUN

    def total_all(rr_, Mb, Mc):
        """The baryons and the dark mass boosted together under the whole field."""
        rm = rr_ * MPC
        g = dmp.law_on(G * (Mb + Mc) * MSUN / rm ** 2, np.zeros_like(np.asarray(Mb, float)))
        return g * rm ** 2 / G / MSUN

    def crms_of(fun):
        return float(np.median([np.sqrt(np.mean(np.log10(fun(p) / p['Mobs']) ** 2)) for p in cprep]))

    def cat_of(fun, idx=(1, 3, 4, 6)):
        return ', '.join(f'{np.median([fun(p)[i] / p["Mobs"][i] for p in cprep]):.2f}' for i in idx)

    P('')
    P('4. Further checks. Unless stated the hot gas and the dark mass are not boosted, the members are, and the groups take the shape continued.')
    P('   a. the bins outside the validated range, 12 points each: chi2 with the law on the baryons and no dark mass; with the law off at 6.6 and')
    P('      at the cosmic proportion; with the members alone at the cosmic proportion under either drive; and the proportion that the bin asks for')
    known = {'M1': (14.4, 8.6, 9.2), 'L1': (14.7, 4.5, 9.0)}
    for bname, _ in rest:
        p = prep[bname]
        v = (chi_m(p, m_sys(p, 0.0, sh, 'whole')), chi_m(p, m_sys(p, 6.6, sh, 'off')), chi_m(p, m_sys(p, COSMIC, sh, 'off')))
        if bname in known:
            assert all(abs(a - b_) < 0.1 for a, b_ in zip(v, known[bname])), (bname, v)
        es = minimize_scalar(lambda c: chi_m(p, m_mem(p, c, sh, 'whole')), bounds=(0.0, 30.0), method='bounded')
        eb = minimize_scalar(lambda c: chi_m(p, m_mem(p, c, sh, 'gathered')), bounds=(0.0, 30.0), method='bounded')
        eo = minimize_scalar(lambda c: chi_m(p, m_sys(p, c, sh, 'off')), bounds=(0.0, 30.0), method='bounded')
        fs = float(np.interp(p['r200'], r, p['stars']) / np.interp(p['r200'], r, p['Mb']))
        P(f"      {bname} (M500c {p['M500']:.2e} Msun, stars over baryons {fs:.2f}): law, no dark mass {v[0]:.1f}; law off at 6.6 {v[1]:.1f}, at the cosmic {v[2]:.1f}, "
          f"asks for {eo.x:.1f} at {eo.fun:.1f}; members, whole field {chi_m(p, m_mem(p, COSMIC, sh, 'whole')):.1f} (shape cut {chi_m(p, m_mem(p, COSMIC, 'halo', 'whole')):.1f}), "
          f"asks for {es.x:.1f} at {es.fun:.1f}; members, rule's drive {chi_m(p, m_mem(p, COSMIC, sh, 'gathered')):.1f}, asks for {eb.x:.1f} at {eb.fun:.1f}")
    for lab, sel in (('the two light bins', ('M1', 'L1')), ('the three heavy bins', ('L5', 'M5', 'L6'))):
        sel = [s for s in sel if s in prep]
        P(f"      {lab} together, {12 * len(sel)} points: law off at 6.6 {sum(chi_m(prep[s], m_sys(prep[s], 6.6, sh, 'off')) for s in sel):.1f}, at the cosmic "
          f"{sum(chi_m(prep[s], m_sys(prep[s], COSMIC, sh, 'off')) for s in sel):.1f}; members at the cosmic, whole field "
          f"{sum(chi_m(prep[s], m_mem(prep[s], COSMIC, sh, 'whole')) for s in sel):.1f}, rule's drive {sum(chi_m(prep[s], m_mem(prep[s], COSMIC, sh, 'gathered')) for s in sel):.1f}; "
          f"law on the baryons, no dark mass {sum(chi_m(prep[s], m_sys(prep[s], 0.0, sh, 'whole')) for s in sel):.1f}")

    P('   b. the dark mass boosted with the baryons under the whole field, as it would be if it had crossed the material and were gathered')
    assert abs(sum(chi_m(prep[n], total_all(r, prep[n]['Mb'], 0.0 * prep[n]['Mb'])) for n in names) - 135.3) < 0.5
    for shape in ('halo', sh):
        f = lambda c: sum(chi_m(prep[n], total_all(r, prep[n]['Mb'], c * prep[n]['shapes'][shape])) for n in names)
        b_ = minimize_scalar(f, bounds=(0.0, 20.0), method='bounded')
        P(f'      groups, the shape {shape}: best proportion {b_.x:.2f} at chi2 {b_.fun:.1f}; at the cosmic proportion {f(COSMIC):.1f}')
    fa = lambda c: crms_of(lambda p: total_all(p['rr'], p['Mb'], c * p['halo']))
    b_ = minimize_scalar(fa, bounds=(0.0, 20.0), method='bounded')
    P(f"      clusters: best proportion {b_.x:.2f} at {b_.fun:.3f} dex ({cat_of(lambda p: total_all(p['rr'], p['Mb'], float(b_.x) * p['halo']))}); "
      f"at the cosmic proportion {fa(COSMIC):.3f} dex ({cat_of(lambda p: total_all(p['rr'], p['Mb'], COSMIC * p['halo']))})")

    P('   c. the mass that the members\' boost adds at the cosmic proportion, over the stars and over the baryons, within r200c (groups) and r500 (clusters)')
    for law in ('whole', 'gathered'):
        go, gb_ = [], []
        for n in names:
            p = prep[n]
            at = lambda a: float(np.interp(p['r200'], r, a))
            add = at(m_mem(p, COSMIC, sh, law)) - at(p['Mb']) - COSMIC * at(p['shapes'][sh])
            go.append(add / at(p['stars']))
            gb_.append(add / at(p['Mb']))
        co, cb = [], []
        for p in cprep:
            add = (total3(p['rr'], p['stars'], p['gas'] + COSMIC * p['halo'], law) - p['Mb'] - COSMIC * p['halo'])[-1]
            co.append(add / p['stars'][-1])
            cb.append(add / p['Mb'][-1])
        P(f'      {DRIVE[law]}: groups {min(go):.1f} to {max(go):.1f} times the stars, {min(gb_):.2f} to {max(gb_):.2f} times the baryons; '
          f'clusters {min(co):.1f} to {max(co):.1f} times the stars, {min(cb):.2f} to {max(cb):.2f} times the baryons')

    P(f'   d. the fields that a member\'s drive would hold, in units of the law\'s scale {A0:.3e} m/s^2, as medians')
    for lab, xs in (('0.3 r200c', 0.3), ('r200c', 1.0)):
        tot, mem, memn = [], [], []
        for n in names:
            p = prep[n]
            rm = xs * p['r200'] * MPC
            at = lambda a: float(np.interp(xs * p['r200'], r, a))
            tot.append(G * at(m_mem(p, COSMIC, sh, 'whole')) * MSUN / rm ** 2 / A0)
            memn.append(G * at(p['stars']) * MSUN / rm ** 2 / A0)
            mem.append(float(self_boost(np.array([G * at(p['stars']) * MSUN / rm ** 2]))[0]) / A0)
        P(f'      groups at {lab}: the whole field {np.median(tot):.3f}; the members\' own field unboosted {np.median(memn):.4f} and under the rule\'s drive {np.median(mem):.3f}')
    for lab, i in (('0.1 r500', 1), ('0.3 r500', 3), ('0.5 r500', 4), ('r500', 6)):
        tot = [p['X'][i] for p in cprep]
        memn = [G * p['stars'][i] * MSUN / (p['rr'][i] * MPC) ** 2 / A0 for p in cprep]
        mem = [float(self_boost(np.array([G * p['stars'][i] * MSUN / (p['rr'][i] * MPC) ** 2]))[0]) / A0 for p in cprep]
        P(f'      clusters at {lab}: the hydrostatic field {np.median(tot):.3f}; the members\' own field unboosted {np.median(memn):.4f} and under the rule\'s drive {np.median(mem):.3f}')

    P('   e. the clusters\' cores: the predicted over the hydrostatic mass at 0.05 and 0.1 r500, as medians')
    for lab, fun in (('the law off at 6.57', lambda p: p['Mb'] + 6.57 * p['halo']), ('the law off at the cosmic proportion', lambda p: p['Mb'] + COSMIC * p['halo']),
                     ('the members at the cosmic proportion, the drive on the whole field', lambda p: total3(p['rr'], p['stars'], p['gas'] + COSMIC * p['halo'], 'whole')),
                     ('the members at the cosmic proportion, the rule\'s drive', lambda p: total3(p['rr'], p['stars'], p['gas'] + COSMIC * p['halo'], 'gathered'))):
        P(f'      {lab}: {cat_of(fun, (0, 1))}')

    P('   f. the groups\' common proportion with its intervals at a rise of 1 and of 4 in chi2')
    from scipy.optimize import brentq

    def interval(f, cb, fm, d):
        lo = brentq(lambda c: f(c) - fm - d, 0.0, cb) if f(0.0) > fm + d else 0.0
        hi = brentq(lambda c: f(c) - fm - d, cb, 30.0)
        return lo, hi

    for lab, f in (('the law off, the shape continued', lambda c: chi(c, sh, 'off', None)),
                   ('the members, the drive on the whole field, the shape continued', lambda c: chi3(c, sh, 'whole')),
                   ('the members, the drive on the whole field, the shape cut', lambda c: chi3(c, 'halo', 'whole')),
                   ('the members, the rule\'s drive, the shape continued', lambda c: chi3(c, sh, 'gathered'))):
        b_ = minimize_scalar(f, bounds=(0.0, 20.0), method='bounded')
        i1, i4 = interval(f, float(b_.x), float(b_.fun), 1.0), interval(f, float(b_.x), float(b_.fun), 4.0)
        P(f'      {lab}: {b_.x:.2f}, {i1[0]:.2f} to {i1[1]:.2f} and {i4[0]:.2f} to {i4[1]:.2f}; the cosmic proportion lies {f(COSMIC) - b_.fun:.1f} above the minimum')

    P('   g. the members under a drive that holds the baryons\' fields, their own and the gas\'s, and not the dark mass\'s')
    fg = lambda c, wg=True: sum(chi_m(prep[n], total_bar(r, prep[n]['stars'], prep[n]['gas'], c * prep[n]['shapes'][sh], wg)) for n in names)
    assert abs(fg(COSMIC, False) - chi3(COSMIC, sh, 'gathered')) < 0.5, (fg(COSMIC, False), chi3(COSMIC, sh, 'gathered'))
    b_ = minimize_scalar(fg, bounds=(0.0, 20.0), method='bounded')
    P(f'      groups: best proportion {b_.x:.2f} at chi2 {b_.fun:.1f}; at the cosmic proportion {fg(COSMIC):.1f}')
    fc = lambda c: crms_of(lambda p: total_bar(p['rr'], p['stars'], p['gas'], c * p['halo']))
    b_ = minimize_scalar(fc, bounds=(0.0, 20.0), method='bounded')
    P(f"      clusters: best proportion {b_.x:.2f} at {b_.fun:.3f} dex; at the cosmic proportion {fc(COSMIC):.3f} dex "
      f"({cat_of(lambda p: total_bar(p['rr'], p['stars'], p['gas'], COSMIC * p['halo']))})")

    P('   h. the radius within which the proportion is counted')
    g5 = []
    for n in names:
        p = prep[n]
        hb = float(np.interp(p['r500'], r, p['Mn']) / np.interp(p['r200'], r, p['Mn']))
        bb = float(np.interp(p['r500'], r, p['Mb']) / np.interp(p['r200'], r, p['Mb']))
        g5.append(hb / bb)
    P(f'      groups: a proportion counted within r200c is this many times larger within r500, by the gas profile of the stacks: {fmt(g5)}; '
      f'the cosmic proportion within r200c is {fmt([COSMIC * x for x in g5])} within r500')
    sb, fac = [], []
    for p in cprep:
        s_ = math.log(p['Mb'][6] / p['Mb'][5]) / math.log(XS[6] / XS[5])
        sb.append(s_)
        fac.append(p['grow'] / (p['r200'] / p['rr'][-1]) ** s_)
    P(f'      clusters: the baryons\' mass rises as the radius to the power {fmt(sb)} between 0.7 and 1 r500; r200c is {fmt([p["r200"] / p["rr"][-1] for p in cprep])} r500')
    P(f'      and the fitted halo holds {fmt([p["grow"] for p in cprep])} times more within r200c than within r500. If the baryons kept that slope to r200c, which is an')
    P(f'      extrapolation beyond the data, a proportion counted within r500 would be this many times its value within r200c: {fmt([1.0 / x for x in fac])}')
    for lab, law in (('the law off', 'off'), ('the members, the drive on the whole field', 'whole'), ('the members, the rule\'s drive', 'gathered')):
        each = []
        for p, fx in zip(cprep, fac):
            if law == 'off':
                f1 = lambda c, p=p: float(np.sqrt(np.mean(np.log10((p['Mb'] + c * p['halo']) / p['Mobs']) ** 2)))
            else:
                f1 = lambda c, p=p: float(np.sqrt(np.mean(np.log10(total3(p['rr'], p['stars'], p['gas'] + c * p['halo'], law) / p['Mobs']) ** 2)))
            c5 = float(minimize_scalar(f1, bounds=(0.0, 30.0), method='bounded').x)
            each.append((c5, c5 * fx))
        P(f'      {lab}: the proportion that each cluster asks for within r500 {", ".join(f"{a:.1f}" for a, _ in each)}; '
          f'extrapolated to r200c {", ".join(f"{b2:.1f}" for _, b2 in each)}, median {np.median([b2 for _, b2 in each]):.2f}')

    P('   i. a share of the groups\' hot gas in the boosted source, the drive on the whole field, at the cosmic proportion and at the best proportion')
    for fr in (0.0, 0.1, 0.25, 0.5, 1.0):
        f = lambda c: sum(chi_m(prep[n], total3(r, prep[n]['stars'] + fr * prep[n]['gas'], (1.0 - fr) * prep[n]['gas'] + c * prep[n]['shapes'][sh], 'whole')) for n in names)
        b_ = minimize_scalar(f, bounds=(0.0, 20.0), method='bounded')
        P(f'      share {fr:g}: at the cosmic proportion {f(COSMIC):.1f}; best proportion {b_.x:.2f} at {b_.fun:.1f}')
        if fr == 1.0:
            assert abs(f(COSMIC) - 225.4) < 0.5, f(COSMIC)

    def chi_scaled(ss, sg, law='whole'):
        """The six stacks at the cosmic proportion of baryons whose stars and gas are scaled by ss and sg."""
        tot = 0.0
        for n in names:
            p = prep[n]
            st, gas = ss * p['stars'], sg * p['gas']
            mb2 = float(np.interp(p['r200'], r, st + gas))
            comp = COSMIC * p['Mn'] / float(np.interp(p['r200'], r, p['Mn'])) * mb2
            tot += chi_m(p, total3(r, st, gas + comp, law))
        return tot

    P('   j. the stars taken lighter or heavier, the gas kept, at the cosmic proportion of the baryons so changed')
    for sc in (0.5, 1.0, 1.5, 2.0):
        out = [chi_scaled(sc, 1.0, law) for law in ('whole', 'gathered')]
        cs = []
        for law in ('whole', 'gathered'):
            def fun(p, law=law):
                st = np.minimum(sc * p['stars'], p['Mb'])
                return total3(p['rr'], st, (p['Mb'] - st) + COSMIC * p['halo'], law)
            cs.append(crms_of(fun))
        P(f'      stars times {sc:g}: groups, whole field {out[0]:.1f}, rule\'s drive {out[1]:.1f}; clusters, with the baryons\' total kept, whole field {cs[0]:.3f} dex, rule\'s drive {cs[1]:.3f} dex')

    for sc in (0.5, 1.5):
        P(f'      the groups\' hot gas times {sc:g}, the stars kept, the drive on the whole field: {chi_scaled(1.0, sc):.1f}')
    for lab, f in (('the stars', lambda s: chi_scaled(s, 1.0)), ('the hot gas', lambda s: chi_scaled(1.0, s))):
        b_ = minimize_scalar(f, bounds=(0.2, 3.0), method='bounded')
        i1 = interval(f, float(b_.x), float(b_.fun), 1.0)
        P(f'      the scale of {lab} that the six stacks select at the cosmic proportion, the drive on the whole field: {b_.x:.2f} of the adopted, '
          f'{i1[0]:.2f} to {i1[1]:.2f} at a rise of 1, at chi2 {b_.fun:.1f}')

    def chi_scaled_off(ss, sg):
        """The same with the law off: the baryons and the dark mass at the cosmic proportion, Newtonian."""
        tot = 0.0
        for n in names:
            p = prep[n]
            st, gas = ss * p['stars'], sg * p['gas']
            mb2 = float(np.interp(p['r200'], r, st + gas))
            tot += chi_m(p, st + gas + COSMIC * p['Mn'] / float(np.interp(p['r200'], r, p['Mn'])) * mb2)
        return tot

    assert abs(chi_scaled_off(1.0, 1.0) - 87.5) < 0.5, chi_scaled_off(1.0, 1.0)
    for lab, f in (('the stars', lambda s: chi_scaled_off(s, 1.0)), ('the hot gas', lambda s: chi_scaled_off(1.0, s))):
        b_ = minimize_scalar(f, bounds=(0.2, 4.0), method='bounded')
        i1 = interval(f, float(b_.x), float(b_.fun), 1.0)
        P(f'      the scale of {lab} that the six stacks select at the cosmic proportion with the law off: {b_.x:.2f} of the adopted, '
          f'{i1[0]:.2f} to {i1[1]:.2f} at a rise of 1, at chi2 {b_.fun:.1f}')

    P('   k. the dark mass as the uniform sphere of 2.6 r200c under the members\' account, at the cosmic proportion')
    for law in ('whole', 'gathered'):
        f = lambda c: chi3(c, 'sphere', law)
        b_ = minimize_scalar(f, bounds=(0.0, 30.0), method='bounded')
        cs = crms_of(lambda p: total3(p['rr'], p['stars'], p['gas'] + COSMIC * p['sphere'], law))
        P(f"      {DRIVE[law]}: groups {f(COSMIC):.1f}, best proportion {b_.x:.1f} at {b_.fun:.1f}; clusters {cs:.3f} dex "
          f"({cat_of(lambda p: total3(p['rr'], p['stars'], p['gas'] + COSMIC * p['sphere'], law))})")

    P('   l. a uniform loss inside a system\'s own Lagrangian radius, 200^(1/3) r200m, the counterpart of the radius that serves the lenses')
    lag = {}
    for n, m in bins + rest:
        b, _ = gs.halo_dict(m['M200m_single'], m['z'], m['Mc'], n, m['Mstar_tot'])
        lag[n] = 200.0 ** (1.0 / 3.0) * b['r200m']
    every = names + [b for b, _ in rest]
    P(f"      the radius in Mpc: {fmt([lag[n] for n in names])}; in units of r200c: {fmt([lag[n] / prep[n]['r200'] for n in names])}")
    for law in ('whole', 'gathered'):
        f = lambda c: sum(chi_m(prep[n], total(r, prep[n]['Mb'], c * prep[n]['shapes'][sh], law, lag[n])) for n in names)
        b_ = minimize_scalar(f, bounds=(0.0, 20.0), method='bounded')
        P(f'      the system as one body, {DRIVE[law]}: best proportion {b_.x:.2f} at {b_.fun:.1f}; at the cosmic proportion {f(COSMIC):.1f}')

        def fm(c, law=law, who=names):
            tot = 0.0
            for n in who:
                p = prep[n]
                st = np.maximum(p['stars'] - p['stars'][-1] * np.minimum(1.0, (r / lag[n]) ** 3), 0.0)
                tot += chi_m(p, total3(r, st, p['gas'] + c * p['shapes'][sh], law))
            return tot
        b_ = minimize_scalar(fm, bounds=(0.0, 20.0), method='bounded')
        P(f'      the members alone, their gathered mass less a uniform loss, {DRIVE[law]}: best proportion {b_.x:.2f} at {b_.fun:.1f}; at the cosmic proportion {fm(COSMIC):.1f}; '
          f'the eleven bins at the cosmic proportion {fm(COSMIC, law, every):.1f}')

    P('      the members\' gathered mass less a uniform loss inside a multiple of r200c, the drive on the whole field: chi2 of the six stacks at the cosmic proportion with')
    P('      the shape continued and cut, the best proportion with the shape continued, and the eleven bins at the cosmic proportion')
    allb = names + [b for b, _ in rest]
    for s_ in (1.0, 1.5, 2.0, 2.6, 4.0):
        def fs(c, shape=sh, who=names, s_=s_):
            tot = 0.0
            for n in who:
                p = prep[n]
                st = np.maximum(p['stars'] - p['stars'][-1] * np.minimum(1.0, (r / (s_ * p['r200'])) ** 3), 0.0)
                tot += chi_m(p, total3(r, st, p['gas'] + c * p['shapes'][shape], 'whole'))
            return tot
        b_ = minimize_scalar(fs, bounds=(0.0, 20.0), method='bounded')
        P(f"      over {s_:g} r200c: continued {fs(COSMIC):.1f}, cut {fs(COSMIC, 'halo'):.1f}; best proportion {b_.x:.2f} at {b_.fun:.1f}; eleven bins {fs(COSMIC, sh, allb):.1f}")

    P('   m. all eleven bins of the stack together, 132 points')
    P(f"      the law on the baryons with no dark mass {sum(chi_m(prep[s], m_sys(prep[s], 0.0, sh, 'whole')) for s in allb):.1f}; the law off at 6.6 "
      f"{sum(chi_m(prep[s], m_sys(prep[s], 6.6, sh, 'off')) for s in allb):.1f} and at the cosmic proportion {sum(chi_m(prep[s], m_sys(prep[s], COSMIC, sh, 'off')) for s in allb):.1f}; "
      f"the members at the cosmic proportion, the drive on the whole field {sum(chi_m(prep[s], m_mem(prep[s], COSMIC, sh, 'whole')) for s in allb):.1f}, "
      f"the rule's drive {sum(chi_m(prep[s], m_mem(prep[s], COSMIC, sh, 'gathered')) for s in allb):.1f}")
    for lab, fall in (('the law off', lambda c: sum(chi_m(prep[s], m_sys(prep[s], c, sh, 'off')) for s in allb)),
                      ('the members, the drive on the whole field', lambda c: sum(chi_m(prep[s], m_mem(prep[s], c, sh, 'whole')) for s in allb)),
                      ('the members, the rule\'s drive', lambda c: sum(chi_m(prep[s], m_mem(prep[s], c, sh, 'gathered')) for s in allb))):
        b_ = minimize_scalar(fall, bounds=(0.0, 20.0), method='bounded')
        i1 = interval(fall, float(b_.x), float(b_.fun), 1.0)
        P(f'      {lab}: best common proportion {b_.x:.2f} at {b_.fun:.1f}, {i1[0]:.2f} to {i1[1]:.2f} at a rise of 1')

    with open(os.path.join(HERE, 'proportion_by_system-results.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
