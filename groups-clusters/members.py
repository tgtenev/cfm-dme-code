r"""The member galaxies of groups and clusters as bodies with tidal edges, under the two drives.

What it computes. Under the rule of gathered mass (Paper II §2.2) a member galaxy of a group or cluster is a body of
its own, whose stars exceed the cosmic proportion at its place, and its boost ends at the edge of the region inside
the system that its stars were drawn from. Paper II §5.1 takes that edge as the member's tidal radius, where the
host's tide takes the place of the expansion in Eq. (8):
    r_t = d [m_eff / ((3 - s) M_sys(<d))]^(1/3),     s = dln M_sys / dln d,
with d the member's distance from the centre, M_sys the system's whole mass and m_eff the member's boosted mass within
r_t, taken before the loss as Paper II takes the binding radius. A member of stellar mass m then holds the gathered
mass of Eq. (7), m [1 - min(1, (r / r_t)^3)], and its boosted field ends at r_t. The edge is a shell of the member's
past and may lie further out, so part 4 also takes it at 2 and 4 times r_t, and at the smaller radius that the stars
alone give, with m_eff = m. It also takes the edge where Eq. (6) taken about the member closes: there the member's
stars equal the shortfall of the system's gas below the amount in the cosmic proportion to the dark mass, so the edge
is (3 m / (4 pi (rho_dark / p - rho_gas)))^(1/3).

The model of a system. Its baryons are those of group_stack.py and chandra_clusters.py, and its dark mass is a
proportion of its baryons in the shape of its fitted halo, neither boosted. Two kinds of gathered mass are boosted.
The centre holds the gathered core of Eq. (6) at the system's scale, M_core(<r) = max[M_b(<r) - M_dark(<r) / p, 0],
with p = 5.36 the cosmic proportion of the dark sessile mass. The satellites are a Schechter population (log M* = 10.9,
slope -1) on the halo's profile out to r200c (groups) or r200 (clusters), each with its tidal edge. A body's field
solves the algebraic relation g = nu(|g + e_par, e_perp| / a0) g_N, with nu the law's boost, g_N the Newtonian field
of its gathered mass and e the further field in its drive, along its own field (e_par) or across it (e_perp).
    The drive on the whole field: a satellite's drive holds the system's whole field across its own, with the ambient
        field of 0.0100 a_MOND; the core's holds the field of the rest of the system along its own.
    The drive on gathered mass, the rule's drive: a satellite's drive holds the field of the other gathered mass, the
        core's boosted field and the satellites', each ended at its own edge; the core's holds the satellites' field
        along its own. Both are found by iteration, starting from no further field.

What it computes. 1, the six validated group stacks on 72 points; 2, the seven relaxed Chandra clusters at 0.05 to
1 r500; each at a grid of proportions, for the law off and each drive. 3, the field of the other gathered mass at 0.5
and 1 r500 of the clusters. 4, the edge taken at other radii. 5, the velocity dispersion of an ultra-diffuse galaxy at
0.5 and 1 r500 under each drive with its own tidal edge, over the isolated prediction that Freundlich et al. (2022,
A&A 658, A26) find the Coma galaxies to meet.

It supports Paper II §§5.1, 5.2 and 5.3: the tidal radius of 75 kpc for a member of 3e10 solar masses halfway to r200c
of a group; the field of 0.0001 to 0.00015 a_MOND that reaches a member from beyond it; the boosts of the core and the
members, at most 4.2 percent of the predicted mass at 0.05 r500 and 0.6 percent at 0.1 r500; the stacks at 63.3 with
the core and the members boosted, 62.2 to 63.3 with the members' edges at one to four tidal radii and 61.4 where Eq. (6)
taken about the member closes; the stacks at 89.9 at the cosmic proportion; the proportion of 6.59 with its interval
of 6.36 to 6.82 at a rise of one in chi2 (MEMBERS_PROPORTIONS=interval); the proportions of 1, 2 and 3 at 101.5, 73.1
and 105.1 for the stacks and 0.40, 0.29 and 0.21 dex for the clusters (MEMBERS_PROPORTIONS=small); and the typical
member of 10^8.5 solar masses, half within 4 kpc, at 0.99 to 1.00 of the isolated dispersion under the rule's drive
with its edge at 14 to 26 kpc, against 0.30 to 0.53 under the whole field.

Known answers, returned first. The law off with the halo's shape continued gives the groups 63.5 at a proportion of
6.59 and the clusters 0.050 dex at 6.57 (proportion_by_system-results.txt). The tidal radius of a point mass beside a
point host is d (m_eff / 3M)^(1/3). A satellite's boosted field adds no mass to a sphere that holds the whole of it.

Inputs: groups-clusters/group_stack-figdata.json and groups-clusters/chandra_clusters-figdata.json.
Outputs and commands, from the repository root (about 25 min each):
    python -I -B groups-clusters/members.py data
        the proportions 5.36, 6.0, 6.59 and 7.2: groups-clusters/members-results.txt
    MEMBERS_PROPORTIONS=interval python -I -B groups-clusters/members.py data
        the proportions 6.2 to 7.0 about the best fit: groups-clusters/members-proportion-grid-results.txt
    MEMBERS_PROPORTIONS=small python -I -B groups-clusters/members.py data
        the proportions 1, 2 and 3, below the cosmic one: groups-clusters/members-small-proportions-results.txt
The grid sets the proportions of parts 1 to 3; part 5 takes the drive on gathered mass at the fitted 6.59. Needs numpy,
scipy and camb.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dark_mass_proportion as dmp  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

np, lc, gal, gs = dmp.np, dmp.lc, dmp.gal, dmp.gs
G, MSUN, MPC, A0, E_AMB = dmp.G, dmp.MSUN, dmp.MPC, dmp.A0, dmp.E_AMB
COSMIC = dmp.COSMIC_SESSILE                           # 5.36, the cosmic proportion of the dark sessile mass
DFV = lc.DELTA_FV
LAM = math.log1p(DFV)
DGRID = np.geomspace(1e-4, 3.0, 400)                 # distances from a body, Mpc
MGRID = np.logspace(8.0, 12.2, 22)                    # satellites' stellar masses, solar masses
LOGMS, ALPHA = 10.9, -1.0
NX = 36                                               # satellites' distances from the centre
# the grids of proportions of the dark mass to the baryons, and the results file of each
GRIDS = {'': ((COSMIC, 6.0, 6.59, 7.2), 'members-results.txt'),
         'interval': ((6.2, 6.3, 6.4, 6.5, 6.7, 6.8, 6.9, 7.0), 'members-proportion-grid-results.txt'),
         'small': ((1.0, 2.0, 3.0), 'members-small-proportions-results.txt')}
PROPORTIONS, _name = GRIDS[os.environ.get('MEMBERS_PROPORTIONS', '')]
OUTFILE = os.path.join(HERE, _name)


def nfw_shape(x, rs):
    return 1.0 / ((x / rs) * (1 + x / rs) ** 2)


def stretch(X):
    return 1.0 + DFV / np.expm1(np.minimum(LAM * np.maximum(X, 1e-30), 700.0))


def field(gN, e_par=0.0, e_perp=0.0):
    """The boosted field g = l(|g + e_par, e_perp| / a0) gN, by bisection in log g, all in m/s^2."""
    gN = np.asarray(gN, float)
    ep = np.broadcast_to(np.asarray(e_par, float), gN.shape)
    eq = np.broadcast_to(np.asarray(e_perp, float), gN.shape)
    lo, hi = gN.copy(), gN * 1e5 + 1e-300
    for _ in range(90):
        mid = np.sqrt(np.maximum(lo, 1e-300) * hi)
        up = stretch(np.hypot(mid + ep, eq) / A0) * gN > mid
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return np.sqrt(np.maximum(lo, 1e-300) * hi)


def phantom(Mg, e_par=0.0, e_perp=0.0, d=DGRID):
    """The phantom mass within each distance d of a body whose gathered mass within d is Mg."""
    gN = G * np.maximum(Mg, 0.0) * MSUN / (d * MPC) ** 2
    g = field(np.maximum(gN, 1e-40), e_par, e_perp)
    return np.where(Mg > 0, (g / np.maximum(gN, 1e-300) - 1.0) * Mg, 0.0)


def tidal(m, e_perp, dpos, msys, slope, stars_only=False):
    """The tidal radius in Mpc of satellites of stellar mass m at the distances dpos, with the boosted mass before the loss."""
    fac = np.maximum(3.0 - slope, 0.5) * msys
    rt = dpos * (m / fac) ** (1.0 / 3.0)
    if stars_only:
        return rt
    for _ in range(60):
        gN = G * m * MSUN / (rt * MPC) ** 2
        new = dpos * (m * field(gN, 0.0, e_perp) / gN / fac) ** (1.0 / 3.0)
        if np.all(np.abs(new / rt - 1.0) < 1e-7):
            return new
        rt = new
    return rt


def inside(d, x, R):
    """The share of a shell of radius d round a point at distance x that lies within R of the centre, as (x, R, d)."""
    D = d[None, None, :]
    X = np.asarray(x, float)[:, None, None]
    RR = np.asarray(R, float)[None, :, None]
    f = (RR ** 2 - (X - D) ** 2) / (4.0 * np.maximum(X, 1e-12) * D)
    return np.clip(f, 0.0, 1.0) * (D > np.abs(X - RR)) + ((D <= RR - X) & (X < RR))


def loglog(x, xp, fp):
    """Interpolation in log-log, continued as a power law beyond both ends."""
    lx, lxp, lf = np.log(np.asarray(x, float)), np.log(xp), np.log(np.maximum(fp, 1e-300))
    y = np.interp(lx, lxp, lf)
    s0 = (lf[1] - lf[0]) / (lxp[1] - lxp[0])
    s1 = (lf[-1] - lf[-2]) / (lxp[-1] - lxp[-2])
    y = np.where(lx < lxp[0], lf[0] + s0 * (lx - lxp[0]), y)
    y = np.where(lx > lxp[-1], lf[-1] + s1 * (lx - lxp[-1]), y)
    return np.exp(y)


def density(rr, M, d):
    """The density at the distances d, in solar masses per Mpc^3, of the enclosed-mass profile M on rr."""
    s = np.gradient(np.log(np.maximum(M, 1e-30)), np.log(rr))
    return np.interp(np.log(d), np.log(rr), s) * loglog(d, rr, M) / (4.0 * math.pi * np.asarray(d, float) ** 3)


def system(rr, core_fn, rest_fn, msys_fn, stars_sat, rs, rnorm, rmax, drive, edge=1.0, stars_only=False, short=None):
    """The phantom mass of the core and the satellites within each radius rr of one system, under one drive.

    core_fn(d): the core's gathered mass within d; rest_fn(d): the Newtonian mass of the rest of the system within d;
    msys_fn(d): the system's whole mass within d, which sets the tide. With short(d), the system's dark density over p
    less its gas density, each member's edge is the radius where Eq. (6) taken about the member closes,
    (3 m / (4 pi short))^(1/3), in place of its tidal radius. Returns the phantom on rr and the further field in the
    satellites' drive at their distances, in m/s^2."""
    xs = np.geomspace(0.01, rmax, NX)
    shell = 4 * math.pi * xs ** 2 * nfw_shape(xs, rs) * np.gradient(xs)
    shell /= np.sum(shell[xs <= rnorm])
    Ms = 10 ** LOGMS
    w = (MGRID / Ms) ** (ALPHA + 1) * np.exp(-MGRID / Ms) * math.log(MGRID[1] / MGRID[0])
    norm = stars_sat / np.sum(w * MGRID)
    msys = msys_fn(xs)
    slope = np.gradient(np.log(msys), np.log(xs))
    ins_r = inside(DGRID, xs, rr)                       # (x, R, d)
    ins_x = inside(DGRID, xs, xs)                       # (x, x', d)
    core = core_fn(DGRID)
    dm = DGRID * MPC
    e_whole = np.hypot(G * msys * MSUN / (xs * MPC) ** 2, E_AMB)
    e_rest_core = G * np.maximum(rest_fn(DGRID), 0.0) * MSUN / dm ** 2
    e_sat = e_whole if drive == 'whole' else np.zeros(NX)
    e_core = e_rest_core if drive == 'whole' else np.zeros_like(DGRID)
    for it in range(8):
        ph_core = phantom(core, e_core, E_AMB if drive == 'whole' else 0.0)
        ph = np.interp(rr, DGRID, ph_core, left=0.0, right=ph_core[-1])
        gath_sat = np.zeros(NX)
        for m, wm in zip(MGRID, w):
            if short is not None:
                rt = np.minimum((3.0 * m / (4.0 * math.pi * np.maximum(short(xs), 1e-30))) ** (1.0 / 3.0), 3.0)
            else:
                rt = edge * tidal(m, e_sat, xs, msys, slope, stars_only)
            Mg = m * (1.0 - np.minimum(1.0, (DGRID[None, :] / rt[:, None]) ** 3))
            prof = phantom(Mg, 0.0, e_sat[:, None])
            k = norm * wm * shell
            ph += np.einsum('x,xrd,xd->r', k, ins_r, np.diff(prof, axis=1, prepend=0.0))
            if drive == 'gathered':
                gath_sat += np.einsum('x,xyd,xd->y', k, ins_x, np.diff(prof + Mg, axis=1, prepend=0.0))
        if drive == 'whole':
            return ph, e_sat
        gath = gath_sat + np.interp(xs, DGRID, core + ph_core)
        e_new = np.abs(G * gath * MSUN / (xs * MPC) ** 2)
        e_core_new = np.interp(DGRID, xs, G * gath_sat * MSUN / (xs * MPC) ** 2, left=0.0, right=0.0)
        done = np.allclose(e_new, e_sat, rtol=1e-3, atol=1e-15)
        e_sat, e_core = e_new, e_core_new
        if done:
            break
    return ph, e_sat


def main():
    L = []

    def P(s=''):
        L.append(s)
        print(s, flush=True)

    P('The member galaxies of groups and clusters as bodies with tidal edges, under the two drives (members.py)')
    P(lc.banner())
    P(f'setup: {lc.bg.label()}; cosmic proportion of the dark sessile mass {COSMIC:.2f}; satellites log M* {LOGMS}, slope {ALPHA}, '
      f'{MGRID[0]:.0e} to {MGRID[-1]:.1e} solar masses; ambient field {E_AMB / 1.2e-10:.4f} of 1.2e-10 m/s^2 in the drive on '
      'the whole field')
    # known answer: the tidal radius of a point mass beside a point host
    rt0 = float(tidal(1e10, np.array([0.0]), np.array([1.0]), np.array([1e14]), np.array([0.0]))[0])
    gN0 = G * 1e10 * MSUN / (rt0 * MPC) ** 2
    meff = 1e10 * float(field(np.array([gN0]))[0]) / gN0
    P(f'known answer: the tidal radius at 1 Mpc from a point host of 1e14 solar masses, for a member of 1e10: {rt0 * 1e3:.2f} kpc, '
      f'with the boosted mass {meff:.3e} within it, against d (m_eff / 3M)^(1/3) = {1e3 * (meff / 3e14) ** (1 / 3):.2f} kpc')
    assert abs(rt0 / (meff / 3e14) ** (1 / 3) - 1.0) < 1e-5
    # known answer: a satellite's boosted field adds nothing to a sphere that holds the whole of it
    Mg = 1e10 * (1.0 - np.minimum(1.0, (DGRID / 0.1) ** 3))
    prof = phantom(Mg)
    a = np.einsum('xrd,d->xr', inside(DGRID, np.array([0.5]), np.array([0.3, 0.55, 2.0])), np.diff(prof, prepend=0.0))[0]
    P(f'known answer: a member of 1e10 with its edge at 0.1 Mpc, 0.5 Mpc from the centre, its boosted field peaking at {prof.max():.2e} '
      f'solar masses: its phantom within 0.3, 0.55 and 2 Mpc of the centre {a[0]:.1e}, {a[1]:.2e} and {a[2]:.1e}')
    assert abs(a[0]) < 1e-6 * 1e10 and abs(a[2]) < 1e-6 * 1e10 and a[1] > 0

    # ------------------------------------------------------------------ the groups
    gr = dmp.load_groups()
    r = gal.R_GRID
    bins = sorted(((b, m) for b, m in gr['models'].items() if not b.startswith('_') and m['in_range']), key=lambda t: t[1]['M500c_single'])
    prep = {}
    for bname, m in bins:
        b, halo = gs.halo_dict(m['M200m_single'], m['z'], m['Mc'], bname, m['Mstar_tot'])
        bar = gs.grp.baryons(b, fgas=1.0, fstar=1.0, trunc='r200c')
        Mn = np.asarray(halo.mass(r), float)
        Mb200 = float(np.interp(b['r200c'], r, bar['M']))
        prep[bname] = dict(R=np.array(m['R']), d=np.array(m['esd']), err=np.array(m['err']), two=np.array(m['esd_standard_two']),
                           Mb=np.asarray(bar['M'], float), shape=Mn / float(np.interp(b['r200c'], r, Mn)) * Mb200, b=b,
                           sat=max(m['Mstar_tot'] - m['Mc'], 0.0), gas=np.maximum(np.asarray(bar['gas'], float), 1e-30))
    names = [b for b, _ in bins]

    def chi_one(n, M):
        p = prep[n]
        return float(np.sum(((p['d'] - (lc.esd_from_mass(p['R'], r, M) / 1e12 + p['two'])) / p['err']) ** 2))

    b0 = minimize_scalar(lambda k: sum(chi_one(n, prep[n]['Mb'] + k * prep[n]['shape']) for n in names), bounds=(0.0, 20.0), method='bounded')
    P(f"known answer: the groups, the law off with the halo's shape continued: {b0.fun:.1f} at {b0.x:.2f} (63.5 at 6.59)")
    assert abs(b0.fun - 63.5) < 0.5 and abs(b0.x - 6.59) < 0.05
    rr_g = np.geomspace(1e-3, 10.0, 60)

    def group_model(n, k, drive, edge=1.0, stars_only=False, bracket=False):
        p = prep[n]
        Mdark = k * p['shape']
        Mtot = p['Mb'] + Mdark
        if drive == 'off':
            return Mtot, 0.0, None
        brk = np.maximum(p['Mb'] - Mdark / COSMIC, 0.0)
        core_fn = lambda d: np.interp(d, r, brk)
        rest_fn = lambda d: np.interp(d, r, Mtot - brk)
        msys_fn = lambda d: np.interp(d, r, Mtot)
        short = (lambda d: density(r, Mdark, d) / COSMIC - density(r, p['gas'], d)) if bracket else None
        ph, _ = system(rr_g, core_fn, rest_fn, msys_fn, p['sat'], p['b']['rs'], p['b']['r200c'], p['b']['r200c'], drive, edge, stars_only,
                       short)
        model = Mtot + np.interp(r, rr_g, ph, left=0.0, right=ph[-1])
        r2 = p['b']['r200c']
        ext = float(r[np.nonzero(brk > 0)[0][-1]]) if np.any(brk > 0) else 0.0
        return model, float(np.interp(r2, rr_g, ph) / np.interp(r2, r, p['Mb'])), ext

    P('')
    P('1. The six validated group stacks, 72 points. Each cell: chi2 at the proportion, and in parentheses the phantom mass of the')
    P("   core and the members within r200c over the baryons there, the median over the stacks")
    P(f"   {'':34s}" + ''.join(f'{f"proportion {k:.2f}":>20s}' for k in PROPORTIONS))
    ext_g = {}
    for drive in ('off', 'whole', 'gathered'):
        cells = []
        for k in PROPORTIONS:
            out = {n: group_model(n, k, drive) for n in names}
            cells.append((sum(chi_one(n, out[n][0]) for n in names), float(np.median([out[n][1] for n in names]))))
            if drive != 'off':
                ext_g[(drive, k)] = [out[n][2] for n in names]
        lab = {'off': 'the law off', 'whole': 'the drive on the whole field', 'gathered': 'the drive on gathered mass'}[drive]
        P(f'   {lab:34s}' + ''.join(f'{f"{c:7.1f} ({q:+.3f})":>20s}' for c, q in cells))
    P('   the gathered core of Eq. (6) ends at ' + '; '.join(f'proportion {k:.2f}: ' + ', '.join(f'{1e3 * e:.0f}' for e in ext_g[('whole', k)]) + ' kpc' for k in PROPORTIONS))
    for drive in ('whole', 'gathered'):
        bx = minimize_scalar(lambda k: sum(chi_one(n, group_model(n, k, drive)[0]) for n in names), bounds=(4.0, 9.0), method='bounded',
                             options={'xatol': 0.01})
        P(f"   the best proportion under the drive on {'the whole field' if drive == 'whole' else 'gathered mass'}: {bx.x:.2f} at {bx.fun:.1f}")

    # ------------------------------------------------------------------ the clusters
    cl = dmp.load_clusters()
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
        stars = np.minimum(1e12 + max(mstar - 1e12, 0.0) * mm(rr / rs) / mm(rr[-1] / rs), Mb)      # as proportion_by_system.py
        cprep.append(dict(rr=rr, X=X, Mobs=Mobs, Mb=Mb, halo=Mn / Mn[-1] * Mb[-1], name=c['name'], rs=rs, r200=r200,
                          r500=c['r500'], sat=max(mstar - 1e12, 0.0), gas=np.maximum(Mb - stars, 1e-30)))

    def crms(models):
        return float(np.median([np.sqrt(np.mean(np.log10(mo / p['Mobs']) ** 2)) for mo, p in zip(models, cprep)]))

    c0 = minimize_scalar(lambda k: crms([p['Mb'] + k * p['halo'] for p in cprep]), bounds=(0.0, 20.0), method='bounded')
    P('')
    P(f'known answer: the clusters, the law off: {c0.fun:.3f} dex at {c0.x:.2f} (0.050 dex at 6.57)')
    assert abs(c0.fun - 0.050) < 0.003

    def cluster_model(p, k, drive, edge=1.0, stars_only=False, bracket=False):
        Mdark = k * p['halo']
        Mtot = p['Mb'] + Mdark
        if drive == 'off':
            return Mtot, 0.0, None
        brk = np.maximum(p['Mb'] - Mdark / COSMIC, 0.0)
        core_fn = lambda d: np.interp(d, p['rr'], brk, left=0.0, right=0.0)
        rest_fn = lambda d: loglog(d, p['rr'], p['Mobs']) - core_fn(d)
        msys_fn = lambda d: loglog(d, p['rr'], p['Mobs'])
        short = (lambda d: density(p['rr'], Mdark, d) / COSMIC - density(p['rr'], p['gas'], d)) if bracket else None
        ph, es = system(p['rr'], core_fn, rest_fn, msys_fn, p['sat'], p['rs'], p['r500'], p['r200'], drive, edge, stars_only, short)
        xs = np.geomspace(0.01, p['r200'], NX)
        efld = [float(np.interp(q * p['r500'], xs, es)) / A0 for q in (0.5, 1.0)]
        return Mtot + ph, float(ph[-1] / p['Mb'][-1]), efld

    P('2. The seven clusters: the median rms of log10(predicted over hydrostatic mass) at 0.05 to 1 r500, and in parentheses the')
    P("   phantom mass of the core and the members within r500 over the baryons there, the median over the clusters")
    P(f"   {'':34s}" + ''.join(f'{f"proportion {k:.2f}":>20s}' for k in PROPORTIONS))
    efields = {}
    for drive in ('off', 'whole', 'gathered'):
        cells = []
        for k in PROPORTIONS:
            out = [cluster_model(p, k, drive) for p in cprep]
            cells.append((crms([o[0] for o in out]), float(np.median([o[1] for o in out]))))
            if drive != 'off':
                efields[(drive, k)] = np.median(np.array([o[2] for o in out]), axis=0)
        lab = {'off': 'the law off', 'whole': 'the drive on the whole field', 'gathered': 'the drive on gathered mass'}[drive]
        P(f'   {lab:34s}' + ''.join(f'{f"{c:.3f} ({q:+.3f})":>20s}' for c, q in cells))
    # the boosts' share of the predicted mass in the cores, where the hydrostatic profiles begin
    for drive in ('whole', 'gathered'):
        sh = []
        for p in cprep:
            Mp, _, _ = cluster_model(p, 6.57, drive)
            ph = Mp - (p['Mb'] + 6.57 * p['halo'])
            sh.append([float(np.interp(q * p['r500'], p['rr'], ph / Mp)) for q in (0.05, 0.1)])
        sh = np.array(sh)
        lab = 'the whole field' if drive == 'whole' else 'gathered mass'
        P(f'   the boosts of the core and the members over the predicted mass at 0.05 and 0.1 r500, proportion 6.57, the drive on '
          f'{lab}: median {np.median(sh[:, 0]):.4f} and {np.median(sh[:, 1]):.4f}, largest {sh[:, 0].max():.4f} and {sh[:, 1].max():.4f}')
    # the median over the clusters is not smooth in the proportion, so the best proportion is found on a grid
    kgrid = np.round(np.arange(6.30, 6.91, 0.03), 2)
    for drive in ('off', 'whole', 'gathered'):
        v, kb = min((crms([cluster_model(p, k, drive)[0] for p in cprep]), k) for k in kgrid)
        lab = 'the law off' if drive == 'off' else f"the drive on {'the whole field' if drive == 'whole' else 'gathered mass'}"
        P(f'   the best proportion on a grid of 0.03 from 6.30 to 6.90, {lab}: {kb:.2f} at {v:.3f} dex')

    P('')
    P("3. The further field in a member's drive at 0.5 and 1 r500 of the clusters, in units of the law's scale, the median over the")
    P('   clusters (the hydrostatic field there is ' + ', '.join(f'{np.median([p["X"][i] for p in cprep]):.3f}' for i in (4, 6)) + ')')
    for k in PROPORTIONS:
        P(f"   proportion {k:.2f}: the drive on the whole field {efields[('whole', k)][0]:.4f} and {efields[('whole', k)][1]:.4f}; "
          f"the drive on gathered mass {efields[('gathered', k)][0]:.5f} and {efields[('gathered', k)][1]:.5f}")

    P('')
    P("4. The edge at other radii, at the proportions that the law off fits: chi2 of the groups at 6.59 and the clusters' rms at 6.57")
    variants = (('the radius of the stars alone, m_eff = m', 1.0, True, False), ('the tidal radius', 1.0, False, False),
                ('2 times the tidal radius', 2.0, False, False), ('4 times the tidal radius', 4.0, False, False),
                ('where Eq. (6) taken about the member closes', 1.0, False, True))
    for lab, edge, so, br in variants:
        cells = []
        for drive in ('whole', 'gathered'):
            g_ = sum(chi_one(n, group_model(n, 6.59, drive, edge, so, br)[0]) for n in names)
            c_ = crms([cluster_model(p, 6.57, drive, edge, so, br)[0] for p in cprep])
            cells.append(f'{g_:6.1f} and {c_:.3f} dex')
        P(f'   {lab:44s} the whole field: {cells[0]};  gathered mass: {cells[1]}')
    P('   the law off: ' + f"{sum(chi_one(n, prep[n]['Mb'] + 6.59 * prep[n]['shape']) for n in names):.1f} and "
      + f"{crms([p['Mb'] + 6.57 * p['halo'] for p in cprep]):.3f} dex")
    P(f'   The same at the cosmic proportion, the groups and the clusters at {COSMIC:.2f}:')
    for lab, edge, so, br in variants[1:2] + variants[4:]:
        cells = []
        for drive in ('whole', 'gathered'):
            g_ = sum(chi_one(n, group_model(n, COSMIC, drive, edge, so, br)[0]) for n in names)
            c_ = crms([cluster_model(p, COSMIC, drive, edge, so, br)[0] for p in cprep])
            cells.append(f'{g_:6.1f} and {c_:.3f} dex')
        P(f'   {lab:44s} the whole field: {cells[0]};  gathered mass: {cells[1]}')
    P('   the law off: ' + f"{sum(chi_one(n, prep[n]['Mb'] + COSMIC * prep[n]['shape']) for n in names):.1f} and "
      + f"{crms([p['Mb'] + COSMIC * p['halo'] for p in cprep]):.3f} dex")
    kg = np.round(np.arange(5.6, 7.01, 0.2), 2)
    for drive in ('whole', 'gathered'):
        vals = [(sum(chi_one(n, group_model(n, k, drive, bracket=True)[0]) for n in names), k) for k in kg]
        v, kb = min(vals)
        P(f"   the groups with the edge where Eq. (6) closes, the drive on {'the whole field' if drive == 'whole' else 'gathered mass'}, "
          f'on a grid of 0.2 from 5.6 to 7.0: best {kb:.1f} at {v:.1f}; ' + ', '.join(f'{k:.1f}: {c:.1f}' for c, k in vals))
    # the two edges of a member of 3e10 solar masses halfway to r200c (groups) or r500 (clusters)
    m0 = 3e10
    for k in (COSMIC, 6.59):
        rows = []
        for n in names:
            p = prep[n]
            x = 0.5 * p['b']['r200c']
            Mtot = p['Mb'] + k * p['shape']
            msys = float(np.interp(x, r, Mtot))
            sl = float(np.interp(np.log(x), np.log(r), np.gradient(np.log(Mtot), np.log(r))))
            ew = math.hypot(G * msys * MSUN / (x * MPC) ** 2, E_AMB)
            rt_w = float(tidal(m0, np.array([ew]), np.array([x]), np.array([msys]), np.array([sl]))[0])
            rt_g = float(tidal(m0, np.array([0.0]), np.array([x]), np.array([msys]), np.array([sl]))[0])
            sh = float(density(r, k * p['shape'], np.array([x]))[0] / COSMIC - density(r, p['gas'], np.array([x]))[0])
            re_ = (3.0 * m0 / (4.0 * math.pi * max(sh, 1e-30))) ** (1.0 / 3.0)
            rows.append((rt_w, rt_g, re_))
        v = np.median(np.array(rows), axis=0) * 1e3
        P(f'   a member of 3e10 solar masses at 0.5 r200c of the groups, proportion {k:.2f}: the tidal radius {v[0]:.0f} kpc under the whole field '
          f'and {v[1]:.0f} kpc under gathered mass; Eq. (6) about it closes at {v[2]:.0f} kpc (medians over the stacks)')

    # ------------------------------------------------------------------ the ultra-diffuse galaxies
    P('')
    P('5. An ultra-diffuse galaxy of baryonic mass M, half of it within R, at 0.5 and 1 r500 of each cluster with its own tidal edge.')
    P("   Its field at R is G M_step / R^2 + l G M_g / R^2, with M_g = M/2 - M (R / r_t)^3 and M_step the system's mean density times the")
    P('   volume. Each cell: the dispersion over the isolated prediction, the median over the clusters, at 0.5 / 1 r500, with the')
    P('   further field of part 3 at the proportion 6.59 for the drive on gathered mass')
    eg = efields.get(('gathered', 6.59))
    if eg is None:
        # with MEMBERS_PROPORTIONS the fitted proportion may not be among the parts' proportions
        eg = np.median(np.array([cluster_model(p, 6.59, 'gathered')[2] for p in cprep]), axis=0)

    def udg(Mtot_b, Rk, p, q, drive):
        dpos = q * p['r500']
        msys = float(loglog(np.array([dpos]), p['rr'], p['Mobs'])[0])
        s = float(np.gradient(np.log(p['Mobs']), np.log(p['rr']))[np.argmin(abs(p['rr'] - dpos))])
        e = math.hypot(float(np.interp(dpos, p['rr'], p['X'])) * A0, E_AMB) if drive == 'whole' else eg[0 if q < 0.75 else 1] * A0
        rt = float(tidal(Mtot_b, np.array([e]), np.array([dpos]), np.array([msys]), np.array([s]))[0])
        R = Rk / 1e3
        Mg = max(Mtot_b / 2 - Mtot_b * (R / rt) ** 3, 0.0)
        Mstep = s * msys * (R / dpos) ** 3 / 3.0
        gN = G * Mg * MSUN / (R * MPC) ** 2
        gstep = G * Mstep * MSUN / (R * MPC) ** 2
        g = float(field(np.array([gN]), gstep, e)[0]) + gstep
        gi = float(field(np.array([G * Mtot_b / 2 * MSUN / (R * MPC) ** 2]))[0])
        return math.sqrt(g / gi), rt

    for logM in (8.0, 8.5, 9.0):
        for Rk in (2.0, 4.0, 6.0):
            row = f'   M = 10^{logM:.1f} solar masses, R = {Rk:.0f} kpc:'
            for drive in ('whole', 'gathered'):
                v = [[udg(10 ** logM, Rk, p, q, drive) for p in cprep] for q in (0.5, 1.0)]
                rat = [float(np.median([x[0] for x in vq])) for vq in v]
                rts = [float(np.median([x[1] for x in vq])) * 1e3 for vq in v]
                row += f"  {'the whole field' if drive == 'whole' else 'gathered mass'} {rat[0]:.2f} / {rat[1]:.2f} (edge {rts[0]:.0f} / {rts[1]:.0f} kpc);"
            P(row.rstrip(';'))
    with open(OUTFILE, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
