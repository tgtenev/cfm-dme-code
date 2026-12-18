r"""The isolated lens samples under the rule of gathered mass: Paper II §3.2, Appendix B (Table B1), Figures 1 and 2.

The rule. The law boosts the field of gathered mass, and the field of gathered mass alone drives it (Paper II §2.2). A
lens's stars and cold gas were drawn from a region round it, so the gathered mass round a lens is the lens less the
baryons that the region lost. With dep(<r) = M_gal min(1, (r / r_e)^3) the baryons that a uniform loss inside the edge
r_e removes (Paper II Eq. 7),

    M(<r) = nu [M_gal - dep(<r)] + surr(<r),

where nu follows the law in the lens's ambient field and surr holds the dark sessile mass under its cap and the baryons
round the lens in the cosmic proportion to it, both unboosted and undiminished (lens_model.comps_of). The loss enters
once, in the gathered mass, so the form returns the mass present where nu is one. The boosted field ends at the edge.
The stack gives each lens its own ambient field, distributed as the magnitude of a Gaussian random field: 41 shares of
a Maxwell distribution about the median, 4.05e-5 a_MOND (1.2e-10 m/s^2), the web's own ambient field at redshift 0.2
under the rule's drive on the halo model's extended grid of ambient fields (Paper II §3.1 and Appendix A). The stretch
has no cap.

The edges (the rows of Table B1):
    bind:s    s times the binding radius, the largest radius at which the gradient of the lens's boosted field, with the
              unboosted mass round it, exceeds the square of the expansion rate at redshift 0.2 (Eq. 8), evaluated
              before the loss and for each lens of the stack in its own ambient field; bind:1 is the adopted edge;
    lag:s     s times the Lagrangian radius of the halo that the stellar-to-halo relation gives the lens, the radius of
              the sphere that holds that halo's mass at the mean matter density;
    bar:1     the sphere that holds the lens's baryons at the mean baryon density, the smallest edge possible;
    none      no loss and no end of the boost;
    abrupt    no loss, with the boost ended abruptly at the binding radius (spread over the stack by 0.12 in its
              logarithm, lens_model.ended).
The standard halo of each lens, with mean relations, is given beside them, with every lens a central and with the
satellites of the catalogue: those satellites keep their own halos, or their stars alone, and sit in the standard
halos of their hosts with the hosts' bias.

The other rows, each at the adopted edge.
    The sources. A share of the mass round a lens inside its edge moves from the unboosted part into the law's source,
    which the rule excludes: the dark sessile mass (dark:s) or the baryons that are not the lens's own (gas:s). The
    field of that share ends at the edge (Paper II §3.2: 5.3 and 2.15 times the published profiles beyond 0.3 Mpc).
    The other drive. The drive on the whole field, with its ambient field of 0.0100 a_MOND (law_common.E_WHOLE_FIELD).
    The turnaround sphere. Dark sessile mass at the density of turnaround, a uniform sphere to twice r_200 that holds
    the share q of the region's dark mass, (1 - f_b) q M_200c, unboosted, added to the mass round the lens. It is
    computed with every lens a central, against the published profiles and against those divided by 1.3 beyond 0.3
    Mpc for the isolation.
    The shifts. A common shift of the lenses' baryonic masses in dex, each lens keeping its halo (Paper II §3.2: +0.10
    dex for Brouwer et al., -0.10 dex for Mistele et al.).
gas_departures.py adds the rows of Table B2 (def:d, exc:x, wloss), which lens() computes as well.

The samples.
    brouwer     the four bins of Brouwer et al. (2021), isolated with photometric redshifts, 60 points with their
                covariance (galaxies.read_brouwer_fig3);
    gama        their GAMA lenses, isolated with spectroscopic redshifts, 15 points of their Figure 4, for an assumed
                mass of 10^10.6 solar masses at the radius of each point's baryonic acceleration;
    mistele     the three photometric bins of Mistele et al. (2024) below the mass threshold, 42 bins with independent
                errors, the surface densities recovered from their velocities (mistele_lenses.invert);
    wide-gama   the GAMA lenses of Mistele et al., isolated with spectroscopic redshifts, one wide bin of 15 radii,
                with the lens's mass fitted to the eight bins inside 0.3 Mpc;
    wide-all    their photometric lenses in the same wide bin;
    all         all the KiDS-bright lenses of Brouwer et al., with no isolation (their Fig. A.4), 60 points.
The satellites that each isolation admits come from the catalogue of satellites of Appendix C (satellite_hosts.py),
whose hosts are under the same drive as the lenses, with an eighth, 0.18 and a quarter of the subhalos kept; the
columns give the share kept. A satellite's lens mass is that of a central of its mass; its host's mean mass round it
is the catalogue's, and the mass round the host scales with the hosts' bias over the centrals'.

Inputs, under the data folder given as the first argument (default data/ at the repository root):
    brouwer2021-rar/extracted/                       the release of Brouwer et al. (2021): Figure 3, Figure 4
                                                     (GAMA), Figure A.4 (all lenses) and their covariances
    mistele2024-lensing-vc-2026-11-27/table1.tsv     Table 1 of Mistele et al. (2024)
and the catalogues of satellites in the run boxes, runs/boxes/satellites-z0.2-L300-N384-s1-thin<share>[-mistele]-
<drive>.npz, which satellite_hosts.py writes.
Outputs: lenses/lens_stacks-<sample>-results.txt and, except for the sample all, lens_stacks-<sample>-figdata.json
(the radii, the data and their errors, the lenses' masses and their three radii of Figure 1, and the lensing circular
velocity of the curves of Figure 2: the adopted edge with every lens a central and with each share of satellites kept,
the sphere of the baryons, no end, the abrupt end and the standard halo, passed through the estimator of Mistele et al.
for their samples).
Commands, from the repository root, after satellite_hosts.py (ten to seventy minutes each):
    python -I -B lenses/lens_stacks.py data brouwer
and likewise gama, mistele, wide-gama, wide-all and all.
Option: the environment variable DRIVE=whole puts every row under the drive on the whole field, at its ambient field
of 0.0100 a_MOND, with the catalogues whose hosts are under that drive; its row of the other drive is then the rule's
drive. No deposited output comes from it directly; lens_stacks_drives.py runs it. Needs numpy, scipy, astropy and
camb.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8')
import lens_model as lm  # noqa: E402
import mistele_lenses as ml  # noqa: E402
import numpy as np  # noqa: E402

lc, gal, bnd = lm.lc, lm.gal, lm.bnd
import samples as smp  # noqa: E402
import runs  # noqa: E402

R, NSHARE = lm.R, lm.NSHARE
RM = R * lc.MPC
DRIVE = os.environ.get('DRIVE', 'gathered')
assert DRIVE in ('gathered', 'whole'), 'DRIVE is gathered (the rule\'s drive, the default) or whole'
GATHERED = DRIVE == 'gathered'
E_GATHERED = 4.05e-5                     # a_MOND, the web's own ambient field at redshift 0.2 under the rule's drive
E_WHOLE = lm.E_WHOLE                     # a_MOND, the ambient field of the drive on the whole field, 0.0100
BOXES = os.path.join(runs.RUNS, 'boxes')
CATALOGUE = 'z0.2-L300-N384-s1'          # the box of the catalogue of satellites: redshift, side, cells, seed
PHOT = 'photometric, neighbours above 10^10'
SPEC_SEL = 'spectroscopic, neighbours above 10^10'
THINS = (None, 0.125, 0.18, 0.25)
RECORD = ('bind', 1.0)                   # the adopted edge: the binding radius
EDGES = ((('bind', 1.0), 'the binding radius, the adopted edge'),
         (('bind', 0.75), '0.75 binding radii'),
         (('bind', 1.25), '1.25 binding radii'),
         (('lag', 1.0), 'one Lagrangian radius'),
         (('lag', 0.75), '0.75 Lagrangian radii'),
         (('lag', 1.5), '1.5 Lagrangian radii'),
         (('lag', 2.0), '2 Lagrangian radii'),
         (('bar', 1.0), 'the sphere of the lens\'s baryons at the mean baryon density'),
         (('none', 0.0), 'no loss and no end of the boost'),
         (('abrupt', 1.0), 'no loss, the boost ended abruptly at the binding radius'))
# a share of the mass round a lens in the law's source, with the adopted edge: the dark sessile mass or the baryons
# that are not the lens's own, which the rule leaves unboosted
SOURCES = ((('dark', 1.0), 'all the dark sessile mass round the lens in the source'),
           (('dark', 0.03), 'a share of 0.03 of that dark sessile mass in the source'),
           (('gas', 1.0), 'all the baryons round the lens in the source'),
           (('gas', 0.3), 'a share of 0.3 of those baryons in the source'),
           (('gas', 0.1), 'a share of 0.1 of those baryons in the source'))
STANDARD_SATS = ((('std', 1.0), 'the standard halo, satellites with their own halos'),
                 (('std', 0.0), 'the standard halo, satellites with their stars alone'))
TURNAROUND = ((('ta', 0.5), 'a sphere to 2 r_200 with half the region\'s dark mass'),
              (('ta', 1.0), 'a sphere to 2 r_200 with all the region\'s dark mass'))
SHIFTS = dict(brouwer=(0.05, 0.1, 0.15, 0.2), mistele=(-0.1, -0.05, 0.05))
MISTELE_BINS = ((0, 10.10), (1, 10.66), (2, 10.96))
# chi2 with every lens a central at one Lagrangian radius and at the binding radius under DRIVE=whole, as this script
# gives them; under that drive it checks them
KNOWN_WHOLE = dict(brouwer=(269.9, 264.3), gama=(23.2, 21.0), mistele=(54.7, 53.3))
SAMPLES = ('brouwer', 'gama', 'mistele', 'wide-gama', 'wide-all', 'all')
KPC = lc.MPC / 1000.0


def catalogue_path(thin, tag, drive=DRIVE):
    """The catalogue of satellites with the share thin of the subhalos kept, the isolation of Brouwer et al. (tag '')
    or of Mistele et al. (tag '-mistele'), its hosts under the drive."""
    return os.path.join(BOXES, f'satellites-{CATALOGUE}-thin{thin:g}{tag}-{drive}.npz')


def column(t):
    """The label of a column of satellites: 'none', the share kept, or a catalogue's name."""
    return 'none' if t is None else (t if isinstance(t, str) else f'{t:g}')


class Variant:
    """The settings of a run of main(). The defaults give lens_stacks-<sample>-results.txt and its figure data; the
    scripts that run this one (lens_stacks_measured_shares.py, lens_stacks_drives.py, gas_departures.py) change them."""
    title = 'under the rule of gathered mass (lens_stacks.py)'
    catalogues = {}               # extra columns: name -> {tag: path}, read by load()
    edges = EDGES
    standard_sats = STANDARD_SATS
    sources = SOURCES
    other_drive = True
    turnaround = TURNAROUND
    shifts = SHIFTS
    offsets = {}                  # sample -> ((label, shifts of each lens in dex), ...), rows after the shifts
    figdata = True

    def results(self, sample):
        return os.path.join(HERE, f'lens_stacks-{sample}-results.txt')

    def load(self, t, tag, path):
        return np.load(path)

    def preamble(self, P, sample):
        pass

    def check(self, sample, grid, P):
        pass

    def check_shift(self, sample, dm, row, P):
        pass

    def closing(self, L, base, lens):
        pass


def mock_terms(mock, sel, bins):
    """The satellites' share among the selected lenses of the given bins, the share of them in hosts below the mass
    threshold, the hosts' mean mass round a satellite on R, the bias of the hosts over that of the centrals, and the
    hosts' mean mass round a satellite with every host given its standard halo."""
    n, p_b, host, bias, nfw = [], [], [], [], []
    for b in bins:
        key = f'{sel}|bin{b}'
        if f'{key}|n' not in mock.files:
            continue
        n.append(np.asarray(mock[f'{key}|n'], float))
        p_b.append(float(mock[f'{key}|f_law']))
        host.append(p_b[-1] * mock[f'{key}|host_law'] + (1.0 - p_b[-1]) * mock[f'{key}|host_std'])
        bias.append(np.asarray(mock[f'{key}|bias'], float))
        nfw.append(mock[f'{key}|host_nfw'] if f'{key}|host_nfw' in mock.files else None)
    n, p_b, bias = np.array(n), np.array(p_b), np.array(bias)
    if not n.size or n[:, 2].sum() == 0:
        return 0.0, 0.0, np.zeros_like(R), 1.0, np.zeros_like(R)
    ws = n[:, 2] / n[:, 2].sum()
    wc = n[:, 1] / n[:, 1].sum()
    on_R = lambda prof: np.interp(np.log(R), np.log(mock['r_out']), prof, left=0.0, right=prof[-1])
    Hr = on_R(sum(w * h for w, h in zip(ws, host)))
    Hn = None if any(x is None for x in nfw) else on_R(sum(w * h for w, h in zip(ws, nfw)))
    bc, bh = float(wc @ bias[:, 0]), float(ws @ bias[:, 1])
    return float(n[:, 2].sum() / n[:, 0].sum()), float(ws @ p_b), Hr, (bh / bc if bc > 0 else 1.0), Hn


def main(sample, v=None):
    v = v or Variant()
    L = []

    def P(s=''):
        L.append(s)
        print(s, flush=True)

    P(f'The lens sample {sample} {v.title}')
    P(lc.banner())
    P(f'setup: {lc.bg.label()}; {lc.pattern_label()}; '
      + (f"the rule's drive, the drive on the field of gathered mass, its median ambient field {E_GATHERED:g} of 1.2e-10 m/s^2, "
         'no cap on the stretch' if GATHERED
         else f'the drive on the whole field, its median ambient field {E_WHOLE:g} of 1.2e-10 m/s^2')
      + f'; the catalogue of satellites {CATALOGUE}, its hosts under the same drive (satellite_hosts.py)'
      + '; the baryons round a lens that are not its own on the capped pattern; the loss of the region in the gathered '
        "mass alone; a share of the mass round the lens in the law's source inside the edge")
    v.preamble(P, sample)
    kids = smp.Kids()
    lp = kids.lp
    scales = lm.maxwell_scales()
    rho_m = lc.RHO_CRIT0_H2 * lp.h ** 2 * lc.OM                       # comoving, Msun / Mpc^3
    rho_b = lc.RHO_CRIT0_H2 * lp.h ** 2 * lc.OB

    def sphere(M, rho):
        """Radius of the sphere that holds M at the comoving density rho, in physical Mpc at the lens redshift."""
        return (3.0 * M / (4.0 * math.pi * rho)) ** (1.0 / 3.0) / (1.0 + gal.Z_LENS)

    def boosted(M, e):
        """The enclosed mass whose Newtonian field is the law's boost of the field of M in the ambient field e."""
        gN = lc.G * M * lc.MSUN / RM ** 2
        g = lc.internal_boost_unboosted_external(gN, e)
        return g * RM ** 2 / lc.G / lc.MSUN

    cache = {}

    def lens(Mgal, Mh, edge):
        """The stack's enclosed mass of one lens: its boosted part, the unboosted part and the median edge."""
        key = (round(math.log10(Mgal), 6), round(math.log10(Mh), 6), edge)
        if key in cache:
            return cache[key]
        kind, s = edge
        if kind == 'std':
            n1h, n2h, b2h = lc.standard_pattern_mass(R, Mh, gal.Z_LENS, lp, standard=True, f2h=1.0)
            cache[key] = dict(own=Mgal + n1h + n2h + b2h, surr=np.zeros_like(R), Mgal=Mgal, edge=float('nan'),
                              std=True, keep=s, n1h=n1h, two=n2h + b2h)
            return cache[key]
        c = lm.comps_of(Mh, lp)
        b2h = c['f2h'] * lc.FB / ((1.0 - lc.FB) * lc.A_PATTERN)
        dark = c['f1h'] + c['f2h']
        surr = dark + b2h
        # the baryons in the cosmic proportion within R: those that follow the pattern and those of the mean
        pool = b2h + 4.0 * math.pi / 3.0 * rho_b * (1.0 + gal.Z_LENS) ** 3 * R ** 3
        # a share of the mass round the lens in the law's source, a departure of the gas from the cosmic proportion,
        # a loss drawn in proportion to that gas, the other drive, or a turnaround sphere, each at the adopted edge
        extra, added = np.zeros_like(R), np.zeros_like(R)
        depart, weighted, zeros = np.zeros_like(R), False, []
        eamb = E_GATHERED if GATHERED else E_WHOLE
        if kind in ('gas', 'dark'):
            extra = s * (b2h if kind == 'gas' else dark)
            kind, s = RECORD
        elif kind in ('def', 'exc'):
            depart = (-s if kind == 'def' else s) * pool
            kind, s = RECORD
        elif kind == 'wloss':
            weighted = True
            kind, s = RECORD
        elif kind == 'other':
            eamb = E_WHOLE if GATHERED else E_GATHERED
            kind, s = RECORD
        elif kind == 'ta':
            r200 = lc.nfw_params(Mh, gal.Z_LENS)[0]
            added = (1.0 - lc.FB) * s * Mh * np.minimum(1.0, (R / (2.0 * r200)) ** 3)
            kind, s = RECORD
        own, ex_sum, radii = np.zeros_like(R), np.zeros_like(R), []
        full = np.full_like(R, Mgal)
        for sc in scales:
            e = eamb * sc * lc.A_MOND
            rb = None
            if kind in ('bind', 'abrupt'):
                M0 = boosted(full, e)
                rb = bnd.binding_radius(R, M0 + surr, 'H0', gal.Z_LENS)
            rh = {'lag': s * sphere(Mh, rho_m), 'bar': s * sphere(Mgal, rho_b), 'bind': s * rb if rb else None}.get(kind)
            dep = Mgal * np.minimum(1.0, (R / rh) ** 3) if rh else np.zeros_like(R)
            if weighted and rh:
                dep = Mgal * np.minimum(1.0, pool / np.interp(rh, R, pool))
            ex = extra * (R < rh) if rh else extra
            dp = depart * (R < rh) if rh else depart
            if kind == 'abrupt':
                Md = lm.ended(M0, full, R, rb)
            else:
                # a gathered mass below zero is none, Paper II Eq. (6); the shortfall adds its field unboosted
                X = Mgal - dep + dp
                Md = boosted(np.maximum(X, 0.0) + ex, e) + np.minimum(X, 0.0)
                if rh:
                    gone = np.where((X <= 0.0) & (R < rh))[0]
                    zeros.append(float(R[gone[0]]) if gone.size else float(rh))
            own += Md
            ex_sum += ex
            radii.append(rh if rh else (rb if rb else float('nan')))
        # the mass round the lens is unboosted and undiminished; the loss stands in the gathered mass, in own
        rest = surr + added - ex_sum / NSHARE
        cache[key] = dict(own=own / NSHARE, surr=rest, Mgal=Mgal, edge=float(np.median(radii)),
                          zero=float(np.median(zeros)) if zeros else float('nan'),
                          pool_edge=float(np.interp(np.median(radii), R, pool)), pat_edge=float(np.interp(np.median(radii), R, b2h)))
        return cache[key]

    def mass(lp_, terms):
        cen = lp_['own'] + lp_['surr']
        if terms is None:
            return cen
        f, p, H, ratio, Hn = terms
        if lp_.get('std'):
            # the standard model's satellites: their stars, their own halos or none, their hosts' standard halos and
            # the two-halo term with the hosts' bias
            if Hn is None:
                return None
            return (1.0 - f) * cen + f * (lp_['Mgal'] + lp_['keep'] * lp_['n1h'] + Hn + ratio * lp_['two'])
        return (1.0 - f) * cen + f * (lp_['Mgal'] + p * (lp_['own'] - lp_['Mgal']) + H + ratio * lp_['surr'])

    def lens_mass(Mgal, Mh, edge, terms):
        """The stack's enclosed mass of one lens with its satellites."""
        return mass(lens(Mgal, Mh, edge), terms)

    tag = '-mistele' if sample in ('mistele', 'wide-gama', 'wide-all') else ''
    mocks = {}
    for t in THINS + tuple(v.catalogues):
        if t is None:
            mocks[t] = None
            continue
        path = v.catalogues[t][tag] if t in v.catalogues else catalogue_path(t, tag)
        if os.path.exists(path):
            mocks[t] = v.load(t, tag, path)

    sel, est, logM_fit = PHOT, None, None
    if sample == 'brouwer':
        base = list(kids.halos)                                         # (Mgal, Mh) of the four bins
        Rb = [np.asarray(b['R']) for b in kids.bins]
        d = np.concatenate([b['esd'] for b in kids.bins])
        C = np.linalg.inv(kids.Cinv)
        scale = 1e12
        mock_bins = ((1,), (2,), (3,), (4,))
    elif sample == 'all':
        base = list(kids.halos)
        bA, C = lm.read_binned('Fig-A4_RAR-KiDS-all')
        Rb = [np.sqrt(lc.G * Mgal * lc.MSUN / b['x']) / lc.MPC for b, (Mgal, _) in zip(bA, base)]
        d = np.concatenate([b['esd'] for b in bA])
        scale = 1e12
        mock_bins = ((1,), (2,), (3,), (4,))
        sel = 'all'
    elif sample == 'gama':
        Mref = bnd.M_REF
        base = [(Mref, lc.moster_halo(gal.mstar_from_mgal(Mref), gal.Z_LENS))]
        bG, C = lm.read_single('Fig-4-C1_RAR-GAMA-isolated')
        Rb = [np.sqrt(lc.G * Mref * lc.MSUN / b['x']) / lc.MPC for b in bG]
        d = np.concatenate([b['esd'] for b in bG])
        scale = 1e12
        mock_bins = ((2,),)
        sel = SPEC_SEL
    else:
        tab = ml.read_table(os.path.join(gal.DATA, 'mistele2024-lensing-vc-2026-11-27'))
        if sample == 'mistele':
            todo = [('All', col, logM) for col, logM in MISTELE_BINS]
            mock_bins = ((1,), (2,), (3,))
        else:
            todo = [('GAMA (not split by mass)' if sample == 'wide-gama' else 'All (not split by mass)', 0, None)]
            mock_bins = ((1, 2, 3, 4),)
            sel = SPEC_SEL if sample == 'wide-gama' else PHOT
        base, Rb, ds, er, est = [], [], [], [], []
        for key, col, logM in todo:
            rows = [(r_, v_[col]) for r_, v_ in tab[key] if v_[col] is not None]
            Rk = np.array([r_ for r_, _ in rows])
            V, st = (np.array([v_[j] for _, v_ in rows]) for j in range(2))
            Cm, _, _, dsk, var, ok = ml.invert(Rk, V, st)
            assert ok
            Rb.append(Rk / 1000.0)
            ds.append(dsk)
            er.append(np.sqrt(var))
            est.append(dict(C=Cm, V=V, stat=st, Rk=Rk))
            if logM is None:
                # the mass of a wide bin: fitted to the bins inside 0.3 Mpc with the adopted edge, every lens a central
                inner = Rk / 1000.0 <= 0.3
                scan = {}
                for lm_ in ml.SCAN:
                    Mh_ = lc.moster_halo(gal.mstar_from_mgal(10.0 ** lm_), gal.Z_LENS)
                    mo = lc.esd_from_mass(Rk[inner] / 1000.0, R, mass(lens(10.0 ** lm_, Mh_, RECORD), None))
                    scan[lm_] = float(np.sum(((dsk[inner] - mo) / np.sqrt(var[inner])) ** 2))
                logM = min(scan, key=scan.get)
                logM_fit = logM
                P('')
                P('The mass of the wide bin from the bins inside 0.3 Mpc with the adopted edge, chi2 by log10 of the mass: '
                  + ', '.join(f'{lm_:.2f}: {c2:.1f}' for lm_, c2 in scan.items()))
                P(f'mass taken: 10^{logM:.2f} solar masses')
            base.append((10.0 ** logM, lc.moster_halo(gal.mstar_from_mgal(10.0 ** logM), gal.Z_LENS)))
        d = np.concatenate(ds)
        C = np.diag(np.concatenate(er) ** 2)
        scale = 1.0
    Rall = np.concatenate(Rb)
    small, far = Rall <= 0.3, Rall > 0.3
    Ci = np.linalg.inv(C)
    Cf = np.linalg.inv(C[np.ix_(far, far)])
    Cs = np.linalg.inv(C[np.ix_(small, small)])
    # the profiles corrected for the isolation: the data beyond 0.3 Mpc divided by 1.3, their errors likewise
    corr = np.where(far, 1.0 / 1.3, 1.0)
    d_corr = d * corr
    Ci_corr = np.linalg.inv(C * np.outer(corr, corr))

    def model(lenses, t, edge):
        mock = mocks.get(t)
        parts = []
        for rb, (Mgal, Mh), bins in zip(Rb, lenses, mock_bins):
            M = lens_mass(Mgal, Mh, edge, None if mock is None else mock_terms(mock, sel, bins))
            if M is None:
                return None
            parts.append(lc.esd_from_mass(rb, R, M) / scale)
        return np.concatenate(parts)

    def stats(m):
        r = d - m
        a = float((m[far] @ Cf @ d[far]) / (m[far] @ Cf @ m[far]))
        ea = 1.0 / math.sqrt(float(m[far] @ Cf @ m[far]))
        return float(r @ Ci @ r), float(r[small] @ Cs @ r[small]), float(r[far] @ Cf @ r[far]), 1.0 / a, a, ea

    cell = lambda s: '{:7.1f} {:6.1f} {:7.1f}  {:5.3f}'.format(*s[:4]) if s is not None else ' ' * 26 + 'n.a.'
    P('')
    P('The lenses: baryonic mass and halo mass in solar masses; in physical Mpc at the lens redshift the sphere of the baryons,')
    P('the Lagrangian radius and the median binding radius; and the share of the baryons of the Lagrangian sphere that the lens holds')
    for Mgal, Mh in base:
        rb_, rl_ = sphere(Mgal, rho_b), sphere(Mh, rho_m)
        P(f'   10^{math.log10(Mgal):5.2f}  10^{math.log10(Mh):5.2f}   baryons\' sphere {rb_:5.2f}   Lagrangian {rl_:5.2f}   '
          f'binding {lens(Mgal, Mh, ("bind", 1.0))["edge"]:5.2f}   share {(rb_ / rl_) ** 3:5.3f}')
    P('')
    P(f'{d.size} points, {int(small.sum())} inside 0.3 Mpc and {int(far.sum())} beyond it. Each cell: chi2 on every point, inside 0.3 Mpc, beyond it,')
    P('and the model over the data beyond 0.3 Mpc with the amplitude fitted there. Columns: the share of the satellites kept.')
    P(f"{'edge':62s}" + ''.join(f"{column(t):>32s}" for t in mocks))
    grid = {}
    for edge, lab in v.edges:
        for t in mocks:
            grid[(edge, t)] = stats(model(base, t, edge))
        P(f'{lab:62s}' + ''.join(f'{cell(grid[(edge, t)]):>32s}' for t in mocks))
    std = stats(model(base, None, ('std', 0.0)))
    v.check(sample, grid, P)
    P(f"{'the standard halo with mean relations':62s}{cell(std):>32s}")
    for edge, lab in v.standard_sats:
        cells = [None if t is None else model(base, t, edge) for t in mocks]
        P(f'{lab:62s}' + ''.join(f'{cell(None if m is None else stats(m)):>32s}' for m in cells))
    P('')
    P("A share of the mass round the lens in the law's source, with the adopted edge: the cells as above")
    for src, lab in v.sources:
        P(f'{lab:62s}' + ''.join(f'{cell(stats(model(base, t, src))):>32s}' for t in mocks))
    P('')
    if v.other_drive:
        if GATHERED:
            P(f'The drive on the whole field, with no cap and its ambient field of {E_WHOLE:g} in the drive, with the adopted edge: the cells as above')
        else:
            P(f"The rule's drive, the drive on the field of gathered mass, with no cap and an ambient field of {E_GATHERED:g} in the "
              'drive, with the adopted edge: the cells as above')
        other = 'the drive on the whole field' if GATHERED else "the rule's drive"
        P(f'{other:62s}' + ''.join(f"{cell(stats(model(base, t, ('other', 1.0)))):>32s}" for t in mocks))
    P('')
    P('Dark sessile mass at the density of turnaround round each lens, unboosted, every lens a central: chi2 on every point against')
    P('the published profiles and against those divided by 1.3 beyond 0.3 Mpc, and the model over the published data beyond 0.3 Mpc')
    for edge, lab in ((RECORD, 'no sphere, the adopted edge'),) + v.turnaround:
        m = model(base, None, edge)
        r1, r2 = d - m, d_corr - m
        P(f'{lab:62s}   {float(r1 @ Ci @ r1):7.1f}   {float(r2 @ Ci_corr @ r2):7.1f}   {stats(m)[3]:5.3f}')
    s0 = grid[(RECORD, None)]
    P('')
    P(f'the data over the model beyond 0.3 Mpc, the adopted edge, every lens a central: {s0[4]:.2f} +- {s0[5]:.2f}')
    if not GATHERED and sample in KNOWN_WHOLE and (('lag', 1.0), None) in grid:
        got = (grid[(('lag', 1.0), None)][0], grid[(('bind', 1.0), None)][0])
        assert all(abs(a - b) < 0.6 for a, b in zip(got, KNOWN_WHOLE[sample])), (got, KNOWN_WHOLE[sample])
        P(f'Known answers returned with every lens a central: {got[0]:.1f} at one Lagrangian radius and {got[1]:.1f} at the binding radius.')

    # the points beyond each lens's adopted edge
    edges = [lens(Mgal, Mh, RECORD)['edge'] for Mgal, Mh in base]
    out = np.concatenate([rb > e for rb, e in zip(Rb, edges)])
    if out.sum() >= 2:
        Co = np.linalg.inv(C[np.ix_(out, out)])
        P('')
        P(f'The {int(out.sum())} points beyond the adopted edge of their lens: the model over the data there, by the share of the satellites kept')
        for t in mocks:
            m = model(base, t, RECORD)
            a = float((m[out] @ Co @ d[out]) / (m[out] @ Co @ m[out]))
            P(f"   {column(t):>6s}   {1.0 / a:5.2f}")

    if sample in v.shifts:
        P('')
        P('A common shift of the lenses\' baryonic masses, in dex, with the halo of each lens kept: the cells as above, the adopted edge')
        P(f"{'shift':62s}" + ''.join(f"{column(t):>32s}" for t in mocks))
        P(f"{'none':62s}" + ''.join(f'{cell(grid[(RECORD, t)]):>32s}' for t in mocks))
        for dm in v.shifts[sample]:
            moved = [(Mgal * 10.0 ** dm, Mh) for Mgal, Mh in base]
            row = {t: stats(model(moved, t, RECORD)) for t in mocks}
            v.check_shift(sample, dm, row, P)
            P(f'{dm:+.2f}'.ljust(62) + ''.join(f'{cell(row[t]):>32s}' for t in mocks))
        for lab, offs in v.offsets.get(sample, ()):
            moved = [(Mgal * 10.0 ** o, Mh) for (Mgal, Mh), o in zip(base, offs)]
            row = {t: stats(model(moved, t, RECORD)) for t in mocks}
            P(lab.ljust(62) + ''.join(f'{cell(row[t]):>32s}' for t in mocks))

    v.closing(L, base, lens)
    if v.figdata and sample != 'all':
        fd = dict(sample=sample, catalogue=CATALOGUE, R=[np.asarray(rb).tolist() for rb in Rb], data=np.asarray(d).tolist(),
                  err=np.sqrt(np.diag(C)).tolist(), logMgal=[math.log10(Mgal) for Mgal, _ in base],
                  logMh=[math.log10(Mh) for _, Mh in base], lagrangian=[sphere(Mh, rho_m) for _, Mh in base],
                  binding=[lens(Mgal, Mh, ('bind', 1.0))['edge'] for Mgal, Mh in base],
                  baryons_sphere=[sphere(Mgal, rho_b) for Mgal, _ in base], logM_fit=logM_fit)
        curves = (('adopted edge', RECORD, None), ('satellites 0.125', RECORD, 0.125), ('satellites 0.18', RECORD, 0.18),
                  ('satellites 0.25', RECORD, 0.25), ('baryons sphere', ('bar', 1.0), None), ('no end', ('none', 0.0), None),
                  ('abrupt', ('abrupt', 1.0), None), ('standard', ('std', 0.0), None))
        if est is None:
            R_fine = np.geomspace(0.03, 3.0, 121)
            fd['R_fine'] = R_fine.tolist()
            fd['vc'] = {}
            for name, edge, t in curves:
                mock = mocks.get(t)
                if t is not None and mock is None:
                    continue
                fd['vc'][name] = [gal.vcirc(lc.esd_from_mass(R_fine, R, lens_mass(Mgal, Mh, edge, None if mock is None else mock_terms(mock, sel, bins))) / scale,
                                            R_fine).tolist() for (Mgal, Mh), bins in zip(base, mock_bins)]
        else:
            # the circular velocity of each model, passed through the estimator of the measurement
            fd['Vc'], fd['stat'] = [e_['V'].tolist() for e_ in est], [e_['stat'].tolist() for e_ in est]
            fd['models_Vc'] = {}
            for name, edge, t in curves:
                mock = mocks.get(t)
                if t is not None and mock is None:
                    continue
                rows = []
                for e_, (Mgal, Mh), bins in zip(est, base, mock_bins):
                    mo = lc.esd_from_mass(e_['Rk'] / 1000.0, R, lens_mass(Mgal, Mh, edge, None if mock is None else mock_terms(mock, sel, bins)))
                    gm = e_['C'] @ mo * 4.0 * bnd.GSI
                    rows.append((np.sqrt(np.maximum(gm, 0.0) * e_['Rk'] * KPC) / 1e3).tolist())
                fd['models_Vc'][name] = rows
        with open(os.path.join(HERE, f'lens_stacks-{sample}-figdata.json'), 'w', encoding='utf-8', newline='\n') as f:
            json.dump(fd, f)
    with open(v.results(sample), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    if len(sys.argv) < 3 or sys.argv[2] not in SAMPLES:
        raise SystemExit('usage: lens_stacks.py <data> ' + '|'.join(SAMPLES))
    main(sys.argv[2])
