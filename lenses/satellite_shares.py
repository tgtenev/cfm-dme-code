r"""The share of satellites among the lenses that the isolation criteria of the lens papers call isolated, measured on
the GAMA groups.

Paper II §3.2 fits the stacked lensing of lenses isolated with photometric redshifts by Brouwer et al. (2021) (no
neighbour with more than a tenth of the lens's stellar mass within 3 Mpc) and by Mistele et al. (2024) (within 4 Mpc).
Its share of satellites among those lenses comes from a catalogue of the model's own bodies (satellite_hosts.py, on
satellite_catalogue.py): with an eighth to a quarter of the subhalos kept, 5 to 18 percent of the photometrically
isolated lenses are satellites (5 to 17 within 4 Mpc), none on true positions and 2 to 4 percent in redshift space,
with 0.33 to 0.37 of the lenses of 10^10 to 10^11 solar masses called isolated. This script measures the same shares on
real galaxies whose satellites are known: the GAMA galaxies of the group catalogue G3C v10 (Robotham et al. 2011),
where a satellite is a member of a group of two or more that is not its central galaxy. It supports Paper II Appendix
C: "On the spectroscopic groups of GAMA the same criterion admits 22 percent of satellites among the isolated lenses
at every mass, or 11 to 14 percent by bin if only hosts of three or more members count. With the photometric errors
emulated, in the catalogue's convention of the sphere, it admits 24 to 26 percent by bin, or 15 to 17 percent" (the
latter from the output -proper), the shares to which satellite_catalogue_measured.py matches its catalogues.

The catalogue. The G3C galaxies of the equatorial regions G09, G12 and G15 (r < 19.8, spectroscopic redshifts). G3C
holds no stellar masses, so each galaxy takes the stellar mass of its KiDS-bright counterpart (Bilicki et al. 2021, matched within 1 arcsec) in the convention of Brouwer et al., rebuilt
as gama_groups.py states, moved from the photometric to the spectroscopic redshift at fixed mass-to-light ratio. A
galaxy without a counterpart, or whose photometric redshift misses its spectroscopic one by more than 0.1 (1 + z),
takes the mass that the matched galaxies' median relation between mass, r magnitude and redshift gives it.

The criteria: a lens is isolated if no other galaxy with more than 0.1 of its stellar mass lies within a sphere of
3 Mpc (Brouwer et al.) or 4 Mpc (Mistele et al.), in the background of the papers (Omega_m = 0.2793, H0 = 70). The
sphere is formed as the papers' published counts require (gama_groups.py, kids_bright_isolation.py): each galaxy at its
angular-diameter distance, the radius fixed. With ISOLATION_FRAME=proper it is formed as satellite_catalogue.py forms
it, at comoving distances with a proper radius, which is shorter along the line of sight. Neighbours count above the
flux limit three ways: every GAMA galaxy (the survey's own r < 19.8, near KiDS-bright's r < 20), or, as the catalogue
of satellites does, only those above 10^9.5 or 10^10 solar masses of stars. Lenses lie at redshifts 0.1 to 0.5. The ways:
    true          the fingers of god collapsed: every member of a group at its central galaxy's redshift, which stands
                  for the true positions, since only the satellites' own velocities are removed;
    redshift      the observed spectroscopic redshifts, as for GAMA lenses;
    photometric   every redshift offset by a normal error of 0.02 (1 + z) and every stellar mass by 0.12 dex, as the
                  catalogue of satellites and Brouwer et al.'s test on MICE do, with several seeds; lenses are chosen by their offset
                  redshifts and masses;
    photometric, masses with the distance
                  the same, with each mass moved with its offset redshift at fixed flux instead of the 0.12 dex;
    KiDS          each galaxy at its own KiDS-bright photometric redshift with its KiDS-bright mass, the errors of the
                  survey itself (a galaxy without a counterpart takes the photometric way's offsets).
GAMA's edges: a lens counts only if its isolation sphere, projected on the sky, lies inside its survey region, so that
no neighbour is lost past an edge. GAMA's incompleteness: G3C holds the galaxies with redshifts, 98.5 percent of the
targets to r < 19.8 (Liske et al. 2015); the run removes a further 1.5 and 5 percent of the neighbours at random, with
several seeds, and reports the change, which bounds the effect of the missing 1.5 percent.

What it reports. For each criterion, way and neighbour count, by bin of stellar mass: the lenses, the share called
isolated, the share of those that are satellites (G3C's iterative central; the brightest galaxy and the most massive
member as other definitions of the central), with errors from counting and, for the photometric ways, over the seeds;
the hosts' multiplicity and the satellites' distance from their centrals; and the share of satellites among all
lenses of each bin.

Known answers, checked before the measurement:
- the satellite flags against G3C's ranks: every grouped galaxy with RankIterCen = 1 is its group's iterative central,
  and the number of satellites equals the sum over groups of Nfof - 1;
- the criterion by direct count over all pairs on a small region equals the tree's;
- on the true positions with every galaxy counted, an isolated satellite has its central outside its sphere or below
  a tenth of its mass.
Beside them it gives the isolated share of the GAMA lenses within 4 Mpc with spectroscopic redshifts, against the
9 percent (13,957 lenses) of Mistele et al.

Inputs: those of gama_groups.py. Outputs: lenses/satellite_shares-results.txt and, with ISOLATION_FRAME=proper,
lenses/satellite_shares-proper-results.txt, also printed.
Commands, from the repository root (about 3 minutes each):
    python -I -B lenses/satellite_shares.py data
    ISOLATION_FRAME=proper python -I -B lenses/satellite_shares.py data
Needs numpy, scipy and astropy.
"""
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np  # noqa: E402
import gama_groups as gc  # noqa: E402

SIG_Z, SIG_M = 0.02, 0.12
Z_LO, Z_HI = 0.1, 0.5
CRITERIA = {'Brouwer et al., 3 Mpc': (3.0, (9.0, 9.5, 10.3, 10.6, 10.8, 11.0)),
            'Mistele et al., 4 Mpc': (4.0, (9.0, 9.5, 10.39, 10.73, 11.06, 11.48))}
FLOORS = (('every GAMA galaxy (r < 19.8)', None), ('above 10^9.5', 9.5), ('above 10^10', 10.0))
N_SEEDS = 10
N_SEEDS_DL = 5
N_SEEDS_INC = 5
OUTLIER = 0.1                                     # |z_ph - z_spec| > OUTLIER (1 + z_spec): mass from the median relation


def build(data_dir, say):
    """The G3C galaxies with stellar masses, redshifts for each way and satellite flags."""
    g = gc.read_g3c(data_dir)
    kb = gc.read_kids_bright(data_dir)
    n = g['RA'].size
    idx, sep = gc.sky_match(g['RA'], g['Dec'], kb['ra'], kb['dec'], 1.0)
    m = idx >= 0
    m[m] &= kb['good'][idx[m]]
    zk = np.where(m, kb['zph'][np.maximum(idx, 0)], np.nan)
    lmk = np.where(m, kb['logm_b'][np.maximum(idx, 0)], np.nan)
    lm_spec = np.full(n, np.nan)
    lm_spec[m] = gc.mstar_at_redshift(lmk[m], zk[m], g['Z'][m])
    outl = m & (np.abs(zk - g['Z']) > OUTLIER * (1.0 + g['Z']))
    good = m & ~outl
    # the median relation of the matched galaxies: log M* + 0.4 (r - DM) in bins of redshift
    y = lm_spec + 0.4 * (g['Rpetro'] - gc.dist_mod_b(g['Z']))
    zb = np.arange(0.0, 0.62, 0.02)
    ib = np.clip(np.digitize(g['Z'], zb) - 1, 0, zb.size - 2)
    med = np.array([np.median(y[good & (ib == k)]) if (good & (ib == k)).sum() > 20 else np.nan for k in range(zb.size - 1)])
    zc = 0.5 * (zb[1:] + zb[:-1])
    ok = np.isfinite(med)
    yfit = np.interp(g['Z'], zc[ok], med[ok])
    lm_lum = yfit - 0.4 * (g['Rpetro'] - gc.dist_mod_b(g['Z']))
    sc = np.std((y - yfit)[good & (g['Z'] > 0.1) & (g['Z'] < 0.5)])
    use_lum = ~good
    logm = np.where(use_lum, lm_lum, lm_spec)
    say(f'   the catalogue: {n:,} G3C galaxies in G09, G12 and G15; {int(m.sum()):,} ({m.mean():.3f}) with a KiDS-bright counterpart and mass, '
        f'{int(outl.sum()):,} of them with a photometric redshift off by more than {OUTLIER:g} (1 + z); {int(use_lum.sum()):,} take the median relation '
        f'of mass, r magnitude and redshift, whose scatter is {sc:.2f} dex at z 0.1 to 0.5')
    # satellites: G3C's iterative central, the brightest galaxy, and the most massive member
    grouped = g['grouped']
    gid = g['GroupID']
    order = np.lexsort((-logm, gid))
    first = np.ones(n, dtype=bool)
    first[1:] = gid[order][1:] != gid[order][:-1]
    top = np.zeros(n, dtype=bool)
    top[order[first]] = True
    sat_mass = grouped & ~top
    z_true = np.where(grouped, g['IterCenZ'], g['Z'])
    # the row of each grouped galaxy's iterative central
    row_of = {int(c): i for i, c in enumerate(g['CATAID'])}
    cen_row = np.array([row_of.get(int(c), -1) if gr else -1 for c, gr in zip(g['IterCenCATAID'], grouped)])
    assert np.all(cen_row[grouped] >= 0), 'a group\'s iterative central is missing from the catalogue'
    cat = dict(ra=g['RA'], dec=g['Dec'], z=g['Z'], z_true=z_true, logm=logm, use_lum=use_lum, matched=m, cen_row=cen_row,
               mass_dyn=g['MassAfunc'] / 0.7,
               zk=np.where(m, zk, np.nan), lmk=np.where(m, lmk, np.nan), rpetro=g['Rpetro'],
               sat_iter=g['sat_iter'], sat_bcg=g['sat_bcg'], sat_mass=sat_mass, grouped=grouped, nfof=g['Nfof'],
               gid=gid, cosep=g['CoSepIterCen'], rank_iter=g['RankIterCen'], rank_bcg=g['RankBCG'],
               cataid=g['CATAID'], itercen=g['IterCenCATAID'], bcg=g['BCGCATAID'], edge=g['edge'], region=g['region'])
    return cat, g['groups']


def known_answers(cat, groups, say):
    """The satellite flags against G3C's ranks, and the criterion by direct count against the tree."""
    gr = cat['grouped']
    ok1 = np.array_equal(cat['rank_iter'][gr] == 1, ~cat['sat_iter'][gr])
    ok2 = np.array_equal(cat['rank_bcg'][gr] == 1, ~cat['sat_bcg'][gr])
    gids = np.unique(cat['gid'][gr])
    sel = np.isin(groups['GroupID'], gids)
    nsat_expected = int((groups['Nfof'][sel] - 1).sum())
    counts = np.bincount(np.searchsorted(gids, cat['gid'][gr]))
    nf = groups['Nfof'][sel][np.argsort(groups['GroupID'][sel])]
    ok3 = int(cat['sat_iter'].sum()) == nsat_expected and np.array_equal(counts, nf)
    say(f'   known answer, satellite flags: RankIterCen = 1 exactly for the iterative centrals {ok1}; RankBCG = 1 exactly for the brightest {ok2}; '
        f'{int(cat["sat_iter"].sum()):,} satellites against sum(Nfof - 1) = {nsat_expected:,} over {gids.size:,} groups, each group complete in the catalogue {ok3}')
    if not (ok1 and ok2 and ok3):
        raise SystemExit('the satellite flags do not match the ranks of G3C')
    # direct count on a small region of G12
    z = cat['z']
    pos = gc.xyz(cat['ra'], cat['dec'], gc.place(z))
    cand = np.where((cat['ra'] > 178.0) & (cat['ra'] < 180.0) & (cat['dec'] > -1.0) & (cat['dec'] < 1.0)
                    & (z >= 0.1) & (z < 0.3) & (cat['logm'] >= 9.0) & (cat['logm'] < 11.5))[0]
    rcom = gc.sphere_radius(3.0, z[cand])
    for floor in (None, 10.0):
        a = gc.isolated(pos, cat['logm'], cand, rcom, floor)
        b = gc.isolated_brute(pos, cat['logm'], cand, rcom, floor)
        say(f'   known answer, direct count on 178 < RA < 180, -1 < Dec < 1, z 0.1 to 0.3, floor {floor}: {cand.size} lenses, '
            f'{int(a.sum())} isolated by the tree and {int(b.sum())} by direct count, identical {np.array_equal(a, b)}')
        if not np.array_equal(a, b):
            raise SystemExit('the tree and the direct count disagree')


def selection(cat, z_way, lm_way, r_isol, bins, nb_mask=None, floors=FLOORS):
    """Lenses of one way and criterion with their isolation for each floor."""
    dist_all = gc.place(z_way)
    pos = gc.xyz(cat['ra'], cat['dec'], dist_all)
    zl_ok = (z_way >= Z_LO) & (z_way < Z_HI) & (lm_way >= bins[0]) & (lm_way < bins[-1])
    rcom_all = gc.sphere_radius(r_isol, z_way)
    theta = np.degrees(rcom_all / np.maximum(dist_all, 1e-3))
    cand = np.where(zl_ok & (cat['edge'] > theta))[0]
    rcom = rcom_all[cand]
    iso = {}
    for name, floor in floors:
        iso[name] = gc.isolated(pos, lm_way, cand, rcom, floor, nb_mask=nb_mask)
    return cand, iso


def tally(cat, cand, iso, lm_way, bins):
    """Counts by bin: lenses, isolated, isolated satellites under the three definitions, hosts and distances."""
    out = []
    edges = [(bins[b], bins[b + 1]) for b in range(len(bins) - 1)] + [(10.0, 11.0)]
    for lo, hi in edges:
        inb = (lm_way[cand] >= lo) & (lm_way[cand] < hi)
        c = cand[inb]
        i = c[iso[inb]] if iso is not None else c
        s = i[cat['sat_iter'][i]]
        nf = cat['nfof'][s]
        rich = s[(nf >= 3) & (np.nan_to_num(cat['mass_dyn'][s]) > 0)]
        out.append(dict(n=c.size, n_iso=i.size, sat=int(cat['sat_iter'][i].sum()), sat_bcg=int(cat['sat_bcg'][i].sum()),
                        sat_mass=int(cat['sat_mass'][i].sum()), sat_all=int(cat['sat_iter'][c].sum()),
                        sat_all3=int((cat['sat_iter'][c] & (cat['nfof'][c] >= 3)).sum()), sat3=int((nf >= 3).sum()),
                        nf2=int((nf == 2).sum()), nf34=int(((nf >= 3) & (nf <= 4)).sum()), nf5=int((nf >= 5).sum()),
                        sep=float(np.median(cat['cosep'][s] / 0.7 / (1.0 + cat['z'][s]))) if s.size else float('nan'),
                        lm_cen=float(np.median(cat['logm'][cat['cen_row'][s]])) if s.size else float('nan'),
                        lm_dyn=float(np.median(np.log10(cat['mass_dyn'][rich]))) if rich.size else float('nan')))
    return out


def true_way_check(cat, say):
    """On the true positions with every galaxy counted, an isolated satellite must have its central outside its sphere
    or below a tenth of its mass."""
    for crit, (r_isol, bins) in CRITERIA.items():
        cand, iso = selection(cat, cat['z_true'], cat['logm'], r_isol, bins, floors=FLOORS[:1])
        i = cand[iso[FLOORS[0][0]]]
        s = i[cat['sat_iter'][i]]
        c = cat['cen_row'][s]
        pos_s = gc.xyz(cat['ra'][s], cat['dec'][s], gc.place(cat['z_true'][s]))
        pos_c = gc.xyz(cat['ra'][c], cat['dec'][c], gc.place(cat['z_true'][c]))
        d = np.sqrt(((pos_s - pos_c) ** 2).sum(axis=1))
        inside = d < gc.sphere_radius(r_isol, cat['z_true'][s])
        heavy = cat['logm'][c] > cat['logm'][s] - 1.0
        bad = int((inside & heavy).sum())
        say(f'   known answer, true positions, {crit}, every galaxy counted: {s.size} isolated satellites of {i.size} isolated lenses; '
            f'{int((~inside).sum())} have their central outside the sphere, {int((inside & ~heavy).sum())} a central below a tenth of their mass, '
            f'{bad} neither')
        if bad:
            raise SystemExit('an isolated satellite has a heavy central inside its sphere')


def fmt_runs(runs, key_num, key_den):
    """Mean over runs with the scatter over runs and the counting error of the pooled counts."""
    vals = np.array([r[key_num] / r[key_den] if r[key_den] else np.nan for r in runs])
    k = sum(r[key_num] for r in runs)
    n = sum(r[key_den] for r in runs)
    p, e = gc.share(k, n)
    e_single = e * math.sqrt(len(runs))
    if len(runs) == 1:
        return f'{p:.3f} +- {e:.3f}', p, e
    return f'{np.nanmean(vals):.3f} +- {np.nanstd(vals, ddof=1):.3f} (seeds; count {e_single:.3f} per seed)', float(np.nanmean(vals)), float(np.nanstd(vals, ddof=1))


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), 'data')
    tag = '' if gc.FRAME == 'da' else f'-{gc.FRAME}'
    t0 = time.time()
    lines = []

    def say(s):
        lines.append(s)
        print(s, flush=True)

    say('The share of satellites among the lenses that the isolation criteria call isolated, on the GAMA groups G3C v10 (satellite_shares.py)')
    say(f'setup: isolation frame {gc.FRAME}; background Omega_m = {gc.OM_B}, H0 = {100 * gc.H_B:g}; lenses at z {Z_LO} to {Z_HI}; '
        f'photometric errors {SIG_Z} (1 + z) and {SIG_M} dex; {N_SEEDS} seeds for the photometric way')
    cat, groups = build(data_dir, say)
    say(f'   [{time.time() - t0:.0f} s] the catalogue is built')
    known_answers(cat, groups, say)
    true_way_check(cat, say)
    say(f'   [{time.time() - t0:.0f} s] the known answers hold')
    # beside Mistele et al.'s GAMA lenses: 13,957 isolated within 4 Mpc with spectroscopic redshifts, 9 percent
    z = cat['z']
    pos = gc.xyz(cat['ra'], cat['dec'], gc.place(z))
    for cut_edge in (False, True):
        cand = np.where((z >= Z_LO) & (z < Z_HI) & (cat['logm'] >= 9.0))[0]
        rc = gc.sphere_radius(4.0, z[cand])
        if cut_edge:
            keep = cat['edge'][cand] > np.degrees(rc / gc.place(z[cand]))
            cand, rc = cand[keep], rc[keep]
        iso = gc.isolated(pos, cat['logm'], cand, rc, None)
        say(f'   beside Mistele et al. (13,957 GAMA lenses isolated within 4 Mpc, 9 percent): lenses of 10^9 solar masses and more at z 0.1 to 0.5, '
            f'spectroscopic redshifts, every galaxy counted, {"edges cut" if cut_edge else "no edge cut"}: {int(iso.sum()):,} isolated of {cand.size:,} ({iso.mean():.3f})')

    n = cat['z'].size
    ways = {}
    ways['true'] = [(cat['z_true'], cat['logm'])]
    ways['redshift'] = [(cat['z'], cat['logm'])]
    ph, phd, kd = [], [], []
    for s in range(N_SEEDS):
        rng = np.random.default_rng(7100 + s)
        zp = np.maximum(cat['z'] + rng.normal(0.0, SIG_Z * (1.0 + cat['z'])), 1e-3)
        lp = cat['logm'] + rng.normal(0.0, SIG_M, n)
        ph.append((zp, lp))
        if s < N_SEEDS_DL:
            phd.append((zp, gc.mstar_at_redshift(cat['logm'], cat['z'], zp)))
            kz = np.where(np.isfinite(cat['zk']), cat['zk'], zp)
            klm = np.where(np.isfinite(cat['lmk']), cat['lmk'], lp)
            kd.append((np.maximum(kz, 1e-3), klm))
    ways['photometric'] = ph
    ways['photometric, masses with the distance'] = phd
    ways['KiDS photometric redshifts'] = kd[:1]

    results = {}
    for crit, (r_isol, bins) in CRITERIA.items():
        for way, runs in ways.items():
            for zw, lw in runs:
                cand, iso = selection(cat, zw, lw, r_isol, bins)
                for fname, _ in FLOORS:
                    results.setdefault((crit, way, fname), []).append(tally(cat, cand, iso[fname], lw, bins))
                results.setdefault((crit, way, 'all'), []).append(tally(cat, cand, None, lw, bins))
            say(f'   [{time.time() - t0:.0f} s] {crit}: the way "{way}" is done')
        # GAMA's incompleteness: a further share of the neighbours removed at random
        for frac in (0.015, 0.05):
            for way in ('redshift', 'photometric'):
                for s in range(N_SEEDS_INC):
                    rng = np.random.default_rng(9100 + s + int(1000 * frac))
                    nb = rng.random(n) >= frac
                    zw, lw = ways[way][s % len(ways[way])]
                    cand, iso = selection(cat, zw, lw, r_isol, bins, nb_mask=nb, floors=FLOORS[:1] + FLOORS[2:])
                    for fname in (FLOORS[0][0], FLOORS[2][0]):
                        results.setdefault((crit, f'{way}, {100 * frac:g} percent more neighbours missing', fname), []).append(
                            tally(cat, cand, iso[fname], lw, bins))
        say(f'   [{time.time() - t0:.0f} s] {crit}: the incompleteness runs are done')

    model = {'Brouwer et al., 3 Mpc': 'the model catalogue (thin 0.125 / 0.18 / 0.25, neighbours above 10^10): isolated share of 10^10 to 10^11 '
                                      'photometric 0.367 / 0.348 / 0.330; satellites among the photometrically isolated, bins 9.5-10.3, 10.3-10.6, 10.6-10.8, 10.8-11: '
                                      '0.104-0.181, 0.082-0.144, 0.067-0.120, 0.049-0.085; in redshift space 0.026-0.044; true positions 0.000-0.001; '
                                      'satellites among all lenses 0.122-0.217, 0.112-0.200, 0.080-0.148, 0.055-0.104',
            'Mistele et al., 4 Mpc': 'the model catalogue (thin 0.125 / 0.18 / 0.25, neighbours above 10^10): isolated share of 10^10 to 10^11 '
                                     'photometric 0.106 and lower; satellites among the photometrically isolated, bins 9.5-10.39, 10.39-10.73, 10.73-11.06, 11.06-11.48: '
                                     '0.098-0.171, 0.070-0.122, 0.047-0.089, 0.022-0.036; in redshift space 0.015-0.037; true positions 0.000-0.001'}
    save = {}
    for crit, (r_isol, bins) in CRITERIA.items():
        labels = [f'{bins[b]:g}-{bins[b + 1]:g}' for b in range(len(bins) - 1)] + ['10-11']
        say('')
        say(f'== {crit}: bins of log10 of the stars {", ".join(labels[:-1])}, and 10 to 11 together')
        say(f'   {model[crit]}')
        allr = results[(crit, 'redshift', 'all')][0]
        say('   satellites among all lenses of each bin (G3C, spectroscopic redshifts), and in hosts of 3 or more members: '
            + ', '.join(f'{labels[b]} {r["sat_all"] / r["n"]:.3f} and {r["sat_all3"] / r["n"]:.3f} of {r["n"]}' if r['n'] else f'{labels[b]} -'
                        for b, r in enumerate(allr)))
        for fname, _ in FLOORS:
            say(f'   neighbours counted: {fname}')
            for way in list(ways) + [w for (c, w, f) in results if c == crit and f == fname and 'missing' in w]:
                key = (crit, way, fname)
                if key not in results:
                    continue
                runs = results[key]
                if not runs:
                    continue
                say(f'      {way} ({len(runs)} run{"s" if len(runs) > 1 else ""}):')
                for b, lab in enumerate(labels):
                    rb = [r[b] for r in runs]
                    if sum(x['n'] for x in rb) == 0:
                        continue
                    fi, pi, ei = fmt_runs(rb, 'n_iso', 'n')
                    fsat, ps, es = fmt_runs(rb, 'sat', 'n_iso')
                    f3, p3, e3 = fmt_runs(rb, 'sat3', 'n_iso')
                    k_iso = sum(x['n_iso'] for x in rb)
                    pb = sum(x['sat_bcg'] for x in rb) / k_iso if k_iso else float('nan')
                    pm = sum(x['sat_mass'] for x in rb) / k_iso if k_iso else float('nan')
                    ksat = sum(x['sat'] for x in rb)
                    hosts = ''
                    if lab != '10-11' and ksat:
                        hosts = (f'; hosts of 2, 3-4, 5+ members {sum(x["nf2"] for x in rb) / ksat:.2f}, {sum(x["nf34"] for x in rb) / ksat:.2f}, '
                                 f'{sum(x["nf5"] for x in rb) / ksat:.2f}; median distance from the central {np.nanmedian([x["sep"] for x in rb]):.2f} Mpc, '
                                 f'median log M* of the central {np.nanmedian([x["lm_cen"] for x in rb]):.2f}, median log dynamical mass of hosts of 3+ '
                                 f'{np.nanmedian([x["lm_dyn"] for x in rb]):.2f}')
                    say(f'         {lab:12s} {int(np.mean([x["n"] for x in rb])):6d} lenses; isolated {fi}; satellites among them {fsat}; '
                        f'in hosts of 3+ members {f3}; with the brightest as central {pb:.3f}, the most massive {pm:.3f}{hosts}')
                    save[f'{crit}|{way}|{fname}|{lab}'] = np.array([pi, ei, ps, es, p3, e3, pb, pm])
    say(f'[{time.time() - t0:.0f} s]')
    with open(os.path.join(HERE, f'satellite_shares{tag}-results.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
