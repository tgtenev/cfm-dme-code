r"""The catalogue of satellites among the isolated lenses, at the lenses' redshift: Paper II Appendix C.

The lens model treats every lens as the central galaxy of its own halo. The KiDS-bright lenses of Brouwer et al.
(2021) are isolated with photometric distances, whose error along the line of sight is 65 Mpc/h, and the authors state
that their selection is reliable only inside 0.3 Mpc: beyond it the lensing of the photometrically isolated lenses lies
about 30 percent above that of truly isolated ones on their mock of the standard model, through satellites that the
selection admits (their Appendix A). The catalogue measures, on a box of the model's own bodies, how many satellites
each selection admits, in which hosts they sit and how far from the centre, and it gives the mass of the hosts round
those satellites for the lens stacks of lens_stacks.py.

The catalogue. A periodic box at the lenses' redshift (pattern_box.Box) holds the halos of the inventory of the run
base from 10^11.1 solar masses, placed with the lognormal bias. Each halo holds a central galaxy with the stars of the
relation of Moster et al. (2013). Its satellites are drawn from the unevolved subhalo mass function of Jiang and van
den Bosch (2016), dN/dln psi = 0.22 psi^-0.91 exp(-6 psi^3) with psi the infall mass over the host's, which the
inventory itself uses for the satellites' stars. Each satellite has the stars of Moster's relation at its infall mass
and sits in the host's NFW shape inside r200c. That function counts every subhalo ever accreted, so the argument thin
keeps only a share of the satellites, drawn at random, which stands for those that merged or dissolved. With kept
shares by bin of the satellites' stars (satellite_catalogue_measured.py), each satellite then stays with the probability
t(m*) / thin, t the share of its bin, from a generator of its own (seed 31000 + seed); a thinned Poisson draw stays a
Poisson draw, so a satellite of the bin b is kept with the share t_b, and with every t equal to thin nothing is dropped.

The selections: a lens is isolated if no other galaxy with more than a tenth of its stellar mass lies within a sphere of
3 h70^-1 Mpc (Brouwer et al.), or 4 h70^-1 Mpc with the bins of Mistele et al. (2024).
    all           every galaxy in the bin, with no isolation;
    true          the criterion on the true positions and masses, neighbours counted above the flux limit;
    spectroscopic the same in redshift space: each satellite is offset along the line of sight by its velocity, drawn
                  with the dispersion V200 / sqrt(2) of its host, which stands for a survey with spectroscopic
                  redshifts such as GAMA;
    photometric   the criterion as the survey applies it: every distance along the line of sight offset by a normal
                  error of 0.02 (1 + z) in redshift and every stellar mass by 0.12 dex, neighbours counted above the
                  flux limit.
The flux limit stands for r < 20 at this redshift: a stellar mass of 10^10 h70^-2 solar masses for neighbours (10^9.5
as a second case) and 10^9.5 for the lenses themselves. The box's side is chosen near sqrt(2 pi) times the error of a
pair's separation along the line of sight, so that the wrapped error gives a true neighbour the chance of being seen
that the Gaussian error gives it.

The hosts' mass round a satellite. A host below the mass threshold, 10^13 solar masses of halo mass, holds the boosted
field of its gathered mass (Paper II Eq. 7), its baryons less a uniform loss inside its binding radius, in the web's own
ambient field at the box's redshift: the fixed point of the run edges (the rule's drive, on the extended grid of
ambient fields) or, with drive='whole', of the run edges-whole-field (the drive on the whole field), with the binding
radius that stage 2 of the run edges, or of the run base for the whole field, holds for that field. A host above it holds 7.6 times its baryons, its baryons and the
dark mass at 6.6 times them that Paper II §5.1 fits, in the shape of its standard halo. For a satellite at the distance
d from the centre, the host's mass inside a sphere of radius r round the satellite is the sum over the host's shells of
the share of each shell inside that sphere, [r^2 - (s - d)^2] / (4 s d) between 0 and 1. The catalogue averages it over
the satellites of each selection and bin, for the hosts below and above the threshold and for every host given its
standard halo (host_nfw), with which lens_stacks.py gives the standard model the same satellites.

What catalogue() returns. For each selection and stellar-mass bin: the lenses, their centrals and satellites, the share
of the satellites in hosts below the threshold, the mean bias of the centrals' halos and of the hosts, and the hosts'
mean mass round a satellite on the radii R_OUT, as a table that satellite_hosts.py and satellite_catalogue_measured.py
write to the run boxes (runs/boxes/satellites-<run>.npz), and the lines of a text summary.
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pattern_box as pb  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

lc = pb.lc
import halo_model as hm  # noqa: E402
import runs  # noqa: E402

BOXES = os.path.join(runs.RUNS, 'boxes')
Z, SIDE, CELLS, SEED = 0.2, 300.0, 384, 1       # the box: redshift, side (Mpc/h comoving), cells along a side, seed
BINS = (9.5, 10.3, 10.6, 10.8, 11.0)            # log10 M* / (h70^-2 Msun); the first bin starts at the lenses' flux limit
F_SAT, R_SAT, SIG_Z, SIG_M = 0.1, 3.0, 0.02, 0.12
LOGM_LO = 11.1
MSTAR_LO = 9.2                                  # log10 of the least stellar mass kept in the catalogue (h70^-2 Msun)
R_OUT = np.geomspace(0.01, 30.0, 120)           # Mpc, physical
D_EDGES = np.geomspace(0.002, 4.0, 45)          # Mpc, physical: the satellites' distances from their hosts' centres
FITTED = 7.6                                    # the systems' total mass over their baryons above the threshold
HOST_RUN = {'gathered': 'edges', 'whole': 'edges-whole-field'}     # the run whose fixed point gives the hosts' field
RADII_RUN = {'gathered': 'edges', 'whole': 'base'}                # the run whose stage 2 gives their binding radii


def place_halos(box, lo):
    """Halos from 10^lo solar masses, placed with the lognormal bias on the linear field: positions (Mpc/h comoving)
    and the index of each in the inventory's grid of masses."""
    s1, iz, N, V = box.s1, box.iz, box.N, box.V
    Pb = box.on_grid(s1['ktab'], s1['Plin'][iz])
    wk = box.fft(box.rng.standard_normal((N, N, N), dtype=np.float32))
    Gb = box.lognormal(Pb, wk)
    del wk, Pb
    logm = s1['logm']
    sel = np.where(logm >= lo - 1e-9)[0]
    nbar = s1['n_t08'][iz][sel] * 0.1 * math.log(10.0)
    bias = s1['bias'][iz][sel]
    counts = box.rng.poisson(nbar * V)
    pos_all, bin_all = [], []
    groups = np.round(bias / 0.05).astype(int)
    for gval in np.unique(groups):
        wgt = np.exp(0.05 * gval * Gb.astype(np.float64).ravel())
        cdf = np.cumsum(wgt)
        del wgt
        cdf /= cdf[-1]
        for j in np.where(groups == gval)[0]:
            n = int(counts[j])
            if n == 0:
                continue
            c = np.searchsorted(cdf, box.rng.random(n))
            pos = np.stack(np.unravel_index(c, (N, N, N)), axis=1) + box.rng.random((n, 3))
            pos_all.append(pos * box.cell)
            bin_all.append(np.full(n, sel[j]))
        del cdf
    return np.concatenate(pos_all), np.concatenate(bin_all)


def satellites(box, pos, hb, rng, thin):
    """The satellites of every halo above the catalogue's least stellar mass: positions (Mpc/h comoving), stars
    (Msun), the host's index among the halos and the distance from its centre (Mpc, physical)."""
    s1, iz, z, h = box.s1, box.iz, box.z, box.h
    M = 10 ** s1['logm']
    h70 = h / 0.7
    m_min = lc.moster_halo(10 ** MSTAR_LO / h70 ** 2, z)
    lpsi = np.linspace(math.log(1e-6), 0.0, 6000)
    psi = np.exp(lpsi)
    dn = 0.22 * psi ** -0.91 * np.exp(-6.0 * psi ** 3)
    above = np.concatenate([np.cumsum((0.5 * (dn[1:] + dn[:-1]) * np.diff(lpsi))[::-1])[::-1], [0.0]])     # N(> psi)
    out = dict(pos=[], mstar=[], host=[], d=[], v=[])
    for j in np.unique(hb):
        pmin = m_min / M[j]
        if pmin >= 1.0:
            continue
        idx = np.where(hb == j)[0]
        nb = float(np.interp(math.log(pmin), lpsi, above))
        ns = rng.poisson(thin * nb, idx.size)
        tot = int(ns.sum())
        if tot == 0:
            continue
        host = np.repeat(idx, ns)
        target = rng.random(tot) * nb                              # N(> psi) uniform between 0 and N(> psi_min)
        lp = np.interp(target, above[::-1], lpsi[::-1])
        ms = lc.moster_mstar(np.exp(lp) * M[j], z)
        c, r200 = float(s1['c200'][iz, j]), float(s1['r200'][iz, j])
        xs = np.linspace(0.0, c, 4001)
        cdf = np.log1p(xs) - xs / (1.0 + xs)
        cdf /= cdf[-1]
        d = np.interp(rng.random(tot), cdf, xs) * r200 / c         # Mpc, physical
        mu = rng.uniform(-1.0, 1.0, tot)
        ph = rng.uniform(0.0, 2.0 * math.pi, tot)
        st = np.sqrt(1.0 - mu * mu)
        unit = np.stack([st * np.cos(ph), st * np.sin(ph), mu], axis=1)
        out['pos'].append(pos[host] + (d * (1.0 + z) * h)[:, None] * unit)
        out['mstar'].append(ms)
        out['host'].append(host)
        out['d'].append(d)
        v200 = math.sqrt(4.30091e-9 * M[j] / r200)                  # km/s
        out['v'].append(rng.normal(0.0, v200 / math.sqrt(2.0), tot))
    return {k: np.concatenate(v) for k, v in out.items()}


def isolated(pos_obs, m_obs, cand, rsat, L, mlim):
    """For each candidate: no other galaxy above mlim with more than F_SAT of its stellar mass within rsat."""
    keep = np.where(m_obs > mlim)[0]
    tn = cKDTree(np.mod(pos_obs[keep], L), boxsize=L)
    out = np.ones(cand.size, dtype=bool)
    step = 200_000
    for a in range(0, cand.size, step):
        ch = cand[a:a + step]
        tc = cKDTree(np.mod(pos_obs[ch], L), boxsize=L)
        sm = tc.sparse_distance_matrix(tn, rsat, output_type='coo_matrix')
        ci, k = ch[sm.row], keep[sm.col]
        bad = (k != ci) & (m_obs[k] > F_SAT * m_obs[ci])
        out[a + np.unique(sm.row[bad])] = False
    return out


def offset_mass(P, s, r, d):
    """The mass of a spherical profile with enclosed mass P on the radii s, inside spheres of radii r whose centre
    lies at the distance d from the profile's centre."""
    dP = np.diff(P)
    sm = np.sqrt(s[1:] * s[:-1])
    f = np.clip((r[:, None] ** 2 - (sm[None, :] - d) ** 2) / (4.0 * sm[None, :] * d), 0.0, 1.0)
    return f @ dP + P[0] * (r > d)


def catalogue(thin=1.0, risol=R_SAT, bins=BINS, drive='gathered', kept=None, title='', z=Z, L=SIDE, N=CELLS, seed=SEED):
    """The catalogue: returns the lines of its summary and its table. kept = (shares, edges) keeps the satellites
    by the bin of their stars, with one share more than edges (log10 of the stars, h70^-2 Msun)."""
    BINS_ = tuple(bins)
    t0 = time.time()
    lines = []

    def say(s):
        lines.append(s)
        print(s, flush=True)

    say(title)
    say(lc.banner())
    say(f'setup: {lc.bg.label()}; box of {L:g} Mpc/h with {N}^3 cells at z = {z:g}, seed {seed}; '
        f'{thin:g} of the satellites of the unevolved subhalo function kept; isolation within {risol:g} h70^-1 Mpc; '
        f'bins of log10 of the stars {", ".join(f"{b:g}" for b in BINS_)}')
    box = pb.Box(L, N, z, seed, lambda s: None)
    s1, iz, h, L = box.s1, box.iz, box.h, box.L
    h70 = h / 0.7
    pos_h, hb = place_halos(box, LOGM_LO)
    rng = np.random.default_rng(2000 + seed)
    sat = satellites(box, pos_h, hb, rng, thin)
    nh, ns = pos_h.shape[0], sat['d'].size
    say(f'   [{time.time() - t0:.0f} s] {nh} halos from 10^{LOGM_LO:g} solar masses and {ns} satellites above 10^{MSTAR_LO:g} solar masses of stars')
    # the catalogue: centrals, then satellites
    pos = np.concatenate([pos_h, sat['pos']])
    mstar = np.concatenate([s1['mstar'][iz][hb], sat['mstar']]) * h70 ** 2            # h70^-2 Msun
    is_sat = np.concatenate([np.zeros(nh, bool), np.ones(ns, bool)])
    host = np.concatenate([np.arange(nh), sat['host']])                               # the halo that holds each galaxy
    dist = np.concatenate([np.zeros(nh), sat['d']])
    vlos = np.concatenate([np.zeros(nh), sat['v']])
    hbin = hb[host]
    logm = s1['logm']
    del pos_h, sat
    lm = np.log10(mstar)
    keep = lm >= MSTAR_LO
    pos, mstar, is_sat, hbin, dist, lm, vlos = pos[keep], mstar[keep], is_sat[keep], hbin[keep], dist[keep], lm[keep], vlos[keep]
    if kept is not None:
        # the share kept depends on the bin of the satellite's stars
        shares, edges = kept
        t_ = np.asarray(shares, float) / thin
        assert np.all(t_ <= 1.0 + 1e-12), 'a bin keeps more than the share drawn'
        jb = np.searchsorted(np.asarray(edges, float), lm, side='right')
        pk = np.where(is_sat, t_[jb], 1.0)
        stay = np.random.default_rng(31000 + seed).random(lm.size) < pk
        nsat0 = int(is_sat.sum())
        pos, mstar, is_sat, hbin, dist, lm, vlos = pos[stay], mstar[stay], is_sat[stay], hbin[stay], dist[stay], lm[stay], vlos[stay]
        say(f'   the subhalos drawn with the share {thin:g}, then kept by the bin of their stars '
            f'(edges {", ".join(f"{e:g}" for e in edges)}) with the shares {", ".join(f"{t:g}" for t in shares)}: '
            f'{int(is_sat.sum())} of {nsat0} satellites kept')
    rsat = risol / h70 * (1.0 + z) * h
    E = math.sqrt(box.OM * (1.0 + z) ** 3 + 1.0 - box.OM)
    sig_los = 2997.92458 * SIG_Z * (1.0 + z) / E
    say(f'   the catalogue: {pos.shape[0]} galaxies, {float(is_sat.mean()):.3f} of them satellites; r_sat = {rsat:.2f} Mpc/h comoving; '
        f'the error along the line of sight is {sig_los:.1f} Mpc/h, and sqrt(2 pi) times the error of a separation is {math.sqrt(4 * math.pi) * sig_los:.0f} Mpc/h')
    pos_ph = pos.copy()
    pos_ph[:, 2] += rng.normal(0.0, sig_los, pos.shape[0])
    lm_ph = lm + rng.normal(0.0, SIG_M, lm.size)
    m_ph = 10 ** lm_ph
    pos_sp = pos.copy()
    pos_sp[:, 2] += vlos * (1.0 + z) / (100.0 * E)                  # redshift space, Mpc/h comoving
    cand_t = np.where((lm >= BINS_[0]) & (lm < BINS_[-1]))[0]
    cand_p = np.where((lm_ph >= BINS_[0]) & (lm_ph < BINS_[-1]))[0]
    sels = {'all': (cand_t, lm)}
    for ml in (10.0, 9.5):
        sels[f'true, neighbours above 10^{ml:g}'] = (cand_t[isolated(pos, mstar, cand_t, rsat, L, 10 ** ml)], lm)
        sels[f'spectroscopic, neighbours above 10^{ml:g}'] = (cand_t[isolated(pos_sp, mstar, cand_t, rsat, L, 10 ** ml)], lm)
        sels[f'photometric, neighbours above 10^{ml:g}'] = (cand_p[isolated(pos_ph, m_ph, cand_p, rsat, L, 10 ** ml)], lm_ph)
    say(f'   [{time.time() - t0:.0f} s] the selections are made')
    say('   the share of the lenses of 10^10 to 10^11 solar masses of stars that each selection calls isolated (Brouwer et al. find 32 to 37 percent):')
    for k, (sel, lmk) in sels.items():
        base = cand_t if k.startswith(('all', 'true', 'spectroscopic')) else cand_p
        base = base[lmk[base] >= 10.0]
        say(f'      {k:40s} {float(np.isin(base, sel).mean()):.3f}')
    say('   the share that each selection calls isolated, by bin:')
    for k, (sel, lmk) in sels.items():
        base = cand_t if k.startswith(('all', 'true', 'spectroscopic')) else cand_p
        cells = []
        for b in range(4):
            inb = base[(lmk[base] >= BINS_[b]) & (lmk[base] < BINS_[b + 1])]
            cells.append(f'{float(np.isin(inb, sel).mean()) if inb.size else 0.0:.3f}')
        say(f'      {k:40s} ' + ', '.join(cells))
    say('   the share of satellites among all lenses of each bin (true masses): '
        + ', '.join(f'{float(is_sat[cand_t[(lm[cand_t] >= BINS_[b]) & (lm[cand_t] < BINS_[b + 1])]].mean()):.3f}' for b in range(4)))

    # the hosts' profiles under the rule of gathered mass: below the threshold the boosted field of the gathered
    # mass, the baryons less a uniform loss inside the binding radius; above it FITTED times the baryons in the
    # standard halo's shape
    host_ck = runs.checkpoints('halos', HOST_RUN[drive])
    radii_ck = runs.checkpoints('halos', RADII_RUN[drive])
    hm.use_run(RADII_RUN[drive])                    # the grid of ambient fields on which that run's stage 2 was made
    s1d = hm.load_npz(os.path.join(runs.checkpoints('halos', 'base'), 'stage1.npz'))
    izh = hm.zi(z)
    with open(os.path.join(host_ck, 'stage4.json'), encoding='utf-8') as f:
        e_h = float(json.load(f)['fixed'][f'gal13:continuous|{hm.KEY}']['e'][izh])
    with np.load(os.path.join(radii_ck, f'stage2_z{izh:02d}.npz'), allow_pickle=False) as d2:
        radii_grid = d2['reach'].copy()                  # stage 2 keeps the binding radii under the key 'reach'
    assert radii_grid.shape[0] == hm.EGRID.size, (radii_grid.shape, hm.EGRID.size)
    le, lg = np.log(e_h), np.log(hm.EGRID)
    j0 = int(np.clip(np.searchsorted(lg, le) - 1, 0, lg.size - 2))
    tw = float(np.clip((le - lg[j0]) / (lg[j0 + 1] - lg[j0]), 0.0, 1.0))
    rb_h = (1.0 - tw) * radii_grid[j0] + tw * radii_grid[j0 + 1]
    bh = hm.bodies_at(s1d, izh)
    rr_, rm_ = hm.RGRID, hm.RGRID * lc.MPC
    Mb_h = hm.baryon_mass(rr_, bh)
    mt_h = Mb_h[:, -1]
    dep_h = mt_h[:, None] * np.minimum(1.0, (rr_[None, :] / np.maximum(rb_h, 1e-6)[:, None]) ** 3)
    gath_h = np.maximum(Mb_h - dep_h, 0.0)
    g_h = lc.internal_boost_unboosted_external(lc.G * gath_h * lc.MSUN / rm_[None, :] ** 2, e_h * lc.A_MOND)
    prof_law = g_h * rm_[None, :] ** 2 / lc.G / lc.MSUN
    law = hm.LOGM < 13.0 - 1e-9
    profs_nfw = hm.nfw_profiles(s1d, izh)
    profs = profs_nfw * np.where(law, 1.0, FITTED * mt_h / 10.0 ** hm.LOGM)[:, None]
    profs[law] = prof_law[law]
    i12 = int(np.argmin(np.abs(hm.LOGM - 12.0)))
    say(f'   the hosts under the rule: at 10^12 solar masses the binding radius is {rb_h[i12]:.2f} Mpc at an ambient field of {format(e_h, ".4f" if e_h >= 1e-3 else ".3g")}; '
        f'above 10^13 the hosts hold {FITTED:g} times their baryons')
    say(f'   [{time.time() - t0:.0f} s] the hosts\' profiles are ready (ambient field {e_h:.4f} of 1.2e-10 m/s^2)')
    bias = s1['bias'][iz]
    dmid = np.sqrt(D_EDGES[1:] * D_EDGES[:-1])
    cache, cache_nfw = {}, {}

    def host_term(members):
        """The hosts' mean mass round the given satellites inside the radii R_OUT: for hosts below and above the
        threshold under the rule, each as a mean over its own satellites, and for every host given its standard halo."""
        out = {}
        for name, cls, P, cch in (('law', logm[hbin[members]] < 13.0 - 1e-9, profs, cache),
                                  ('std', logm[hbin[members]] >= 13.0 - 1e-9, profs, cache),
                                  ('nfw', np.ones(members.size, dtype=bool), profs_nfw, cache_nfw)):
            mine = members[cls]
            acc = np.zeros(R_OUT.size)
            if mine.size:
                jd = np.clip(np.digitize(dist[mine], D_EDGES) - 1, 0, dmid.size - 1)
                pairs, cnt = np.unique(np.stack([hbin[mine], jd], axis=1), axis=0, return_counts=True)
                for (j, k), c in zip(pairs, cnt):
                    if (j, k) not in cch:
                        cch[(j, k)] = offset_mass(P[j], hm.RGRID, R_OUT, dmid[k])
                    acc += c * cch[(j, k)]
                acc /= mine.size
            out[name] = acc
        return out

    res = dict(r_out=R_OUT, bins=np.array(BINS_), thin=thin, z=z, L=L)
    for b in range(4):
        say(f'   bin {b + 1}, log10 of the stars {BINS_[b]:g} to {BINS_[b + 1]:g}:')
        for k, (sel, lmk) in sels.items():
            mine = sel[(lmk[sel] >= BINS_[b]) & (lmk[sel] < BINS_[b + 1])]
            if mine.size == 0:
                continue
            sats, cens = mine[is_sat[mine]], mine[~is_sat[mine]]
            fs = sats.size / mine.size
            hmass = logm[hbin[sats]] if sats.size else np.array([np.nan])
            f_law = float((hmass < 13.0 - 1e-9).mean()) if sats.size else 0.0
            ht = host_term(sats)
            b_host = float(bias[hbin[sats]].mean()) if sats.size else 0.0
            b_cen = float(bias[hbin[cens]].mean()) if cens.size else 0.0
            key = f'{k}|bin{b + 1}'
            res[f'{key}|n'] = np.array([mine.size, cens.size, sats.size])
            res[f'{key}|f_law'] = np.array(f_law)
            res[f'{key}|bias'] = np.array([b_cen, b_host])
            res[f'{key}|host_law'], res[f'{key}|host_std'] = ht['law'], ht['std']
            res[f'{key}|host_nfw'] = ht['nfw']
            res[f'{key}|lmstar'] = np.array(float(np.log10(np.mean(10 ** lm[mine]))))
            i05, i1, i2 = (int(np.argmin(np.abs(R_OUT - x))) for x in (0.5, 1.0, 2.0))
            mix = f_law * ht['law'] + (1.0 - f_law) * ht['std']
            say(f'      {k:40s} {mine.size:8d} lenses, satellites {fs:.3f}; of those in hosts below 10^13 {f_law:.2f}, median host 10^{float(np.median(hmass)):.1f}, '
                f'median distance {float(np.median(dist[sats])) if sats.size else 0.0:.2f} Mpc; bias of the centrals\' halos {b_cen:.2f}, of the hosts {b_host:.2f}; '
                f'the hosts\' mass round a satellite inside 0.5, 1 and 2 Mpc {mix[i05]:.2e}, {mix[i1]:.2e}, {mix[i2]:.2e} solar masses')
    say(f'[{time.time() - t0:.0f} s]')
    return lines, res


def arguments(ap):
    """The arguments of a catalogue, shared by satellite_hosts.py and satellite_catalogue_measured.py."""
    ap.add_argument('--thin', type=float, default=1.0)
    ap.add_argument('--risol', type=float, default=R_SAT, help='the radius of the isolation sphere, h70^-1 Mpc')
    ap.add_argument('--bins', default=','.join(f'{b:g}' for b in BINS), help='five edges of log10 of the stars, h70^-2 Msun')
    ap.add_argument('--tag', default='', help='a name for a run with another radius or other bins, or other kept shares')
    ap.add_argument('--drive', default=os.environ.get('DRIVE', 'gathered'), choices=('gathered', 'whole'),
                    help="the hosts' drive: the rule's drive (gathered, the default) or the drive on the whole field")


def run_name(args):
    """The catalogue's name: its box, its share drawn, its tag and its hosts' drive."""
    return f'z{Z:g}-L{SIDE:g}-N{CELLS}-s{SEED}-thin{args.thin:g}' + (f'-{args.tag}' if args.tag else '') + f'-{args.drive}'


def save(args, res):
    """The table, runs/boxes/satellites-<run>.npz."""
    os.makedirs(BOXES, exist_ok=True)
    path = os.path.join(BOXES, f'satellites-{run_name(args)}.npz')
    np.savez(path, **res)
    return path
