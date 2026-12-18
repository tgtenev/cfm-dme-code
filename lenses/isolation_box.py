r"""The surroundings of isolated lenses on a box of the web, under the isolation criterion of the surveys: Paper II §3.2.

The lens model gives every lens the mean surroundings of a galaxy of its halo mass. The KiDS-bright and GAMA lenses of
Brouwer et al. (2021) are selected for isolation: no other galaxy with more than a tenth of the lens's stellar mass
within a sphere of 3 Mpc (their r_sat = 3 h70^-1 Mpc, from projected and redshift distances), and a lens stellar mass
below 10^11 h70^-2 solar masses. This script applies that criterion to the bodies of a box and measures the matter
round the lenses that pass it. It supports Paper II §3.2: "On a realization of the pattern the survey's criterion of
isolation leaves 0.65 to 1.0 of those mean surroundings at 1 to 3 Mpc, a reduction that the stack does not apply"
(isolation_surroundings.py averages the two seeds).

The box (pattern_box.Box), at the lenses' redshift of 0.2, 96 Mpc/h on a side with 384^3 cells: the dark sessile mass
as a lognormal field with the capped pattern's power, the gas outside bodies as a lognormal field with the linear
power, and the bodies of the inventory of the run base placed with their bias. The bodies above 10^13 solar masses of
halo mass are placed as well, so that a lens near a group is not counted as isolated; their mass is not put on the
grid.

The selections, for lenses in the four stellar-mass bins of Brouwer et al., [8.5, 10.3, 10.6, 10.8, 11.0] in log10 of
the stellar mass in h70^-2 solar masses:
    all           every body in the bin;
    true          the criterion on the true positions and stellar masses;
    photometric   the criterion as the photometric survey applies it: every body's distance along the line of sight
                  offset by a normal error of sigma_z = 0.02 (1 + z) in redshift and its stellar mass by 0.12 dex, the
                  test that Brouwer et al. made on the MICE mock (their Appendix A); the bin and the mass limit are
                  taken on the offset masses;
    photometric, flux-limited   the same, with neighbours counted only above a stellar mass of 10^9.5 or 10^10
                  h70^-2 solar masses, which stands in for the survey's limit of r < 20 at this redshift.
The line-of-sight error is larger than the box, so on the periodic box it is close to uniform; a true neighbour is
then counted with a chance of about 2 r_sat / L.

What it measures, for each selection and bin: the number of lenses and their share of the bin; the excess mass of the
dark sessile mass and of the baryons other than the lens's own inside radii of 0.5 to 20 Mpc, in units of the lens's
baryons, from the true positions; and the same over the bin's value for all lenses.

Inputs: the run base (stage 1 of halo_model.py, the inventory of bodies). Outputs: lenses/isolation_box-s<seed>-results.txt,
also printed, and the table runs/boxes/isolation-z0.2-L96-N384-s<seed>.npz, which isolation_surroundings.py reads.
Commands, from the repository root (a few minutes each, some 6 GB of memory):
    python -I -B lenses/isolation_box.py --seed 1
    python -I -B lenses/isolation_box.py --seed 2
Needs numpy, scipy, astropy and camb.
"""
import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8')
import pattern_box as pb  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

lc = pb.lc
import runs  # noqa: E402

BOXES = os.path.join(runs.RUNS, 'boxes')
Z, SIDE, CELLS = 0.2, 96.0, 384                         # the box: redshift, side (Mpc/h) and cells along a side
BINS = (8.5, 10.3, 10.6, 10.8, 11.0)                    # log10 M* / (h70^-2 Msun)
RADII = np.array([0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0])   # Mpc, physical
F_SAT = 0.1
R_SAT = 3.0                                             # h70^-1 Mpc, physical
SIG_Z = 0.02
SIG_M = 0.12                                            # dex
FLUX_LIMITS = (9.5, 10.0)                               # log10 M* / (h70^-2 Msun)


def place(box, logm_max=15.0):
    """The box's fields and every body up to logm_max: positions (Mpc/h comoving), bins, and the mass deposited for
    the bodies below the mass threshold."""
    s1, iz, z, N, V = box.s1, box.iz, box.z, box.N, box.V
    ktab, Plin = s1['ktab'], s1['Plin'][iz]
    X = pb.transfer(ktab, z)
    Pc = box.on_grid(ktab, (lc.A_PATTERN * X) ** 2 * Plin)
    Pb = box.on_grid(ktab, Plin)
    wk = box.fft(box.rng.standard_normal((N, N, N), dtype=np.float32))
    Gc = box.lognormal(Pc, wk)
    Gb = box.lognormal(Pb, wk)
    del wk, Pc, Pb
    ddark = np.exp(Gc - Gc.var() / 2.0)
    ddark /= ddark.mean()
    ddark -= 1.0
    del Gc
    dgas = np.exp(Gb - Gb.var() / 2.0)
    dgas /= dgas.mean()
    dgas -= 1.0
    logm = s1['logm']
    sel = np.where((logm >= pb.LOGM_MIN - 1e-9) & (logm <= logm_max + 1e-9))[0]
    dlnM = 0.1 * math.log(10.0)
    nbar = s1['n_t08'][iz][sel] * dlnM
    mbar = s1['mbar'][iz][sel]
    bias = s1['bias'][iz][sel]
    counts = box.rng.poisson(nbar * V)
    light = logm[sel] < pb.M_THRESHOLD - 1e-9
    f_bod = float(np.sum((nbar * mbar)[light])) / (box.OM * lc.RHO_CRIT0_H2 / box.h) / box.FB
    mass = np.zeros(N ** 3, dtype=np.float64)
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
            if light[j]:
                i0 = np.floor(pos - 0.5).astype(np.int64)
                fr = pos - 0.5 - i0
                for dx in (0, 1):
                    for dy in (0, 1):
                        for dz in (0, 1):
                            wt = (fr[:, 0] if dx else 1 - fr[:, 0]) * (fr[:, 1] if dy else 1 - fr[:, 1]) * (fr[:, 2] if dz else 1 - fr[:, 2])
                            flat = np.ravel_multi_index(((i0[:, 0] + dx) % N, (i0[:, 1] + dy) % N, (i0[:, 2] + dz) % N), (N, N, N))
                            np.add.at(mass, flat, wt * mbar[j])
            pos_all.append(pos * box.cell)
            bin_all.append(np.full(n, sel[j]))
        del cdf
    del Gb
    dbod = (mass / box.Mcell).astype(np.float32).reshape(N, N, N)
    del mass
    dbar = (box.FB * (1.0 - f_bod)) * dgas + (dbod - dbod.mean())
    del dgas, dbod
    ddm = box.FF * ddark
    del ddark
    return ddm, dbar, np.concatenate(pos_all), np.concatenate(bin_all)


def isolated(pos_obs, mstar_obs, cand, rsat, L, mlim=None):
    """For each candidate index: no other body with more than F_SAT of its stellar mass within rsat (Mpc/h comoving),
    counting only bodies above mlim if given."""
    if mlim is not None:
        keep = np.where(mstar_obs > mlim)[0]
    else:
        keep = np.arange(pos_obs.shape[0])
    tree = cKDTree(np.mod(pos_obs[keep], L), boxsize=L)
    out = np.ones(cand.size, dtype=bool)
    hits = tree.query_ball_point(np.mod(pos_obs[cand], L), rsat)
    for n, (i, h) in enumerate(zip(cand, hits)):
        for j in h:
            k = keep[j]
            if k != i and mstar_obs[k] > F_SAT * mstar_obs[i]:
                out[n] = False
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()
    run = f'z{Z:g}-L{SIDE:g}-N{CELLS}-s{args.seed}'
    lines = []

    def say(s):
        lines.append(s)
        print(s, flush=True)

    say('The surroundings of isolated lenses on a box of the web, under the isolation criterion of the surveys (isolation_box.py)')
    say(lc.banner())
    say(f'setup: {lc.bg.label()}; {lc.pattern_label()}; box of {SIDE:g} Mpc/h with {CELLS}^3 cells at z = {Z:g}, seed {args.seed}')
    box = pb.Box(SIDE, CELLS, Z, args.seed, lambda s: None)
    h, z, L = box.h, Z, box.L
    h70 = h / 0.7
    ddm, dbar, pos, bins = place(box)
    s1 = box.s1
    mstar = s1['mstar'][box.iz][bins] * h70 ** 2                  # h70^-2 Msun
    mbar = s1['mbar'][box.iz][bins]                                # Msun
    light = s1['logm'][bins] < pb.M_THRESHOLD - 1e-9
    say(f'   {pos.shape[0]} bodies placed, {int((~light).sum())} of them above 10^{pb.M_THRESHOLD:g} solar masses of halo mass (in the catalogue, not on the grid)')
    rsat = R_SAT / h70 * (1.0 + z) * h                             # Mpc/h comoving
    E = math.sqrt(box.OM * (1.0 + z) ** 3 + 1.0 - box.OM)
    sig_los = 2997.92458 * SIG_Z * (1.0 + z) / E                    # Mpc/h comoving
    say(f'   r_sat = {R_SAT:g} h70^-1 Mpc = {rsat:.2f} Mpc/h comoving; the line-of-sight error is {sig_los:.1f} Mpc/h comoving, against a box of {L:g} Mpc/h')
    rng = np.random.default_rng(1000 + args.seed)
    pos_ph = pos.copy()
    pos_ph[:, 2] = pos[:, 2] + rng.normal(0.0, sig_los, pos.shape[0])
    mstar_ph = mstar * 10 ** rng.normal(0.0, SIG_M, mstar.size)
    lm_true, lm_ph = np.log10(mstar), np.log10(mstar_ph)
    lenses_true = np.where(light & (lm_true >= BINS[0]) & (lm_true < BINS[-1]))[0]
    lenses_ph = np.where(light & (lm_ph >= BINS[0]) & (lm_ph < BINS[-1]))[0]
    sels = {'all': (lenses_true, lm_true),
            'true': (lenses_true[isolated(pos, mstar, lenses_true, rsat, L)], lm_true),
            'photometric': (lenses_ph[isolated(pos_ph, mstar_ph, lenses_ph, rsat, L)], lm_ph)}
    for ml in FLUX_LIMITS:
        sels[f'photometric, neighbours above 10^{ml:g}'] = (lenses_ph[isolated(pos_ph, mstar_ph, lenses_ph, rsat, L, 10 ** ml)], lm_ph)
    big_t = lenses_true[lm_true[lenses_true] >= 10.0]
    big_p = lenses_ph[lm_ph[lenses_ph] >= 10.0]
    say('   the share of the lenses of 10^10 to 10^11 solar masses that each selection calls isolated (Brouwer et al. find about 32 to 37 percent'
        ' of the KiDS-bright lenses isolated, by their Appendix A):')
    for k, (sel, lm) in sels.items():
        base = big_t if k in ('all', 'true') else big_p
        say(f'      {k:38s} {float(np.isin(base, sel).mean()):.3f}')

    # the surroundings: the top-hat mean of the dark sessile mass and of the baryons at each lens's cell, at each radius
    N = box.N
    cell_of = np.floor(np.mod(pos, L) / box.cell).astype(np.int64) % N
    flat = np.ravel_multi_index((cell_of[:, 0], cell_of[:, 1], cell_of[:, 2]), (N, N, N))
    rho_m = box.OM * lc.RHO_CRIT0_H2 * h ** 2 * (1.0 + z) ** 3      # Msun / Mpc^3, physical
    vol = 4.0 / 3.0 * math.pi * RADII ** 3
    dk_d, dk_b = box.fft(ddm), box.fft(dbar)
    del ddm, dbar
    every = np.unique(np.concatenate([s for s, _ in sels.values()]))
    filt_d = np.zeros((RADII.size, every.size))
    filt_b = np.zeros((RADII.size, every.size))
    for k, r in enumerate(RADII):
        x = np.maximum(box.kmag * (r * h * (1.0 + z)), 1e-6)
        W = (3.0 * (np.sin(x) - x * np.cos(x)) / x ** 3).astype(np.float32)
        filt_d[k] = box.ifft(dk_d * W).ravel()[flat[every]]
        filt_b[k] = box.ifft(dk_b * W).ravel()[flat[every]]
    where = {b: i for i, b in enumerate(every)}
    out = dict(radii=RADII, z=z, L=L, N=N)
    say('\n   the excess mass inside r of the dark sessile mass and of the baryons other than the lens\'s own, in units of the lens\'s baryons, at r (Mpc) = '
        + ', '.join(f'{r:g}' for r in RADII))
    ref = {}
    for b in range(len(BINS) - 1):
        say(f'   bin {b + 1}, log10 M* = {BINS[b]:g} to {BINS[b + 1]:g}:')
        for k, (sel, lm) in sels.items():
            mine = sel[(lm[sel] >= BINS[b]) & (lm[sel] < BINS[b + 1])]
            if mine.size == 0:
                continue
            idx = np.array([where[i] for i in mine])
            mb = mbar[mine]
            ed = (filt_d[:, idx] * rho_m * vol[:, None]) / mb[None, :]
            eb = (filt_b[:, idx] * rho_m * vol[:, None] - mb[None, :]) / mb[None, :]
            d_m, b_m = ed.mean(axis=1), eb.mean(axis=1)
            if k == 'all':
                ref[b] = (d_m, b_m)
            n_all = int(((lm[sels['all'][0]] >= BINS[b]) & (lm[sels['all'][0]] < BINS[b + 1])).sum()) if k in ('all', 'true') else \
                int(((lm_ph[lenses_ph] >= BINS[b]) & (lm_ph[lenses_ph] < BINS[b + 1])).sum())
            rd = d_m / ref[b][0]
            rb = b_m / ref[b][1]
            tot = (d_m + b_m) / (ref[b][0] + ref[b][1])
            say(f'      {k:38s} {mine.size:6d} lenses ({mine.size / max(n_all, 1):.2f} of the bin); dark sessile mass ' + ', '.join(f'{v:.1f}' for v in d_m)
                + '; other baryons ' + ', '.join(f'{v:.1f}' for v in b_m))
            say(f'      {"":38s} over all lenses: dark sessile mass ' + ', '.join(f'{v:.2f}' for v in rd) + '; other baryons ' + ', '.join(f'{v:.2f}' for v in rb)
                + '; the two together ' + ', '.join(f'{v:.2f}' for v in tot))
            key = k.replace(' ', '_').replace(',', '').replace('^', '')
            out[f'{key}|bin{b + 1}|dark'] = d_m
            out[f'{key}|bin{b + 1}|baryons'] = b_m
            out[f'{key}|bin{b + 1}|n'] = np.array(mine.size)
    os.makedirs(BOXES, exist_ok=True)
    np.savez(os.path.join(BOXES, f'isolation-{run}.npz'), **out)
    with open(os.path.join(HERE, f'isolation_box-s{args.seed}-results.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
