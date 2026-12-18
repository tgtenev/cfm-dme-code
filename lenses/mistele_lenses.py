r"""The lensing circular velocities of Mistele et al. (2024) turned back into surface densities, and the lens model and
the standard halo against them: Paper II Appendix B.

The data. Table 1 of Mistele, McGaugh, Lelli, Schombert and Li (2024, ApJL 969, L3), in its machine-readable form,
gives the circular velocity V_c(R) implied by weak lensing at 15 radii from 34 kpc to 2.5 Mpc, with a statistical and
a systematic error, for
    GAMA      lenses of the GAMA survey isolated with spectroscopic redshifts, one wide bin of baryonic mass;
    KiDS      the KiDS-bright lenses isolated with photometric redshifts, in the same wide bin;
    bins 1-4  the same photometric lenses in four bins of baryonic mass, 10^10.10, 10^10.66, 10^10.96 and 10^11.29
              solar masses by their Table 2.
Their isolation asks for no neighbour above a tenth of the lens's stellar mass within 4 Mpc/h70 in three dimensions.

The estimator. V_c^2 = R g_obs, and g_obs(R_a) = 4G sum_{i >= a} C_ai DeltaSigma_i (their Eqs. B1 and B4 to B7): the
deprojection of the excess surface density, interpolated linearly between the bin centres and continued as 1/R beyond
the last one. The statistical covariance of g_obs follows from independent errors of the DeltaSigma_i (their Eq. B2).

What it computes.
1. The inversion of the estimator: the DeltaSigma_i of each sample from the published velocities, and their errors
   from the published statistical errors by back-substitution of Eq. B2, with the check that the recovered surface
   densities return the published accelerations. The systematic error of the table is that of the interpolation and
   the continuation, so it does not enter a comparison made in DeltaSigma (Paper II Appendix B). lens_stacks.py takes
   the inversion from here (invert, read_table, SCAN).
2. For a lens of baryonic mass M, two models:
     own baryons, the binding radius         a stack over the ambient field of a drive on the whole field, 0.0100 a_MOND
                                             (lens_model.py): the lens's own baryons boosted, the mass round it
                                             unboosted, the boost ended at the binding radius of that profile
                                             (lens_model.whole_field_profile);
     the standard halo with its two-halo term.
   For the fourth bin the stellar-to-halo relation gives a halo of 6e13 solar masses, above the mass threshold, and
   that bin's lensing does not fit such a halo (Paper II Appendix B), so the paper does not use the bin.
3. chi2 in DeltaSigma on the bins inside and beyond 0.3 Mpc. For the two wide bins, whose mass the table does not
   state, M is fitted to the eight bins inside 0.3 Mpc with the first model (10^10.85 and 10^10.90 solar masses, which
   lens_stacks.py finds with the adopted edge as well); each model's own best mass over all fifteen bins is given beside
   it.
4. The same comparison in V_c, each model passed through the estimator.

Inputs, under the data folder given as the first argument (default data/ at the repository root):
    mistele2024-lensing-vc-2026-11-27/table1.tsv      Table 1 of Mistele et al. (2024), machine-readable
    brouwer2021-rar/extracted/                         (the linear power at the lenses' redshift, through samples.Kids)
Output: lenses/mistele_lenses-results.txt, also printed.
Command, from the repository root (a few minutes):
    python -I -B lenses/mistele_lenses.py data
Needs numpy, scipy, astropy and camb.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8')
import lens_model as lm  # noqa: E402
import numpy as np  # noqa: E402

lc, gal, bnd = lm.lc, lm.gal, lm.bnd
R = lm.R
NSHARE = lm.NSHARE
OUTFILE = os.path.join(HERE, 'mistele_lenses-results.txt')
KPC = lc.MPC / 1000.0
SPLIT = 0.3                                              # Mpc: the bins inside it fix a wide bin's mass
BIN_LOGM = (10.10, 10.66, 10.96, 11.29)                  # Mistele et al. Table 2, the four bins of the whole sample
SCAN = [round(10.55 + 0.05 * i, 2) for i in range(13)]   # log10 of the baryonic mass scanned for the wide bins
MODELS = ('binding', 'standard halo')
LABEL = {'binding': 'own baryons, the binding radius', 'standard halo': 'standard halo with its two-halo term'}


def read_table(folder):
    """sample -> list of (R_kpc, [(V, stat, syst) or None for each of the four column groups])."""
    out = {}
    with open(os.path.join(folder, 'table1.tsv'), encoding='utf-8') as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            c = line.rstrip('\n').split('\t')
            vals = []
            for k in range(4):
                g = c[2 + 3 * k: 5 + 3 * k]
                vals.append(tuple(float(x) for x in g) if len(g) == 3 and all(x.strip() for x in g) else None)
            out.setdefault(c[0], []).append((float(c[1]), vals))
    return out


def estimator_matrix(Rc):
    """C of Mistele et al. Eq. B4: g_obs(R_a) = 4G sum_i C_ai DeltaSigma_i, upper triangular."""
    n = Rc.size
    C = np.zeros((n, n))
    for a in range(n):
        Ra = Rc[a]

        def theta(i):
            return math.asin(min(1.0, Ra / Rc[i]))

        def ath(i):
            return math.atanh(math.sqrt(max(0.0, 1.0 - (Ra / Rc[i]) ** 2)))

        f = {}
        dth = {}
        for i in range(a, n - 1):
            dth[i] = theta(i) - theta(i + 1)
            f[i] = (-Ra * ath(i) + Ra * ath(i + 1) - Rc[i] * dth[i]) / (Rc[i + 1] - Rc[i])
        fcont = Rc[-1] / Ra * (1.0 - math.sqrt(max(0.0, 1.0 - (Ra / Rc[-1]) ** 2)))
        for i in range(a, n):
            if i == n - 1:
                C[a, i] = fcont + (f[n - 2] if a < n - 1 else 0.0)
            elif i == a:
                C[a, i] = dth[a] - f[a]
            else:
                C[a, i] = dth[i] - f[i] + f[i - 1]
    return C


def invert(Rkpc, V, stat):
    """DeltaSigma_i (Msun/Mpc^2) and its statistical error from the published V_c and its error (km/s)."""
    Rc = np.asarray(Rkpc, float)
    C = estimator_matrix(Rc)
    g = (np.asarray(V) * 1e3) ** 2 / (Rc * KPC)                          # m/s^2
    sg_ = 2.0 * np.asarray(V) * np.asarray(stat) * 1e6 / (Rc * KPC)
    ds = np.linalg.solve(C, g) / (4.0 * bnd.GSI)
    n = Rc.size
    var = np.zeros(n)
    ok = True
    for a in range(n - 1, -1, -1):
        rest = sum(C[a, i] ** 2 * var[i] for i in range(a + 1, n))
        var[a] = (sg_[a] ** 2 / (4.0 * bnd.GSI) ** 2 - rest) / C[a, a] ** 2
        if var[a] <= 0:
            ok = False
    return C, g, sg_, ds, var, ok


def main():
    L = []

    def P(s=''):
        L.append(s)
        print(s, flush=True)

    import samples as smp
    P('The lensing circular velocities of Mistele et al. (2024) in surface density, against the lens model and the standard halo')
    P(lc.banner())
    P(f'setup: {lc.bg.label()}; {lc.pattern_label()}; the drive on the whole field, its median ambient field {lm.E_WHOLE:g} of 1.2e-10 m/s^2')
    tab = read_table(os.path.join(gal.DATA, 'mistele2024-lensing-vc-2026-11-27'))
    lp = smp.Kids().lp
    scales = lm.maxwell_scales()
    cache = {}

    def profiles(logM):
        if logM in cache:
            return cache[logM]
        Mgal = 10.0 ** logM
        Mh = lc.moster_halo(gal.mstar_from_mgal(Mgal), gal.Z_LENS)
        c = lm.comps_of(Mh, lp)
        Mn = lm.newton_profile(Mgal, c)
        acc = np.zeros_like(R)
        for sc in scales:
            acc += lm.ended(lm.whole_field_profile(Mgal, c, sc), Mn, R, lm.whole_field_binding_radius(Mgal, c, sc))
        out = {'binding': acc / NSHARE}
        n1h, n2h, b2h = lc.standard_pattern_mass(R, Mh, gal.Z_LENS, lp, standard=True, f2h=1.0)
        out['standard halo'] = Mgal + n1h + n2h + b2h
        cache[logM] = (out, dict(halo=Mh, binding=lm.whole_field_binding_radius(Mgal, c)))
        return cache[logM]

    def model_ds(logM, name, Rkpc):
        return lc.esd_from_mass(np.asarray(Rkpc) / 1000.0, R, profiles(logM)[0][name])       # Msun/Mpc^2

    samples = [('GAMA, spectroscopic isolation, one wide bin', 'GAMA (not split by mass)', 0, None),
               ('KiDS-bright, photometric isolation, the same wide bin', 'All (not split by mass)', 0, None)]
    samples += [(f'KiDS-bright, photometric isolation, bin {k + 1}, 10^{BIN_LOGM[k]:.2f} Msun', 'All', k, BIN_LOGM[k]) for k in range(4)]
    for title, key, col, logM_given in samples:
        rows = [(r_, v[col]) for r_, v in tab[key] if v[col] is not None]
        Rk = np.array([r_ for r_, _ in rows])
        V, st, sy = (np.array([v[j] for _, v in rows]) for j in range(3))
        C, g, sg_, ds, var, ok = invert(Rk, V, st)
        err = np.sqrt(np.where(var > 0, var, np.nan))
        inner, outer = Rk / 1000.0 <= SPLIT, Rk / 1000.0 > SPLIT
        P(f'\n{title}: {Rk.size} bins from {Rk[0]:.0f} to {Rk[-1]:.0f} kpc')
        P('  radius (kpc), V_c (km/s) with its statistical and systematic errors, and the surface density recovered from it (Msun/pc^2) with its error')
        for i in range(Rk.size):
            P(f'    {Rk[i]:8.1f}   {V[i]:7.1f} +- {st[i]:5.1f} (syst {sy[i]:6.1f})    {ds[i] / 1e12:8.3f} +- {err[i] / 1e12:6.3f}')
        if not ok:
            P('  the back-substitution gives a negative variance in some bin: the errors of the surface densities are not independent as assumed, and chi2 is not given for this sample')
            continue
        chk = float(np.max(np.abs(C @ ds * 4.0 * bnd.GSI / g - 1.0)))
        P(f'  check: the recovered surface densities return the published accelerations to {chk:.1e}; '
          f'signal over error beyond {SPLIT:g} Mpc: {", ".join(f"{ds[i] / err[i]:+.1f}" for i in np.where(outer)[0])}')

        def chi(logM, name, sel):
            return float(np.sum(((ds[sel] - model_ds(logM, name, Rk[sel])) / err[sel]) ** 2))

        def amp(logM, name, sel):
            mo = model_ds(logM, name, Rk[sel])
            F = float(np.sum(mo ** 2 / err[sel] ** 2))
            return float(np.sum(mo * ds[sel] / err[sel] ** 2)) / F, 1.0 / math.sqrt(F)

        if logM_given is None:
            scan_in = {lm_: chi(lm_, 'binding', inner) for lm_ in SCAN}
            logM = min(scan_in, key=scan_in.get)
            P(f'  the mass from the {int(inner.sum())} bins inside {SPLIT:g} Mpc with the first model: chi2 by log10 M: '
              + ', '.join(f'{lm_:.2f}: {c2:.1f}' for lm_, c2 in scan_in.items()))
            P(f'  mass taken: 10^{logM:.2f} Msun')
        else:
            logM = logM_given
        info = profiles(logM)[1]
        P(f'  for 10^{logM:.2f} Msun: halo {info["halo"]:.2e} Msun, binding radius {info["binding"]:.2f} Mpc')
        P(f'  chi2 in surface density at that mass: inside {SPLIT:g} Mpc ({int(inner.sum())} bins), beyond it ({int(outer.sum())} bins), beyond 0.5 Mpc '
          f'({int((Rk > 500).sum())} bins), and the data over the model beyond {SPLIT:g} Mpc')
        base = None
        for name in MODELS:
            ci, co, c5 = chi(logM, name, inner), chi(logM, name, outer), chi(logM, name, Rk > 500)
            a, ae = amp(logM, name, outer)
            if base is None:
                base = co
            P(f'    {LABEL[name]:44s} {ci:7.1f}  {co:7.1f}  {c5:7.1f}   against the first {co - base:+7.1f}   data over model {a:5.2f} +- {ae:4.2f}')
        zero = float(np.sum((ds[outer] / err[outer]) ** 2))
        P(f'    {"no signal":44s} {"":7s}  {zero:7.1f}  {float(np.sum((ds[Rk > 500] / err[Rk > 500]) ** 2)):7.1f}')
        if logM_given is None:
            P('  each model at its own best mass over all bins: log10 M, chi2 on all bins, chi2 beyond the split')
            for name in MODELS:
                allc = {lm_: chi(lm_, name, np.ones(Rk.size, bool)) for lm_ in SCAN}
                lb = min(allc, key=allc.get)
                P(f'    {LABEL[name]:44s} {lb:.2f}   {allc[lb]:7.1f}   {chi(lb, name, outer):7.1f}')
        # the same in V_c, each model passed through the estimator
        vm = {}
        for name in MODELS:
            gm = C @ model_ds(logM, name, Rk) * 4.0 * bnd.GSI
            vm[name] = np.sqrt(np.maximum(gm, 0.0) * Rk * KPC) / 1e3
        P('  in V_c (km/s), each model passed through the estimator: radius, data, statistical error, then the binding radius and the standard halo')
        for i in range(Rk.size):
            P(f'    {Rk[i]:8.1f}   {V[i]:7.1f} +- {st[i]:5.1f}    {vm["binding"][i]:7.1f}  {vm["standard halo"][i]:7.1f}')
    with open(OUTFILE, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
