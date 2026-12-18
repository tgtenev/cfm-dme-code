r"""The web with the mass threshold at three masses, or set by the contrast of the pattern on a system's own scale.

The question. Paper II places the mass threshold near a host halo mass of 10^13 solar masses in M200c, the same at
every redshift (§§4.2 and 5.1). At the lenses' redshift of 0.2 that mass is the one whose own region, the sphere that
holds it at the mean matter density, has an rms linear contrast of 1.41. A threshold set by the contrast on a system's
own scale would fall with redshift as the pattern's contrast does. The lenses, the groups and the clusters lie at
redshifts near 0.2 and cannot tell the two apart; the web's lensing reaches higher redshifts.

What it computes. halo_model.py with the bodies under the law ended at their binding radii, as in the run edges
(web_edges.py, its profile 'continuous', the stage-2 arrays read and not recomputed), under the rule's drive, standard
halos above the threshold and the baryons outside bodies on the capped pattern of the dark sessile mass
(web_bodies.capped_baryons). The three tables that halo_model.py builds for thresholds of 10^12.5, 10^13 and 10^13.5
solar masses hold three specifications instead:
    a mass M     a body is a standard halo above M, at every redshift;
    a contrast s a body is a standard halo where the rms linear contrast on its own scale, sigma(M, z) of stage 1, lies
                 below s, so the threshold mass falls with redshift.
The mass grid has a step of 0.1 dex, and a node stands for the 0.1 dex round it. A threshold inside a node's interval
gives the node the two parts in proportion, so a mass of 10^12.95 is halo_model.py's threshold of 10^13.

It supports Paper II §4.2 and Table 1 (with standard halos above the threshold the shear's chi2 is 411, 487 and 1,197
at 10^12.5, 10^13 and 10^13.5 solar masses; with the amplitude fitted, shear_fitted_amplitude.py) and §5.1 (the runs
fix the contrast at 1.45, near that of their threshold mass of 10^12.95, and at that contrast the threshold falls to
10^11.8 solar masses at redshift 1 and 10^10.5 at redshift 2).

The runs (common/runs.py) and their outputs, beside this script:
    web-threshold-mass        (no option)            the masses 10^12.45, 10^12.95, 10^13.45     web_threshold-mass-results.txt
    web-threshold-contrast    THRESHOLD=contrast     the contrasts 1.4, 1.45, 1.5                web_threshold-contrast-results.txt

Inputs: the run edges (stage 2) and the run base (stage 1); under the data folder given as the first argument (default
data/ at the repository root) those of samples.Web (planck2018-lensing/, act-dr6/v1.2/, kids1000/xipm_k1000.fits).
Commands, from the repository root:
    python -I -B web/web_threshold.py data --workers 6                         a few minutes
    THRESHOLD=contrast python -I -B web/web_threshold.py data --workers 6
With --report a run's results file is written from its stored stages, in a few seconds. Needs numpy, scipy, astropy
and camb.
"""
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
THRESHOLD = os.environ.get('THRESHOLD', 'mass')
assert THRESHOLD in ('mass', 'contrast'), THRESHOLD
SPECS = ((('mass', 12.45), ('mass', 12.95), ('mass', 13.45)) if THRESHOLD == 'mass'
         else (('contrast', 1.4), ('contrast', 1.45), ('contrast', 1.5)))
RUN = f'web-threshold-{THRESHOLD}'
os.environ['RUN_NAME'] = RUN
sys.path.insert(0, HERE)
import web_bodies as wb  # noqa: E402

np, lc, hm, runs = wb.np, wb.lc, wb.hm, wb.runs
SRC_RUN = 'edges'
SRC_CK = runs.checkpoints('halos', SRC_RUN)
SLOT = 1                                             # the bodies ended at one binding radius
wb.capped_baryons()
BELOW_TEXT = (f'every body under the law ended at its binding radius, as in the run {SRC_RUN}; '
              'the baryons outside bodies on the capped pattern of the dark sessile mass')
MODE = 'continuous'
OUTFILE = os.path.join(HERE, f'web_threshold-{THRESHOLD}-results.txt')
THR = tuple(hm.THRESHOLDS)
MASKS = {thr: hm.LOGM >= thr - 1e-9 for thr in THR}
STEP = 0.1


def cut(spec, s1):
    """log10 of the mass above which a body is a standard halo, at each redshift of the table."""
    kind, v = spec
    nz = hm.ZTAB.size
    if kind == 'mass':
        return np.full(nz, v)
    out = np.empty(nz)
    for iz in range(nz):
        s = s1['sigma'][iz]                          # falls with the mass
        if v >= s[0]:
            out[iz] = hm.LOGM[0] - 1.0               # every body of the grid is a standard halo
        elif v <= s[-1]:
            out[iz] = hm.LOGM[-1] + 1.0              # every body of the grid is under the law
        else:
            out[iz] = float(np.interp(-v, -s, hm.LOGM))
    return out


def std_weight(spec, s1):
    """The share of each node of the mass grid that is a standard halo, (nz, nm)."""
    t = cut(spec, s1)
    return np.clip(np.round((hm.LOGM[None, :] + 0.5 * STEP - t[:, None]) / STEP, 9), 0.0, 1.0)


def _task2_stored(a):
    """The stage-2 arrays of the run that supplies the bodies under the law, as stored."""
    iz, ie, z, e, b = a
    with np.load(os.path.join(SRC_CK, f'stage2_z{iz:02d}.npz'), allow_pickle=False) as d:
        # the run that supplies the bodies must lie on this run's grid of ambient fields
        assert d['u'].shape[1] == hm.EGRID.size, (SRC_CK, d['u'].shape, hm.EGRID.size)
        u = np.repeat(d['u'][SLOT, ie][None], 3, axis=0)
        mnet = np.repeat(d['mnet'][SLOT, ie][None], 3, axis=0)
        rb, mrb, r90 = d['reach'][ie].copy(), d['mreach'][ie].copy(), d['r90'][ie].copy()
    return iz, ie, u, mnet, rb, mrb, r90


_CT = hm.content_tables


def tables_by_redshift(s1, s2, n, b, unfw, Mstd, wstd):
    """halo_model.content_tables with the two masks replaced by a share of each node at each redshift."""
    w = hm.mass_weights()
    nz, ne, nk = hm.ZTAB.size, hm.EGRID.size, hm.KTAB.size
    Fe, Qe = np.zeros((3, nz, ne, nk)), np.zeros((3, nz, ne, nk))
    F0, Q0 = np.zeros((nz, nk)), np.zeros((nz, nk))
    on, bn = np.zeros((3, nz, ne)), np.zeros((3, nz, ne))
    orc, br = np.zeros((nz, ne)), np.zeros((nz, ne))
    for iz in range(nz):
        wl, ws = w * (1.0 - wstd[iz]), w * wstd[iz]
        ub, mb = s2['ub'][iz], s1['mbar'][iz]
        Mh = Mstd[iz] * hm.H
        F0[iz] = (ws * n[iz] * b[iz] * Mh) @ (unfw[iz] - 1.0) / hm.RHO_M
        Q0[iz] = (ws * n[iz] * Mh ** 2) @ unfw[iz] ** 2 / hm.RHO_M ** 2
        for im in range(3):
            u = s2['u'][im, iz]
            Fe[im, iz] = np.einsum('m,emk->ek', wl * n[iz] * b[iz], (u - ub[None]) * hm.H) / hm.RHO_M
            Qe[im, iz] = np.einsum('m,emk->ek', wl * n[iz], (u * hm.H) ** 2) / hm.RHO_M ** 2
            ph = (s2['mnet'][im, iz] - mb[None]) * hm.H
            on[im, iz] = ph @ (wl * n[iz]) / hm.RHO_C
            bn[im, iz] = ph @ (wl * n[iz] * b[iz]) / hm.RHO_M
        pr = (s2['mreach'][iz] - mb[None]) * hm.H
        orc[iz] = pr @ (wl * n[iz]) / hm.RHO_C
        br[iz] = pr @ (wl * n[iz] * b[iz]) / hm.RHO_M
    return dict(Fe=Fe, Qe=Qe, F0=F0, Q0=Q0, om_net=on, om_reach=orc, bw_net=bn, bw_reach=br)


def content_tables_spec(s1, s2, n, b, unfw, Mstd, law, std):
    """The three threshold tables of halo_model.py hold the three specifications; the other tables are its own."""
    std_b, law_b = np.asarray(std, bool), np.asarray(law, bool)
    for thr, spec in zip(THR, SPECS):
        if np.array_equal(std_b, MASKS[thr]) and np.array_equal(law_b, ~MASKS[thr]):
            return tables_by_redshift(s1, s2, n, b, unfw, Mstd, std_weight(spec, s1))
    return _CT(s1, s2, n, b, unfw, Mstd, law, std)


hm._task2 = _task2_stored
hm.content_tables = content_tables_spec


def report():
    new4, new5 = wb.load(hm.CK, 'stage4.json'), wb.load(hm.CK, 'stage5.json')
    s1 = hm.load_npz(os.path.join(hm.CK, 'stage1.npz'))
    kc = hm.KEY
    cell = lambda s, k, c: f'{1 / s[k]:6.3f} ({s[c]:7.1f})'
    row = lambda s: f"Planck {cell(s, 'pl_alpha', 'pl_chi2')}  ACT {cell(s, 'act_alpha', 'act_chi2')}  shear {cell(s, 'sh_alpha', 'sh_chi2')}"
    iz = hm.zi(0.25)
    L = ["The web when the mass threshold follows the contrast of the pattern on a system's own scale (web_threshold.py)", lc.banner(),
         f'setup: {lc.bg.label()}; {lc.pattern_label()}; {BELOW_TEXT}',
         f'the run that supplies the bodies under the law: {wb.rel(SRC_CK)}', f'this run: {wb.rel(hm.CK)}',
         'Model over data is the inverse of the fitted amplitude; chi2 at unit amplitude. Planck 2018 lensing (9 bins), ACT DR6 lensing (10 bins),',
         'KiDS-1000 shear (225 points, intrinsic alignment off), each at its own fixed point of the ambient field.', '']
    for thr, spec in zip(THR, SPECS):
        key = f'gal{thr:g}:{MODE}|{kc}'
        s = new5['fixed'][key]
        t = cut(spec, s1)
        lab = f'log M {spec[1]:g}' if spec[0] == 'mass' else f'contrast {spec[1]:g}'
        L.append(f"  {lab:13s} {row(s)}")
        # the field lies far below 0.0001, so it is given to six decimals
        L.append(f"  {'':13s} log10 of the threshold mass at z = 0, 0.2, 0.5, 1, 2, 3: " + ', '.join(f'{t[hm.zi(z)]:.2f}' for z in (0.0, 0.2, 0.5, 1.0, 2.0, 3.0))
                 + f"; ambient field at z = 0.25 {new4['fixed'][key]['e'][iz]:.6f} a_MOND; phantom mass at z = 0, "
                 + f"the largest enclosed, {new4['fixed'][key]['omega_net'][0]:.3f}" + ' of the critical density')
    for var, lab in (('std-bodies', 'standard halos for every body'), ('faults', 'the pattern alone, no bodies')):
        L.append(f"  {lab:32s} {row(new5['fixed'][f'{var}|{kc}'])}")
    text = '\n'.join(L) + '\n'
    with open(OUTFILE, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print(text)


def main():
    if '--report' not in sys.argv:
        try:
            wb.make_run()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
    report()


if __name__ == '__main__':
    main()
