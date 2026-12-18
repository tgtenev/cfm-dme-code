r"""The web's model of record: the bodies below the mass threshold ended at their binding radii, and the groups and
clusters above it with their dark mass.

The model (Paper II §4.2). Below the mass threshold of 10^13 solar masses in M200c every body holds the boosted field of
its gathered mass, the baryons less a uniform loss inside the edge (Eq. 7), ended at its binding radius, under the rule's
drive: the bodies of the run edges (web_edges.py, its profile 'continuous'), read from its stage 2 and not recomputed.
Above the threshold a group or cluster holds an unboosted mass kappa M200c in the shape of its standard halo,
truncated at r200c, its baryons with a dark mass. SYSTEMS names kappa:
    fitted     (the default) kappa = 7.6 M_bar / M200c, the dark mass at 6.6 times the baryons that Paper II §5.1 fits;
    cosmic     kappa = M_bar / (f_b M200c), the dark mass in the cosmic proportion to the baryons, 5.39 with the
               neutrinos counted;
    standard   kappa = 1, the standard halo, with dark mass at 5.4 to 9.3 times the baryons (systems_dark_multiple.py).
The baryons outside bodies follow the capped pattern of the dark sessile mass (BARYONS_OUTSIDE=capped, the default;
web_bodies.capped_baryons) or the linear field (BARYONS_OUTSIDE=linear). Under the rule's drive a system's own
gathered mass, the baryons in excess of the cosmic proportion to its dark mass at each radius, hot gas included,
    M_g(<r) = max[M_b(<r) - (kappa M_NFW(<r) - M_b(<r)) f_b / (1 - f_b), 0],
is boosted only where it is positive. halo_model.py's three profiles of the systems hold three treatments of it:
    'none'         no boost in the system, the model of record;
    'continuous'   the system's gathered mass boosted under the drive on the whole field, g = g_rest + nu(sqrt(g^2 +
                   e^2) / a0) g_g, with g_rest the field of the rest of the system and e the ambient field;
    'point-wise'   the system's gathered mass boosted under the rule's drive, g = nu(g / a0) g_g, its own field alone.
The systems enter the halo-model tables through the standard part, F_0 and Q_0 with the mass kappa M200c, and the
phantom mass u_ph of their boosted gathered mass adds to the field-dependent part,
    F_e += sum n b u_ph / rho_m,     Q_e += sum n [2 kappa M u u_ph + u_ph^2] / rho_m^2,
in the tables of the threshold 10^13; the other tables are those of halo_model.py. The results compare each with the
bodies of the run edges and standard halos above the threshold, the baryons outside bodies on the linear field.

It supports Paper II §4.2, Table 1, and §6.1, Table 2: the model of record lenses the microwave background at 1.00 of
the Planck power and 0.99 of the ACT power and the shear at 1.68 times the data, a chi2 of 420.9 on 225 points (279.5
with the amplitude fitted, shear_fitted_amplitude.py); standard halos above the threshold give 487 at 1.82 times the
data, the cosmic proportion 340 at 1.47; caps of 0.8 and 1.2 give 398 and 438; the baryons outside bodies on the
linear field 427; standard halos on every body 329.0. Under the drive on the whole field (DRIVE=whole) the model of
record fits the shear's shape at 272.1 with the amplitude fitted (Paper II §4.2), and with standard halos above the
threshold the bodies below it cost the shear 51 against standard halos on every body, or 4.7 with the amplitude
fitted (Paper II Appendix A); shear_fitted_amplitude.py computes both from this script's runs.

The runs (common/runs.py) and their outputs, beside this script:
    web-model                    (no option)                web_model-results.txt
    web-model-cosmic             SYSTEMS=cosmic             web_model-cosmic-results.txt
    web-model-standard           SYSTEMS=standard           web_model-standard-results.txt
    web-model-cap0.8             SESSILE_CAP=0.8            web_model-cap0.8-results.txt
    web-model-cap1.2             SESSILE_CAP=1.2            web_model-cap1.2-results.txt
    web-model-linear-baryons     BARYONS_OUTSIDE=linear     web_model-linear-baryons-results.txt
    web-model-whole-field        DRIVE=whole                web_model-whole-field-results.txt
    web-model-standard-whole-field
                                 SYSTEMS=standard DRIVE=whole
                                                            web_model-standard-whole-field-results.txt
With --curves the script writes, from a run's stored stages, the lensing power of the microwave background and the
shear xi+ of the deepest source bin of each of the three profiles at its fixed point, web_model-figdata.json for the
model of record (Paper II Figure 3). With DRIVE=whole the bodies below the threshold come from the run
edges-whole-field (web_edges.py with DRIVE=whole), on its grid of ambient fields, and the run is named with the suffix
-whole-field.

Inputs: the run edges (stages 2, 4 and 5; edges-whole-field with DRIVE=whole) and the run base (stage 1); under the data folder given as the first argument
(default data/ at the repository root) those of samples.Web (planck2018-lensing/, act-dr6/v1.2/,
kids1000/xipm_k1000.fits).
Commands, from the repository root:
    python -I -B web/web_model.py data --workers 6                 the run web-model, a few minutes
    SYSTEMS=cosmic python -I -B web/web_model.py data --workers 6  and so on for the other runs above
    python -I -B web/web_model.py data --curves                    web_model-figdata.json, about a minute
With --report a run's results file is written from its stored stages, in a few seconds. Needs numpy, scipy, astropy
and camb.
"""
import json
import math
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEMS = os.environ.get('SYSTEMS', 'fitted')
assert SYSTEMS in ('cosmic', 'standard', 'fitted'), SYSTEMS
BARYONS_OUTSIDE = os.environ.get('BARYONS_OUTSIDE', 'capped')
assert BARYONS_OUTSIDE in ('linear', 'capped'), BARYONS_OUTSIDE
SESSILE_CAP = float(os.environ.get('SESSILE_CAP', '1.0'))
WHOLE = os.environ.get('DRIVE', 'gathered') == 'whole'
RUN = ('web-model' + ('' if SYSTEMS == 'fitted' else '-' + SYSTEMS) + ('' if SESSILE_CAP == 1.0 else f'-cap{SESSILE_CAP:g}')
       + ('' if BARYONS_OUTSIDE == 'capped' else '-linear-baryons') + ('-whole-field' if WHOLE else ''))
os.environ['RUN_NAME'] = RUN
sys.path.insert(0, HERE)
import web_bodies as wb  # noqa: E402

np, lc, hm, runs = wb.np, wb.lc, wb.hm, wb.runs
BELOW_RUN = 'edges-whole-field' if WHOLE else 'edges'
BELOW_CK = runs.checkpoints('halos', BELOW_RUN)
BELOW_SLOT, BELOW_KEY = 1, 'gal13:continuous'        # the bodies ended at one binding radius
BELOW_TEXT = f'every body below 10^13 solar masses ended at its binding radius, as in the run {BELOW_RUN}'
if BARYONS_OUTSIDE == 'capped':
    wb.capped_baryons()
    BELOW_TEXT += '; the baryons outside bodies on the capped pattern of the dark sessile mass'
BIG = hm.LOGM >= 13.0 - 1e-9
FITTED = 6.6                                         # the dark mass over the baryons that Paper II §5.1 fits
A0 = lc.A0
LAM = math.log1p(lc.DELTA_FV)
OUTFILE = os.path.join(HERE, f'web_model{RUN[len("web-model"):]}-results.txt')
SLOTS = {'none': 'no boost in the system', 'continuous': 'the excess boosted, the drive on the whole field',
         'point-wise': "the excess boosted, the rule's drive"}


def nu_tot(X):
    return 1.0 + lc.DELTA_FV / np.expm1(np.minimum(LAM * np.maximum(X, 1e-12), 700.0))


def field_whole(gs, gr, e):
    """The total field when the field gs of the gathered mass is boosted under the whole field and gr is not:
    g = gr + nu gs, with the drive sqrt(g^2 + e^2) / a0."""
    drive = lambda g: np.sqrt(g * g + e * e) / A0
    lo = gr + gs
    hi = gr + gs * nu_tot(drive(lo))
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        f = mid - gr - gs * nu_tot(drive(mid))
        hi = np.where(f > 0, mid, hi)
        lo = np.where(f > 0, lo, mid)
    return 0.5 * (lo + hi)


def field_gathered(gs):
    """The field of the gathered mass boosted under the rule's drive, which holds that field alone: g = nu(g / a0) gs."""
    lo, hi = gs.copy(), gs * 1e6 + 1e-300
    for _ in range(100):
        mid = np.sqrt(np.maximum(lo, 1e-300) * hi)
        up = nu_tot(mid / A0) * gs > mid
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return np.sqrt(np.maximum(lo, 1e-300) * hi)


def kappa(mbar):
    """The share of the standard halo's mass that a system holds as unboosted mass, for every body."""
    if SYSTEMS == 'standard':
        return np.ones_like(mbar)
    if SYSTEMS == 'fitted':
        return np.where(BIG, (1.0 + FITTED) * mbar / 10.0 ** hm.LOGM, 1.0)
    return np.where(BIG, np.minimum(1.0, mbar / (hm.FB * 10.0 ** hm.LOGM)), 1.0)


def systems(z, e, b):
    """The systems above the threshold on the radial grid: their baryons and the phantom mass of their gathered mass in
    the three profiles, as enclosed masses in solar masses."""
    r = hm.RGRID
    rm = r * lc.MPC
    Mb_all = wb._BARYONS(r, b)
    mtot = Mb_all[:, -1]
    M200 = 10.0 ** hm.LOGM[BIG]
    c, r200 = b['c200'][BIG], b['r200'][BIG]
    mm = lambda x: np.log1p(x) - x / (1.0 + x)
    kap = kappa(mtot)[BIG]
    Mnfw = (kap * M200)[:, None] * mm(np.minimum(r[None, :], r200[:, None]) * c[:, None] / r200[:, None]) / mm(c)[:, None]
    k = lc.G * lc.MSUN / rm[None, :] ** 2
    Mb = Mb_all[BIG]
    # the baryons in excess of the cosmic proportion to the system's dark mass; the rest is not boosted
    mg = np.maximum(Mb - np.maximum(Mnfw - Mb, 0.0) * hm.FB / (1.0 - hm.FB), 0.0)
    gs, gr = k * mg, k * np.maximum(Mnfw - mg, 0.0)
    ph = np.zeros((3, M200.size, r.size))
    ph[1] = (field_whole(gs, gr, e * lc.A_MOND) - gr - gs) / k
    ph[2] = (field_gathered(gs) - gs) / k
    return dict(mtot=mtot[BIG], ph=ph)


def _task2_systems(a):
    """The stage-2 arrays of the run of the bodies below the threshold, with the phantom mass of the systems'
    gathered mass in their rows."""
    iz, ie, z, e, b = a
    with np.load(os.path.join(BELOW_CK, f'stage2_z{iz:02d}.npz'), allow_pickle=False) as d:
        # the run of the bodies below the threshold must lie on this run's grid of ambient fields
        assert d['u'].shape[1] == hm.EGRID.size, (BELOW_CK, d['u'].shape, hm.EGRID.size)
        u = np.repeat(d['u'][BELOW_SLOT, ie][None], 3, axis=0)
        mnet = np.repeat(d['mnet'][BELOW_SLOT, ie][None], 3, axis=0)
        rb, mrb, r90 = d['reach'][ie].copy(), d['mreach'][ie].copy(), d['r90'][ie].copy()
    s = systems(z, e, b)
    u[:, BIG] = hm.transform(s['ph'], hm.transform_matrix(z))
    mnet[:, BIG] = s['mtot'][None, :] + np.max(s['ph'], axis=2)
    return iz, ie, u, mnet, rb, mrb, r90


_CT = hm.content_tables


def content_tables_systems(s1, s2, n, b, unfw, Mstd, law, std):
    """halo_model.content_tables with the systems above 10^13 at the mass kappa M200c and with the phantom mass of their
    gathered mass."""
    if not np.array_equal(np.asarray(std, bool), BIG):
        return _CT(s1, s2, n, b, unfw, Mstd, law, std)
    kap = np.array([kappa(s1['mbar'][iz]) for iz in range(hm.ZTAB.size)])
    Mk = np.asarray(Mstd) * kap
    d = _CT(s1, s2, n, b, unfw, Mk, law, std)
    ws = hm.mass_weights() * std
    for iz in range(hm.ZTAB.size):
        Mh = Mk[iz] * hm.H
        for im in range(3):
            u = s2['u'][im, iz] * hm.H                                # (ne, nm, nk): the systems' phantom in their rows
            d['Fe'][im, iz] += np.einsum('m,emk->ek', ws * n[iz] * b[iz], u) / hm.RHO_M
            d['Qe'][im, iz] += np.einsum('m,emk->ek', ws * n[iz], 2.0 * (Mh[:, None] * unfw[iz])[None] * u + u ** 2) / hm.RHO_M ** 2
            ph = (s2['mnet'][im, iz] - s1['mbar'][iz][None]) * hm.H
            d['om_net'][im, iz] += ph @ (ws * n[iz]) / hm.RHO_C
            d['bw_net'][im, iz] += ph @ (ws * n[iz] * b[iz]) / hm.RHO_M
    return d


hm._task2 = _task2_systems
hm.content_tables = content_tables_systems
if 'gal13:none' not in hm.VARIANTS_MAIN:
    hm.VARIANTS_MAIN.append('gal13:none')


def report():
    below5 = wb.load(BELOW_CK, 'stage5.json')
    new4, new5 = wb.load(hm.CK, 'stage4.json'), wb.load(hm.CK, 'stage5.json')
    kc = hm.KEY
    cell = lambda s, k, c: f'{1 / s[k]:6.3f} ({s[c]:7.1f})'
    row = lambda s: f"Planck {cell(s, 'pl_alpha', 'pl_chi2')}  ACT {cell(s, 'act_alpha', 'act_chi2')}  shear {cell(s, 'sh_alpha', 'sh_chi2')}"
    iz = hm.zi(0.25)
    what = {'standard': 'the standard halo',
            'cosmic': "the system's baryons over the cosmic baryon share, in the standard halo's shape",
            'fitted': f"{1 + FITTED:g} times the system's baryons, the proportion fitted to the groups and clusters, in the standard halo's shape"}[SYSTEMS]
    L = ['The web with the bodies below 10^13 solar masses ended at their binding radii and the systems above it with their dark mass (web_model.py)',
         lc.banner(),
         f'setup: {lc.bg.label()}; {lc.pattern_label()}; {BELOW_TEXT}',
         f'the unboosted mass of a system: {what}',
         "the source of a system's boost: the baryons, hot gas included, in excess of the cosmic proportion to the system's dark mass at each radius",
         f'the run that supplies the bodies below the threshold: {wb.rel(BELOW_CK)}', f'this run: {wb.rel(hm.CK)}',
         'Model over data is the inverse of the fitted amplitude; chi2 at unit amplitude. Planck 2018 lensing (9 bins), ACT DR6 lensing (10 bins),',
         'KiDS-1000 shear (225 points, intrinsic alignment off), each at its own fixed point of the ambient field.', '']
    base = below5['fixed'][f'{BELOW_KEY}|{kc}']
    L.append(f"  {f'the run {BELOW_RUN}, standard halos above the threshold':58s} {row(base)}")
    for mode in hm.MODES:
        key = f'gal13:{mode}|{kc}'
        s = new5['fixed'][key]
        L.append(f"  {SLOTS[mode]:58s} {row(s)}")
        if hm.EGRID_OFFSET > 0:
            # on the extended grid the field lies far below 0.0001, so it is given to six decimals at four redshifts
            ef = new4['fixed'][key]['e']
            L.append(f"  {'':58s} ambient field at z = 0, 0.25, 0.5, 1: " + ', '.join(f'{ef[hm.zi(z)]:.6f}' for z in (0.0, 0.25, 0.5, 1.0))
                     + f" a_MOND; phantom mass at z = 0, the largest enclosed, {new4['fixed'][key]['omega_net'][0]:.3f} of the critical density; "
                     f"shear chi2 less that of the run {BELOW_RUN} {s['sh_chi2'] - base['sh_chi2']:+.1f}")
            continue
        L.append(f"  {'':58s} ambient field at z = 0.25 {new4['fixed'][key]['e'][iz]:.4f} a_MOND; phantom mass at z = 0, the largest enclosed, "
                 f"{new4['fixed'][key]['omega_net'][0]:.3f} of the critical density; shear chi2 less that of the run {BELOW_RUN} {s['sh_chi2'] - base['sh_chi2']:+.1f}")
    for var, lab in (('std-bodies', 'standard halos for every body'), ('faults', 'the pattern alone, no bodies')):
        L.append(f"  {lab:58s} {row(new5['fixed'][f'{var}|{kc}'])}")
    text = '\n'.join(L) + '\n'
    with open(OUTFILE, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print(text)


def curves():
    """The lensing power and the shear of the deepest source bin at the fixed point of each profile, as figure data."""
    import samples as smp
    import lensing_common as lens
    m = hm.Model()
    s4 = wb.load(hm.CK, 'stage4.json')
    web = smp.Web()
    wg = hm.WebGrid(web, m)
    sd = lens.load_shear(os.path.join(smp.DATA, 'kids1000', 'xipm_k1000.fits'), 'kids1000')
    sel = [i for i, row in enumerate(sd['rows']) if row[0] == 'xip' and row[1] == (5, 5)]
    out = dict(run=RUN, L=np.asarray(web.Lc).tolist(), theta55=[float(sd['rows'][i][2]) for i in sel], slots=SLOTS, curves={})
    for mode in hm.MODES:
        e = np.array(s4['fixed'][f'gal13:{mode}|{hm.KEY}']['e'])
        Pc, Ps = wg.power(f'gal13:{mode}', e, hm.A_REC)
        st = web.stats(Pc, Ps)
        cl = (2.0 / math.pi) * web.grid.cl(Pc, web.kern) * 1e7
        v = web.sm.vector(Ps)
        out['curves'][mode] = dict(cl=np.asarray(cl).tolist(), xip55=np.asarray(v)[sel].tolist(),
                                   stats={k: float(st[k]) for k in ('pl_alpha', 'pl_chi2', 'act_alpha', 'act_chi2', 'sh_alpha', 'sh_chi2')})
        print(f"  {SLOTS[mode]}: shear {1 / st['sh_alpha']:.3f} ({st['sh_chi2']:.1f}), Planck {1 / st['pl_alpha']:.3f}, ACT {1 / st['act_alpha']:.3f}")
    path = OUTFILE.replace('-results.txt', '-figdata.json')
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(out, f)
    print('figure data:', os.path.basename(path))


def main():
    if '--curves' in sys.argv:
        curves()
        return
    if '--report' not in sys.argv:
        try:
            wb.make_run()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
    report()


if __name__ == '__main__':
    main()
