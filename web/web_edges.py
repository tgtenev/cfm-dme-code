r"""The web when each body's boost ends at its binding radius.

Under the rule of gathered mass a body's boost ends at its edge, which the computations take at the binding radius:
the largest radius at which the gradient of the body's boosted field exceeds the square of the expansion rate,
where baryons at rest in the growing fabric are still bound to the body (Paper II §2.2, Eq. 8). This script puts that
edge to the web. It is web_bodies.py with each body's gathered mass of Eq. (7) ended at s times its binding radius,
s = 0.75, 1 and 1.25 in halo_model.py's three profiles:
    'none'         the edge at 0.75 binding radii,
    'continuous'   the edge at one binding radius, the adopted edge,
    'point-wise'   the edge at 1.25 binding radii,
each for the law on every body ('every system a body') and for the law below 10^13 solar masses with standard halos
above it and the baryons outside bodies on the linear field. The binding radius of each body at each redshift and
ambient field is that of the run base, which stage 2 of halo_model.py stores for the body's baryons, not depleted,
boosted by the law in the ambient field. Below the 21 fields of the run base (the grid extended to 1e-5 a_MOND) it is
computed in the same way (binding_radius_at).

It supports Paper II §4.2 and Table 1 (the edge at 0.75 and 1.25 binding radii, +137 and -87 in the shear's chi2
against the adopted edge's 493.8; every system a body, 5.89 times the data and a chi2 of 5,533), §§2.2 and 3.1 (the web's
own ambient field of 0.00003 to 0.00005 a_MOND between redshifts 0 and 1, and the binding radius over the Lagrangian
radius at redshift 0.2, 1.11 to 1.41 between 10^11.5 and 10^12.8 solar masses at that field), and through
construction_spread.py and shear_fitted_amplitude.py, Appendix A. The results end with that check of the binding
radius against the Lagrangian radius, by halo mass.

The runs (common/runs.py):
    edges                 the rule's drive (the default), on the grid extended to 1e-5 a_MOND; writes
                          web/web_edges-results.txt, with the rows of the run lagrangian-edges (web_bodies.py) beside
    edges-constructions   CONSTRUCTIONS=all: the same with the two other constructions of the halo model, the ratio to
                          the standard halo model's power and the direct halo model at 200 times the mean density, and
                          the spread of the ambient fields (Paper II Appendix A), which the run edges leaves out; writes
                          web/web_edges-variants-results.txt, whose rows equal those of the run edges, and
                          construction_spread.py reads its stages
    edges-whole-field     DRIVE=whole: the drive on the whole field, on the grid of 21 fields from 0.002 a_MOND, with
                          every reading; construction_spread.py reads its stages, and its results go into its run
                          folder, runs/edges-whole-field/halos/web_edges-results.txt

Inputs: the run base (stages 1 and 2); the run lagrangian-edges (stage 5) for the run edges; under the data folder
given as the first argument (default data/ at the repository root) those of samples.Web (planck2018-lensing/,
act-dr6/v1.2/, kids1000/xipm_k1000.fits).
Commands, from the repository root:
    python -I -B web/web_edges.py data --workers 6                              the run edges, about an hour
    CONSTRUCTIONS=all python -I -B web/web_edges.py data --workers 6            the run edges-constructions, a few
        minutes after the run edges: it copies that run's stages 1 to 3m and computes stages 4 and 5
    DRIVE=whole python -I -B web/web_edges.py data --workers 6                  the run edges-whole-field, about an hour
Each with --report writes its results file from the stored stages, in a few seconds. Needs numpy, scipy, astropy and
camb.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCALES = (0.75, 1.0, 1.25)                           # the edges of the three profiles, in binding radii
DRIVE = os.environ.get('DRIVE', 'gathered')
CONSTRUCTIONS = os.environ.get('CONSTRUCTIONS', '') == 'all'
assert not (CONSTRUCTIONS and DRIVE == 'whole'), 'the run under the whole field holds every construction already'
RUN = 'edges-whole-field' if DRIVE == 'whole' else 'edges-constructions' if CONSTRUCTIONS else 'edges'
os.environ['RUN_NAME'] = RUN
sys.path.insert(0, HERE)
import web_bodies as wb  # noqa: E402

np, lc, hm, bnd, runs = wb.np, wb.lc, wb.hm, wb.bnd, wb.runs
if RUN == 'edges':
    # the comparison of the drives needs the bodies alone; the run leaves the other readings out
    for lst in (hm.VARIANTS_SENS, hm.VARIANTS_LIT, hm.VARIANTS_200M, hm.VARIANTS_SPREAD):
        lst[:] = []
OUTFILE = {'edges': os.path.join(HERE, 'web_edges-results.txt'),
           'edges-constructions': os.path.join(HERE, 'web_edges-variants-results.txt'),
           'edges-whole-field': os.path.join(hm.RUN, 'web_edges-results.txt')}[RUN]
LAG_CK = runs.checkpoints('halos', 'lagrangian-edges')


def binding_radius_at(iz, e, b):
    """The binding radius of every body at the redshift ZTAB[iz] and the ambient field e (a_MOND), in physical Mpc, as
    halo_model._task2 computes it: the bodies b, not depleted, boosted by the law in the ambient field, and the largest
    radius at which the gradient of the boosted field exceeds the square of the expansion rate."""
    r = hm.RGRID
    Mb = wb._BARYONS(r, b)
    rm = r * lc.MPC
    gN = lc.G * Mb * lc.MSUN / rm[None, :] ** 2
    g = lc.internal_boost_unboosted_external(gN, e * lc.A_MOND)
    Meff = g * rm[None, :] ** 2 / lc.G / lc.MSUN
    return np.array([bnd.binding_radius(r, Meff[i], 'H0', float(hm.ZTAB[iz])) for i in range(Mb.shape[0])])


def binding(iz, ie, b=None):
    """The binding radius of every body at one redshift and ambient field, in physical Mpc: that of the run base, or
    below its 21 fields computed in the same way."""
    j = ie - hm.EGRID_OFFSET                          # the field's index on the grid of the run base
    if j < 0:
        if b is None:
            b = hm.bodies_at(hm.load_npz(os.path.join(wb.BASE_CK, 'stage1.npz')), iz)
        return binding_radius_at(iz, float(hm.EGRID[ie]), b)
    with np.load(os.path.join(wb.BASE_CK, f'stage2_z{iz:02d}.npz'), allow_pickle=False) as d:
        return d['reach'][j].copy()


def _task2_binding(a):
    """halo_model._task2 with the gathered mass of Eq. (7) in each profile, its edge at a multiple of the binding radius.
    Stage 2 stores the binding radius and the mass within the adopted edge."""
    iz, ie, z, e, b = a
    rb = binding(iz, ie, b)
    r = hm.RGRID
    Mb = wb._BARYONS(r, b)
    mtot = Mb[:, -1]
    nm = Mb.shape[0]
    prof = np.empty((3, nm, r.size))
    mnet = np.empty((3, nm))
    for s, sc in enumerate(SCALES):
        prof[s], mg = wb.gathered_profiles(r, Mb, np.maximum(sc * rb, 1e-6), e)
        mnet[s] = mtot + np.max(prof[s] - mg, axis=1)        # the baryons and the largest phantom enclosed
    u = hm.transform(prof, hm.transform_matrix(z))
    return iz, ie, u, mnet, rb, mnet[1].copy(), rb.copy()


hm._task2 = _task2_binding
if 'gal13:none' not in hm.VARIANTS_MAIN:
    hm.VARIANTS_MAIN.append('gal13:none')


def check():
    s1 = hm.load_npz(os.path.join(wb.BASE_CK, 'stage1.npz'))
    iz = hm.zi(0.2)
    # the ambient field near the lenses: the field of sessile mass, 0.0123 a_MOND on the grid, under the whole field,
    # and the lowest field of the grid of the run base, 0.002, under the rule's drive
    ie = int(np.argmin(np.abs(hm.EGRID - (0.0123 if DRIVE == 'whole' else 0.002))))
    rb = binding(iz, ie)
    rl = wb.lagrangian_radius(float(hm.ZTAB[iz]))
    L = [f'check: the binding radius over the Lagrangian radius at redshift {hm.ZTAB[iz]:g} and an ambient field of {hm.EGRID[ie]:.4f} a_MOND, by log10 of the halo mass']
    for lm in (11.0, 11.5, 12.0, 12.5, 12.8, 13.0, 13.5, 14.0):
        i = int(np.argmin(np.abs(hm.LOGM - lm)))
        L.append(f'   {lm:5.1f}   binding {rb[i]:6.3f} Mpc   Lagrangian {rl[i]:6.3f} Mpc   ratio {rb[i] / rl[i]:5.2f}')
    p4 = os.path.join(hm.CK, 'stage4.json')
    if hm.EGRID_OFFSET > 0 and os.path.exists(p4):
        # on the extended grid, also at the field of the grid nearest the fixed point at this redshift
        e4 = float(wb.load(hm.CK, 'stage4.json')['fixed'][f'gal13:continuous|{hm.KEY}']['e'][iz])
        je = int(np.argmin(np.abs(np.log(hm.EGRID / e4))))
        rj = binding(iz, je, hm.bodies_at(s1, iz))
        L.append(f'  the same at the field of the grid nearest the fixed point at redshift {hm.ZTAB[iz]:g} ({e4:.6f}), {hm.EGRID[je]:.6f}, '
                 f'and the change of the binding radius from {hm.EGRID[ie]:.4f}')
        for lm in (11.0, 11.5, 12.0, 12.5, 12.8, 13.0, 13.5, 14.0):
            i = int(np.argmin(np.abs(hm.LOGM - lm)))
            L.append(f'   {lm:5.1f}   binding {rj[i]:6.3f} Mpc   Lagrangian {rl[i]:6.3f} Mpc   ratio {rj[i] / rl[i]:5.2f}   change {rj[i] - rb[i]:+.3f} Mpc')
        sel = (hm.LOGM >= 11.0 - 1e-9) & (hm.LOGM < 13.0 - 1e-9)
        L.append(f'   the largest change between 10^11 and 10^13 solar masses: {np.max(np.abs(rj - rb)[sel]):.3f} Mpc')
    for line in L:
        print(line)
    return L


def report():
    lag5 = wb.load(LAG_CK, 'stage5.json') if RUN == 'edges' else None
    new4, new5 = wb.load(hm.CK, 'stage4.json'), wb.load(hm.CK, 'stage5.json')
    kc = hm.KEY
    cell = lambda s, k, c: f'{1 / s[k]:6.3f} ({s[c]:7.1f})'
    row = lambda s: f"Planck {cell(s, 'pl_alpha', 'pl_chi2')}  ACT {cell(s, 'act_alpha', 'act_chi2')}  shear {cell(s, 'sh_alpha', 'sh_chi2')}"
    iz = hm.zi(0.25)
    L = ["The web when each body's boost ends at its binding radius (web_edges.py)", lc.banner(),
         f'setup: {lc.bg.label()}; {lc.pattern_label()}; standard halos above 10^13 solar masses, the baryons outside bodies on the linear field; '
         + ('the drive on the whole field' if DRIVE == 'whole' else "the rule's drive, the drive on the field of gathered mass"),
         f'this run: {wb.rel(hm.CK)}',
         'Model over data is the inverse of the fitted amplitude; chi2 at unit amplitude. Planck 2018 lensing (9 bins), ACT DR6 lensing (10 bins),',
         'KiDS-1000 shear (225 points, intrinsic alignment off), each at its own fixed point of the ambient field.', '']
    for mode, sc in zip(hm.MODES, SCALES):
        key = f'gal13:{mode}|{kc}'
        if key not in new5['fixed']:
            continue
        L.append(f"  {f'bodies below 10^13 ended at {sc:g} binding radii':58s} {row(new5['fixed'][key])}")
        if hm.EGRID_OFFSET > 0:
            # on the extended grid the field lies far below 0.0001, so it is given to six decimals at four redshifts
            ef = new4['fixed'][key]['e']
            L.append(f"  {'':58s} ambient field at z = 0, 0.25, 0.5, 1: " + ', '.join(f'{ef[hm.zi(z)]:.6f}' for z in (0.0, 0.25, 0.5, 1.0))
                     + f" a_MOND; phantom mass at z = 0, the largest enclosed, {new4['fixed'][key]['omega_net'][0]:.3f} of the critical density")
            continue
        L.append(f"  {'':58s} ambient field at z = 0.25 {new4['fixed'][key]['e'][iz]:.4f} a_MOND; phantom mass at z = 0, the largest enclosed, "
                 f"{new4['fixed'][key]['omega_net'][0]:.3f} of the critical density")
    if lag5 is not None:
        for key, lab in (('gal13:continuous', 'the same ended at one Lagrangian radius'), ('gal13:point-wise', 'the same ended at 1.5 Lagrangian radii')):
            L.append(f"  {lab:58s} {row(lag5['fixed'][f'{key}|{kc}'])}")
    for mode, sc in zip(hm.MODES, SCALES):
        key = f'{mode}|{kc}'
        if key in new5['fixed']:
            L.append(f"  {f'every system a body, ended at {sc:g} binding radii':58s} {row(new5['fixed'][key])}")
    for var, lab in (('std-bodies', 'standard halos for every body'), ('faults', 'the pattern alone, no bodies')):
        L.append(f"  {lab:58s} {row(new5['fixed'][f'{var}|{kc}'])}")
    L += [''] + check()
    text = '\n'.join(L) + '\n'
    with open(OUTFILE, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print(text)


def copy_edges_stages():
    """The run edges-constructions shares the stages 1 to 3m of the run edges, which do not depend on the readings."""
    src = runs.checkpoints('halos', 'edges')
    os.makedirs(hm.CK, exist_ok=True)
    for f in sorted(os.listdir(src)):
        if f.startswith(('stage1', 'stage2', 'stage3')) and not os.path.exists(os.path.join(hm.CK, f)):
            wb.shutil.copyfile(os.path.join(src, f), os.path.join(hm.CK, f))


def main():
    if '--report' not in sys.argv:
        if RUN == 'edges-constructions':
            copy_edges_stages()
        wb.make_run()
    report()


if __name__ == '__main__':
    main()
