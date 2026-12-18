r"""The law as written on the lensing of the web: the baryons' field of structure boosted, against the lensing of the
microwave background (Planck 2018, ACT DR6) and the KiDS-1000 cosmic shear.

Supports Paper II §4.2: applied to the baryons' field of structure, the algebraic relation gives 3.9 to 11 times the
measured lensing power of the microwave background and 13 to 220 times that of the cosmic shear (the inverse of the
amplitudes 'pl_alpha' and 'alpha' below, which web/law_as_written.py reads), and the curves of Figure 3.

The lensing contrast of the law as written is comp(k, z) delta_m with comp = f_b nu_b(k, z): the baryons' share of the
Planck 2018 fit's matter field, boosted by the law at the working pair. The boost is a band between two prescriptions
for the field that drives it: the Newtonian peculiar acceleration of each logarithmic interval of wavenumber of the
baryons' linear field ('per scale', the upper end), and the rms acceleration of that field smoothed in a top-hat of
2 Mpc acting as an external field with the quasi-linear response of an external field, nu0 sqrt(1 + 2L/3 + L^2/5) with
L the logarithmic slope of nu ('rms field', the lower end). The standard model uses the same machinery with comp = 1.
The lensing kernels are Limber integrals on the Planck 2018 background; the intrinsic alignment of the shear is off.

Inputs, under the data folder given as the first argument (default data/ at the repository root):
    planck2018-lensing/       the Planck 2018 lensing bandpowers (conservative, CMB-marginalized), covariance,
                              fiducial correction, win/ and lensdelta/ (github.com/CobayaSampler/planck_supp_data_and_covmats)
    act-dr6/v1.2/             the ACT DR6 lensing likelihood data (LAMBDA, ACT_dr6_likelihood_v1.2.tgz)
    kids1000/xipm_k1000.fits  the KiDS-1000 cosmic-shear data vector (KiDS1000_cosmic_shear_data_release.tgz)
Output: common/structure-figdata.json: the multipoles 'L' and the curves (2/pi) C_L^kk x 1e7 of the standard model and
the law as written at both ends of the band; the Planck and ACT bandpowers; for each curve the amplitude of the data
relative to it, its error and the chi2 at unit amplitude ('cmb': Planck, 9 bins; ACT, 10 bins; 'shear': 225 points, with
the chi2 at the best amplitude); the ambient field taken for the law as written at isolated lenses, 0.040 a_MOND
('ambient', law_common.E_AS_WRITTEN, the value of MOND's simple function, where the law gives 0.038); and
xi+ of the tomographic pairs (5,5) and (3,5) with the curves. A summary is printed.
Command, from the repository root (about 5 s, most of it the CAMB run):
    python -I -B common/structure.py data
Needs numpy, scipy, astropy and camb.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import law_common as lc  # noqa: E402
import lensing_common as lens  # noqa: E402
import runs  # noqa: E402
import web_lensing_core as wlc  # noqa: E402

DATA = runs.data_folder(sys.argv)
FIGDATA = os.path.join(HERE, 'structure-figdata.json')
R_SMOOTH_MPC = 2.0          # the top-hat of the rms field, Mpc comoving
CURVES = {'LCDM': 'the standard model', 'as written, rms field': 'the law as written, the rms field',
          'as written, per scale': 'the law as written, per scale'}


def boosts(tpl, kgrid_h, zgrid, omega):
    """The boosts per scale and of the rms field on a (k, z) grid for a component of density parameter omega whose
    linear contrast follows the template. Returns nu_scale, nu_rms, each of shape kgrid x z."""
    h = tpl.h
    H0 = 100.0 * h
    k_mpc = kgrid_h * h
    nu_s = np.empty((kgrid_h.size, zgrid.size))
    nu_e = np.empty_like(nu_s)
    ks_h = np.geomspace(1e-4, 30.0, 600)
    for j, z in enumerate(zgrid):
        Pl = tpl.P(np.full_like(kgrid_h, z), kgrid_h, nonlinear=False) / h ** 3
        gN = wlc.accel_per_lnk(omega, z, k_mpc, Pl, H0)
        nu_s[:, j] = lc.nu_law(gN / lc.A0)
        Prow = tpl.P(np.full_like(ks_h, z), ks_h, nonlinear=False) / h ** 3
        ye = wlc.accel_rms(omega, z, ks_h * h, Prow, H0, R=R_SMOOTH_MPC) / lc.A0
        nu0 = float(lc.nu_law(np.array([ye]))[0])
        s = float((np.log(lc.nu_law(np.array([ye * 1.001]))[0]) - math.log(nu0)) / math.log(1.001))
        nu_e[:, j] = nu0 * math.sqrt(1.0 + 2.0 * s / 3.0 + s * s / 5.0)
    return nu_s, nu_e


def main():
    print('The law as written on the lensing of the web: CMB lensing (Planck 2018, ACT DR6) and KiDS-1000 shear')
    print(lc.banner())
    tpl = lens.Template(zs=lens.default_z_cmb())
    geom = lens.ModelGeometry(om=lc.OM)
    print(f'template sigma8 = {tpl.sigma8:.4f}; Omega_m = {lc.OM}, chi_* = {geom.chi_star:.1f} Mpc/h')

    # ------------------------------------------------------------------ CMB lensing
    Lc = np.unique(np.round(np.geomspace(2, 4000, 260)).astype(int)).astype(float)
    zc = lens.cmb_lensing_z(geom, n=900)
    grid = lens.LimberGrid(geom, Lc, zc)
    Pz, _ = grid.arrays(tpl)
    kern = lens.cmb_kernel_sq(geom, zc)
    # the baryons' boosts on a coarse (k, z) table, interpolated in log k onto the Limber grids
    kt = np.geomspace(1e-4, 50.0, 160)
    zt = np.unique(np.concatenate([np.linspace(0.0, 5.0, 26), np.geomspace(5.5, 1100.0, 16)]))
    nub_s, nub_e = boosts(tpl, kt, zt, lc.OB)

    def on_grid(tab, kk, zz):
        lk = np.log(np.clip(kk, kt[0], kt[-1]))
        out = np.empty_like(kk)
        for j in range(kk.shape[1]):
            col = np.array([np.interp(zz[j], zt, tab[i, :]) for i in range(kt.size)])
            out[:, j] = np.interp(lk[:, j], np.log(kt), col)
        return out

    print('\nthe baryons\' boost per scale at k = 0.03 /Mpc: '
          + ', '.join(f'z = {z}: {float(np.interp(math.log(0.03 / tpl.h), np.log(kt), [np.interp(z, zt, nub_s[i]) for i in range(kt.size)])):.1f}'
                      for z in (0.5, 2.0)))

    def ckk(comp):
        return grid.cl(comp ** 2 * Pz, kern)

    comp_c = {'LCDM': np.ones_like(grid.k), 'as written, per scale': lc.FB * on_grid(nub_s, grid.k, zc),
              'as written, rms field': lc.FB * on_grid(nub_e, grid.k, zc)}
    curves = {name: ckk(c) for name, c in comp_c.items()}

    def full(c):
        L = np.arange(0, 4001)
        out = np.interp(L, Lc, c)
        out[:2] = 0.0
        return out

    pl = wlc.PlanckPR3Lensing(os.path.join(DATA, 'planck2018-lensing'))
    act = wlc.ACTDR6Lensing(os.path.join(DATA, 'act-dr6', 'v1.2'))
    print('\nCMB lensing: the amplitude of the data relative to each model (data = alpha x model), and chi^2 at alpha = 1')
    print('  model                                     Planck alpha     chi2 (9)     ACT alpha        chi2 (10)')
    cmb = {}
    for name in ('LCDM', 'as written, rms field', 'as written, per scale'):
        c = full(curves[name])
        ap, ape = pl.amplitude(c)
        aa, aae = act.amplitude(c)
        cmb[name] = dict(pl_alpha=float(ap), pl_err=float(ape), pl_chi2=pl.chi2(c),
                         act_alpha=float(aa), act_err=float(aae), act_chi2=act.chi2(c))
        print(f'  {CURVES[name]:40s}  {ap:7.4f} +/- {ape:.4f}  {pl.chi2(c):10.1f}   {aa:7.4f} +/- {aae:.4f}  {act.chi2(c):10.1f}')

    # ------------------------------------------------------------------ cosmic shear, KiDS-1000
    sd = lens.load_shear(os.path.join(DATA, 'kids1000', 'xipm_k1000.fits'), 'kids1000')
    sm = lens.ShearModel(sd, geom)
    Ps, _ = sm.grid.arrays(tpl)
    zs = sm.z
    comp_s = {'LCDM': np.ones_like(sm.grid.k), 'as written, rms field': lc.FB * on_grid(nub_e, sm.grid.k, zs),
              'as written, per scale': lc.FB * on_grid(nub_s, sm.grid.k, zs)}
    Cinv = np.linalg.inv(sd['cov'])
    print(f"\nKiDS-1000 cosmic shear: {len(sd['data'])} points of xi+ and xi-, survey cuts, intrinsic alignment off")
    print('  model                                     alpha (data/model)   chi2 at alpha = 1   chi2 at best alpha')
    shear = {}
    vecs = {}
    for name in ('LCDM', 'as written, rms field', 'as written, per scale'):
        v = sm.vector(comp_s[name] ** 2 * Ps)
        vecs[name] = v
        d = sd['data']
        a = float((v @ Cinv @ d) / (v @ Cinv @ v))
        r1 = d - v
        ra_ = d - a * v
        shear[name] = dict(alpha=a, chi2=float(r1 @ Cinv @ r1), chi2_best=float(ra_ @ Cinv @ ra_), n=len(d))
        print(f'  {CURVES[name]:40s}  {a:10.4f}            {shear[name]["chi2"]:12.1f}       {shear[name]["chi2_best"]:10.1f}')

    # ------------------------------------------------------------------ the ambient field taken for the law as written
    amb = {'as written': lc.E_AS_WRITTEN}
    print('\nthe ambient field taken for the law as written at isolated lenses, MOND\'s value (the law gives 0.038), median,'
          ' units of a_MOND = 1.2e-10 m/s^2, against the '
          'ceilings 0.024 (flat to 300 kpc) and 0.011 (to 1 Mpc)')
    for k_, v in amb.items():
        print(f'  {k_:14s} {v:.4f}   {v / 0.024:5.2f} of the 300 kpc ceiling   {v / 0.011:5.2f} of the 1 Mpc ceiling')

    # ------------------------------------------------------------------ the output
    fig = dict(L=Lc, curves={k: (2.0 / math.pi) * v * 1e7 for k, v in curves.items()},
               planck=dict(L=pl.Lav, y=pl.data * 1e7, err=pl.err * 1e7),
               act=dict(L=act.Lcent, y=(2.0 / math.pi) * act.data * 1e7,
                        err=(2.0 / math.pi) * np.sqrt(np.diag(act.cov)) * 1e7),
               cmb=cmb, shear=shear, ambient=amb)
    # xi+ of the tomographic pairs (5,5) and (3,5)
    for key, pair in (('xip55', (5, 5)), ('xip35', (3, 5))):
        sel = [i for i, r in enumerate(sd['rows']) if r[0] == 'xip' and r[1] == pair]
        fig[key] = dict(theta=np.array([sd['rows'][i][2] for i in sel]), data=sd['data'][sel],
                        err=np.sqrt(np.diag(sd['cov']))[sel], models={k: v[sel] for k, v in vecs.items()})
    lc.dump(FIGDATA, fig)
    print(f'\nwritten: common/{os.path.basename(FIGDATA)}')


if __name__ == '__main__':
    main()
