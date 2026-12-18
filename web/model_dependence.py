r"""The model dependence of the data reductions: how far each comparison of Paper II moves when the data are re-reduced
in the model's background, or the prediction is made with it.

Each observable was reduced by its authors in a standard cosmology. The model's background is the Planck 2018 fit,
flat with Omega_m = 0.3152 and h = 0.6736 (common/planck2018_background.py). The script asks how far the ratio of the
model to the data moves when the data are re-reduced in that background, and separates three parts: the convention
(H0), the geometry (Omega_m), and the estimator, the part of a reduction that is not a distance.

1. KiDS-1000 lensing of isolated galaxies (Brouwer et al. 2021, reduced in the WMAP9 background with Omega_m = 0.2793
   and h = 0.70). The critical surface density over the KiDS-1000 source distribution and the lens distance at
   z = 0.2 are computed on a grid of flat backgrounds, and from them the change of the model over the data for a
   deep-MOND profile, with the published stellar masses held and with them rescaled.
2. Chandra clusters (Vikhlinin et al. 2006, Omega_m = 0.30 and h = 0.72). The angular-diameter distance of each
   cluster is computed in both backgrounds. With M_HSE ~ D_A and M_gas ~ D_A^(5/2) at fixed angle, the median of
   law(g_bar)/g_HSE at 0.1 r500 and r500 is recomputed in the model's distances.
3. SPARC. The galaxies and rotation-curve points with Hubble-flow distances (H0 = 73 in Lelli et al. 2016) are
   counted, and the shift of g_obs is given for the flow distances put on the model's H0. Nothing is refitted.
4. Lensing of the microwave background (Planck 2018, ACT DR6). The predicted power for one template is compared
   between the model's flat background, a flat background at Omega_m = 0.315 and the template's own CAMB background.
   The Planck likelihood's linear correction for the fiducial dependence of its N1 bias is evaluated per bin and split
   into its theory-dependent part, M (C - C_fid) with CAMB's Planck 2018 spectrum as C_fid, and a fixed offset that the
   fiducial correction file carries. The fraction of the power from redshifts above 2.3 is computed from the Limber
   integrand.
5. KiDS-1000 cosmic shear. The nonlinear fraction of each element of the data vector is computed, with the share of
   the chi2 weight that sits in elements more than half nonlinear. The published alignment amplitude is quoted as a
   literature value.
6. Literature. The numbers of Brouwer et al. (2021) that item 1 and the isolation test rely on, transcribed by hand
   from the arXiv source of arXiv:2106.11677v1, with the alignment amplitudes of Asgari et al. (2021).
All distances here are for flat matter plus Lambda backgrounds without radiation, which changes the distance ratios
below z = 6 by less than 1e-3. The lensing of the microwave background and the shear use the machinery of samples.Web
(lensing_common and the likelihoods of web_lensing_core).

It supports Paper II Appendix A: the choice of H0 moves the clusters' comparison by 9 percent, the rotation curves with
Hubble-flow distances by 8 percent and the isolated lenses by 4 percent.

Inputs, under the data folder given as the first argument (default data/ at the repository root):
brouwer2021-rar/extracted/, kids1000/xipm_k1000.fits, vikhlinin2006/ (through ../groups-clusters/chandra_clusters.py),
sparc/SPARC_Lelli2016c.mrt and sparc/rotmod_ltg/, and those of samples.Web (planck2018-lensing/, act-dr6/v1.2/).
Output: web/model_dependence-results.txt, also printed.
Command, from the repository root (about ten seconds):
    python -I -B web/model_dependence.py data
Needs numpy, scipy, astropy and camb.
"""
import math
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'groups-clusters'))
import law_common as lc  # noqa: E402
import runs  # noqa: E402

DATA = runs.data_folder(sys.argv)
RESULTS = os.path.join(HERE, 'model_dependence-results.txt')
SPARC = os.path.join(DATA, 'sparc')
KIDS_FITS = os.path.join(DATA, 'kids1000', 'xipm_k1000.fits')
OUT = []

C_KMS = 299792.458
H_MODEL = lc.bg.H_P18                    # the model's H0/100, Planck 2018
MODEL = (lc.OM, H_MODEL)                  # flat, Omega_m = 0.3152
B21 = (0.2793, 0.70)                      # Brouwer et al. 2021, Section 1 (WMAP9)
REF = (0.30, 0.70)                        # the reference of item 1's grid
V06 = (0.30, 0.72)                        # Vikhlinin et al. 2006
OM_GRID = [0.25, 0.2793, 0.30, 0.304, 0.315, 0.35]
H_GRID = [0.674, 0.70, 0.74]
H_SPARC = 73.0                            # Lelli et al. 2016, flow distances
XS = np.array([0.1, 1.0])                 # the clusters' radii, in units of r500
H_ONLY = f'h only (0.72 -> {H_MODEL})'
OM_ONLY = f'Omega_m only (0.30 -> {MODEL[0]:.4f})'
MODEL_FLAT = f'model, flat Omega_m = {MODEL[0]:.4f} (Web)'
MODEL_CASE = f'model, Omega_m = {MODEL[0]:.4f}'


def pct(x):
    return 100.0 * (x - 1.0)


def line(s=''):
    OUT.append(s)
    print(s, flush=True)


# ----------------------------------------------------------------------------------------------
# distances in flat matter plus Lambda backgrounds
# ----------------------------------------------------------------------------------------------
def chi_flat(z, om, h, n=40001):
    """Comoving distance (Mpc) at redshifts z for a flat background with E^2 = om (1+z)^3 + 1 - om."""
    z = np.atleast_1d(np.asarray(z, float))
    zz = np.linspace(0.0, max(float(z.max()), 1e-4), n)
    inv_e = 1.0 / np.sqrt(om * (1.0 + zz) ** 3 + 1.0 - om)
    chi = np.concatenate([[0.0], np.cumsum(0.5 * (inv_e[1:] + inv_e[:-1]) * np.diff(zz))])
    return np.interp(z, zz, chi) * C_KMS / (100.0 * h)


def d_ang(z, om, h):
    z = np.atleast_1d(np.asarray(z, float))
    return chi_flat(z, om, h) / (1.0 + z)


# ----------------------------------------------------------------------------------------------
# 1. KiDS-1000 lensing of isolated galaxies
# ----------------------------------------------------------------------------------------------
def read_kids_nz(path, sub=20):
    """The five tomographic n(z) of the KiDS-1000 release (SOM-calibrated gold sample) and their effective
    number densities NGAL_i, each histogram bin sub-sampled uniformly. Returns z, the per-bin weights
    [nbin, nz] normalized to 1, and NGAL."""
    from astropy.io import fits
    with fits.open(path) as f:
        t = f['NZ_SOURCE'].data
        hdr = f['NZ_SOURCE'].header
        zlo = np.array(t['Z_LOW'], float)
        zhi = np.array(t['Z_HIGH'], float)
        nb = len([c for c in t.columns.names if c.startswith('BIN')])
        nz = np.array([np.array(t[f'BIN{i}'], float) for i in range(1, nb + 1)])
        ngal = np.array([float(hdr.get(f'NGAL_{i}', 1.0)) for i in range(1, nb + 1)])
    off = (np.arange(sub) + 0.5) / sub
    zs = (zlo[:, None] + off[None, :] * (zhi - zlo)[:, None]).ravel()
    w = np.repeat(np.clip(nz, 0.0, None) * (zhi - zlo)[None, :], sub, axis=1) / sub
    w = w / w.sum(axis=1, keepdims=True)
    return zs, w, ngal


def sigma_crit_inv(zl, zs, w, om, h):
    """Inverse critical surface density in units of 4 pi G/c^2 (proper, Brouwer et al. Eq. 18 for one lens
    redshift): D_l int n(z_s) D_ls/D_s dz_s over z_s > z_l, flat, so D_ls/D_s = 1 - chi_l/chi_s."""
    chi = chi_flat(np.concatenate([[zl], np.atleast_1d(zs)]), om, h)
    chil, chis = chi[0], chi[1:]
    eff = np.where(np.atleast_1d(zs) > zl, 1.0 - chil / np.maximum(chis, 1e-30), 0.0)
    return chil / (1.0 + zl) * (w @ eff)


def kids_lensing():
    """Item 1. Ratios of the critical surface density (s) and the lens distance (t) to a reference background,
    and the change of the model over the data for a deep-MOND profile, Delta Sigma ~ sqrt(M)/R."""
    import galaxies as gal
    zl = gal.Z_LENS
    out = dict(z_lens=zl, grid=[], reference=dict(om=REF[0], h=REF[1]))
    have_nz = os.path.exists(KIDS_FITS)
    if have_nz:
        zs, wb, ngal = read_kids_nz(KIDS_FITS)
        wc = (ngal[:, None] * wb).sum(axis=0) / ngal.sum()
        src = (f'KiDS-1000 release n(z) (NZ_SOURCE of {os.path.basename(KIDS_FITS)}), five tomographic bins '
               f'weighted by NGAL = ' + ', '.join(f'{x:.3f}' for x in ngal) + ' per arcmin^2, mean z = '
               f'{float(wc @ zs):.3f}')
    else:
        zs, wb, ngal, wc = np.array([0.7]), np.ones((1, 1)), np.ones(1), np.ones(1)
        src = 'no n(z) file found: a single effective source redshift z_s = 0.7'
    out['sources'] = src

    def calc(om, h, zlens=zl):
        S_c = sigma_crit_inv(zlens, zs, wc, om, h)
        S_b = np.array([sigma_crit_inv(zlens, zs, wb[i], om, h) for i in range(len(ngal))])
        S_1 = sigma_crit_inv(zlens, np.array([0.7]), np.ones(1), om, h)
        Dl = float(d_ang(zlens, om, h)[0])
        return S_c, S_b, S_1, Dl

    def ratios(c, r):
        """s = Delta Sigma(c)/Delta Sigma(r) at fixed shear, for the full-population Sigma_crit of Brouwer et al.,
        for the per-bin estimator with weights NGAL_i Sigma_crit,i^-2 (Eq. 19 and 20), and for z_s = 0.7."""
        s_comb = r[0] / c[0]
        s_bins = float(np.sum(ngal * r[1] * c[1]) / np.sum(ngal * c[1] ** 2))
        s_one = r[2] / c[2]
        t = c[3] / r[3]
        return dict(s=float(s_comb), s_bins=s_bins, s_single=float(s_one), t=float(t),
                    model_over_data_fixed_mass=float((1.0 / t) / s_comb),
                    model_over_data_rescaled_mass=float(1.0 / s_comb))

    line('1. KiDS-1000 lensing of isolated galaxies (Brouwer et al. 2021, Figure 3 profiles and Figure 4 RAR)')
    line(f'   lens redshift z_l = {zl} (galaxies.Z_LENS); sources: {src}')
    line('   s = Sigma_crit/Sigma_crit,ref at fixed measured shear (the data Delta Sigma scales by s); t = D_l/D_l,ref'
         ' (the proper radius at fixed angle scales by t).')
    line('   Model over data for a deep-MOND profile, Delta Sigma_model ~ sqrt(M)/R, at a fixed angular bin:')
    line('     published masses held (as the lens computations do): (1/t)/s;  masses rescaled with D_L^2, the consistent'
         ' re-reduction and the RAR plane: 1/s')
    ref = calc(*REF)
    line(f'\n   grid against the reference Omega_m = {REF[0]}, h = {REF[1]:.2f}')
    line('   Omega_m    h      s (Sigma_crit)   t (D_l)    s per-bin est.   s at z_s=0.7   model/data,'
         ' masses held   model/data, masses rescaled')
    for om in OM_GRID:
        for h in H_GRID:
            r = ratios(calc(om, h), ref)
            r.update(om=om, h=h)
            out['grid'].append(r)
            line(f'   {om:6.4f}   {h:5.3f}   {r["s"]:8.5f}        {r["t"]:8.5f}     {r["s_bins"]:8.5f}       '
                 f'{r["s_single"]:8.5f}       {pct(r["model_over_data_fixed_mass"]):+7.3f} %          '
                 f'{pct(r["model_over_data_rescaled_mass"]):+7.3f} %')
    # the separation
    g = ratios(calc(lc.OM, REF[1]), ref)
    c = ratios(calc(REF[0], H_MODEL), ref)
    line(f'\n   geometry only (h = 0.70), Omega_m 0.30 -> {lc.OM:.4f}: s = '
         f'{g["s"]:.5f}, t = {g["t"]:.5f}; model/data {pct(g["model_over_data_fixed_mass"]):+.3f} % (masses held), '
         f'{pct(g["model_over_data_rescaled_mass"]):+.3f} % (masses rescaled)')
    line(f'   convention only (Omega_m = 0.30), h 0.70 -> {H_MODEL}: s = {c["s"]:.5f} (= {H_MODEL}/0.70 exactly), t = '
         f'{c["t"]:.5f} (= 0.70/{H_MODEL}); model/data {pct(c["model_over_data_fixed_mass"]):+.3f} % (masses held, the h'
         f' dependence cancels exactly), {pct(c["model_over_data_rescaled_mass"]):+.3f} % (masses rescaled)')
    b21 = calc(*B21)
    tot = ratios(calc(*MODEL), b21)
    geo = ratios(calc(lc.OM, B21[1]), b21)
    con = ratios(calc(B21[0], H_MODEL), b21)
    line(f'   from the authors\' own background (WMAP9, Omega_m = {B21[0]}, h = {B21[1]}) to the model\'s'
         f' (Omega_m = {lc.OM}, h = {H_MODEL}):')
    for name, r in (('total', tot), (f'geometry, Omega_m 0.2793 -> {lc.OM:.4f} at h = 0.70', geo),
                    (f'convention, h 0.70 -> {H_MODEL} at Omega_m = 0.2793', con)):
        line(f'     {name:48s} s = {r["s"]:.5f}  t = {r["t"]:.5f}  model/data {pct(r["model_over_data_fixed_mass"]):+.3f} %'
             f' (masses held), {pct(r["model_over_data_rescaled_mass"]):+.3f} % (masses rescaled)')
    line('     source treatment at this point: s = '
         f'{tot["s"]:.5f} (full-population n(z), as Brouwer et al.), {tot["s_bins"]:.5f} (per-bin estimator), '
         f'{tot["s_single"]:.5f} (single z_s = 0.7)')
    out['b21_to_model'] = dict(total=tot, geometry=geo, convention=con)
    out['reference_separation'] = dict(geometry=g, convention=c)
    zdep = []
    for z in (0.1, 0.25, 0.4):
        r = ratios(calc(*MODEL, zlens=z), calc(*B21, zlens=z))
        r['z_lens'] = z
        zdep.append(r)
    out['b21_to_model_zdep'] = zdep
    line('     the same at other lens redshifts (KiDS-bright spans 0.1 < z < 0.5, mean 0.25): ' + '; '.join(
        f'z_l = {r["z_lens"]}: 1/s {pct(r["model_over_data_rescaled_mass"]):+.2f} %, (1/t)/s '
        f'{pct(r["model_over_data_fixed_mass"]):+.2f} %' for r in zdep))
    line('     (the z_B + 0.2 > z_l source cut of Brouwer et al. removes no KiDS source at z_l = 0.2, since z_B > 0.1;'
         ' at z_l = 0.4 it would remove part of bin 1, which is not modelled here)')
    line('   g_bar = G M_*/R^2 at a fixed angle does not depend on the background: M_* ~ L ~ D_L^2 F and R = theta D_A,'
         ' so g_bar ~ (D_L/D_A)^2 = (1+z)^4 for every h and Omega_m (Etherington). Both D_L^2 and D_A^2 scale as h^-2.')
    line('   In the RAR plane only g_obs = 4 G Delta Sigma moves, by s, so the model over the data moves by 1/s for any'
         ' law that is a function of g_bar alone.')
    return out


# ----------------------------------------------------------------------------------------------
# 2. Chandra clusters
# ----------------------------------------------------------------------------------------------
def overdensity_radius(r, M, rho_c, Delta=500.0):
    f = M - Delta * rho_c * 4.0 / 3.0 * math.pi * r ** 3
    sel = np.where((f[:-1] > 0) & (f[1:] <= 0) & (r[:-1] > 0.05))[0]
    i = sel[0]
    return r[i] - f[i] * (r[i + 1] - r[i]) / (f[i + 1] - f[i])


def clusters():
    """Item 2. Distances of the seven clusters in Vikhlinin's background and the model's, and the law over the
    hydrostatic field with M_HSE ~ D_A, M_gas ~ D_A^(5/2) and the stars scaled like the gas."""
    import chandra_clusters as cc
    out = dict(v06=dict(om=V06[0], h=cc.H72), model=dict(om=MODEL[0], h=MODEL[1]), clusters=[])
    line('\n2. Chandra clusters (Vikhlinin et al. 2006): distances in their background (flat, Omega_m = 0.30, h = '
         f'{cc.H72}) and in the model\'s (flat, Omega_m = {MODEL[0]}, h = {MODEL[1]})')
    # the clusters' gas, stars and hydrostatic masses, and their fields at 0.1 r500 and r500
    tabs = cc.parse_tables()
    cls = [cc.Cluster(n, tabs[n]) for n in cc.SAMPLE]
    prep = []
    for cl in cls:
        Mst, _ = cc.stars(cl)
        rr = XS * cl.r500
        rm = rr * lc.MPC
        g_hse = lc.G * cl.M_at(cl.Mhse, rr) * lc.MSUN / rm ** 2
        g_bar = lc.G * (cl.M_at(cl.Mgas, rr) + cl.M_at(Mst, rr)) * lc.MSUN / rm ** 2
        prep.append(dict(rr=rr, rm=rm, g_hse=g_hse, g_bar=g_bar))
    names = cc.SAMPLE
    zs = [cl.z for cl in cls]
    line('   cluster   z        D_A V06 (Mpc)   D_A model (Mpc)   f = ratio   h part   Omega_m part')
    f_all, fh_all, fo_all = [], [], []
    for n, z in zip(names, zs):
        dv = float(d_ang(z, *V06)[0])
        dm = float(d_ang(z, *MODEL)[0])
        dh = float(d_ang(z, V06[0], MODEL[1])[0])
        do = float(d_ang(z, MODEL[0], V06[1])[0])
        f, fh, fo = dm / dv, dh / dv, do / dv
        f_all.append(f)
        fh_all.append(fh)
        fo_all.append(fo)
        out['clusters'].append(dict(name=n, z=z, DA_v06=dv, DA_model=dm, f=f, f_h=fh, f_om=fo))
        line(f'   {n:7s}  {z:.4f}   {dv:9.2f}       {dm:9.2f}         {f:.5f}    {fh:.5f}  {fo:.5f}')
    f_all, fh_all, fo_all = map(np.array, (f_all, fh_all, fo_all))

    def scaled(fv, stars_like_gas=True):
        vals = []
        for cl, p, f in zip(cls, prep, fv):
            rr, rm = p['rr'], p['rm']
            Mst, _ = cc.stars(cl)
            g_gas = lc.G * cl.M_at(cl.Mgas, rr) * lc.MSUN / rm ** 2
            g_st = lc.G * cl.M_at(Mst, rr) * lc.MSUN / rm ** 2
            g_bar = (g_gas + g_st) * math.sqrt(f) if stars_like_gas else g_gas * math.sqrt(f) + g_st
            vals.append(lc.law_g(g_bar) / (p['g_hse'] / f))
        return np.array(vals)

    base_each = np.array([lc.law_g(p['g_bar']) / p['g_hse'] for p in prep])
    base = np.median(base_each, axis=0)
    rows = {'model background, fixed angle': scaled(f_all),
            H_ONLY: scaled(fh_all),
            OM_ONLY: scaled(fo_all),
            'model background, stars ~ D_L^2 (photometric)': scaled(f_all, stars_like_gas=False)}
    # r500 recomputed in the model background: r -> f r, M_HSE -> f M_HSE, M_bar -> f^(5/2) M_bar
    vals, shift = [], []
    for cl, p, f in zip(cls, prep, f_all):
        Mst, _ = cc.stars(cl)
        r_v = cl.r
        rc_v = lc.rho_crit_phys(cl.z, h=V06[1], om=V06[0])
        rc_m = lc.rho_crit_phys(cl.z, h=MODEL[1], om=MODEL[0])
        r500_v = overdensity_radius(r_v, cl.Mhse, rc_v)
        r500_m = overdensity_radius(f * r_v, f * cl.Mhse, rc_m)
        k = r500_m / r500_v
        shift.append(k / f)
        rr_m = XS * cl.r500 * k                          # the published r500 moved as the rebuilt one moves
        x = rr_m / f                                     # the same points on the original radius grid
        g_hse = lc.G * f * cl.M_at(cl.Mhse, x) * lc.MSUN / (rr_m * lc.MPC) ** 2
        g_bar = lc.G * f ** 2.5 * (cl.M_at(cl.Mgas, x) + cl.M_at(Mst, x)) * lc.MSUN / (rr_m * lc.MPC) ** 2
        vals.append(lc.law_g(g_bar) / g_hse)
    rows['model background, r500 recomputed in it'] = np.array(vals)
    out['r500_angle_shift'] = shift
    out['median_base'] = base.tolist()
    out['per_cluster_base'] = base_each.tolist()
    line(f'\n   median law(g_bar)/g_HSE over the seven, at 0.1 r500 and r500 (unscaled: {base[0]:.3f}, {base[1]:.3f})')
    line('   variant                                           0.1 r500   change     r500     change    effective'
         ' exponent of f')
    fm = float(np.median(f_all))
    out['variants'] = {}
    for name, v in rows.items():
        med = np.median(v, axis=0)
        ch = [pct(med[i] / base[i]) for i in range(2)]
        fref = {H_ONLY: np.median(fh_all), OM_ONLY: np.median(fo_all)}.get(name, fm)
        ex = [math.log(med[i] / base[i]) / math.log(fref) if abs(math.log(fref)) > 5e-3 else float('nan')
              for i in range(2)]
        out['variants'][name] = dict(median=med.tolist(), change_pct=ch, exponent=ex, per_cluster=v.tolist())
        line(f'   {name:48s}  {med[0]:.4f}   {ch[0]:+6.2f} %   {med[1]:.4f}   {ch[1]:+6.2f} %   ' + ', '.join('n/a' if math.isnan(x) else f'{x:.2f}' for x in ex))
    line(f'   r500 in the model background sits at {min(shift):.4f} to {max(shift):.4f} of the original angle: a pure'
         ' change of h is self-similar (rho_crit ~ h^2, D_A ~ 1/h), so r500 stays at its angle.')
    line('   The stars are scaled like the gas (M ~ D_A^(5/2)), as an assumption; the row "stars ~ D_L^2" treats them'
         ' as photometric masses instead. Expected exponents of f: 3/2 where the law is Newtonian, 5/4 in the deep limit.')
    return out


# ----------------------------------------------------------------------------------------------
# 3. SPARC
# ----------------------------------------------------------------------------------------------
def sparc():
    """Item 3. Distance methods of the 175 SPARC galaxies and the share of rotation-curve points on flow
    distances; the shift of g_obs = V^2/R when the flow distances move from H0 = 73 to 67.4."""
    path = os.path.join(SPARC, 'SPARC_Lelli2016c.mrt')
    with open(path, encoding='latin-1') as f:
        lines = f.read().splitlines()
    notes, in_note = [], False
    for ln in lines:
        if ln.startswith('Note (2)'):
            in_note = True
            continue
        if in_note:
            if ln.startswith('Note (') or ln.startswith('---'):
                break
            notes.append(ln.strip())
    gal = {}
    for ln in lines:
        t = ln.split()
        if len(t) < 18 or not t[1].isdigit():
            continue
        try:
            gal[t[0]] = dict(D=float(t[2]), fD=int(t[4]), inc=float(t[5]), Q=int(t[17]))
        except ValueError:
            continue
    for n, g in gal.items():
        fn = os.path.join(SPARC, 'rotmod_ltg', f'{n}_rotmod.dat')
        cnt = 0
        if os.path.exists(fn):
            with open(fn, encoding='latin-1') as f:
                cnt = sum(1 for x in f if x.strip() and not x.lstrip().startswith('#'))
        g['npts'] = cnt
    fac = H_SPARC / (100.0 * H_MODEL)
    shift_dex = -math.log10(fac)
    out = dict(flag_notes=notes, h_sparc=H_SPARC, h_model=100 * H_MODEL, distance_factor=fac,
               shift_dex_gobs=shift_dex, samples={})
    line('\n3. SPARC rotation curves (sparc/SPARC_Lelli2016c.mrt and sparc/rotmod_ltg/ of the data folder)')
    line('   distance-method flag f_D, from the file header (Note 2): ' + ' | '.join(notes))
    for label, keep in (('all 175 galaxies', lambda g: True),
                        ('Q <= 2 and i >= 30 deg (the sample of galaxies)', lambda g: g['Q'] in (1, 2) and g['inc'] >= 30.0)):
        sel = {n: g for n, g in gal.items() if keep(g)}
        ng = len(sel)
        npt = sum(g['npts'] for g in sel.values())
        by = {}
        for fl in sorted({g['fD'] for g in sel.values()}):
            gg = [g for g in sel.values() if g['fD'] == fl]
            by[str(fl)] = dict(galaxies=len(gg), points=sum(g['npts'] for g in gg))
        flow = by.get('1', dict(galaxies=0, points=0))
        out['samples'][label] = dict(galaxies=ng, points=npt, by_flag=by, flow_frac_galaxies=flow['galaxies'] / ng,
                                     flow_frac_points=flow['points'] / max(npt, 1),
                                     mean_shift_dex=shift_dex * flow['points'] / max(npt, 1))
        line(f'   {label}: {ng} galaxies, {npt} points; by flag: ' + ', '.join(
            f'{k}: {v["galaxies"]} galaxies / {v["points"]} points' for k, v in by.items()))
        line(f'     Hubble-flow share: {flow["galaxies"] / ng:.3f} of the galaxies, {flow["points"] / max(npt, 1):.3f}'
             ' of the points')
    line(f'   flow distances scale by f = {H_SPARC:.0f}/{100 * H_MODEL:.1f} = {fac:.4f}: g_obs = V^2/R moves by 1/f, '
         f'{shift_dex:+.4f} dex ({pct(1 / fac):+.2f} %), and g_bar = G M/R^2 does not move (M ~ D^2, R^2 ~ D^2). The law'
         f' over the data for those points moves by f, {pct(fac):+.2f} %, at every acceleration.')
    s_all = out['samples']['all 175 galaxies']
    line(f'   averaged over all points the shift is {s_all["mean_shift_dex"]:+.4f} dex; flags 2 to 5 are treated as'
         ' independent of H0 (the Ursa Major galaxies share the cluster distance). Nothing is refitted: a refit of a0'
         ' would absorb part of the shift.')
    line('   The header gives flag 5 as supernova light curves (not surface-brightness fluctuations).')
    return out


# ----------------------------------------------------------------------------------------------
# 4 and 5. CMB lensing and cosmic shear
# ----------------------------------------------------------------------------------------------
def planck_pp_reference():
    """[L(L+1)]^2 C_L^pp/2pi for L = 0..3000 from CAMB at the Planck 2018 parameters of the template (lensing_common's
    P18, HMcode-2020, lensing accuracy 4): the stand-in for the FFP10 fiducial of the Planck likelihood."""
    import camb
    import lensing_common as lens
    pars = lens.camb_params(want_cls=True, lmax=3500, lens_acc=4)
    res = camb.get_results(pars)
    return res.get_lens_potential_cls(lmax=3000)[:, 0].copy()


def planck_correction(pl, ckk, pp_ref):
    """The linear correction of the Planck 2018 CMB-marginalized likelihood, which bins the theory as
    W C + M C - F with M the lensdelta window (the response of the N1 bias to C^pp) and F the fiducial correction
    file. F = M C_fid + K, where K is a fixed offset that does not depend on the lensing theory, so the
    correction as implemented, M C - F, is the theory-dependent part M (C - C_fid) minus K. C_fid is taken as
    CAMB's Planck 2018 spectrum (pp_ref). Returns both parts per bin, and the amplitude and chi2 as implemented,
    with the offset K alone (no theory dependence), and with no correction at all."""
    pp = pl.pp_from_kk(None, ckk[:3001])
    Wpp = pl.W @ pp
    Mpp = pl.M @ pp
    Mref = pl.M @ pp_ref[:3001]
    K = pl.fidcorr - Mref
    impl = Mpp - pl.fidcorr
    theory = Mpp - Mref
    fid_binned = pl.data / pl.Ahat_file
    Ci = pl.cinv

    def fit(T, y):
        F = T @ Ci @ T
        return float((T @ Ci @ y) / F), float(1.0 / math.sqrt(F))

    def chi2(m):
        r = pl.data - m
        return float(r @ Ci @ r)
    a_i, e_i = fit(Wpp + Mpp, pl.data + pl.fidcorr)       # A (W + M) C - F
    a_k, _ = fit(Wpp, pl.data + K)                        # A W C - K
    a_n, _ = fit(Wpp, pl.data)                            # A W C
    return dict(impl=impl, theory=theory, offset=-K, pct_impl=100 * impl / pl.data, pct_theory=100 * theory / pl.data,
                pct_offset=-100 * K / pl.data, theory_over_err=theory / pl.err, Mpp_over_Mref=Mpp / Mref,
                theory_over_fid=Wpp / fid_binned,
                summed_pct_impl=float(100 * impl.sum() / pl.data.sum()),
                summed_pct_theory=float(100 * theory.sum() / pl.data.sum()),
                summed_pct_offset=float(-100 * K.sum() / pl.data.sum()),
                alpha_impl=a_i, alpha_offset_only=a_k, alpha_none=a_n, alpha_err=e_i,
                alpha_theory_pct=pct(a_i / a_k), alpha_offset_pct=pct(a_k / a_n), alpha_total_pct=pct(a_i / a_n),
                chi2_impl=chi2(Wpp + impl), chi2_offset_only=chi2(Wpp - K), chi2_none=chi2(Wpp),
                chi2_best_impl=chi2(a_i * (Wpp + Mpp) - pl.fidcorr), chi2_best_offset_only=chi2(a_k * Wpp - K),
                chi2_best_none=chi2(a_n * Wpp))


def web_items():
    """Items 4 and 5, on one instance of samples.Web."""
    import samples as smp
    import lensing_common as lens
    out = {}
    t0 = time.time()
    web = smp.Web()
    out['time_web_s'] = time.time() - t0
    base = web.lcdm()
    out['lcdm'] = base

    # ---- 4(a) geometry
    line(f'\n4. Lensing of the microwave background (samples.Web built in {out["time_web_s"]:.0f} s; one CAMB'
         f' template, Planck 2018 h = {web.tpl.h:.4f}, Omega_m = {web.tpl.om:.4f}, sigma8 = {web.tpl.sigma8:.4f})')
    line('   (a) geometry: the same template in three backgrounds (distances in Mpc/h, so h enters only through the'
         ' template)')
    geoms = [(MODEL_FLAT, None), ('flat Omega_m = 0.315', lens.ModelGeometry(om=0.315)),
             ('CAMB background of the template', lens.PlanckGeometry(web.tpl))]
    c304 = web.full(web.grid.cl(web.Pz, web.kern))
    geo, spectra = {}, {}
    Lchk = np.array([40, 100, 200, 400, 763])
    for name, g in geoms:
        if g is None:
            c, sh = c304, base['sh_alpha']
        else:
            zc = lens.cmb_lensing_z(g, n=900)
            grid = lens.LimberGrid(g, web.Lc, zc)
            Pz, _ = grid.arrays(web.tpl)
            c = web.full(grid.cl(Pz, lens.cmb_kernel_sq(g, zc)))
            sm2 = lens.ShearModel(web.sm.sd, g)
            Ps2, _ = sm2.grid.arrays(web.tpl)
            v = sm2.vector(Ps2)
            sh = float((v @ web.Cinv @ web.d) / (v @ web.Cinv @ v))
        spectra[name] = c
        ap, ape = web.pl.amplitude(c)
        aa, aae = web.act.amplitude(c)
        geo[name] = dict(om=(lc.OM if g is None else float(g.om)), pl_alpha=float(ap), pl_err=float(ape),
                         act_alpha=float(aa), act_err=float(aae), sh_alpha=sh, ckk_ratio_L=(c[Lchk] / c304[Lchk]).tolist())
    out['geometry'] = geo
    line('   background                            Omega_m   Planck alpha   ACT alpha   shear alpha   C_L/C_L(model) at'
         ' L = 40, 100, 200, 400, 763')
    for name, r in geo.items():
        line(f'   {name:36s}  {r["om"]:.4f}    {r["pl_alpha"]:.4f}       {r["act_alpha"]:.4f}      {r["sh_alpha"]:.4f}     '
             + ', '.join(f'{x:.4f}' for x in r['ckk_ratio_L']))
    g0, g1 = geo[MODEL_FLAT], geo['flat Omega_m = 0.315']
    pref = (0.315 / lc.OM) ** 2
    dpl, dact, dsh = g0['pl_alpha'] / g1['pl_alpha'], g0['act_alpha'] / g1['act_alpha'], g0['sh_alpha'] / g1['sh_alpha']
    out['geometry_effect_pct'] = dict(planck=pct(dpl), act=pct(dact), shear=pct(dsh), prefactor=pct(pref),
                                      planck_distance_only=pct(dpl / pref), act_distance_only=pct(dact / pref),
                                      shear_distance_only=pct(dsh / pref))
    line(f'   Omega_m 0.315 against the model\'s {lc.OM:.4f}, both flat without radiation, raises the predicted power by {pct(dpl):+.2f} %'
         f' (Planck), {pct(dact):+.2f} % (ACT) and {pct(dsh):+.2f} % (KiDS shear); the kernel prefactor (0.315/{lc.OM:.4f})^2'
         f' alone is {pct(pref):+.2f} %, so the distances give {pct(dpl / pref):+.2f}, {pct(dact / pref):+.2f} and'
         f' {pct(dsh / pref):+.2f} %.')
    g2 = geo['CAMB background of the template']
    e2 = dict(planck=pct(g0['pl_alpha'] / g2['pl_alpha']), act=pct(g0['act_alpha'] / g2['act_alpha']),
              shear=pct(g0['sh_alpha'] / g2['sh_alpha']))
    out['geometry_effect_camb_pct'] = e2
    line(f'   Against the template\'s own CAMB background (Omega_m = {g2["om"]:.4f} with radiation and a massive'
         f' neutrino) the model background predicts less power by {e2["planck"]:.2f} % (Planck), {e2["act"]:.2f} %'
         f' (ACT) and {e2["shear"]:.2f} % (shear).')
    line('   The difference from the flat rows is the radiation, which shortens the distance to the last-scattering'
         ' surface; the flat background without radiation has none.')

    # ---- 4(b) the Planck linear correction
    pl = web.pl
    pp_ref = planck_pp_reference()
    ref_chk = dict(W_over_fid=((pl.W @ pp_ref[:3001]) / (pl.data / pl.Ahat_file)).tolist(),
                   M_over_F=((pl.M @ pp_ref[:3001]) / pl.fidcorr).tolist())
    out['planck_reference_check'] = ref_chk
    line('\n   (b) the data side: the Planck 2018 likelihood (web_lensing_core.PlanckPR3Lensing) bins the theory as'
         ' W C + M C - F, with M the lensdelta window (the response of the N1 bias to C^pp, CMB-marginalized) and F')
    line('       the fiducial correction file, as cobaya does. The correction is in the code. F is not M C_fid alone:'
         ' with CAMB\'s Planck 2018 C^pp as C_fid, which reproduces the binned fiducial (PP/Ahat) to')
    line('       ' + ', '.join(f'{x:.3f}' for x in ref_chk['W_over_fid']) + ' in the nine bins, M C_fid/F = '
         + ', '.join(f'{x:.3f}' for x in ref_chk['M_over_F']) + '.')
    line('       So F = M C_fid + K with a fixed offset K that does not depend on the lensing theory. A separate check'
         ' against the non-marginalized windows of the Cobaya repository (TT, EE, TE and PP columns; not in the data')
    line('       folder) reproduced their fiducial correction to 0.35 percent with the same CAMB spectra, which suggests'
         ' that K is the CMB-spectrum part of the correction held at fixed CMB spectra when they are marginalized.')
    line('       The theory-dependent part is M (C - C_fid); -K is the same for every theory.')
    cases = [(MODEL_CASE, c304), ('model x 0.9', 0.9 * c304), ('model x 1.1', 1.1 * c304)]
    for nm in ('flat Omega_m = 0.315', 'CAMB background of the template'):
        if nm in spectra:
            cases.append((nm, spectra[nm]))
    corr = {}
    for name, c in cases:
        corr[name] = planck_correction(pl, c, pp_ref)
    out['planck_correction'] = corr
    m = corr[MODEL_CASE]
    line('       bin  L range    data PP    W C/fid  M C/M C_fid | % of data PP: as implemented  = theory part  +'
         ' offset -K | theory part x0.9, x1.1 | theory part in sigma')
    for b in range(len(pl.data)):
        line(f'       {b + 1}   {int(pl.Lmin[b]):3d}-{int(pl.Lmax[b]):3d}  {pl.data[b]:.3e}   {m["theory_over_fid"][b]:.4f}   '
             f'{m["Mpp_over_Mref"][b]:.4f}    |      {m["pct_impl"][b]:+.3f}           {m["pct_theory"][b]:+.3f}       '
             f'{m["pct_offset"][b]:+.3f}   |   {corr["model x 0.9"]["pct_theory"][b]:+.3f}, '
             f'{corr["model x 1.1"]["pct_theory"][b]:+.3f}     |  {m["theory_over_err"][b]:+.4f}')
    line('       case                             summed % of PP: impl., theory, offset | alpha: impl.  offset only  none |'
         ' alpha shift from the theory part, from the offset | chi2 at alpha = 1: impl., offset only, none'
         ' | chi2 at best alpha: impl., none')
    for name, r in corr.items():
        line(f'       {name:32s} {r["summed_pct_impl"]:+.3f}, {r["summed_pct_theory"]:+.3f}, {r["summed_pct_offset"]:+.3f}'
             f'      | {r["alpha_impl"]:.4f}  {r["alpha_offset_only"]:.4f}  {r["alpha_none"]:.4f} |'
             f'  {r["alpha_theory_pct"]:+.3f} %, {r["alpha_offset_pct"]:+.3f} %'
             f'                    | {r["chi2_impl"]:6.2f}, {r["chi2_offset_only"]:6.2f}, {r["chi2_none"]:6.2f}'
             f' | {r["chi2_best_impl"]:5.2f}, {r["chi2_best_none"]:5.2f}')
    line('       The ACT DR6 likelihood as implemented (web_lensing_core.ACTDR6Lensing, lensing-only, CMB-marginalized'
         ' covariance) applies no linear correction, so its data side is not evaluated here.')

    # ---- 4(c) the share of the power from z > 2.3
    integ = web.Pz * (web.kern * web.grid.wz)[None, :]
    zc = web.grid.z
    hi = zc > 2.3
    c_hi_nodes = integ[:, hi].sum(axis=1)
    c_all_nodes = integ.sum(axis=1)
    frac_nodes = c_hi_nodes / c_all_nodes
    c_hi, c_all = web.full(c_hi_nodes), web.full(c_all_nodes)
    L = np.arange(c_all.size)
    hz = {}
    for lo, up in ((40, 400), (100, 763)):
        s = (L >= lo) & (L <= up)
        fr = c_hi[s] / c_all[s]
        hz[f'{lo}-{up}'] = dict(min=float(fr.min()), max=float(fr.max()), summed=float(c_hi[s].sum() / c_all[s].sum()))
    pp_hi, pp_all = pl.pp_from_kk(None, c_hi[:3001]), pl.pp_from_kk(None, c_all[:3001])
    T_hi, T_all = (pl.W + pl.M) @ pp_hi, (pl.W + pl.M) @ pp_all
    hz['planck_bins'] = (pl.W @ pp_hi / (pl.W @ pp_all)).tolist()
    hz['planck_fisher'] = float((T_hi @ pl.cinv @ T_all) / (T_all @ pl.cinv @ T_all))
    A_hi, A_all = web.act.binned(c_hi), web.act.binned(c_all)
    hz['act_bins'] = (A_hi / A_all).tolist()
    hz['act_fisher'] = float((A_hi @ web.act.cinv @ A_all) / (A_all @ web.act.cinv @ A_all))
    hz['at_L'] = {str(int(x)): float(np.interp(x, web.Lc, frac_nodes)) for x in Lchk}
    out['high_z'] = hz
    line(f'\n   (c) the share of C_L^kk from z > 2.3 (Limber integrand of the model\'s background, Omega_m = {lc.OM:.4f}, split at z = 2.3)')
    line('       at L = ' + ', '.join(f'{k}: {v:.3f}' for k, v in hz['at_L'].items()))
    for k in ('40-400', '100-763'):
        line(f'       L = {k}: from {hz[k]["min"]:.3f} to {hz[k]["max"]:.3f}; of the C_L summed over the range {hz[k]["summed"]:.3f}')
    line('       Planck bins: ' + ', '.join(f'{x:.3f}' for x in hz['planck_bins'])
         + f'; weighted by the amplitude information {hz["planck_fisher"]:.3f}')
    line('       ACT bins: ' + ', '.join(f'{x:.3f}' for x in hz['act_bins'])
         + f'; weighted by the amplitude information {hz["act_fisher"]:.3f}')

    # ---- 5. cosmic shear: the nonlinear fraction
    sm = web.sm
    v_nl = sm.vector(web.Ps)
    v_lin = sm.vector(web.Psl)
    fnl = (v_nl - v_lin) / v_nl
    rows = sm.sd['rows']
    is_p = np.array([r[0] == 'xip' for r in rows])
    ang = np.array([r[2] for r in rows])
    d, Ci, cov = web.d, web.Cinv, sm.sd['cov']
    tot = float(d @ Ci @ d)
    cd = d * (Ci @ d)
    cv = v_nl * (Ci @ v_nl)
    ca = v_nl * (Ci @ d)
    sel = fnl > 0.5

    def sub_snr(mask):
        if not mask.any():
            return 0.0
        Cs = cov[np.ix_(mask, mask)]
        return float(d[mask] @ np.linalg.solve(Cs, d[mask]))
    sh = dict(n=int(len(d)), n_xip=int(is_p.sum()), n_xim=int((~is_p).sum()),
              fnl=fnl.tolist(), is_xip=is_p.tolist(), theta=ang.tolist(),
              median_fnl_xip=float(np.median(fnl[is_p])), median_fnl_xim=float(np.median(fnl[~is_p])),
              frac_elements_gt05_xip=float(np.mean(sel[is_p])), frac_elements_gt05_xim=float(np.mean(sel[~is_p])),
              share_data_snr2=float(cd[sel].sum() / tot), share_model_fisher=float(cv[sel].sum() / cv.sum()),
              share_amplitude=float(ca[sel].sum() / ca.sum()), share_subblock_snr2=sub_snr(sel) / tot,
              share_subblock_snr2_complement=sub_snr(~sel) / tot, data_snr2=tot)
    out['shear'] = sh
    line(f'\n5. KiDS-1000 cosmic shear (samples.Web.sm: {sh["n"]} elements, {sh["n_xip"]} of xi+ at 0.5 to 300 arcmin'
         f' and {sh["n_xim"]} of xi- at 4 to 300 arcmin; HMcode-2020 against the linear power of the same template)')
    line(f'   nonlinear fraction (xi_nl - xi_lin)/xi_nl: median {sh["median_fnl_xip"]:.3f} for xi+ and '
         f'{sh["median_fnl_xim"]:.3f} for xi-; elements above 0.5: {sh["frac_elements_gt05_xip"]:.3f} of xi+, '
         f'{sh["frac_elements_gt05_xim"]:.3f} of xi-')
    line('   median over the 15 tomographic pairs at each angle (arcmin):')
    for tag, mk in (('xi+', is_p), ('xi-', ~is_p)):
        th = np.unique(ang[mk])
        line(f'     {tag}: ' + ', '.join(f'{t:.3g}: {np.median(fnl[mk & (ang == t)]):.2f}' for t in th))
    line(f'   share of the weight in elements with nonlinear fraction above 0.5 (d^T C^-1 d = {tot:.1f}):')
    line(f'     per-element terms d_i (C^-1 d)_i of the data: {sh["share_data_snr2"]:.3f}')
    line(f'     per-element terms v_i (C^-1 v)_i of the model (the amplitude information): {sh["share_model_fisher"]:.3f}')
    line(f'     per-element terms v_i (C^-1 d)_i of the fitted amplitude: {sh["share_amplitude"]:.3f}')
    line(f'     the sub-block alone, d_S^T C_SS^-1 d_S / d^T C^-1 d: {sh["share_subblock_snr2"]:.3f} (the complement alone:'
         f' {sh["share_subblock_snr2_complement"]:.3f})')
    line('   Intrinsic alignment is not modelled. LITERATURE VALUE, Asgari et al. 2021 (A&A 645, A104), Table 6: A_IA ='
         ' 0.973 (+0.292, -0.383) for band powers, 0.264 (+0.424, -0.337) for COSEBIs and 0.387 (+0.321, -0.374)')
    line('   for the 2PCFs xi+/- (best fit with the PJ-HPD interval); the marginal maxima are 0.917, 0.389 and 0.370. The'
         ' value near 1.0 +/- 0.3 is the band-power one; this data vector (xi+/-) prefers about 0.4 +/- 0.35.')
    return out


# ----------------------------------------------------------------------------------------------
# 6. Literature
# ----------------------------------------------------------------------------------------------
def literature():
    """Item 6. Transcribed by hand from the arXiv source of Brouwer et al. 2021 (arXiv:2106.11677v1,
    A&A 650, A113, file RAR_paper_Brouwer_4.tex) and from Asgari et al. 2021 (arXiv:2007.15633, Table 6)."""
    lit = dict(
        cosmology=dict(where='Section 1', Om=0.2793, Ob=0.0463, OL=0.7207, sigma8=0.821, H0=70.0,
                       note='WMAP9 (Hinshaw et al. 2013), the basis of BAHAMAS; MICE analysed with Om = 0.25, H0 = 70;'
                            ' h70 = H0/70; "the effect of differences in the cosmological parameters on our results is'
                            ' small" because the lenses are at z ~ 0.2'),
        eq7=dict(where='Section 2.2, Eqs. 3 to 7',
                 text='g_obs(r) = 4 G Delta Sigma_obs(r), from a singular isothermal sphere rho = sigma^2/(2 pi G r^2)'
                      ' (Eq. 3), Delta Sigma_SIS = sigma^2/(2 G R) (Eq. 4), each ESD point normalized to its own SIS,'
                      ' M_obs(<r) = 4 Delta Sigma_obs(r) r^2 (Eq. 6); validated against a piecewise power law on'
                      ' BAHAMAS (Section 4.4); SIS and PPL differ by 0.017 dex in v_circ, 0.038 dex in g_obs (Section 5.1)'),
        isolation=dict(where='Section 3.3 and Appendix A', r_sat_mpc_h70=3.0, f_mstar=0.1, mstar_max=1e11,
                       text='no satellite with more than f_M* = 0.1 of the lens stellar mass within a spherical radius'
                            ' r_sat = 3 h70^-1 Mpc (from projected and redshift distances), and M* < 1e11 h70^-2 Msun;'
                            ' 259,383 isolated lenses, accurate to about 80 percent (false positives below 20 percent)'),
        masses=dict(where='Sections 5.1 and 5.5, Appendices A and C',
                    bins_logMgal=[10.14, 10.57, 10.78, 10.96], bin_edges_logMstar=[8.5, 10.3, 10.6, 10.8, 11.0],
                    kids_isolated_logMstar_mean=10.61, kids_bright_and_full_logMstar_mean=[10.78, 10.77],
                    kids_isolated_logMgal_mean=10.69,
                    gama_isolated='no mean or median stellar mass is stated in the paper',
                    text='Appendix A: "The mean stellar masses of the lens samples are very similar for the bright and'
                         ' the full sample: log<M*> = 10.78 and 10.77 respectively, and slightly lower for the full'
                         ' isolated sample: log<M*> = 10.61" (h70^-2 Msun). Appendix C: the average stellar plus cold'
                         ' gas mass of the lens sample, log<M_gal> = 10.69. Stellar masses of KiDS-bright are'
                         ' normalized to the mean GAMA mass (offset -0.056 dex, Section 3.3).'),
        redshifts=dict(where='Sections 3.2 and 3.3', kids_bright_mean_z=0.25, kids_bright_range=[0.1, 0.5],
                       gama_mean_z=0.22, gama_range=[0.0, 0.5]),
        sources=dict(where='Section 3.1, Eqs. 18 to 21 and footnote 4',
                     text='Sigma_crit^-1 = (4 pi G/c^2) int D(z_l) [int_{z_l} D(z_l,z_s)/D(z_s) n(z_s) dz_s] p(z_l) dz_l'
                          ' with the n(z_s) of the full source population from direct calibration (not the SOM gold'
                          ' sample of the cosmic-shear analyses); sources only where z_B + 0.2 > z_l; proper Sigma_crit'
                          ' and proper R; weights W = w_s Sigma_crit^-2; shear calibration mu ~ 0.014'),
        asgari_A_IA=dict(where='Asgari et al. 2021, Table 6',
                         band_powers=[0.973, 0.292, -0.383], cosebis=[0.264, 0.424, -0.337], xipm=[0.387, 0.321, -0.374]),
    )
    line('\n6. Literature (transcribed by hand from the arXiv source of Brouwer et al. 2021, arXiv:2106.11677v1;'
         ' labeled as literature values)')
    c = lit['cosmology']
    line(f'   cosmology ({c["where"]}): Omega_m = {c["Om"]}, Omega_b = {c["Ob"]}, Omega_Lambda = {c["OL"]}, sigma8 = '
         f'{c["sigma8"]}, H0 = {c["H0"]:.0f} km/s/Mpc; {c["note"]}')
    line(f'   conversion ({lit["eq7"]["where"]}): {lit["eq7"]["text"]}')
    line(f'   isolation ({lit["isolation"]["where"]}): {lit["isolation"]["text"]}')
    m = lit['masses']
    line(f'   stellar masses ({m["where"]}): bins log<M_gal> = {m["bins_logMgal"]} (stars plus cold gas); isolated'
         f' KiDS-bright log<M*> = {m["kids_isolated_logMstar_mean"]}; GAMA isolated: {m["gama_isolated"]}.')
    line(f'     {m["text"]}')
    r = lit['redshifts']
    line(f'   lens redshifts ({r["where"]}): KiDS-bright mean z_ANN = {r["kids_bright_mean_z"]} in {r["kids_bright_range"]};'
         f' GAMA mean z = {r["gama_mean_z"]} in {r["gama_range"]}')
    line(f'   sources ({lit["sources"]["where"]}): {lit["sources"]["text"]}')
    return lit


# ----------------------------------------------------------------------------------------------
def summary(res):
    line('\nSummary: the model-specific error bar per observable, the change of the model over the data in percent'
         f' when the reduction or the prediction moves to the model\'s background (Omega_m = {MODEL[0]:.4f}, h = {H_MODEL})')
    k = res['kids']['b21_to_model']
    line(f'  KiDS isolated lenses, RAR plane (masses rescaled): H0 {pct(k["convention"]["model_over_data_rescaled_mass"]):+.2f},'
         f' Omega_m {pct(k["geometry"]["model_over_data_rescaled_mass"]):+.2f}, total'
         f' {pct(k["total"]["model_over_data_rescaled_mass"]):+.2f}; ESD plane with the published masses: H0'
         f' {pct(k["convention"]["model_over_data_fixed_mass"]):+.2f}, Omega_m {pct(k["geometry"]["model_over_data_fixed_mass"]):+.2f},'
         f' total {pct(k["total"]["model_over_data_fixed_mass"]):+.2f}; estimator (SIS conversion, literature) 0.038 dex')
    c = res['clusters']
    if 'variants' in c:
        v = c['variants']
        line(f'  Chandra clusters at 0.1 r500 and r500: H0 {v[H_ONLY]["change_pct"][0]:+.2f} and'
             f' {v[H_ONLY]["change_pct"][1]:+.2f}, Omega_m {v[OM_ONLY]["change_pct"][0]:+.2f}'
             f' and {v[OM_ONLY]["change_pct"][1]:+.2f}, total'
             f' {v["model background, fixed angle"]["change_pct"][0]:+.2f} and {v["model background, fixed angle"]["change_pct"][1]:+.2f}')
    s = res['sparc']['samples']['all 175 galaxies']
    line(f'  SPARC: H0 {pct(res["sparc"]["distance_factor"]):+.2f} for the flow-distance galaxies ({s["flow_frac_galaxies"]:.2f} of'
         f' the galaxies, {s["flow_frac_points"]:.2f} of the points), 0 for the others; Omega_m below 0.01')
    w = res.get('web', {})
    if 'geometry_effect_pct' in w:
        g = w['geometry_effect_pct']
        pc = w['planck_correction'][MODEL_CASE]
        e2 = w.get('geometry_effect_camb_pct', {})
        line(f'  CMB lensing: Omega_m (prediction side) {g["planck"]:+.2f} Planck and {g["act"]:+.2f} ACT for flat 0.315'
             f' against {MODEL[0]:.4f}, {e2.get("planck", float("nan")):+.2f} and {e2.get("act", float("nan")):+.2f} against the'
             f' CAMB background; H0 none at a fixed template; the Planck N1 correction (data side), theory part'
             f' {pc["summed_pct_theory"]:+.3f} summed and {pc["alpha_theory_pct"]:+.3f} in alpha, fixed offset'
             f' {pc["summed_pct_offset"]:+.3f} summed and {pc["alpha_offset_pct"]:+.3f} in alpha')
        sh = w['shear']
        line(f'  KiDS cosmic shear: Omega_m {g["shear"]:+.2f} (prediction side); nonlinear share of the weight'
             f' {sh["share_data_snr2"]:.2f}; intrinsic alignment not modelled (literature A_IA about 0.4 for xi+/-)')


def main():
    t_start = time.time()
    line('Model dependence of the data reductions: a model-specific error bar per observable')
    line(f'data folder: {os.path.basename(os.path.normpath(DATA))}')
    line(f'the model\'s background: flat, Omega_m = {lc.OM}, H0 = {100 * H_MODEL:.1f} km/s/Mpc (the Planck 2018 fit)\n')
    res = {}
    res['kids'] = kids_lensing()
    res['clusters'] = clusters()
    res['sparc'] = sparc()
    res['web'] = web_items()
    res['literature'] = literature()
    summary(res)
    res['runtime_s'] = time.time() - t_start
    line(f'\nruntime {res["runtime_s"]:.0f} s')
    with open(RESULTS, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
