r"""MOND on the isolated lenses, the groups, the clusters and the web, computed as the scripts of Paper II compute the law.

MOND here is the algebraic relation with the simple interpolation function, mu(x) = x/(1 + x), that is
nu(y) = 1/2 + sqrt(1/4 + 1/y), at a_MOND = 1.2e-10 m/s^2. The external field enters through the angle-averaged radial
field of quasi-linear MOND that the scripts use for the law (law_common.qumond_monopole), with nu replaced by the
simple function: (1/2) int nu(|gN r + eN z|/a0) (gN - eN xi) d xi. A field of structure of total value e enters as its
Newtonian equivalent eN = e^2/(a0 + e), the inverse of the simple relation.

The ambient field at isolated lenses (Paper II §3.1): the baryons alone, tracing the standard field of structure, give
a Newtonian field of 0.0016 a_MOND at redshift 0.25, which MOND's simple function boosts to 0.040 a_MOND
(lenses/structure_field.py; law_common.E_AS_WRITTEN). MOND has no matter beyond the baryons, so its ambient field is
that boosted field of the baryons, 0.040 a_MOND, its own. The ceilings of Paper II §3.1 and the ambient field of a
drive on the whole field, 0.0100 a_MOND, are run beside it as sensitivities.

The classes, each computed as the script that computes the law:
  0. the MOND functions, checked against law_common with the boost law in their place;
  1. the seven relaxed Chandra clusters (../groups-clusters/chandra_clusters.py): MOND's field over the hydrostatic
     field, against the row of chandra_clusters-figdata.json;
  2. the KiDS-1000 isolated lenses (galaxies.py): the excess surface density in four stellar-mass bins, chi2 with the
     full covariance, and the amplitude beyond 0.3 Mpc; the radial-acceleration relations of the KiDS and GAMA
     isolated lenses (Brouwer et al. 2021, Figure 4), as rar_relations.py reads them, with a chi2 in the release's
     covariance;
  3. the GAMA groups stacked in the KiDS-1000 shear (../groups-clusters/group_stack.py, the bins matched to Viola et
     al.'s group fractions): model over data in the bands 0.1 to 0.3, 0.3 to 1 and 1 to 3 Mpc;
  4. the lensing of the web (structure.py): the baryons' field of structure boosted by the simple function, per scale
     and with the rms field as an external field, against Planck 2018, ACT DR6 and KiDS-1000.
The rotation curves are not computed: MOND fits them by construction.

It supports Paper II §6.1, Table 2 and Figure 6 (the column of MOND), and §§3.1 and 3.2: MOND's ambient field at
0.040 a_MOND, 1.67 times the 300 kpc ceiling; the KiDS-1000 lenses beyond 0.3 Mpc at 0.74 +- 0.02 without the external
field and 0.90 +- 0.04 with it, the neighbours' baryons boosted with the lens; the GAMA lenses at 1.06 +- 0.21 and
0.76 +- 0.15 (the inverse of the band 0.3 to 2 Mpc of section 2c); the groups at 0.61, 0.98 and 1.18 in MOND's own
ambient field; the clusters at 0.25, 0.31 and 0.59 of the hydrostatic field at 0.1, 0.3 and 1 r500; and 4.3 to 12.3
times the Planck lensing power and 14 to 247 times the shear power. Section 4 also prints the error of the shear
amplitude for the standard template and for the reference of ../common/halo_model.py, which accounts_by_class.py takes
for the thin bars of Figure 6's row of cosmic shear.

Inputs, under the data folder passed as the first argument (default data/ at the repository root):
    vikhlinin2006/x/mprof.tex                    the TeX source of Vikhlinin et al. (2006)
    brouwer2021-rar/extracted/                   Figures 3 and 4 of Brouwer et al. (2021) and their covariances
    planck2018-lensing/                          the Planck 2018 lensing bandpowers and likelihood files
    act-dr6/v1.2/                                the ACT DR6 lensing likelihood files
    kids1000/xipm_k1000.fits                     the KiDS-1000 cosmic-shear data vector, covariance and n(z)
and the deposited ../groups-clusters/group_stack-figdata.json and ../groups-clusters/chandra_clusters-figdata.json.
Outputs: accounts/mond_lenses_groups_clusters-results.txt (also printed) and
accounts/mond_lenses_groups_clusters-figdata.json.
Command, from the repository root (about half a minute, most of it the CAMB runs):
    python -I -B accounts/mond_lenses_groups_clusters.py data
Needs numpy, scipy, astropy and camb.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'groups-clusters'))
sys.path.insert(0, os.path.join(ROOT, 'common'))
sys.stdout.reconfigure(encoding='utf-8')
import law_common as lc  # noqa: E402
import galaxies as gal  # noqa: E402
import rar_relations as rar  # noqa: E402
import groups_common as grp  # noqa: E402
import chandra_clusters as cc  # noqa: E402
import group_stack as gs  # noqa: E402

DATA = gal.DATA
RESULTS = os.path.join(HERE, 'mond_lenses_groups_clusters-results.txt')
FIGDATA = os.path.join(HERE, 'mond_lenses_groups_clusters-figdata.json')
GROUPS_FIG = os.path.join(ROOT, 'groups-clusters', 'group_stack-figdata.json')
CLUSTERS_FIG = os.path.join(ROOT, 'groups-clusters', 'chandra_clusters-figdata.json')

A0_M = 1.2e-10                      # MOND's a0, a_MOND, m/s^2
E_N_BARYONS = lc.E_BARYONS_NEWTONIAN   # the baryons alone, Newtonian median at isolated lenses, units of a_MOND
CEILINGS = {'0.024 (flat to 300 kpc)': 0.024, '0.011 (flat to 1 Mpc)': 0.011,
            f"{lc.E_WHOLE_FIELD:.4f} (a drive on the whole field)": lc.E_WHOLE_FIELD}

LINES = []


def P(s=''):
    LINES.append(s)
    print(s, flush=True)


# ----------------------------------------------------------------------------------------------
# 0. MOND's simple function and the QUMOND monopole with any nu
# ----------------------------------------------------------------------------------------------
def nu_simple(y):
    """The simple interpolation function in its nu form: nu(y) = 1/2 + sqrt(1/4 + 1/y), y = g_N/a0."""
    y = np.maximum(np.asarray(y, float), 1e-300)
    return 0.5 + np.sqrt(0.25 + 1.0 / y)


def mond_g(gN, a0=A0_M):
    """Algebraic MOND, g = nu(g_N/a0) g_N (exact in spherical symmetry with no external field)."""
    gN = np.asarray(gN, float)
    return nu_simple(np.maximum(gN, 1e-40) / a0) * gN


def mond_newtonian_of_total(g, a0=A0_M):
    """The Newtonian field whose MOND value is g: g_N = mu(g/a0) g = g^2/(a0 + g)."""
    g = np.asarray(g, float)
    return g * g / (a0 + g)


def qumond_monopole_nu(gN, eN, nu, a0):
    """law_common.qumond_monopole with the interpolation function nu and the scale a0 as arguments."""
    gN = np.atleast_1d(np.asarray(gN, float))
    if eN <= 0:
        return nu(np.maximum(gN, 1e-40) / a0) * gN
    out = np.zeros_like(gN)
    for x, w in zip(lc._XI, lc._WXI):
        mag = np.sqrt(gN * gN + eN * eN - 2.0 * gN * eN * x)
        out += w * nu(np.maximum(mag, 1e-40) / a0) * (gN - eN * x)
    return 0.5 * out


def mond_monopole(gN, eN):
    return qumond_monopole_nu(gN, eN, nu_simple, A0_M)


def ratio_stats(m, d, Cinv):
    """Amplitude of the data relative to the model, alpha = data/model, its error, and model/data = 1/alpha."""
    a = float((m @ Cinv @ d) / (m @ Cinv @ m))
    ae = float(1.0 / math.sqrt(m @ Cinv @ m))
    return a, ae, 1.0 / a, ae / a ** 2


def section0():
    P('0. THE MOND FUNCTIONS AND THEIR CHECKS')
    P('-' * 110)
    P('MOND: nu(y) = 1/2 + sqrt(1/4 + 1/y), the simple function mu(x) = x/(1 + x), at a_MOND = 1.2e-10 m/s^2.')
    gN = np.geomspace(1e-15, 1e-8, 400)
    eN_law = float(lc.newtonian_of_total(np.array([lc.E_AS_WRITTEN * lc.A_MOND]))[0])
    a = qumond_monopole_nu(gN, eN_law, lc.nu_law, lc.A0)
    b = lc.qumond_monopole(gN, eN_law)
    P(f'  the monopole with nu passed as an argument, given the boost law, against law_common.qumond_monopole: '
      f'largest relative difference {np.max(np.abs(a / b - 1.0)):.1e} over g_N = 1e-15 to 1e-8 m/s^2')
    g = mond_g(gN)
    P(f'  the inverse of the simple relation: largest relative error {np.max(np.abs(mond_newtonian_of_total(g) / gN - 1.0)):.1e}')
    P(f'  the deep and Newtonian limits: g/sqrt(g_N a0) at g_N = 1e-16 m/s^2 is {float(mond_g(1e-16) / math.sqrt(1e-16 * A0_M)):.5f};'
      f' g/g_N at g_N = 1e-7 m/s^2 is {float(mond_g(1e-7) / 1e-7):.5f}')
    eN_round = E_N_BARYONS * lc.A_MOND
    e_law = float(lc.law_g(np.array([eN_round]))[0]) / lc.A_MOND
    e_simple = float(mond_g(eN_round)) / lc.A_MOND
    e_mond = lc.E_AS_WRITTEN
    eN = float(mond_newtonian_of_total(e_mond * lc.A_MOND))
    P(f'  the ambient field at isolated lenses (Paper II §3.1, z = 0.25): the baryons alone, Newtonian {E_N_BARYONS} a_MOND, boosted')
    P(f'  to {lc.E_AS_WRITTEN} a_MOND by MOND\'s simple function at a_MOND (lenses/structure_field.py, 0.0402 a_MOND; law_common.E_AS_WRITTEN).')
    P('  MOND has no matter beyond the baryons, so that boosted field is')
    P(f'  MOND\'s own ambient field, and it is used here: e = {e_mond} a_MOND, Newtonian equivalent {eN / lc.A_MOND:.5f} a_MOND.')
    P(f'  From the rounded Newtonian {E_N_BARYONS} a_MOND the simple function gives {e_simple:.4f} a_MOND and the boost law {e_law:.4f} a_MOND.')
    P(f'  MOND\'s ambient field is {e_mond / 0.024:.2f} times the ceiling of 0.024 a_MOND for flatness to 300 kpc and'
      f' {e_mond / 0.011:.2f} times the 0.011 a_MOND ceiling for flatness to 1 Mpc')
    P('')
    return dict(e_mond=e_mond, eN=eN, e_simple_from_rounded=e_simple, e_law_from_rounded=e_law)


# ----------------------------------------------------------------------------------------------
# 1. the clusters
# ----------------------------------------------------------------------------------------------
def section1(amb):
    P('1. THE SEVEN CHANDRA CLUSTERS')
    P('-' * 110)
    P('The inputs of chandra_clusters.py: Vikhlinin et al. (2006) gas models and temperature profile, the Giodini stars;')
    P('model over the hydrostatic field, g/g_HSE, at x = r/r500, median of the seven clusters.')
    tabs = cc.parse_tables()
    xs = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0])
    xfine = np.geomspace(0.05, 1.0, 60)
    keys = ['formula', 'mond', 'mond_monopole_noefe', 'mond_efe', 'law']
    per = {k: [] for k in keys}
    clusters = []
    for name in cc.SAMPLE:
        cl = cc.Cluster(name, tabs[name])
        Mst, _ = cc.stars(cl)
        rr = xfine * cl.r500
        rm = rr * lc.MPC
        Mh = cl.M_at(cl.Mhse, rr)
        Mb = cl.M_at(cl.Mgas, rr) + cl.M_at(Mst, rr)
        g_hse = lc.G * Mh * lc.MSUN / rm ** 2
        g_bar = lc.G * Mb * lc.MSUN / rm ** 2
        row = dict(formula=(0.5 + np.sqrt(0.25 + 1.2e-10 / g_bar)) * g_bar / g_hse,
                   mond=mond_g(g_bar) / g_hse,
                   mond_monopole_noefe=mond_monopole(g_bar, 0.0) / g_hse,
                   mond_efe=mond_monopole(g_bar, amb['eN']) / g_hse,
                   law=lc.law_g(g_bar) / g_hse)
        for k in keys:
            per[k].append(np.interp(np.log(xs), np.log(xfine), row[k]))
        clusters.append(dict(name=name, r500=cl.r500, x=xfine, **{k: row[k] for k in keys}))
    med = {k: np.median(np.array(per[k]), axis=0) for k in keys}
    with open(CLUSTERS_FIG, encoding='utf-8') as f:
        rec = json.load(f)['median']
    P('  ' + 'x = r/r500'.ljust(52) + ''.join(f'{x:8.2f}' for x in xs))
    P('  ' + 'chandra_clusters-figdata.json, mond_simple'.ljust(52) + ''.join(f'{v:8.3f}' for v in rec['mond_simple']))
    lab = {'formula': "chandra_clusters.py's formula, recomputed", 'mond': 'this script, algebraic MOND',
           'mond_monopole_noefe': 'this script, the monopole with no external field',
           'mond_efe': f"MOND with the external field {amb['e_mond']:.3f} a_MOND",
           'law': 'the boost law on every baryon, no dark mass'}
    for k in keys:
        P('  ' + lab[k].ljust(52) + ''.join(f'{v:8.3f}' for v in med[k]))
    dev = float(np.max(np.abs(med['mond'] - np.asarray(rec['mond_simple']))))
    P(f'  largest difference from chandra_clusters-figdata.json over the seven radii: {dev:.1e}. MOND gives {med["mond"][1]:.2f}, {med["mond"][3]:.2f}'
      f' and {med["mond"][6]:.2f} of the hydrostatic field at 0.1, 0.3 and 1 r500.')
    P('  Per cluster, MOND at 0.1, 0.3 and 1 r500: ' + '; '.join(
        f"{c['name']} " + ', '.join(f'{v:.3f}' for v in np.interp(np.log([0.1, 0.3, 1.0]), np.log(xfine), c['mond'])) for c in clusters))
    P('')
    return dict(xs=xs, median=med, clusters=clusters, chandra_clusters=rec['mond_simple'], max_dev=dev)


# ----------------------------------------------------------------------------------------------
# 2. the isolated lenses
# ----------------------------------------------------------------------------------------------
def mond_mass(Mboost, eN, unb=None):
    """Effective lensing mass on gal.R_GRID: the MOND monopole of the Newtonian field of Mboost, plus unboosted mass."""
    r_m = gal.R_GRID * lc.MPC
    gN = lc.G * np.maximum(Mboost, 0.0) * lc.MSUN / r_m ** 2
    g = mond_monopole(gN, eN)
    M = g * r_m ** 2 / lc.G / lc.MSUN
    return M if unb is None else M + unb


def mond_variants(Mgal, comps, amb):
    z0 = np.zeros_like(gal.R_GRID)
    b2h = comps['b2h']
    out = {'MOND, no external field': mond_mass(Mgal + z0, 0.0),
           'MOND, no external field, neighbours boosted': mond_mass(Mgal + b2h, 0.0),
           'MOND, its own external field, neighbours boosted': mond_mass(Mgal + b2h, amb['eN']),
           'MOND, external field, galaxy alone': mond_mass(Mgal + z0, amb['eN'])}
    for lab, e in CEILINGS.items():
        out[f'MOND, external field {lab}'] = mond_mass(Mgal + b2h, float(mond_newtonian_of_total(e * lc.A_MOND)))
    return out


LAW_MODELS = {'the law, no ambient field': 'no ambient field',
              'the law as written': 'as written',
              'standard model': 'standard'}


def read_rar_cov(path, gbar):
    rows = np.loadtxt(path)
    n = len(gbar)
    C = np.zeros((n, n))
    Cb = np.zeros((n, n))
    for r in rows:
        i = int(np.argmin(np.abs(np.log(gbar / r[2]))))
        j = int(np.argmin(np.abs(np.log(gbar / r[3]))))
        C[i, j] = r[4]
        Cb[i, j] = r[4] / r[6]
    return C, Cb


def section2(amb, lp):
    P('2. THE KiDS-1000 ISOLATED LENSES (Brouwer et al. 2021) AND THE GAMA ISOLATED LENSES')
    P('-' * 110)
    bins, C, _ = gal.read_brouwer_fig3()
    Cinv = np.linalg.inv(C)
    R_all = np.concatenate([b['R'] for b in bins])
    d_all = np.concatenate([b['esd'] for b in bins])
    small = R_all < 0.3
    large = R_all >= 0.3
    Cs_inv = np.linalg.inv(C[np.ix_(small, small)])
    Cl_inv = np.linalg.inv(C[np.ix_(large, large)])
    offs = np.cumsum([0] + [len(b['R']) for b in bins])
    models, comps_all = {}, []
    for ib, (lm, b) in enumerate(zip(gal.LOGMGAL, bins)):
        Mgal = 10 ** lm
        Mh = lc.moster_halo(gal.mstar_from_mgal(Mgal), gal.Z_LENS)
        f1h, f2h, b2h = lc.standard_pattern_mass(gal.R_GRID, Mh, gal.Z_LENS, lp, f2h=1.0)
        c1h, c2h, _ = lc.standard_pattern_mass(gal.R_GRID, Mh, gal.Z_LENS, lp, standard=True, A=1.0, f2h=1.0)
        comps = dict(f1h=f1h, f2h=f2h, b2h=b2h, cdm1h=c1h, cdm2h=c2h)
        comps_all.append((Mgal, comps))
        profs = {lab: gal.lens_mass_profiles(Mgal, comps, v) for lab, v in LAW_MODELS.items()}
        profs.update(mond_variants(Mgal, comps, amb))
        for lab, M in profs.items():
            models.setdefault(lab, dict(R=[], M=[]))['R'].append(lc.esd_from_mass(b['R'], gal.R_GRID, M) / 1e12)
            Rf = np.geomspace(0.03, 3.0, 80)
            models[lab]['M'].append(dict(Rf=Rf, esd_f=lc.esd_from_mass(Rf, gal.R_GRID, M) / 1e12))
    P(f'2a. The excess surface density of the four stellar-mass bins of Figure 3 (log M_gal = '
      + ', '.join(f'{x:.2f}' for x in gal.LOGMGAL) + f' in solar masses), {len(R_all)} radii from 0.03 to 3 Mpc, the full')
    P('    covariance; lenses at z = 0.2 with the halo model of law_common for the neighbours\' baryons (the two-halo term')
    P('    b2h). Columns as galaxies.py: chi2 of all 60 points, chi2 of the 28 inside 0.3 Mpc, and the amplitude')
    P('    alpha = data/model beyond 0.3 Mpc (32 points, its own covariance block), with model/data = 1/alpha beside it.')
    P('  ' + 'model'.ljust(58) + 'chi2 (60)   chi2 < 0.3 Mpc (28)   alpha data/model     model/data')
    stats = {}
    for lab, m in models.items():
        mm = np.concatenate(m['R'])
        r = d_all - mm
        chi2 = float(r @ Cinv @ r)
        chi2s = float(r[small] @ Cs_inv @ r[small])
        a, ae, md, mde = ratio_stats(mm[large], d_all[large], Cl_inv)
        stats[lab] = dict(chi2=chi2, chi2_small=chi2s, alpha=a, alpha_err=ae, model_over_data=md, model_over_data_err=mde)
        P(f'  {lab:58s}{chi2:8.1f}      {chi2s:7.1f}           {a:.3f} +/- {ae:.3f}     {md:.3f} +/- {mde:.3f}')
    P('')
    P('2b. Each bin on its own beyond 0.3 Mpc: model over data (1/alpha) with its')
    P('    error and the chi2 of the bin\'s 8 points, with the bin\'s own covariance block.')
    P('  ' + 'model'.ljust(58) + ''.join(f'  log M_gal {x:.2f}         ' for x in gal.LOGMGAL))
    per_bin = {}
    for lab, m in models.items():
        cells = []
        for i, b in enumerate(bins):
            idx = np.arange(offs[i], offs[i + 1])
            sel = b['R'] > 0.3
            Cb_inv = np.linalg.inv(C[np.ix_(idx[sel], idx[sel])])
            mm, dd = m['R'][i][sel], b['esd'][sel]
            a, ae, md, mde = ratio_stats(mm, dd, Cb_inv)
            rr = dd - mm
            cells.append(dict(model_over_data=md, err=mde, chi2=float(rr @ Cb_inv @ rr)))
        per_bin[lab] = cells
        P(f'  {lab:58s}' + ''.join(f"  {c['model_over_data']:.3f} +/- {c['err']:.3f} ({c['chi2']:6.1f})" for c in cells))
    P('')

    # the radial-acceleration relations of Figure 4: KiDS (photometric isolation) and GAMA (spectroscopic isolation)
    rr_ = rar.RAR(lp)
    cref = rr_.components()
    P('2c. The radial-acceleration relations of the isolated lenses (Brouwer et al. 2021, Figure 4), 15 bins in g_bar each.')
    P('    g_obs = 4 G Delta Sigma, the release\'s conversion, read as rar_relations.py reads it (the')
    P('    release\'s bias column, 1 + K, is not divided out there and is not here; it would raise the data by 1 to 2 percent).')
    P('    Data over model in the three bands of log g_bar (m/s^2) of rar_relations.py, [-15, -13), [-13, -12) and [-12, -11),')
    P('    weighted by the diagonal errors. "Algebraic" is the relation itself with no projection; the other rows project')
    P(f'    a lens of 10^10.6 solar masses at z = 0.2 (rar_relations.M_REF) through the same conversion. The last columns are')
    P('    data over model in the band 0.3 to 2 Mpc and the chi2 of the 15 points in the release\'s covariance.')
    alg = {}
    for lab, dd in rr_.data.items():
        alg[lab] = {}
        for name, gfun in (('law', lc.law_g), ('MOND', mond_g)):
            gm = gfun(dd['gbar'])
            alg[lab][name] = gm
    Mref = rar.M_REF
    rar_prof = {'the law as written': gal.lens_mass_profiles(Mref, cref, 'as written'),
                'the law, no ambient field': gal.lens_mass_profiles(Mref, cref, 'no ambient field'),
                'standard model': gal.lens_mass_profiles(Mref, cref, 'standard')}
    rar_prof.update(mond_variants(Mref, cref, amb))
    covs = {}
    for lab, name in rar.RAR_FILES.items():
        covs[lab] = read_rar_cov(os.path.join(DATA, 'brouwer2021-rar', 'extracted', name.replace('_Nobins.txt', '_covmatrix.txt')),
                                 rr_.data[lab]['gbar'])
    conv = 4.0 * lc.G * lc.MSUN / lc.PC ** 2

    def rar_row(gm_of):
        row = {}
        for lab, dd in rr_.data.items():
            gm = gm_of(lab, dd)
            ratio, rerr = dd['gobs'] / gm, dd['err'] / gm
            w = 1.0 / rerr ** 2
            lg = np.log10(dd['gbar'])
            bands = []
            for lo, hi in rar.BANDS:
                m = (lg >= lo) & (lg < hi)
                bands.append((float(np.sum(w[m] * ratio[m]) / np.sum(w[m])), float(1.0 / math.sqrt(np.sum(w[m])))))
            sel = (dd['R'] >= 0.3) & (dd['R'] < 2.0)
            ws = w[sel]
            fork = (float(np.sum(ws * ratio[sel]) / np.sum(ws)), float(1.0 / math.sqrt(np.sum(ws))))
            Cg = covs[lab][0] * conv ** 2
            r = dd['gobs'] - gm
            chi2 = float(r @ np.linalg.inv(Cg) @ r)
            Cgb = covs[lab][1] * conv ** 2
            bias = float(np.mean(np.sqrt(np.diag(covs[lab][0]) / np.diag(covs[lab][1]))))
            rb_ = dd['gobs'] / bias - gm
            chi2b = float(rb_ @ np.linalg.inv(Cgb) @ rb_)
            row[lab] = dict(bands=bands, band_03_2=fork, chi2=chi2, chi2_bias=chi2b, g_model=gm)
        return row

    rows = {'the algebraic law, no projection': rar_row(lambda lab, dd: alg[lab]['law']),
            'algebraic MOND, no projection': rar_row(lambda lab, dd: alg[lab]['MOND'])}
    for lab, M in rar_prof.items():
        rows[lab] = rar_row(lambda l_, dd, M=M: 4.0 * rar.GSI * lc.esd_from_mass(dd['R'], gal.R_GRID, M))

    def fb(b):
        return '  '.join(f'{v:.2f}+-{e:.2f}' for v, e in b)
    for s in ('GAMA', 'KiDS'):
        P(f'  {s} ({rar.RAR_FILES[s]}): bands of log g_bar; band 0.3 to 2 Mpc; chi2 (15) without and with the bias divided out')
        for lab, row in rows.items():
            c = row[s]
            P(f"    {lab:70s} {fb(c['bands'])}   {c['band_03_2'][0]:.2f}+-{c['band_03_2'][1]:.2f}   {c['chi2']:7.1f}  {c['chi2_bias']:7.1f}")
    P('')
    fig = dict(bins=[], stats=stats, per_bin=per_bin, rar={})
    for ib, b in enumerate(bins):
        entry = dict(logMgal=gal.LOGMGAL[ib], R=b['R'], esd=b['esd'], err=np.sqrt(np.diag(C))[offs[ib]:offs[ib + 1]],
                     v=gal.vcirc(b['esd'], b['R']), models={}, Rf=models[next(iter(models))]['M'][ib]['Rf'], models_fine={})
        entry['v_err'] = entry['v'] * entry['err'] / np.maximum(b['esd'], 1e-9) * 0.5
        for lab, m in models.items():
            entry['models'][lab] = dict(esd=m['R'][ib], v=gal.vcirc(m['R'][ib], b['R']))
            entry['models_fine'][lab] = dict(esd=m['M'][ib]['esd_f'], v=gal.vcirc(m['M'][ib]['esd_f'], m['M'][ib]['Rf']))
        fig['bins'].append(entry)
    for s, dd in rr_.data.items():
        fig['rar'][s] = dict(gbar=dd['gbar'], gobs=dd['gobs'], err=dd['err'], R=dd['R'],
                             models={lab: dict(g=row[s]['g_model'], bands=row[s]['bands'], band_03_2=row[s]['band_03_2'],
                                               chi2=row[s]['chi2'], chi2_bias=row[s]['chi2_bias']) for lab, row in rows.items()})
    return fig


# ----------------------------------------------------------------------------------------------
# 3. the groups
# ----------------------------------------------------------------------------------------------
GAS = (0.5, 0.707107, 1.0, 1.41421, 2.0)
LAW_LAB = 'law (group_stack.py, held beyond the binding radius)'
STD_LAB = 'standard (group_stack.py)'


def section3(amb):
    P('3. THE GAMA GROUPS STACKED IN THE KiDS-1000 SHEAR (group_stack.py, the bins matched to Viola et al.)')
    P('-' * 110)
    with open(GROUPS_FIG, encoding='utf-8') as f:
        fd = json.load(f)
    d2, d4 = fd['profiles'], fd['models']
    keys = [k for k in d4 if not k.startswith('_')]
    eN_whole = float(mond_newtonian_of_total(lc.E_WHOLE_FIELD * lc.A_MOND))
    models = {'MOND, no external field': lambda gN: mond_g(gN),
              f"MOND, its own external field ({amb['e_mond']:.3f} a_MOND)": lambda gN: mond_monopole(gN, amb['eN']),
              f'MOND, external field {lc.E_WHOLE_FIELD:.4f} a_MOND (the ambient field of the law\'s group test)': lambda gN: mond_monopole(gN, eN_whole)}
    P('Each bin\'s baryons as group_stack.py builds them (groups_common.baryons at the refitted single-mass halo: the')
    P('bin\'s own stars and BCG at 2 Msun/Lsun, the hot gas of Lovisari et al. 2015 at the fitted M500c, truncated at')
    P('r200c), boosted by MOND and projected with law_common.esd_from_mass. Model over data from the amplitude fit with the')
    P('jackknife covariance (Hartlap-corrected) in each band, +- its error, and the chi2 of the model as computed for the')
    P('band\'s radial bins (group_stack.band_stats). The gas fraction is scanned from half to twice the relation.')
    out = {}
    maxdev = 0.0
    for key in keys:
        prof, mo = d2['bins'][key], d4[key]
        R = np.asarray(prof['reff'])
        d = np.asarray(prof['esd']) * 1e12
        C = np.asarray(prof['cov']) * 1e24
        npatch = prof['npatch']
        b0, _ = gs.halo_dict(mo['M200m_single'], mo['z'], mo['Mc'], key, mo['Mstar_tot'])
        rec = dict(bin=key, z=mo['z'], M500c=mo['M500c_single'], in_range=mo['in_range'], R=R, esd=d / 1e12,
                   err=np.sqrt(np.diag(C)) / 1e12, models={}, gas_scan={})
        for fg in GAS:
            bar = grp.baryons(b0, fgas=fg, fstar=1.0, trunc='r200c')
            gN = grp.GSI * bar['M'] / gal.R_GRID ** 2
            if fg == 1.0:
                Mlaw = grp.law_field(gN) * (gal.R_GRID * lc.MPC) ** 2 / lc.G / lc.MSUN
                elaw = lc.esd_from_mass(R, gal.R_GRID, Mlaw)
                bl = gs.band_stats(d, C, npatch, elaw, R)
                recl = mo['law'][gs.DEFAULT_TAG]['modes']['none']['bands']
                maxdev = max(maxdev, max(abs(bl[k]['ratio'] - recl[k]['ratio']) for k in bl))
                rec['law_no_end'] = bl
                rec['law_group_stack'] = mo['law'][gs.DEFAULT_TAG]['modes']['H0:continuous']['bands']
                rec['standard_group_stack'] = mo['standard']
                rec['esd_law_group_stack'] = np.asarray(mo['law'][gs.DEFAULT_TAG]['modes']['H0:continuous']['esd'])
                rec['esd_baryons'] = lc.esd_from_mass(R, gal.R_GRID, bar['M']) / 1e12
                rec['f_gas'] = bar['f_gas']
            for lab, fn in models.items():
                Meff = fn(gN) * (gal.R_GRID * lc.MPC) ** 2 / lc.G / lc.MSUN
                e = lc.esd_from_mass(R, gal.R_GRID, Meff)
                bs = gs.band_stats(d, C, npatch, e, R)
                if fg == 1.0:
                    rec['models'][lab] = dict(bands=bs, esd=e / 1e12, slope=gs.model_slope(e, R))
                rec['gas_scan'].setdefault(lab, {})[f'{fg:g}'] = {k: v['ratio'] for k, v in bs.items()}
        out[key] = rec
    P(f'  validation: the law with no end, recomputed here, against the bands of group_stack.py with no end: largest difference in'
      f' model/data {maxdev:.1e}')
    P('')
    bands = list(gs.BANDS)
    P('  bin  M500c (1e13 Msun)  z      in range | ' + ' | '.join(f'{b} Mpc'.ljust(27) for b in bands))
    for lab in [LAW_LAB] + list(models):
        P(f'  {lab}')
        for key in keys:
            r = out[key]
            bb = r['law_group_stack'] if lab == LAW_LAB else r['models'][lab]['bands']
            P(f"   {key}   {r['M500c'] / 1e13:6.2f}           {r['z']:.3f}  {'yes' if r['in_range'] else 'no '}     | "
              + ' | '.join(f"{bb[b]['ratio']:.2f} +- {bb[b]['ratio_err']:.2f} ({bb[b]['chi2']:5.1f}/{bb[b]['n']})".ljust(27) for b in bands))
    inr = [k for k in keys if out[k]['in_range']]
    P('')
    P(f'  The results over the {len(inr)} bins with M500c of 1e13 to 1e14 Msun (' + ', '.join(inr) + '):')
    P('  the median model over data, the range over the bins, the range over the gas scan, the summed chi2.')
    summ = {}
    for lab in [LAW_LAB, STD_LAB] + list(models):
        summ[lab] = {}
        cells = []
        for b in bands:
            if lab == LAW_LAB:
                v = [out[k]['law_group_stack'][b]['ratio'] for k in inr]
                c2 = sum(out[k]['law_group_stack'][b]['chi2'] for k in inr)
                n = sum(out[k]['law_group_stack'][b]['n'] for k in inr)
                gl = gh = None
            elif lab == STD_LAB:
                v = [out[k]['standard_group_stack'][b]['ratio'] for k in inr]
                c2 = sum(out[k]['standard_group_stack'][b]['chi2'] for k in inr)
                n = sum(out[k]['standard_group_stack'][b]['n'] for k in inr)
                gl = gh = None
            else:
                v = [out[k]['models'][lab]['bands'][b]['ratio'] for k in inr]
                c2 = sum(out[k]['models'][lab]['bands'][b]['chi2'] for k in inr)
                n = sum(out[k]['models'][lab]['bands'][b]['n'] for k in inr)
                gsc = [out[k]['gas_scan'][lab][f'{fg:g}'][b] for k in inr for fg in GAS]
                gl, gh = min(gsc), max(gsc)
            summ[lab][b] = dict(median=float(np.median(v)), lo=float(min(v)), hi=float(max(v)), gas_lo=gl, gas_hi=gh, chi2=c2, n=n)
            cells.append(f"{np.median(v):.2f} ({min(v):.2f} to {max(v):.2f}" + (f'; gas {gl:.2f} to {gh:.2f}' if gl is not None else '')
                         + f'; chi2 {c2:.1f}/{n})')
        P(f'  {lab:66s} ' + ' | '.join(cells))
    P('')
    P('  The logarithmic slope of the ESD at 1 to 3 Mpc, median over the same bins (the data, the law, the standard profile')
    P('  and the baryons alone in group_stack-results.txt, section 5): ' + '; '.join(
        f"{lab} {np.median([out[k]['models'][lab]['slope'] for k in inr]):+.2f}" for lab in models))
    P('')
    return dict(bins=out, summary=summ, in_range=inr, validation_max_dev=maxdev)


# ----------------------------------------------------------------------------------------------
# 4. the web
# ----------------------------------------------------------------------------------------------
def boosts_nu(tpl, kgrid_h, zgrid, omega, nu, a0, R_smooth=2.0):
    """structure.boosts for the baryons with the interpolation function nu and the scale a0 as arguments."""
    import web_lensing_core as wlc
    h = tpl.h
    H0 = 100.0 * h
    k_mpc = kgrid_h * h
    nu_s = np.empty((kgrid_h.size, zgrid.size))
    nu_e = np.empty_like(nu_s)
    ks_h = np.geomspace(1e-4, 30.0, 600)
    for j, z in enumerate(zgrid):
        Pl = tpl.P(np.full_like(kgrid_h, z), kgrid_h, nonlinear=False) / h ** 3
        gN = wlc.accel_per_lnk(omega, z, k_mpc, Pl, H0)
        nu_s[:, j] = nu(gN / a0)
        Prow = tpl.P(np.full_like(ks_h, z), ks_h, nonlinear=False) / h ** 3
        ye = wlc.accel_rms(omega, z, ks_h * h, Prow, H0, R=R_smooth) / a0
        nu0 = float(nu(np.array([ye]))[0])
        s = float((np.log(nu(np.array([ye * 1.001]))[0]) - math.log(nu0)) / math.log(1.001))
        nu_e[:, j] = nu0 * math.sqrt(1.0 + 2.0 * s / 3.0 + s * s / 5.0)
    return nu_s, nu_e


def section4():
    import lensing_common as lens
    import web_lensing_core as wlc
    P('4. THE LENSING OF THE WEB: THE BARYONS\' FIELD OF STRUCTURE UNDER AN ALGEBRAIC LAW (structure.py\'s prescriptions)')
    P('-' * 110)
    P('The lensing contrast is f_b nu_b(k, z) delta_m, the baryons tracing the standard field of the Planck 2018 template on')
    P(f'the Planck 2018 background (Omega_m = {lc.OM:.4f}), with nu_b the boost of the baryons\' own Newtonian field: per scale, or')
    P('the rms field smoothed at 2 Mpc acting as an external field with the QUMOND response (the rms field).')
    P(f'The law is the boost law at the working pair, a0 = {lc.A0:.4g} m/s^2; MOND the simple function at 1.2e-10 m/s^2.')
    tpl = lens.Template(zs=lens.default_z_cmb())
    geom = lens.ModelGeometry(om=lc.OM)
    Lc = np.unique(np.round(np.geomspace(2, 4000, 260)).astype(int)).astype(float)
    zc = lens.cmb_lensing_z(geom, n=900)
    grid = lens.LimberGrid(geom, Lc, zc)
    Pz, _ = grid.arrays(tpl)
    kern = lens.cmb_kernel_sq(geom, zc)
    kt = np.geomspace(1e-4, 50.0, 160)
    zt = np.unique(np.concatenate([np.linspace(0.0, 5.0, 26), np.geomspace(5.5, 1100.0, 16)]))
    tabs = {'law': boosts_nu(tpl, kt, zt, lc.OB, lc.nu_law, lc.A0), 'MOND': boosts_nu(tpl, kt, zt, lc.OB, nu_simple, A0_M)}

    def on_grid(tab, kk, zz):
        lk = np.log(np.clip(kk, kt[0], kt[-1]))
        out = np.empty_like(kk)
        for j in range(kk.shape[1]):
            col = np.array([np.interp(zz[j], zt, tab[i, :]) for i in range(kt.size)])
            out[:, j] = np.interp(lk[:, j], np.log(kt), col)
        return out

    def at(tab, z, k_inv_mpc):
        return float(np.interp(math.log(k_inv_mpc / tpl.h), np.log(kt), [np.interp(z, zt, tab[i]) for i in range(kt.size)]))
    P('  the per-scale baryon boost at k = 0.03 /Mpc: law ' + ', '.join(f'z = {z}: {at(tabs["law"][0], z, 0.03):.1f}' for z in (0.5, 2.0))
      + '; MOND ' + ', '.join(f'z = {z}: {at(tabs["MOND"][0], z, 0.03):.1f}' for z in (0.5, 2.0)))
    P('  the external-field boost (k-independent): law ' + ', '.join(f'z = {z}: {at(tabs["law"][1], z, 0.03):.2f}' for z in (0.0, 0.5, 2.0))
      + '; MOND ' + ', '.join(f'z = {z}: {at(tabs["MOND"][1], z, 0.03):.2f}' for z in (0.0, 0.5, 2.0)))
    names = {'standard': None, 'law, rms field': ('law', 1), 'law, per scale': ('law', 0),
             'MOND, rms field': ('MOND', 1), 'MOND, per scale': ('MOND', 0)}
    curves = {}
    for n, spec in names.items():
        comp = np.ones_like(grid.k) if spec is None else lc.FB * on_grid(tabs[spec[0]][spec[1]], grid.k, zc)
        curves[n] = grid.cl(comp ** 2 * Pz, kern)

    def full(c):
        L = np.arange(0, 4001)
        out = np.interp(L, Lc, c)
        out[:2] = 0.0
        return out
    pl = wlc.PlanckPR3Lensing(os.path.join(DATA, 'planck2018-lensing'))
    act = wlc.ACTDR6Lensing(os.path.join(DATA, 'act-dr6', 'v1.2'))
    P('')
    P('  CMB lensing: the amplitude of the data relative to the model (data = alpha x model), its error, chi2 at alpha = 1;')
    P('  model over data in power = 1/alpha, and in the lensing amplitude (the boost of the contrast) = 1/sqrt(alpha).')
    P('  ' + 'model'.ljust(16) + 'Planck alpha        chi2 (9)    1/alpha  1/sqrt   ACT alpha           chi2 (10)   1/alpha  1/sqrt')
    cmb = {}
    for n in names:
        c = full(curves[n])
        ap, ape = pl.amplitude(c)
        aa, aae = act.amplitude(c)
        cmb[n] = dict(pl_alpha=float(ap), pl_err=float(ape), pl_chi2=float(pl.chi2(c)), act_alpha=float(aa), act_err=float(aae),
                      act_chi2=float(act.chi2(c)))
        P(f'  {n:15s} {ap:7.4f} +/- {ape:.4f}  {cmb[n]["pl_chi2"]:10.1f}   {1 / ap:6.2f}   {1 / math.sqrt(ap):5.2f}   '
          f'{aa:7.4f} +/- {aae:.4f}  {cmb[n]["act_chi2"]:10.1f}   {1 / aa:6.2f}   {1 / math.sqrt(aa):5.2f}')
    sd = lens.load_shear(os.path.join(DATA, 'kids1000', 'xipm_k1000.fits'), 'kids1000')
    sm = lens.ShearModel(sd, geom)
    Ps, _ = sm.grid.arrays(tpl)
    zs = sm.z
    Cinv = np.linalg.inv(sd['cov'])
    P('')
    P(f"  KiDS-1000 cosmic shear, {len(sd['data'])} points of xi+ and xi-, survey cuts, intrinsic alignment off: alpha = data/model")
    P('  (the amplitude of xi), chi2 at alpha = 1 and at the best alpha, model over data = 1/alpha.')
    P('  ' + 'model'.ljust(16) + 'alpha       chi2 at 1        chi2 at best   1/alpha')
    shear, vecs = {}, {}
    for n, spec in names.items():
        comp = np.ones_like(sm.grid.k) if spec is None else lc.FB * on_grid(tabs[spec[0]][spec[1]], sm.grid.k, zs)
        v = sm.vector(comp ** 2 * Ps)
        vecs[n] = v
        d = sd['data']
        a = float((v @ Cinv @ d) / (v @ Cinv @ v))
        r1, rb_ = d - v, d - a * v
        shear[n] = dict(alpha=a, chi2=float(r1 @ Cinv @ r1), chi2_best=float(rb_ @ Cinv @ rb_), n=len(d))
        P(f"  {n:15s} {a:8.4f}  {shear[n]['chi2']:14.1f}  {shear[n]['chi2_best']:10.1f}   {1 / a:8.2f}")
    # the error of the amplitude, 1/sqrt(v C^-1 v), for the standard template and for the reference of halo_model.py,
    # the pattern of the dark sessile mass at its amplitude with the template's nonlinear excess (Figure 6's thin bars)
    Psl, _ = sm.grid.arrays(tpl, nonlinear=False)
    cs = lc.FB + (1.0 - lc.FB) * lc.A_PATTERN * lc.pattern_transfer(sm.grid.k, zs[None, :])
    v_ref = sm.vector(cs ** 2 * Psl + np.clip(Ps - Psl, 0.0, None))
    a_ref = float((v_ref @ Cinv @ sd['data']) / (v_ref @ Cinv @ v_ref))
    e_std, e_ref = (float(1.0 / math.sqrt(v @ Cinv @ v)) for v in (vecs['standard'], v_ref))
    P(f"  the error of alpha, 1/sqrt(v C^-1 v): standard {e_std!r} at alpha {shear['standard']['alpha']!r}; the reference "
      f"of halo_model.py (the pattern at its amplitude and the template's nonlinear excess) {e_ref!r} at alpha {a_ref!r}")
    P('')
    P('  MOND over the law in the lensing power (the ratio of the alphas, law/MOND): CMB Planck '
      + ', '.join(f"{p}: {cmb['law, ' + p]['pl_alpha'] / cmb['MOND, ' + p]['pl_alpha']:.3f}" for p in ('rms field', 'per scale'))
      + '; ACT ' + ', '.join(f"{p}: {cmb['law, ' + p]['act_alpha'] / cmb['MOND, ' + p]['act_alpha']:.3f}" for p in ('rms field', 'per scale'))
      + '; shear ' + ', '.join(f"{p}: {shear['law, ' + p]['alpha'] / shear['MOND, ' + p]['alpha']:.3f}" for p in ('rms field', 'per scale')))
    P('')
    fig = dict(L=Lc, curves={k: (2.0 / math.pi) * v * 1e7 for k, v in curves.items()}, cmb=cmb, shear=shear)
    for pair in ((5, 5), (3, 5)):
        sel = [i for i, r in enumerate(sd['rows']) if r[0] == 'xip' and r[1] == pair]
        fig[f'xip{pair[0]}{pair[1]}'] = dict(theta=np.array([sd['rows'][i][2] for i in sel]), data=sd['data'][sel],
                                             err=np.sqrt(np.diag(sd['cov']))[sel], models={k: v[sel] for k, v in vecs.items()})
    return fig


# ----------------------------------------------------------------------------------------------
def main():
    P('MOND ON THE ISOLATED LENSES, THE GROUPS, THE CLUSTERS AND THE WEB, COMPUTED AS THE SCRIPTS COMPUTE THE LAW')
    P('=' * 110)
    P(f'data folder: {DATA}')
    P('MOND: the simple interpolation function at a_MOND = 1.2e-10 m/s^2, the external field through the QUMOND monopole')
    P('(law_common.qumond_monopole). Every comparison mirrors the script that computes the law, named in its section.')
    P('')
    amb = section0()
    fig = dict(a0=A0_M, ambient=amb)
    fig['clusters'] = section1(amb)
    lp = lc.LinearPower(gal.Z_LENS)
    fig['galaxies'] = section2(amb, lp)
    fig['groups'] = section3(amb)
    fig['lss'] = section4()
    P('figure data: ' + os.path.basename(FIGDATA))
    lc.dump(FIGDATA, fig)
    with open(RESULTS, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
