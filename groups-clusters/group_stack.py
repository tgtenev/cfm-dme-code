r"""The lensing profiles of the GAMA groups stacked in the public KiDS-1000 shear, their validation against Viola et
al. (2015), and the boost law on the groups' baryons against them.

The measurement (stages 1 and 2). The excess surface density (ESD) of the GAMA G3C v10 groups (Robotham et al. 2011)
is measured from the KiDS-1000 gold weak-lensing catalogue (Giblin et al. 2021; 21,262,011 sources), read
memory-mapped in chunks of two million rows and only the columns RAJ2000, DECJ2000, e1, e2, weight and Z_B. The
sources with weight > 0 and 0.1 < Z_B <= 1.2 in the three GAMA fields, with a margin of 3 degrees in RA and Dec from
-6 to +6 degrees, are saved to the checkpoint folder. The additive bias is the weighted mean ellipticity of each
tomographic bin over KiDS-North. The lenses are the groups with at least 5 members at z >= 0.02 whose brightest group
galaxy (BCG) lies in G09, G12 or G15; each lens is centred on its BCG. The random points, 20 per lens, are uniform in
the three fields and take the redshift of a lens drawn at random. For a lens-source pair with Z_B > z_l + 0.1 and S =
<Sigma_crit^-1> the mean over the SOM redshift distribution of the source's tomographic bin (Hildebrandt et al.
2021), the estimator is
    Delta Sigma(R) = sum w_s S e_t / sum w_s S^2,
divided by 1 + K, with K the weighted multiplicative bias of Asgari et al. (2021, Table 1), multiplied by the boost
factor (the weighted pair count per lens over that per random point), with the signal around the random points
subtracted. The value of Sigma_crit^-1 at Z_B is kept as a check (the rows "Z_B"). Radii are physical, in 12
logarithmic bins from 0.05 to 3 Mpc, at the lens's redshift on the Planck 2018 background of
planck2018_background.py (flat, Omega_m = 0.3152, H0 = 67.36 km/s/Mpc). The covariance is a jackknife over 60
patches, 20 per field, with the Hartlap factor on its inverse. The luminosity bins L1 to L6 hold Viola et al.'s
fractions of the groups, their luminosity bins matched by the rank of the group r-band luminosity LumB; the bins M1
to M5 are bins of the dynamical mass proxy MassA, a cross-check.

The validation (stage 3). The cross shear against zero; the random-point signal against the group signal at 0.1 to
1 Mpc; and, per luminosity bin, one NFW halo of M200m with c200m = 0.84 times the relation of Duffy et al. (2008),
38 percent of the groups offset by a 3D Gaussian of width 0.79 r_s, a point mass of 2.06 times Viola et al.'s mean BCG
stellar mass and the linear two-halo term (Tinker et al. 2010 bias, the linear power of the Planck 2018 fit), the mass
free, against their published M200m. The test passes if at most one bin lies beyond 2 sigma; stage 4 runs only if it
passes. Viola et al.'s own model, masses distributed as a log-normal around M~ times the Tinker et al. (2008) mass
function with the mean <M> compared, is given beside it.

The comparison (stage 4). Each bin's halo is refitted with the point mass of its own BCG: 2.06 times 2 Msun/Lsun
times the bin's mean BCG r-band luminosity, the BCG's share of the members' r-band flux times the group's TotRmag
luminosity. The bin's baryons are those of groups_common.baryons at the refitted halo: the stars at 2 Msun/Lsun times
the bin's mean LumB, and the hot gas of Lovisari et al. (2015) at the fitted M500c, scanned from half to twice, with
the stars scaled and the truncation of the gas moved as further checks. The boost law boosts them with the ambient
field of a drive on the whole field, 0.0100 a_MOND, in the drive (groups_common.law_field), every baryon gathered and
no dark mass; its boost is ended at the binding radius of Paper II's Eq. (8) at the expansion rate of the bin's
redshift, held beyond it (continuous) or ended abruptly (point-wise), and is computed with no end and with the binding
radius at the de Sitter floor of the rate as checks. Per bin: the law's ESD over the measured one in the bands 0.1 to
0.3, 0.3 to 1 and 1 to 3 Mpc (an amplitude fit with the jackknife covariance) with the chi-square of the law as
computed; the same for the standard profile (the fitted halo model, NFW plus two-halo term); the law with the dark
sessile mass under its cap and the baryons outside the group, both unboosted; the mass beyond the law's field,
M_data(<r) - M_law(<r), and beyond the baryons, M_data(<r) - M_b(<r), over the baryons at 0.1, 0.3 and 1 r500; and
the logarithmic slope of the ESD at 1 to 3 Mpc. Halo-model terms beyond the centred NFW are projected by the Hankel
transform with J2 on a fine wavenumber grid.

The results (stage 5) support Paper II §5.1, Figure 4 and Table 2: 2,751 groups from 5.8 million sources, the six
luminosity bins within 2.0 standard deviations of Viola et al.'s masses, the six validated bins (L2 to L4 and M2 to M4,
M500c of 1.3e13 to 5.5e13 solar masses), the baryons' Newtonian ESD at 0.12 and 0.07 of the measured one at 0.1 to 1
and 1 to 3 Mpc, the slope of -1.30 +- 0.21 beyond 1 Mpc, the mass beyond the baryons at 7.6 (6.4 to 8.4) times them
within 0.1 r500 and 9.1 times within r500, the law with every baryon gathered at 0.58, 0.91 and 1.21 of the lensing in
the three bands, and the fitted standard profile at 0.86, 1.02 and 0.99. The figure data hold the profiles, the
validation and the models of stage 4, which dark_mass_proportion.py and the scripts after it read.

Inputs, under the data folder passed as the first argument (default data/ at the repository root), none of them
redistributed:
    kids1000-shear-catalogue/KiDS_DR4.1_ugriZYJHKs_SOM_gold_WL_cat.fits   the gold catalogue, 17.7 GB (stage 1)
    kids1000-shear-catalogue/KiDS1000_SOM_N_of_Z.tar.gz                  the SOM n(z) of the 5 tomographic bins
    gama-dr4-g3c/G3CFoFGroupv10.fits and gama-dr4-g3c/G3CGalv10.fits     the G3C v10 groups and their members
    viola2015/x/M3K_paperFinal_v2.1_accepted.tex                          the TeX source of Viola et al. (2015),
                                                                          arXiv:1507.00735v2
Outputs: groups-clusters/group_stack-results.txt and groups-clusters/group_stack-figdata.json; the checkpoints, about
260 MB, go to runs/base/groups-stack/checkpoints/ (not deposited).
Commands, from the repository root:
    python -I -B groups-clusters/group_stack.py data              all five stages (about 10 min with 12 processes)
    python -I -B groups-clusters/group_stack.py data --stage 5    the results file and the figure data from the
                                                                  stored stages (a few seconds)
Options: --stage N runs stage N alone from the checkpoints before it; --workers N sets the processes of stages 2 and 4
(default 12). Needs numpy, scipy, astropy and camb.
"""
import argparse
import io
import json
import math
import os
import sys
import tarfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
sys.stdout.reconfigure(encoding='utf-8')
import law_common as lc  # noqa: E402
import galaxies as gal  # noqa: E402
import binding as bnd  # noqa: E402
import groups_common as grp  # noqa: E402
import runs  # noqa: E402

DATA = gal.DATA
CK = runs.checkpoints('groups-stack')
RESULTS = os.path.join(HERE, 'group_stack-results.txt')
FIGDATA = os.path.join(HERE, 'group_stack-figdata.json')
KIDS = os.path.join(DATA, 'kids1000-shear-catalogue', 'KiDS_DR4.1_ugriZYJHKs_SOM_gold_WL_cat.fits')
NZ_TAR = os.path.join(DATA, 'kids1000-shear-catalogue', 'KiDS1000_SOM_N_of_Z.tar.gz')
G3C = os.path.join(DATA, 'gama-dr4-g3c', 'G3CFoFGroupv10.fits')
G3CGAL = os.path.join(DATA, 'gama-dr4-g3c', 'G3CGalv10.fits')
M_SUN_R = 4.65                                    # absolute magnitude of the Sun, SDSS r (AB), Willmer 2018

# the geometry of the measurement: the Planck 2018 background
OM_G, H_G = lc.bg.OM_P18, lc.bg.H_P18
C_KMS = 299792.458
SIGCRIT_K = (299792458.0 ** 2) / (4.0 * math.pi * lc.G) * lc.MPC / lc.MSUN    # Msun/Mpc: Sigma_crit = K D_s/(D_l D_ls)

# fields: the lens boxes (GAMA II) and the source boxes with a margin of 3 degrees in RA
FIELDS = {'G09': dict(ra=(129.0, 141.0), dec=(-2.0, 3.0)), 'G12': dict(ra=(174.0, 186.0), dec=(-3.0, 2.0)),
          'G15': dict(ra=(211.5, 223.5), dec=(-2.0, 3.0))}
SRC_MARGIN = 3.0
SRC_DEC = (-6.0, 6.0)
Z_MIN_LENS = 0.02
DZ_CUT = 0.1
TOMO_EDGES = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 1.2])
M_BIAS = np.array([-0.009, -0.011, -0.015, 0.002, 0.007])          # Asgari et al. 2021, Table 1
M_BIAS_ERR = np.array([0.019, 0.020, 0.017, 0.012, 0.010])
REDGES = np.geomspace(0.05, 3.0, 13)                                 # Mpc, physical
NR = len(REDGES) - 1
N_RAND_PER_LENS = 20
L_EDGES = [9.4, 12.7]                                                # the outer edges of log LumB / (h^-2 Lsun)
M_EDGES = [12.5, 13.0, 13.5, 14.0, 14.5, 15.5]                       # log MassA / (h^-1 Msun)
N_PATCH_RA, N_PATCH_DEC = 10, 2
# Viola et al. 2015, BCG centre: f_c, p_off, R_off and A_P of their halo model
VIOLA_HM = dict(f_c=0.84, p_off=0.38, R_off=0.79, A_P=2.06)
BANDS = {'0.1-0.3': (0.1, 0.3), '0.3-1': (0.3, 1.0), '1-3': (1.0, 3.0)}
# the pair sums: weight, tangential and cross shear in the two sign conventions and the bias, with <Sigma_crit^-1>
# and with its value at Z_B (suffix z), the pairs and the radius sum
QN = ['W', 'TA', 'XA', 'TB', 'XB', 'M', 'Wz', 'TAz', 'XAz', 'TBz', 'XBz', 'Mz', 'N', 'RW']
Q = {k: i for i, k in enumerate(QN)}
STAGES = {1: 'The source subset in the GAMA fields and the lenses',
          2: 'The stack: randoms, boost, cross shear, jackknife covariance',
          3: 'The validation against Viola et al. 2015',
          4: 'The law and the standard profile per bin',
          5: 'The results file and the figure data'}
CKFILE = {1: 'stage1_lenses.json', 2: 'stage2_profiles_matched.json', 3: 'stage3_validation_matched.json',
          4: 'stage4_models_matched.json', 5: 'stage5_verdict_matched.json'}
R_KEY = 'reach'          # the key under which the stored stages hold the binding radii, kept so that stored runs read
MODE_LABEL = {'H0:continuous': 'held beyond the binding radius', 'H0:point-wise': 'ended at the binding radius'}


def matched_edges(lum, viola):
    """log LumB edges that give each bin Viola et al.'s fraction of the groups."""
    fr = np.array([v['N'] for v in viola], float)
    cum = np.cumsum(fr / fr.sum())[:-1]
    srt = np.sort(lum)
    return [float(srt[min(int(round(c * len(srt))), len(srt) - 1)]) for c in cum]


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def save(n, obj):
    os.makedirs(CK, exist_ok=True)
    lc.dump(os.path.join(CK, CKFILE[n]), obj)


def load(n):
    with open(os.path.join(CK, CKFILE[n]), encoding='utf-8') as f:
        return json.load(f)


# ----------------------------------------------------------------------------------------------
# geometry and critical surface density
# ----------------------------------------------------------------------------------------------
_ZG = np.linspace(0.0, 6.0, 6001)
_EZ = np.sqrt(OM_G * (1.0 + _ZG) ** 3 + 1.0 - OM_G)
_CHI = np.concatenate([[0.0], np.cumsum(0.5 * (1.0 / _EZ[1:] + 1.0 / _EZ[:-1]) * np.diff(_ZG))]) * C_KMS / (100.0 * H_G)


def chi(z):
    return np.interp(z, _ZG, _CHI)


def d_a(z):
    return chi(z) / (1.0 + np.asarray(z, float))


def sigcrit_inv(zl, zs):
    """Sigma_crit^-1 in Mpc^2/Msun (physical), zero for zs <= zl; zl scalar or array, zs array."""
    zl = np.asarray(zl, float)
    zs = np.asarray(zs, float)
    cl, cs = chi(zl), chi(zs)
    dl = cl / (1.0 + zl)
    dls = np.maximum(cs - cl, 0.0) / (1.0 + zs)
    ds = cs / (1.0 + zs)
    return np.where(zs > zl, dl * dls / (ds * SIGCRIT_K), 0.0)


def read_nz():
    out = []
    with tarfile.open(NZ_TAR) as t:
        for k in range(1, 6):
            m = [x for x in t.getmembers() if x.isfile() and f'TOMO{k}_Nz' in x.name][0]
            a = np.loadtxt(io.StringIO(t.extractfile(m).read().decode()))
            out.append(a)
    return out


_ZL_TAB = np.linspace(0.0, 0.8, 801)


def sinv_nz_table():
    """<Sigma_crit^-1>(z_l) over the SOM n(z) of each tomographic bin, each histogram bin sampled at 20 points."""
    nz = read_nz()
    tab = np.zeros((5, _ZL_TAB.size))
    for t, a in enumerate(nz):
        z0, n = a[:, 0], a[:, 1]
        dz = np.diff(z0).mean()
        sub = (np.arange(20) + 0.5) / 20.0 * dz
        zs = (z0[:, None] + sub[None, :]).ravel()
        ws = np.repeat(n, 20)
        norm = ws.sum()
        for i, zl in enumerate(_ZL_TAB):
            tab[t, i] = np.sum(ws * sigcrit_inv(zl, zs)) / norm
    return tab, [float((a[:, 0] + 0.025) @ a[:, 1] / a[:, 1].sum()) for a in nz]


# ----------------------------------------------------------------------------------------------
# stage 1: the source subset and the lenses
# ----------------------------------------------------------------------------------------------
def in_box(ra, dec, box, margin=0.0, dec_range=None):
    a, b = box['ra']
    lo, hi = dec_range if dec_range else box['dec']
    return (ra >= a - margin) & (ra <= b + margin) & (dec >= lo) & (dec <= hi)


def tomo_bin(zb):
    return np.clip(np.searchsorted(TOMO_EDGES, zb, side='left') - 1, -1, 4)


def patch_of(ra, dec):
    out = np.full(ra.shape, -1, int)
    for fi, (name, box) in enumerate(FIELDS.items()):
        m = in_box(ra, dec, box)
        a, b = box['ra']
        lo, hi = box['dec']
        ix = np.clip(((ra[m] - a) / ((b - a) / N_PATCH_RA)).astype(int), 0, N_PATCH_RA - 1)
        iy = np.clip(((dec[m] - lo) / ((hi - lo) / N_PATCH_DEC)).astype(int), 0, N_PATCH_DEC - 1)
        out[m] = fi * N_PATCH_RA * N_PATCH_DEC + ix * N_PATCH_DEC + iy
    return out


def stage1():
    from astropy.io import fits
    log('stage 1: reading the KiDS-1000 gold catalogue memory-mapped, in chunks, six columns')
    t0 = time.time()
    keep = {f: {k: [] for k in ('ra', 'dec', 'e1', 'e2', 'w', 'zb')} for f in FIELDS}
    csum = np.zeros((5, 3))                     # sum w, sum w e1, sum w e2 per tomographic bin, KiDS-North
    ntot, nnorth = 0, 0
    with fits.open(KIDS, memmap=True) as h:
        d = h[1].data
        nrow = h[1].header['NAXIS2']
        cols = {k: d.field(k) for k in ('RAJ2000', 'DECJ2000', 'e1', 'e2', 'weight', 'Z_B')}
        step = 2_000_000
        for i0 in range(0, nrow, step):
            i1 = min(i0 + step, nrow)
            ra = np.asarray(cols['RAJ2000'][i0:i1], '<f8')
            dec = np.asarray(cols['DECJ2000'][i0:i1], '<f8')
            e1 = np.asarray(cols['e1'][i0:i1], '<f8')
            e2 = np.asarray(cols['e2'][i0:i1], '<f8')
            w = np.asarray(cols['weight'][i0:i1], '<f8')
            zb = np.asarray(cols['Z_B'][i0:i1], '<f8')
            good = (w > 0) & np.isfinite(e1) & np.isfinite(e2) & (zb > TOMO_EDGES[0]) & (zb <= TOMO_EDGES[-1])
            tb = tomo_bin(zb)
            north = good & (dec > -15.0)
            for t in range(5):
                m = north & (tb == t)
                csum[t] += [w[m].sum(), (w[m] * e1[m]).sum(), (w[m] * e2[m]).sum()]
            ntot += int(good.sum())
            nnorth += int(north.sum())
            for f, box in FIELDS.items():
                m = good & in_box(ra, dec, box, SRC_MARGIN, SRC_DEC)
                if m.any():
                    keep[f]['ra'].append(ra[m])
                    keep[f]['dec'].append(dec[m])
                    keep[f]['e1'].append(e1[m].astype('f4'))
                    keep[f]['e2'].append(e2[m].astype('f4'))
                    keep[f]['w'].append(w[m].astype('f4'))
                    keep[f]['zb'].append(zb[m].astype('f4'))
            log(f'stage 1: rows {i0:,} to {i1:,} read ({time.time() - t0:.0f} s)')
    c = (csum[:, 1:] / csum[:, :1]).tolist()
    nsrc = {}
    for f in FIELDS:
        for k, v in keep[f].items():
            arr = np.concatenate(v) if v else np.zeros(0)
            np.save(os.path.join(CK, f'src_{f}_{k}.npy'), arr)
        nsrc[f] = int(sum(len(x) for x in keep[f]['ra']))
    log('stage 1: source subset saved: ' + ', '.join(f'{f} {n:,}' for f, n in nsrc.items())
        + f'; additive bias per bin (e1, e2): ' + '; '.join(f'{a:+.5f}, {b:+.5f}' for a, b in c))

    # the lenses
    with fits.open(G3C) as g:
        gd = g[1].data
        cols = ['GroupID', 'Nfof', 'BCGRA', 'BCGDec', 'Zfof', 'IterCenZ', 'LumB', 'MassA', 'MassAfunc', 'VelDisp', 'Rad50',
                'GroupEdge', 'BCGCATAID', 'CenRA', 'CenDec', 'IterCenRA', 'IterCenDec']
        tab = {k: np.asarray(gd[k]).astype(float) for k in cols}
    sel = tab['Nfof'] >= 5
    sel &= tab['Zfof'] >= Z_MIN_LENS
    inf = np.zeros(sel.shape, bool)
    fld = np.full(sel.shape, '', object)
    for f, box in FIELDS.items():
        m = in_box(tab['BCGRA'], tab['BCGDec'], box)
        inf |= m
        fld[m] = f
    sel &= inf
    L = {k: v[sel] for k, v in tab.items()}
    L['field'] = fld[sel].tolist()
    L['patch'] = patch_of(L['BCGRA'], L['BCGDec'])
    L['mbin'] = np.digitize(np.log10(np.maximum(L['MassA'], 1.0)), M_EDGES) - 1
    nl = int(sel.sum())
    # the random points: uniform in the three lens boxes (uniform in RA and in sin Dec), redshift of a random lens
    rng = np.random.default_rng(20261107)
    areas = np.array([(b['ra'][1] - b['ra'][0]) * (math.sin(math.radians(b['dec'][1])) - math.sin(math.radians(b['dec'][0])))
                      for b in FIELDS.values()])
    nr = N_RAND_PER_LENS * nl
    which = rng.choice(len(FIELDS), size=nr, p=areas / areas.sum())
    rra, rdec = np.zeros(nr), np.zeros(nr)
    for fi, box in enumerate(FIELDS.values()):
        m = which == fi
        rra[m] = rng.uniform(*box['ra'], m.sum())
        s0, s1 = math.sin(math.radians(box['dec'][0])), math.sin(math.radians(box['dec'][1]))
        rdec[m] = np.degrees(np.arcsin(rng.uniform(s0, s1, m.sum())))
    parent = rng.integers(0, nl, nr)
    Rr = dict(ra=rra, dec=rdec, z=L['Zfof'][parent], parent=parent, field=[list(FIELDS)[i] for i in which],
              patch=patch_of(rra, rdec), mbin=L['mbin'][parent])
    tab_nz, zmean = sinv_nz_table()
    viola = grp.parse_viola()
    out = dict(n_sources=nsrc, n_good_total=ntot, n_good_north=nnorth, c_bias=c, n_lenses=nl, lenses=L, randoms=Rr,
               nz_mean=zmean, sinv_nz=tab_nz, zl_tab=_ZL_TAB, viola=viola,
               mbin_counts=np.bincount(L['mbin'][(L['mbin'] >= 0) & (L['mbin'] < 5)], minlength=5).tolist())
    save(1, out)
    log(f'stage 1: {nl} lenses (Nfof >= 5, z >= {Z_MIN_LENS}, BCG in G09, G12 or G15); mass-proxy bins '
        f"{out['mbin_counts']}; {nr} random points; SOM n(z) means " + ', '.join(f'{z:.3f}' for z in zmean))
    return out


# ----------------------------------------------------------------------------------------------
# stage 2: the stack
# ----------------------------------------------------------------------------------------------
_W = {}


def _init_field(ck, field, c_bias, sinv_tab, zl_tab):
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    from scipy.spatial import cKDTree
    ld = {k: np.load(os.path.join(ck, f'src_{field}_{k}.npy')) for k in ('ra', 'dec', 'e1', 'e2', 'w', 'zb')}
    tb = tomo_bin(ld['zb'].astype(float))
    c = np.asarray(c_bias)
    ld['e1'] = ld['e1'].astype(float) - c[tb, 0]
    ld['e2'] = ld['e2'].astype(float) - c[tb, 1]
    ld['w'] = ld['w'].astype(float)
    ld['zb'] = ld['zb'].astype(float)
    ld['tb'] = tb
    ld['m'] = M_BIAS[tb]
    ra, dec = np.radians(ld['ra']), np.radians(ld['dec'])
    ld['sd'], ld['cd'] = np.sin(dec), np.cos(dec)
    ld['rar'] = ra
    xyz = np.vstack([ld['cd'] * np.cos(ra), ld['cd'] * np.sin(ra), ld['sd']]).T
    _W['tree'] = cKDTree(xyz)
    _W['src'] = ld
    _W['sinv'] = np.asarray(sinv_tab)
    _W['zl'] = np.asarray(zl_tab)


def pair_sums(ra_l, dec_l, z_l):
    """The pair sums of one lens or random point in the NR radial bins: rows as in QN."""
    s = _W['src']
    out = np.zeros((len(QN), NR))
    dl = float(d_a(z_l))
    theta_max = REDGES[-1] / dl * 1.0005
    a, d = math.radians(ra_l), math.radians(dec_l)
    v = [math.cos(d) * math.cos(a), math.cos(d) * math.sin(a), math.sin(d)]
    idx = np.asarray(_W['tree'].query_ball_point(v, 2.0 * math.sin(theta_max / 2.0)), int)
    if idx.size == 0:
        return out
    zb = s['zb'][idx]
    keep = zb > z_l + DZ_CUT
    idx = idx[keep]
    if idx.size == 0:
        return out
    zb = zb[keep]
    dra = s['rar'][idx] - a
    sd, cd = s['sd'][idx], s['cd'][idx]
    sdl, cdl = math.sin(d), math.cos(d)
    hav = np.sin(0.5 * (np.arcsin(sd) - d)) ** 2 + cdl * cd * np.sin(0.5 * dra) ** 2
    theta = 2.0 * np.arcsin(np.sqrt(np.clip(hav, 0.0, 1.0)))
    R = theta * dl
    rb = np.searchsorted(REDGES, R) - 1
    ok = (rb >= 0) & (rb < NR)
    if not ok.any():
        return out
    idx, R, rb, dra, sd, cd, zb = idx[ok], R[ok], rb[ok], dra[ok], sd[ok], cd[ok], zb[ok]
    # position angle east of north, and the angle from the east axis
    phi = np.arctan2(np.sin(dra) * cd, cdl * sd - sdl * cd * np.cos(dra))
    beta = 0.5 * math.pi - phi
    c2, s2 = np.cos(2.0 * beta), np.sin(2.0 * beta)
    e1, e2, w, m = s['e1'][idx], s['e2'][idx], s['w'][idx], s['m'][idx]
    etA = -(e1 * c2 + e2 * s2)
    exA = e1 * s2 - e2 * c2
    etB = -(e1 * c2 - e2 * s2)
    exB = e1 * s2 + e2 * c2
    tb = s['tb'][idx]
    zi = np.clip(np.searchsorted(_W['zl'], z_l), 1, _W['zl'].size - 1)
    f = (z_l - _W['zl'][zi - 1]) / (_W['zl'][zi] - _W['zl'][zi - 1])
    sinv_bins = _W['sinv'][:, zi - 1] * (1.0 - f) + _W['sinv'][:, zi] * f
    S = sinv_bins[tb]
    Sz = sigcrit_inv(z_l, zb)
    for k, (Sv, suf) in enumerate(((S, ''), (Sz, 'z'))):
        ws2 = w * Sv * Sv
        ws = w * Sv
        out[Q['W' + suf]] = np.bincount(rb, ws2, NR)
        out[Q['TA' + suf]] = np.bincount(rb, ws * etA, NR)
        out[Q['XA' + suf]] = np.bincount(rb, ws * exA, NR)
        out[Q['TB' + suf]] = np.bincount(rb, ws * etB, NR)
        out[Q['XB' + suf]] = np.bincount(rb, ws * exB, NR)
        out[Q['M' + suf]] = np.bincount(rb, ws2 * m, NR)
    out[Q['N']] = np.bincount(rb, None, NR)
    out[Q['RW']] = np.bincount(rb, w * S * S * R, NR)
    return out


def _task(points):
    return [pair_sums(*p) for p in points]


def assemble(SL, SR, nl, nr, conv='A', zb=False):
    """Delta Sigma (Msun/pc^2), the cross term, the boost factor, the random term and R_eff from summed pair sums."""
    suf = 'z' if zb else ''
    W, T, X, M = SL[Q['W' + suf]], SL[Q['T' + conv + suf]], SL[Q['X' + conv + suf]], SL[Q['M' + suf]]
    Wr, Tr, Xr, Mr = SR[Q['W' + suf]], SR[Q['T' + conv + suf]], SR[Q['X' + conv + suf]], SR[Q['M' + suf]]
    with np.errstate(invalid='ignore', divide='ignore'):
        K, Kr = M / W, Mr / Wr
        boost = (W / nl) / (Wr / nr)
        dl, dr = T / W / (1.0 + K), Tr / Wr / (1.0 + Kr)
        xl, xr = X / W / (1.0 + K), Xr / Wr / (1.0 + Kr)
        esd = (boost * dl - dr) / 1e12
        cross = (boost * xl - xr) / 1e12
        reff = SL[Q['RW']] / W
    return dict(esd=esd, cross=cross, boost=boost, random=dr / 1e12, lens_only=dl / 1e12, K=K, reff=reff,
                npairs=SL[Q['N']])


def jackknife(sl, sr, pl, pr, conv='A', zb=False):
    """Jackknife over patches: returns the full-sample profile and the covariances of esd and cross."""
    full = assemble(sl.sum(0), sr.sum(0), len(sl), len(sr), conv, zb)
    patches = np.unique(np.concatenate([pl, pr]))
    patches = patches[patches >= 0]
    E, X = [], []
    SL, SR = sl.sum(0), sr.sum(0)
    for p in patches:
        ml, mr = pl == p, pr == p
        a = assemble(SL - sl[ml].sum(0), SR - sr[mr].sum(0), len(sl) - ml.sum(), len(sr) - mr.sum(), conv, zb)
        E.append(a['esd'])
        X.append(a['cross'])
    E, X = np.array(E), np.array(X)
    n = len(patches)
    ce = (n - 1) / n * (E - E.mean(0)).T @ (E - E.mean(0))
    cx = (n - 1) / n * (X - X.mean(0)).T @ (X - X.mean(0))
    full.update(cov=ce, cov_cross=cx, npatch=n)
    return full


def hartlap(n, p):
    return (n - p - 2.0) / (n - 1.0)


def stage2(workers):
    from multiprocessing import Pool
    d1 = load(1)
    L, Rr = d1['lenses'], d1['randoms']
    for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[k] = '1'
    sums_l = np.zeros((d1['n_lenses'], len(QN), NR))
    sums_r = np.zeros((len(Rr['ra']), len(QN), NR))
    t0 = time.time()
    for f in FIELDS:
        il = [i for i, x in enumerate(L['field']) if x == f]
        ir = [i for i, x in enumerate(Rr['field']) if x == f]
        pts = [(L['BCGRA'][i], L['BCGDec'][i], L['Zfof'][i]) for i in il] + [(Rr['ra'][i], Rr['dec'][i], Rr['z'][i]) for i in ir]
        chunks = [pts[i:i + 40] for i in range(0, len(pts), 40)]
        log(f'stage 2: field {f}: {len(il)} lenses and {len(ir)} random points in {len(chunks)} tasks, {workers} workers')
        res = []
        with Pool(workers, initializer=_init_field, initargs=(CK, f, d1['c_bias'], d1['sinv_nz'], d1['zl_tab'])) as pool:
            for j, r in enumerate(pool.imap(_task, chunks)):
                res.extend(r)
                if (j + 1) % 200 == 0:
                    log(f'stage 2: field {f}: {j + 1} of {len(chunks)} tasks ({time.time() - t0:.0f} s)')
        res = np.array(res)
        sums_l[il] = res[:len(il)]
        sums_r[ir] = res[len(il):]
        log(f'stage 2: field {f} done ({time.time() - t0:.0f} s)')
    np.save(os.path.join(CK, 'sums_lenses.npy'), sums_l)
    np.save(os.path.join(CK, 'sums_randoms.npy'), sums_r)
    return assemble_profiles(d1, sums_l, sums_r)


def assemble_profiles(d1, sums_l, sums_r):
    L, Rr = d1['lenses'], d1['randoms']
    pl, pr = np.asarray(L['patch']), np.asarray(Rr['patch'])
    # the shear convention: the one that gives the larger tangential signal at 0.1 to 1 Mpc over all lenses
    allp = {}
    for conv in ('A', 'B'):
        a = assemble(sums_l.sum(0), sums_r.sum(0), len(sums_l), len(sums_r), conv)
        rmid = (REDGES[:-1] * REDGES[1:]) ** 0.5
        sel = (rmid > 0.1) & (rmid < 1.0)
        allp[conv] = float(np.mean(a['esd'][sel]))
    conv = 'A' if allp['A'] > allp['B'] else 'B'
    out = dict(convention=conv, convention_test=allp, rmid=(REDGES[:-1] * REDGES[1:]) ** 0.5, redges=REDGES, bins={},
               lbins='matched')
    lum = np.log10(np.asarray(L['LumB']))
    edges = matched_edges(lum, d1['viola'])
    lbin_l = np.digitize(lum, edges)
    lbin_r = lbin_l[np.asarray(Rr['parent'])]
    out['l_edges'] = [L_EDGES[0]] + edges + [L_EDGES[-1]]
    log('stage 2: luminosity bins matched to the group fractions of Viola et al.: log LumB edges ' + ', '.join(f'{e:.3f}' for e in edges))
    for kind, key, nb in (('L', 'lbin', 6), ('M', 'mbin', 5)):
        for b in range(nb):
            if kind == 'L':
                ml, mr = lbin_l == b, lbin_r == b
            else:
                ml = np.asarray(L[key]) == b
                mr = np.asarray(Rr[key]) == b
            if ml.sum() < 5:
                continue
            prof = jackknife(sums_l[ml], sums_r[mr], pl[ml], pr[mr], conv)
            prof_z = jackknife(sums_l[ml], sums_r[mr], pl[ml], pr[mr], conv, zb=True)
            zl = np.asarray(L['Zfof'])[ml]
            wl = sums_l[ml][:, Q['W']].sum(1)
            rec = dict(kind=kind, index=b, n_lens=int(ml.sum()), n_rand=int(mr.sum()),
                       z_mean=float(np.average(zl, weights=np.maximum(wl, 1e-30))), z_median=float(np.median(zl)),
                       logLumB_mean=float(np.mean(np.log10(np.asarray(L['LumB'])[ml]))),
                       logMassA_median=float(np.median(np.log10(np.maximum(np.asarray(L['MassA'])[ml], 1.0)))),
                       **{k: prof[k] for k in ('esd', 'cross', 'boost', 'random', 'lens_only', 'K', 'reff', 'npairs', 'cov',
                                               'cov_cross', 'npatch')},
                       esd_zb=prof_z['esd'], cov_zb=prof_z['cov'])
            out['bins'][f'{kind}{b + 1}'] = rec
            err = np.sqrt(np.diag(prof['cov']))
            sn = float(np.sqrt(prof['esd'] @ np.linalg.inv(prof['cov']) @ prof['esd'] * hartlap(prof['npatch'], NR)))
            log(f"stage 2: bin {kind}{b + 1}: {int(ml.sum())} lenses, z {rec['z_mean']:.3f}, S/N {sn:.1f}; ESD (Msun/pc^2) at "
                + ', '.join(f'{r:.2f} Mpc {e:.1f}+-{s:.1f}' for r, e, s in zip(out['rmid'][2::3], prof['esd'][2::3], err[2::3])))
    save(2, out)
    return out


# ----------------------------------------------------------------------------------------------
# halo-model profiles by the Hankel transform
# ----------------------------------------------------------------------------------------------
KK = np.geomspace(1e-4, 3e4, 24000)                   # 1/Mpc, physical
_DLNK = np.gradient(np.log(KK))


def j2_matrix(R):
    from scipy.special import jv
    return jv(2, KK[:, None] * np.asarray(R)[None, :])


def esd_hankel(rho_k, J2):
    """Delta Sigma(R) = int k dk/(2 pi) rho~(k) J2(k R), rho~ in Msun (the 3D transform of the density)."""
    return (KK * KK * rho_k * _DLNK) @ J2 / (2.0 * math.pi)


def rho_mean(z, h=H_G, om=OM_G):
    return lc.RHO_CRIT0_H2 * h * h * om * (1.0 + z) ** 3


def halo_200m(M, z, f_c=VIOLA_HM['f_c']):
    """r200m (Mpc), c200m and r_s for M200m (Msun) with f_c times the Duffy mean-density relation."""
    r200 = (3.0 * M / (4.0 * math.pi * 200.0 * rho_mean(z))) ** (1.0 / 3.0)
    c = f_c * grp.duffy_mean(M * H_G, z)
    return r200, c, r200 / c


_LP = {}


def linpower(z):
    zk = round(float(z), 3)
    if zk not in _LP:
        _LP[zk] = lc.LinearPower(zk)
    return _LP[zk]


def two_halo_unit(z, J2, window=None):
    """Delta Sigma of the linear matter correlation for unit bias, physical Msun/Mpc^2, at the radii of J2. With
    comoving R_c = (1+z) R and k_c = k/(1+z), k_c R_c = k R, and the factors of (1+z) cancel. A window multiplies the
    linear power at comoving k in h/Mpc."""
    lp = linpower(z)
    kcom = KK / (1.0 + z)                                # comoving wavenumbers of the physical grid
    P = np.interp(np.log(kcom / lp.h), np.log(lp.k), lp.P, left=0.0, right=0.0) / lp.h ** 3     # Mpc^3 comoving
    if window is not None:
        P = P * window(kcom / lp.h)
    rho0 = lc.RHO_CRIT0_H2 * H_G * H_G * OM_G
    return rho0 * ((KK * KK * P * _DLNK) @ J2) / (2.0 * math.pi)


def tinker_b(M200m, z):
    lp = linpower(z)
    R_lag = (3.0 * M200m * lp.h / (4.0 * math.pi * lc.RHO_CRIT0_H2 * OM_G)) ** (1.0 / 3.0)
    return float(lc.tinker_bias(1.686 / lp.sigma(R_lag)))


def nfw_rho_k(M, r200, c, p_off=0.0, R_off=0.0):
    u = lc.nfw_uk(KK, r200, c)
    mis = 1.0 - p_off + p_off * np.exp(-0.5 * (KK * R_off * r200 / c) ** 2)
    return M * u * mis


def halo_model_esd(M, z, J2, Mp, hm=VIOLA_HM, two_halo=None, parts=False):
    """The halo model of Viola et al.: the centred truncated NFW projected directly (law_common.esd_from_mass), the
    miscentring as the difference of two Hankel transforms (which cancels the transforms' ringing at the truncation
    radius), the point mass and the two-halo term."""
    r200, c, rs = halo_200m(M, z, hm['f_c'])
    Rr = _J2R[id(J2)]
    one = lc.esd_from_mass(Rr, gal.R_GRID, lc.nfw_mass(gal.R_GRID, M, r200, c))
    if hm['p_off'] > 0:
        one = one + esd_hankel(nfw_rho_k(M, r200, c, hm['p_off'], hm['R_off']) - nfw_rho_k(M, r200, c), J2)
    pm = Mp / (math.pi * Rr ** 2)
    b = tinker_b(M, z)
    two = b * (two_halo if two_halo is not None else two_halo_unit(z, J2))
    tot = one + pm + two
    if parts:
        return dict(total=tot, one=one, pm=pm, two=two, bias=b, r200m=r200, c200m=c, rs=rs)
    return tot


_J2R = {}


def make_j2(R):
    J = j2_matrix(R)
    _J2R[id(J)] = np.asarray(R, float)
    return J


# ----------------------------------------------------------------------------------------------
# stage 3: the validation
# ----------------------------------------------------------------------------------------------
SIG_LOGM = 0.74                                  # Viola et al.: the width of P(M | L) in dex
LOGM_GRID = np.arange(10.0, 15.8001, 0.02)       # log M200m / Msun in the geometry of the measurement


def chi2(d, m, C, n_patch):
    Ci = np.linalg.inv(C) * hartlap(n_patch, len(d))
    r = d - m
    return float(r @ Ci @ r)


def fit_mass(prof, Mp, z, J2, twoh, hm=VIOLA_HM, sel=None):
    """The single-mass fit: one NFW halo of M200m with the held parameters of Viola et al."""
    d = np.asarray(prof['esd']) * 1e12
    C = np.asarray(prof['cov']) * 1e24
    if sel is None:
        sel = np.ones(d.size, bool)
    ds, Cs = d[sel], C[np.ix_(sel, sel)]
    grid = np.arange(12.0, 15.6, 0.01)
    chis = np.array([chi2(ds, halo_model_esd(10 ** lm, z, J2, Mp, hm, twoh)[sel], Cs, prof['npatch']) for lm in grid])
    k = int(np.argmin(chis))
    fine = np.arange(grid[max(k - 3, 0)], grid[min(k + 3, grid.size - 1)], 0.0005)
    fc = np.array([chi2(ds, halo_model_esd(10 ** lm, z, J2, Mp, hm, twoh)[sel], Cs, prof['npatch']) for lm in fine])
    j = int(np.argmin(fc))
    best, cmin = float(fine[j]), float(fc[j])
    allg, allc = np.concatenate([grid, fine]), np.concatenate([chis, fc])
    ok = allg[allc <= cmin + 1.0]
    return dict(logM=best, chi2=cmin, dof=int(sel.sum()) - 1, lo=float(best - ok.min()), hi=float(ok.max() - best))


def sigma_of_m(M, z):
    lp = linpower(z)
    R_lag = (3.0 * np.atleast_1d(M) * lp.h / (4.0 * math.pi * lc.RHO_CRIT0_H2 * OM_G)) ** (1.0 / 3.0)
    return np.array([lp.sigma(r) for r in R_lag])


def tinker08_dndlogm(M, z):
    """Tinker et al. (2008) mass function for M200m, dn/dlog10 M in comoving Mpc^-3, and sigma(M)."""
    sig = sigma_of_m(M, z)
    A = 0.186 * (1.0 + z) ** -0.14
    a = 1.47 * (1.0 + z) ** -0.06
    alpha = 10.0 ** (-(0.75 / math.log10(200.0 / 75.0)) ** 1.2)
    b = 2.57 * (1.0 + z) ** -alpha
    c = 1.19
    f = A * ((sig / b) ** -a + 1.0) * np.exp(-c / sig ** 2)
    dlnsinv = np.gradient(-np.log(sig), np.log(M))
    rho0 = lc.RHO_CRIT0_H2 * H_G * H_G * OM_G
    return f * rho0 / M * dlnsinv * math.log(10.0), sig


def one_halo_esd(M, z, R, J2, hm=VIOLA_HM):
    r200, c, rs = halo_200m(M, z, hm['f_c'])
    one = lc.esd_from_mass(R, gal.R_GRID, lc.nfw_mass(gal.R_GRID, M, r200, c))
    if hm['p_off'] > 0:
        one = one + esd_hankel(nfw_rho_k(M, r200, c, hm['p_off'], hm['R_off']) - nfw_rho_k(M, r200, c), J2)
    return one


def dist_tables(z, R, J2, hm=VIOLA_HM):
    M = 10 ** LOGM_GRID
    hmf, sig = tinker08_dndlogm(M, z)
    bias = lc.tinker_bias(1.686 / sig)
    one = np.array([one_halo_esd(m, z, R, J2, hm) for m in M])
    return dict(M=M, hmf=hmf, bias=bias, one=one, sigma=sig)


def dist_weights(tab, logMt, sig=SIG_LOGM):
    P = np.exp(-0.5 * ((LOGM_GRID - logMt) / sig) ** 2) * np.asarray(tab['hmf'])
    return P / P.sum()


def dist_model(tab, logMt, Mp, R, twoh, sig=SIG_LOGM):
    P = dist_weights(tab, logMt, sig)
    one = P @ np.asarray(tab['one'])
    two = float(P @ np.asarray(tab['bias'])) * twoh
    pm = Mp / (math.pi * R ** 2)
    return dict(total=one + pm + two, one=one, pm=pm, two=two, Mmean=float(P @ np.asarray(tab['M'])),
                bias=float(P @ np.asarray(tab['bias'])), P=P)


def fit_dist(prof, tab, Mp, R, twoh, sig=SIG_LOGM):
    """The fit as Viola et al. fit: P(M | L) a log-normal of 0.74 dex around M~ times the halo mass function, the
    mean of M~ free; returns M~, the mean mass <M> = int P M dM, and its range from Delta chi2 = 1."""
    d = np.asarray(prof['esd']) * 1e12
    C = np.asarray(prof['cov']) * 1e24
    f = lambda lm: chi2(d, dist_model(tab, lm, Mp, R, twoh, sig)['total'], C, prof['npatch'])
    grid = np.arange(11.0, 15.5, 0.01)
    chis = np.array([f(lm) for lm in grid])
    k = int(np.argmin(chis))
    fine = np.arange(grid[max(k - 3, 0)], grid[min(k + 3, grid.size - 1)], 0.0005)
    fc = np.array([f(lm) for lm in fine])
    j = int(np.argmin(fc))
    best, cmin = float(fine[j]), float(fc[j])
    allg, allc = np.concatenate([grid, fine]), np.concatenate([chis, fc])
    ok = allg[allc <= cmin + 1.0]
    mm = lambda lm: math.log10(dist_model(tab, lm, Mp, R, twoh, sig)['Mmean'])
    return dict(logMt=best, chi2=cmin, dof=d.size - 1, logMt_lo=float(ok.min()), logMt_hi=float(ok.max()),
                logMmean=mm(best), logMmean_lo=mm(float(ok.min())), logMmean_hi=mm(float(ok.max())))


def m200m_to_viola(M, z):
    """Our M200m (the geometry of the measurement) as M200m in the cosmology of Viola et al. (Omega_m = 0.315,
    h = 0.673)."""
    from scipy.optimize import brentq
    r200, c, rs = halo_200m(M, z)
    norm = M / float(grp.m_nfw(c))
    rho_v = lc.RHO_CRIT0_H2 * 0.673 ** 2 * 0.315 * (1.0 + z) ** 3
    f = lambda r: norm * float(grp.m_nfw(r / rs)) - 200.0 * rho_v * 4.0 / 3.0 * math.pi * r ** 3
    r = brentq(f, 0.3 * r200, 3.0 * r200)
    return norm * float(grp.m_nfw(r / rs))


def stage3():
    d1, d2 = load(1), load(2)
    viola = d1['viola']
    R = np.asarray(d2['rmid'])
    J2v = make_j2(R)
    r200, c, rs = halo_200m(10 ** 13.8, 0.2)
    e_h = esd_hankel(nfw_rho_k(10 ** 13.8, r200, c), J2v)
    e_p = lc.esd_from_mass(R, gal.R_GRID, lc.nfw_mass(gal.R_GRID, 10 ** 13.8, r200, c))
    hank_check = (e_h / e_p).tolist()
    log('stage 3: the Hankel route over the direct projection for a truncated NFW of 10^13.8 Msun (used for the miscentring'
        ' difference and the two-halo term only): ' + ', '.join(f'{x:.3f}' for x in hank_check))
    rows, mrows, tables = [], [], {}
    for kind, nb in (('L', 6), ('M', 5)):
        for k in range(nb):
            key = f'{kind}{k + 1}'
            if key not in d2['bins']:
                continue
            prof = d2['bins'][key]
            Rb = np.asarray(prof['reff'])
            J2 = make_j2(Rb)
            z = prof['z_mean']
            twoh = two_halo_unit(z, J2)
            if kind == 'L':
                Mc = viola[k]['Mc']
            else:
                Mc = float(lc.moster_mstar(10 ** prof['logMassA_median'] / H_G, z))
            Mp = VIOLA_HM['A_P'] * Mc
            single = fit_mass(prof, Mp, z, J2, twoh)
            single_zb = fit_mass(dict(esd=prof['esd_zb'], cov=prof['cov_zb'], npatch=prof['npatch']), Mp, z, J2, twoh)
            tab = dist_tables(z, Rb, J2)
            tables[key] = dict(one=tab['one'], hmf=tab['hmf'], bias=tab['bias'], M=tab['M'])
            dist = fit_dist(prof, tab, Mp, Rb, twoh)
            dist_zb = fit_dist(dict(esd=prof['esd_zb'], cov=prof['cov_zb'], npatch=prof['npatch']), tab, Mp, Rb, twoh)
            dist_ln = fit_dist(prof, tab, Mp, Rb, twoh, sig=SIG_LOGM / math.log(10.0))
            cx = np.asarray(prof['cov_cross'])
            x = np.asarray(prof['cross'])
            chi_x = chi2(x * 1e12, np.zeros_like(x), cx * 1e24, prof['npatch'])
            e = np.asarray(prof['esd'])
            rsel = (Rb > 0.1) & (Rb < 1.0)
            rand_frac = float(np.mean(np.abs(np.asarray(prof['random'])[rsel])) / np.mean(e[rsel]))
            rec = dict(bin=key, kind=kind, n_lens=prof['n_lens'], z=z, Mc=Mc, Mp=Mp, single=single, single_zb=single_zb,
                       dist=dist, dist_zb=dist_zb, dist_ln=dist_ln, chi2_cross=chi_x, dof_cross=NR, random_over_signal=rand_frac,
                       boost=prof['boost'], logLumB_mean=prof['logLumB_mean'], logMassA_median=prof['logMassA_median'])
            if kind == 'L':
                v = viola[k]
                for lab, lm, lo, hi in (('single', single['logM'], single['logM'] - single['lo'], single['logM'] + single['hi']),
                                        ('dist', dist['logMmean'], dist['logMmean_lo'], dist['logMmean_hi']),
                                        ('dist_ln', dist_ln['logMmean'], dist_ln['logMmean_lo'], dist_ln['logMmean_hi'])):
                    lmv = math.log10(m200m_to_viola(10 ** lm, z) * 0.673)
                    lov = lmv - (lm - lo)
                    hiv = lmv + (hi - lm)
                    diff = lmv - v['logM_h']
                    sv = v['up'] if diff > 0 else v['lo']
                    so = (lmv - lov) if diff > 0 else (hiv - lmv)
                    rec[f'cmp_{lab}'] = dict(logM_h=lmv, lo=lmv - lov, hi=hiv - lmv, viola=v['logM_h'], viola_up=v['up'],
                                             viola_lo=v['lo'], diff=diff, nsigma=diff / math.sqrt(sv ** 2 + so ** 2))
                rec['viola_z'] = v['z']
                rec['viola_N'] = v['N']
                log(f"stage 3: {key}: single-mass log M200m {single['logM']:.3f}; mass distribution: log M~ {dist['logMt']:.3f},"
                    f" log <M> {dist['logMmean']:.3f}; in Viola's definition (h^-1): single {rec['cmp_single']['logM_h']:.3f}"
                    f" ({rec['cmp_single']['nsigma']:+.2f} sigma), <M> {rec['cmp_dist']['logM_h']:.3f} +{rec['cmp_dist']['hi']:.3f}/-{rec['cmp_dist']['lo']:.3f}"
                    f" against {v['logM_h']:.2f} +{v['up']:.2f}/-{v['lo']:.2f} ({rec['cmp_dist']['nsigma']:+.2f} sigma); chi2 single"
                    f" {single['chi2']:.1f}, distribution {dist['chi2']:.1f} for {dist['dof']}; cross chi2 {chi_x:.1f}/{NR}; random/signal {rand_frac:.3f}")
                rows.append(rec)
            else:
                log(f"stage 3: {key}: single-mass log M200m {single['logM']:.3f} (+{single['hi']:.3f}/-{single['lo']:.3f});"
                    f" distribution log <M> {dist['logMmean']:.3f}; median log MassA {prof['logMassA_median']:.2f} h^-1;"
                    f" chi2 {single['chi2']:.1f} and {dist['chi2']:.1f} for {dist['dof']}")
                mrows.append(rec)
    nfail_single = sum(1 for r in rows if abs(r['cmp_single']['nsigma']) > 2.0)
    nfail_dist = sum(1 for r in rows if abs(r['cmp_dist']['nsigma']) > 2.0)
    nfail_ln = sum(1 for r in rows if abs(r['cmp_dist_ln']['nsigma']) > 2.0)
    # the validation test: the NFW fit with the Duffy concentration and the miscentring term
    passed = nfail_single <= 1
    log(f'stage 3: bins beyond 2 sigma: {nfail_single} in the validation test (one NFW halo with miscentring);'
        f' {nfail_dist} with P(M | L) of 0.74 dex, {nfail_ln} with 0.74 in ln M (0.32 dex); validation {"passed" if passed else "FAILED"}')
    out = dict(rows=rows, mass_rows=mrows, n_fail=nfail_single, n_fail_single=nfail_single, n_fail_dist=nfail_dist,
               n_fail_dist_ln=nfail_ln, passed=passed, lbins='matched', l_edges=d2['l_edges'],
               hankel_check=hank_check, halo_model=VIOLA_HM, sig_logm=SIG_LOGM, logm_grid=LOGM_GRID, tables=tables)
    save(3, out)
    return out


# ----------------------------------------------------------------------------------------------
# stage 4: the law and the standard profile
# ----------------------------------------------------------------------------------------------
LAW_SAMPLES = [(fg, 1.0, 'r200c') for fg in (0.5, 0.707107, 1.0, 1.41421, 2.0)] + \
              [(1.0, fs, 'r200c') for fs in (0.25, 0.5, 2.0)] + [(1.0, 1.0, tr) for tr in ('r500', '3r500')]
DEFAULT_TAG = 'fgas1|stars1|r200c'
UPS_R = 2.0                                       # r-band stellar mass-to-light ratio (Msun/Lsun) of the groups' stars


def tag_of(fg, fs, tr):
    return f'fgas{fg:g}|stars{fs:g}|{tr}'


def halo_dict(M200m, z, Mc, key, Mstar_tot=None):
    r200m, c, rs = halo_200m(M200m, z)
    halo = grp.NFW(M200m, 200.0, 'm', c, z, H_G, OM_G)
    r500c, M500c = halo.radius(500.0, 'c')
    r200c, M200c = halo.radius(200.0, 'c')
    return dict(source='stack', label=key, z=z, M500c=M500c, r500c=r500c, r200c=r200c, r200m=r200m, rs=rs, c_data=c,
                Mc=Mc, Mstar_tot=Mstar_tot, M200m=M200m, M200c=M200c), halo


def law_eval(args):
    """The law for one halo mass and one baryon sample: the ESD at R with the boost ended at the binding radius at
    either rate ('H0', the rate at the bin's redshift; 'floor', the de Sitter floor), held ('continuous') or ended
    abruptly ('point-wise'), or with no end ('none'), and the 3D masses at rr; the binding radii under R_KEY."""
    key, M200m, z, Mc, R, fg, fs, tr, rr, Mstar_tot = args
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    R = np.asarray(R)
    rr = np.asarray(rr)
    b, halo = halo_dict(M200m, z, Mc, key, Mstar_tot)
    bar = grp.baryons(b, fgas=fg, fstar=fs, trunc=tr)
    Mb = bar['M']
    gN = grp.GSI * Mb / gal.R_GRID ** 2
    g = grp.law_field(gN)
    Meff = g * (gal.R_GRID * lc.MPC) ** 2 / lc.G / lc.MSUN
    prof = {'none': Meff}
    radii = {}
    for rate in ('H0', 'floor'):
        r_e = bnd.binding_radius(gal.R_GRID, Meff, rate, z)
        radii[rate] = r_e
        for mode in ('continuous', 'point-wise'):
            prof[f'{rate}:{mode}'] = bnd.end_boost(Meff, Mb, gal.R_GRID, r_e, mode)
    esd = {m: lc.esd_from_mass(R, gal.R_GRID, M) for m, M in prof.items()}
    lr = np.log(gal.R_GRID)
    return dict(key=key, M200m=M200m, tag=tag_of(fg, fs, tr), esd=esd, f_gas=bar['f_gas'], **{R_KEY: radii},
                esd_baryons=lc.esd_from_mass(R, gal.R_GRID, Mb),
                M_law=np.interp(np.log(rr), lr, prof['H0:continuous']), M_b=np.interp(np.log(rr), lr, Mb),
                M_nfw=halo.mass(rr), r500c=b['r500c'], M500c=b['M500c'])


def band_stats(d, C, npatch, m, R):
    """Per band and over all bins: model over data from an amplitude fit with the covariance (1/alpha), its error,
    and the chi-square of the model as computed."""
    out = {}
    for name, (lo, hi) in list(BANDS.items()) + [('all', (0.0, 10.0))]:
        sel = (R >= lo) & (R < hi)
        ds, ms = d[sel], m[sel]
        Cs = C[np.ix_(sel, sel)]
        Ci = np.linalg.inv(Cs) * hartlap(npatch, int(sel.sum()))
        a = float(ms @ Ci @ ds / (ms @ Ci @ ms))
        ae = float(1.0 / math.sqrt(ms @ Ci @ ms))
        r = ds - ms
        out[name] = dict(ratio=1.0 / a, ratio_err=ae / a ** 2, chi2=float(r @ Ci @ r), n=int(sel.sum()))
    return out


def slope_fit(d, C, npatch, R, lo=1.0, hi=3.1):
    """Logarithmic slope of the ESD over lo to hi from a weighted fit of ln ESD against ln R (covariance propagated)."""
    sel = (R >= lo) & (R < hi) & (d > 0)
    x = np.log(R[sel])
    y = np.log(d[sel])
    Cy = C[np.ix_(sel, sel)] / np.outer(d[sel], d[sel])
    Ci = np.linalg.inv(Cy) * hartlap(npatch, int(sel.sum()))
    A = np.vstack([np.ones_like(x), x]).T
    cov = np.linalg.inv(A.T @ Ci @ A)
    p = cov @ A.T @ Ci @ y
    return float(p[1]), float(math.sqrt(cov[1, 1]))


def model_slope(m, R, lo=1.0, hi=3.1):
    sel = (R >= lo) & (R < hi) & (m > 0)
    return float(np.polyfit(np.log(R[sel]), np.log(m[sel]), 1)[0])


def own_group_luminosities():
    """Per G3C group: the r-band luminosity of its observed members from TotRmag (h^-2 Lsun, M_sun,r = 4.65) and the
    BCG's share of the members' r-band flux (from Rpetro in G3CGal), so L_BCG = share x L_members."""
    from astropy.io import fits
    with fits.open(G3C) as g:
        gd = g[1].data
        gid = np.asarray(gd['GroupID']).astype(int)
        totr = np.asarray(gd['TotRmag'], float)
        bcg = np.asarray(gd['BCGCATAID']).astype(int)
    with fits.open(G3CGAL) as g:
        md = g[1].data
        mg = np.asarray(md['GroupID']).astype(int)
        mcat = np.asarray(md['CATAID']).astype(int)
        mr = np.asarray(md['Rpetro'], float)
    sel = mg > 0
    flux = 10 ** (-0.4 * mr[sel])
    order = {g: i for i, g in enumerate(gid)}
    idx = np.array([order.get(g, -1) for g in mg[sel]])
    ok = idx >= 0
    fsum = np.bincount(idx[ok], flux[ok], len(gid))
    rmap = dict(zip(mcat[sel], mr[sel]))
    fb = np.array([10 ** (-0.4 * rmap[c]) if c in rmap else np.nan for c in bcg])
    share = fb / fsum
    Lmem = 10 ** (-0.4 * (totr - M_SUN_R))
    return {int(g): (float(Lm), float(s)) for g, Lm, s in zip(gid, Lmem, share)}


def bin_selection(d1, d2, key):
    L = d1['lenses']
    b = int(key[1:]) - 1
    if key[0] == 'L':
        lb = np.digitize(np.log10(np.asarray(L['LumB'])), d2['l_edges'][1:-1])
        return lb == b
    return np.asarray(L['mbin']) == b


def stage4(workers):
    from multiprocessing import Pool
    d1, d2, d3 = load(1), load(2), load(3)
    rows = {r['bin']: r for r in d3['rows'] + d3['mass_rows']}
    lums = own_group_luminosities()
    L = d1['lenses']
    gids = np.asarray(L['GroupID']).astype(int)
    tasks, plan = [], {}
    for key, row in rows.items():
        prof = d2['bins'][key]
        R = np.asarray(prof['reff'])
        J2 = make_j2(R)
        z = row['z']
        twoh = two_halo_unit(z, J2)
        sel = bin_selection(d1, d2, key)
        lumb = np.asarray(L['LumB'])[sel]
        lmem = np.array([lums[g][0] for g in gids[sel]])
        shr = np.array([lums[g][1] for g in gids[sel]])
        Lbcg = lmem * shr
        good = np.isfinite(Lbcg)
        Mstar_tot = UPS_R * float(np.mean(lumb)) / H_G ** 2
        Mc = UPS_R * float(np.mean(Lbcg[good])) / H_G ** 2
        Mp = VIOLA_HM['A_P'] * Mc
        # the halo refitted with the bin's own BCG in the point mass (A_P held), single mass and distribution
        single = fit_mass(prof, Mp, z, J2, twoh)
        dist = fit_dist(prof, d3['tables'][key], Mp, R, twoh)
        Msingle = 10 ** single['logM']
        b0, _ = halo_dict(Msingle, z, Mc, key)
        rr = np.array([0.1, 0.3, 1.0]) * b0['r500c']
        plan[key] = dict(R=R, rr=rr, Mc=Mc, Mp=Mp, Mstar_tot=Mstar_tot, single=single, dist=dist, n=int(sel.sum()),
                         LumB_mean=float(np.mean(lumb)), Lbcg_mean=float(np.mean(Lbcg[good])), bcg_share_median=float(np.median(shr[good])),
                         logM_stage3=row['single']['logM'])
        for fg, fs, tr in LAW_SAMPLES:
            tasks.append((key + '|own', Msingle, z, Mc, R, fg, fs, tr, rr, Mstar_tot))
        tasks.append((key + '|giodini', Msingle, z, Mc, R, 1.0, 1.0, 'r200c', rr, None))
    for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[k] = '1'
    log(f'stage 4: {len(tasks)} law evaluations over {len(rows)} bins, {workers} workers')
    t0 = time.time()
    res = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap(law_eval, tasks, chunksize=2)):
            res.append(r)
    log(f'stage 4: law evaluations done ({time.time() - t0:.0f} s)')
    by = {(r['key'], r['tag']): r for r in res}
    out = {}
    for key, row in rows.items():
        prof = d2['bins'][key]
        pl = plan[key]
        R = pl['R']
        J2 = make_j2(R)
        z = row['z']
        d = np.asarray(prof['esd']) * 1e12
        C = np.asarray(prof['cov']) * 1e24
        npatch = prof['npatch']
        twoh = two_halo_unit(z, J2)
        std = dist_model(d3['tables'][key], pl['dist']['logMt'], pl['Mp'], R, twoh)
        Msingle = 10 ** pl['single']['logM']
        std1 = halo_model_esd(Msingle, z, J2, pl['Mp'], VIOLA_HM, twoh, parts=True)
        b0, halo0 = halo_dict(Msingle, z, pl['Mc'], key)
        rec = dict(bin=key, kind=row['kind'], z=z, n_lens=prof['n_lens'], R=R, esd=d / 1e12, err=np.sqrt(np.diag(C)) / 1e12,
                   M200m_single=Msingle, logM_single=pl['single'], logM_stage3=pl['logM_stage3'], dist=pl['dist'],
                   M500c_single=b0['M500c'], r500c_single=b0['r500c'], in_range=bool(1e13 <= b0['M500c'] <= 1e14),
                   LumB_mean=pl['LumB_mean'], Lbcg_mean=pl['Lbcg_mean'], bcg_share_median=pl['bcg_share_median'],
                   Mstar_tot=pl['Mstar_tot'], Mc=pl['Mc'], Mp=pl['Mp'],
                   standard=band_stats(d, C, npatch, std['total'], R), standard_single=band_stats(d, C, npatch, std1['total'], R),
                   esd_standard=std['total'] / 1e12, esd_standard_one=std['one'] / 1e12, esd_standard_two=std['two'] / 1e12,
                   esd_standard_single=std1['total'] / 1e12,
                   slope_data=slope_fit(d, C, npatch, R), slope_standard=model_slope(std['total'], R),
                   slope_standard_one=model_slope(std['one'] + std['pm'], R))
        law = {}
        for fg, fs, tr in LAW_SAMPLES:
            r = by[(key + '|own', tag_of(fg, fs, tr))]
            modes = {m: dict(bands=band_stats(d, C, npatch, np.asarray(e), R), esd=np.asarray(e) / 1e12,
                             slope=model_slope(np.asarray(e), R)) for m, e in r['esd'].items()}
            Md = np.asarray(r['M_nfw']) + pl['Mp']
            Ml, Mb = np.asarray(r['M_law']), np.asarray(r['M_b'])
            eb = np.asarray(r['esd_baryons'])
            # stored as 'created': the masses at 0.1, 0.3 and 1 r500 and the mass beyond the law's field over the baryons
            law[tag_of(fg, fs, tr)] = dict(modes=modes, **{R_KEY: r[R_KEY]}, f_gas=r['f_gas'],
                                           created=dict(r=pl['rr'], M_data=Md, M_law=Ml, M_b=Mb, over_b=(Md - Ml) / Mb),
                                           baryons_newtonian=dict(esd=eb / 1e12, slope=model_slope(eb, R)))
        rec['law'] = law
        dflt = law[DEFAULT_TAG]
        Ml, Mbr = dflt['created']['M_law'], dflt['created']['M_b']
        for lab, dlm in (('lo', -pl['single']['lo']), ('hi', pl['single']['hi'])):
            Mx = Msingle * 10 ** dlm
            hx = grp.NFW(Mx, 200.0, 'm', halo_200m(Mx, z)[1], z, H_G, OM_G)
            dflt['created'][f'over_b_{lab}'] = ((hx.mass(pl['rr']) + pl['Mp'] - Ml) / Mbr).tolist()
        rg = by[(key + '|giodini', DEFAULT_TAG)]
        e = np.asarray(rg['esd']['H0:continuous'])
        rec['law_giodini'] = dict(bands=band_stats(d, C, npatch, e, R), esd=e / 1e12,
                                  created=((np.asarray(rg['M_nfw']) + pl['Mp'] - np.asarray(rg['M_law'])) / np.asarray(rg['M_b'])).tolist())
        # the law with the dark sessile mass under its cap (its two-halo term; none is gathered round a body) and the
        # baryons outside the group (their two-halo term), both unboosted, at the single-mass halo (Hankel route);
        # stored as 'formA', with the pattern's ESD as 'faults_esd'
        win = lambda kh: lc.pattern_transfer(kh, z)
        two_w = two_halo_unit(z, J2, window=win)
        fb = lc.FB
        bM = tinker_b(Msingle, z)
        pattern = (1.0 - fb) * lc.A_PATTERN * (bM * two_w)
        b2h = fb * bM * twoh
        e = dflt['modes']['H0:continuous']['esd'] * 1e12
        rec['formA'] = dict(bands=band_stats(d, C, npatch, e + pattern + b2h, R), esd=(e + pattern + b2h) / 1e12,
                            slope=model_slope(e + pattern + b2h, R), faults_esd=pattern / 1e12, b2h_esd=b2h / 1e12)
        out[key] = rec
        dl = dflt['modes']['H0:continuous']['bands']
        log(f"stage 4: {key}: M500c {b0['M500c']:.2e} Msun; law/data " + ', '.join(f"{k} {v['ratio']:.2f}+-{v['ratio_err']:.2f} (chi2 {v['chi2']:.1f}/{v['n']})"
                                                                                for k, v in dl.items())
            + '; standard/data ' + ', '.join(f"{k} {v['ratio']:.2f} (chi2 {v['chi2']:.1f})" for k, v in rec['standard'].items()))
    out['_meta'] = dict(lbins='matched', ups_r=UPS_R, m_sun_r=M_SUN_R)
    save(4, out)
    return out


# ----------------------------------------------------------------------------------------------
# stage 5: the results file and the figure data
# ----------------------------------------------------------------------------------------------
# the stage files keep the keys of their first runs; the figure data name them by what they hold
FIG_KEYS = {R_KEY: 'binding_radius', 'formA': 'law_and_pattern', 'faults_esd': 'pattern_esd', 'created': 'beyond_law'}


def fig_keys(o):
    """The stored stages with their keys renamed for the figure data, and the flag of a removed option dropped."""
    if isinstance(o, dict):
        return {FIG_KEYS.get(k, k): fig_keys(v) for k, v in o.items() if k != 'forced'}
    if isinstance(o, list):
        return [fig_keys(v) for v in o]
    return o


def stage5():
    d1, d2, d3 = load(1), load(2), load(3)
    d4 = load(4) if os.path.exists(os.path.join(CK, CKFILE[4])) else None
    L = []
    P = L.append
    P('The lensing profiles of the GAMA groups stacked from the public KiDS-1000 shear, and the law against them')
    P(f'data folder: {DATA}')
    P(f'geometry: flat, Omega_m = {OM_G:.4g}, H0 = {100.0 * H_G:.4g} km/s/Mpc; radii physical (Mpc); ESD in Msun/pc^2; masses in Msun unless h^-1 units are stated')
    P('')
    P('1. The data')
    P(f"  sources: KiDS-1000 gold, {d1['n_good_total']:,} with weight > 0 and 0.1 < Z_B <= 1.2; in the GAMA source boxes "
      + ', '.join(f'{k} {v:,}' for k, v in d1['n_sources'].items()))
    P('  additive bias removed per tomographic bin (weighted mean over KiDS-North), e1, e2: '
      + '; '.join(f'bin {i + 1} {a:+.5f}, {b:+.5f}' for i, (a, b) in enumerate(d1['c_bias'])))
    P('  multiplicative bias per bin (Asgari et al. 2021, Table 1): ' + ', '.join(f'{m:+.3f}+-{s:.3f}' for m, s in zip(M_BIAS, M_BIAS_ERR)))
    P('  SOM n(z) means per bin: ' + ', '.join(f'{z:.3f}' for z in d1['nz_mean']))
    P(f"  lenses: G3C v10, Nfof >= 5, z >= {Z_MIN_LENS}, BCG in G09/G12/G15: {d1['n_lenses']}; random points: {len(d1['randoms']['ra'])}")
    P(f"  source cut Z_B > z_l + {DZ_CUT}; shear convention: {d2['convention']} (mean ESD at 0.1-1 Mpc over all lenses, Msun/pc^2: "
      + ', '.join(f"{k} {v:.2f}" for k, v in d2['convention_test'].items()) + '; the other convention mirrors the RA axis and cancels the signal)')
    P('')
    P('2. The measured profiles (BCG centre; boost and random subtraction applied; jackknife errors over 60 patches)')
    for key, p in d2['bins'].items():
        err = np.sqrt(np.diag(p['cov']))
        P(f"  {key}: {p['n_lens']} lenses, {p['n_rand']} randoms, mean z {p['z_mean']:.3f}, mean log LumB {p['logLumB_mean']:.2f} (h^-2 Lsun),"
          f" median log MassA {p['logMassA_median']:.2f} (h^-1 Msun)")
        P('    R (Mpc)       ' + ' '.join(f'{r:7.3f}' for r in p['reff']))
        P('    ESD           ' + ' '.join(f'{e:7.2f}' for e in p['esd']))
        P('    error         ' + ' '.join(f'{e:7.2f}' for e in err))
        P('    cross         ' + ' '.join(f'{e:7.2f}' for e in p['cross']))
        P('    random term   ' + ' '.join(f'{e:7.2f}' for e in p['random']))
        P('    boost         ' + ' '.join(f'{e:7.3f}' for e in p['boost']))
        P('    ESD, Z_B      ' + ' '.join(f'{e:7.2f}' for e in p['esd_zb']))
        sl, se = slope_fit(np.asarray(p['esd']) * 1e12, np.asarray(p['cov']) * 1e24, p['npatch'], np.asarray(p['reff']))
        sn = float(np.sqrt(np.asarray(p['esd']) @ np.linalg.inv(np.asarray(p['cov'])) @ np.asarray(p['esd']) * hartlap(p['npatch'], NR)))
        P(f'    signal-to-noise {sn:.1f}; logarithmic slope of the measured ESD at 1 to 3 Mpc {sl:+.2f} +- {se:.2f}')
    P('')
    P('3. The validation against Viola et al. (2015)')
    P('  the Hankel route over the direct projection for a truncated NFW (it is used only for the miscentring difference and the two-halo term): '
      + ', '.join(f'{x:.3f}' for x in d3['hankel_check']))
    P(f"  the fit as Viola et al. fit: their f_c, p_off, R_off and A_P held ({d3['halo_model']}); P(M | L) a log-normal of {d3['sig_logm']} dex around M~")
    P('  times the Tinker et al. (2008) mass function; their tabulated mass is the mean <M> over P. The single-mass fit is given beside it.')
    P('  bin  N     z      single-mass log M200m  -> Viola def. (h^-1), sigma   |  distribution: log M~   log <M>   -> Viola def. (h^-1)       Viola et al. (h^-1)   sigma  | chi2 single, dist / dof | cross chi2/12 | random/signal')
    for r in d3['rows']:
        s, dd, cs, cd = r['single'], r['dist'], r['cmp_single'], r['cmp_dist']
        P(f"  {r['bin']}  {r['n_lens']:4d}  {r['z']:.3f}  {s['logM']:.3f} +{s['hi']:.3f}/-{s['lo']:.3f}   {cs['logM_h']:.3f}, {cs['nsigma']:+.2f}"
          f"         |  {dd['logMt']:.3f}            {dd['logMmean']:.3f}     {cd['logM_h']:.3f} +{cd['hi']:.3f}/-{cd['lo']:.3f}     {cd['viola']:.2f} +{cd['viola_up']:.2f}/-{cd['viola_lo']:.2f}"
          f"   {cd['nsigma']:+.2f}  | {s['chi2']:5.1f}, {dd['chi2']:5.1f} / {dd['dof']}   |  {r['chi2_cross']:6.1f}       | {r['random_over_signal']:.3f}")
    P('  the distribution read with 0.74 in ln M (0.32 dex): ' + '; '.join(f"{r['bin']} log <M> {r['cmp_dist_ln']['logM_h']:.3f} h^-1"
                                                                        f" ({r['cmp_dist_ln']['nsigma']:+.2f} sigma, chi2 {r['dist_ln']['chi2']:.1f})" for r in d3['rows']))
    P("  luminosity bins: matched to Viola et al.'s group fractions, log LumB edges " + ', '.join(f'{e:.3f}' for e in d3['l_edges']))
    P(f"  bins beyond 2 sigma: {d3['n_fail_single']} in the validation test (one NFW halo with the Duffy concentration and miscentring);"
      f" {d3['n_fail_dist']} with P(M | L) of 0.74 dex; {d3['n_fail_dist_ln']} with 0.32 dex. Validation "
      f"{'passed' if d3['passed'] else 'FAILED'} (more than one bin beyond 2 sigma fails)")
    P('  Z_B check: log <M> ' + ', '.join(f"{r['bin']} {r['dist_zb']['logMmean']:.3f}" for r in d3['rows']))
    P('  the mass-proxy bins (cross-check): ' + '; '.join(f"{r['bin']} N {r['n_lens']}, z {r['z']:.3f}, single log M200m {r['single']['logM']:.3f}"
                                                         f" (+{r['single']['hi']:.3f}/-{r['single']['lo']:.3f}), log <M> {r['dist']['logMmean']:.3f}, median log MassA {r['logMassA_median']:.2f} h^-1"
                                                         for r in d3['mass_rows']))
    if d4 is not None:
        meta = d4.get('_meta', {})
        bins4 = {k: v for k, v in d4.items() if not k.startswith('_')}
        P('')
        P('4. The law and the standard profile: model over data in the bands from an amplitude fit with the jackknife covariance')
        P('  (Hartlap-corrected), +- its error, and the chi-square of each model as computed for the band\'s radial bins.')
        P(f"  Baryons from each bin's own G3C v10 groups: stars {meta.get('ups_r', UPS_R):g} times the mean LumB (h^-2 Lsun), the BCG"
          f" {meta.get('ups_r', UPS_R):g} times the mean BCG luminosity (its share of the members' r-band flux times the TotRmag luminosity,")
        P(f"  M_sun,r = {meta.get('m_sun_r', M_SUN_R)}), hot gas of Lovisari et al. (2015) at the M500c of the bin's fitted halo [range over f_gas 0.5 to 2].")
        P('  The halo is refitted with the bin\'s own BCG in the point mass (A_P = 2.06 held). The law: every baryon boosted with the')
        P('  ambient field of a drive on the whole field; continuous and point-wise: its boost held beyond or ended at the binding radius;')
        P('  no end; at the floor: the binding radius at the de Sitter floor of the expansion rate.')
        P('  standard: the fitted halo model with the mass distribution of Viola et al.; standard 1: the single-mass fit.')
        for key, r in bins4.items():
            law = r['law']
            dflt = law[DEFAULT_TAG]
            P(f"  {key}: {r['n_lens']} groups, mean z {r['z']:.3f}; refitted log M200m {r['logM_single']['logM']:.3f} (+{r['logM_single']['hi']:.3f}/-{r['logM_single']['lo']:.3f};"
              f" stage 3 {r['logM_stage3']:.3f}), M500c {r['M500c_single']:.2e} Msun (1e13-1e14: {'yes' if r['in_range'] else 'no'}), r500c {r['r500c_single']:.3f} Mpc;"
              f" log <M200m> {r['dist']['logMmean']:.3f}")
            P(f"    own baryons: <LumB> {r['LumB_mean']:.3e} h^-2 Lsun, <L_BCG> {r['Lbcg_mean']:.3e} h^-2 Lsun (median BCG share {r['bcg_share_median']:.2f}),"
              f" stars {r['Mstar_tot']:.2e} Msun, BCG {r['Mc']:.2e} Msun; f_gas {dflt['f_gas']:.3f}; binding radius {dflt[R_KEY]['H0']:.1f} Mpc (at the floor {dflt[R_KEY]['floor']:.1f})")
            for name in list(BANDS) + ['all']:
                vals = [law[tag_of(fg, 1.0, 'r200c')]['modes']['H0:continuous']['bands'][name]['ratio'] for fg, _, _ in LAW_SAMPLES[:5]]
                b0 = dflt['modes']['H0:continuous']['bands'][name]
                bp = dflt['modes']['H0:point-wise']['bands'][name]
                bn = dflt['modes']['none']['bands'][name]
                bf = dflt['modes']['floor:continuous']['bands'][name]
                st = r['standard'][name]
                s1 = r['standard_single'][name]
                fa = r['formA']['bands'][name]
                gi = r['law_giodini']['bands'][name]
                P(f"    {name:7s} law continuous {b0['ratio']:.3f}+-{b0['ratio_err']:.3f} [{min(vals):.3f},{max(vals):.3f}] chi2 {b0['chi2']:7.1f}/{b0['n']}"
                  f" | point-wise {bp['ratio']:.3f}+-{bp['ratio_err']:.3f} chi2 {bp['chi2']:.1f} | no end {bn['ratio']:.3f} | at the floor {bf['ratio']:.3f}"
                  f" | standard {st['ratio']:.3f}+-{st['ratio_err']:.3f} chi2 {st['chi2']:.1f} | standard 1 {s1['ratio']:.3f} chi2 {s1['chi2']:.1f}"
                  f" | law + capped pattern + baryon 2-halo {fa['ratio']:.3f} chi2 {fa['chi2']:.1f} | law, Giodini stars {gi['ratio']:.3f}")
            for fg, fs, tr in LAW_SAMPLES[5:]:
                bb = law[tag_of(fg, fs, tr)]['modes']['H0:continuous']['bands']
                P(f"    {tag_of(fg, fs, tr):22s} " + '  '.join(f"{n} {bb[n]['ratio']:.3f}" for n in list(BANDS) + ['all']))
            cr = dflt['created']
            P('    the mass beyond the law\'s field, (M_data - M_law)/M_b at 0.1, 0.3, 1 r500 (' + ', '.join(f'{x:.3f}' for x in cr['r']) + ' Mpc): '
              + ', '.join(f'{x:+.2f}' for x in cr['over_b']) + ' [fit mass range: ' + ', '.join(f'{a:+.2f} to {b:+.2f}' for a, b in zip(cr['over_b_lo'], cr['over_b_hi'])) + ']'
              + '; f_gas half: ' + ', '.join(f'{x:+.2f}' for x in law[tag_of(0.5, 1.0, 'r200c')]['created']['over_b'])
              + '; f_gas twice: ' + ', '.join(f'{x:+.2f}' for x in law[tag_of(2.0, 1.0, 'r200c')]['created']['over_b'])
              + '; Giodini stars: ' + ', '.join(f'{x:+.2f}' for x in r['law_giodini']['created'])
              + f"; M_data, M_law, M_b at r500: {cr['M_data'][2]:.2e}, {cr['M_law'][2]:.2e}, {cr['M_b'][2]:.2e} Msun")
            P(f"    slope of the ESD at 1-3 Mpc: data {r['slope_data'][0]:+.2f}+-{r['slope_data'][1]:.2f}; law continuous "
              f"{dflt['modes']['H0:continuous']['slope']:+.2f}, point-wise {dflt['modes']['H0:point-wise']['slope']:+.2f}, no end {dflt['modes']['none']['slope']:+.2f};"
              f" law + capped pattern + baryon 2-halo {r['formA']['slope']:+.2f}; baryons alone, Newtonian {dflt['baryons_newtonian']['slope']:+.2f};"
              f" standard {r['slope_standard']:+.2f} (one-halo and point mass alone {r['slope_standard_one']:+.2f})")
        # the results in numbers over the bins with M500c in 1e13 to 1e14
        inr = [r for r in bins4.values() if r['in_range']]
        P('')
        P(f'5. The results in numbers: the {len(inr)} bins with the fitted M500c in 1e13 to 1e14 Msun (' + ', '.join(r['bin'] for r in inr) + ')')
        if inr:
            for name in BANDS:
                for mode in ('H0:continuous', 'H0:point-wise'):
                    v = np.array([r['law'][DEFAULT_TAG]['modes'][mode]['bands'][name]['ratio'] for r in inr])
                    lo = min(min(r['law'][tag_of(fg, 1.0, 'r200c')]['modes'][mode]['bands'][name]['ratio'] for fg, _, _ in LAW_SAMPLES[:5]) for r in inr)
                    hi = max(max(r['law'][tag_of(fg, 1.0, 'r200c')]['modes'][mode]['bands'][name]['ratio'] for fg, _, _ in LAW_SAMPLES[:5]) for r in inr)
                    c2 = sum(r['law'][DEFAULT_TAG]['modes'][mode]['bands'][name]['chi2'] for r in inr)
                    n = sum(r['law'][DEFAULT_TAG]['modes'][mode]['bands'][name]['n'] for r in inr)
                    P(f"  {name:7s} law, {MODE_LABEL[mode]:30s}: median {np.median(v):.3f}, bins {v.min():.3f} to {v.max():.3f}, over f_gas 0.5-2 {lo:.3f} to {hi:.3f};"
                      f" summed chi2 {c2:.1f} for {n} points")
                s = np.array([r['standard'][name]['ratio'] for r in inr])
                c2 = sum(r['standard'][name]['chi2'] for r in inr)
                n = sum(r['standard'][name]['n'] for r in inr)
                P(f"  {name:7s} standard        : median {np.median(s):.3f}, bins {s.min():.3f} to {s.max():.3f}; summed chi2 {c2:.1f} for {n} points")
            c = np.array([r['law'][DEFAULT_TAG]['created']['over_b'] for r in inr])
            P('  the mass beyond the law\'s field over the baryons at 0.1, 0.3, 1 r500: median ' + ', '.join(f'{x:+.2f}' for x in np.median(c, axis=0))
              + '; bins ' + '; '.join(f'{c[:, j].min():+.2f} to {c[:, j].max():+.2f}' for j in range(3)))
            bm = np.array([(np.asarray(r['law'][DEFAULT_TAG]['created']['M_data']) - np.asarray(r['law'][DEFAULT_TAG]['created']['M_b']))
                           / np.asarray(r['law'][DEFAULT_TAG]['created']['M_b']) for r in inr])
            fr = []
            for r in inr:
                Rr, ed = np.asarray(r['R']), np.asarray(r['esd'])
                eb = np.asarray(r['law'][DEFAULT_TAG]['baryons_newtonian']['esd'])
                s1, s2 = (Rr >= 0.1) & (Rr < 1.0), (Rr >= 1.0) & (Rr < 3.0)
                fr.append((eb[s1].sum() / ed[s1].sum(), eb[s2].sum() / ed[s2].sum()))
            fr = np.array(fr)
            P("  the baryons' Newtonian excess surface density over the measured, summed over the radii at 0.1 to 1 and 1 to 3 Mpc: median "
              f'{np.median(fr[:, 0]):.3f} and {np.median(fr[:, 1]):.3f}; bins {fr[:, 0].min():.3f} to {fr[:, 0].max():.3f} and {fr[:, 1].min():.3f} to {fr[:, 1].max():.3f}')
            P('  the mass beyond the baryons over the baryons, (M_data - M_b)/M_b at 0.1, 0.3, 1 r500: median '
              + ', '.join(f'{x:.2f}' for x in np.median(bm, axis=0))
              + '; bins ' + '; '.join(f'{bm[:, j].min():.2f} to {bm[:, j].max():.2f}' for j in range(3)))
            sd = np.array([r['slope_data'][0] for r in inr])
            se = np.array([r['slope_data'][1] for r in inr])
            w = 1.0 / se ** 2
            sl = np.array([r['law'][DEFAULT_TAG]['modes']['H0:continuous']['slope'] for r in inr])
            sp = np.array([r['law'][DEFAULT_TAG]['modes']['H0:point-wise']['slope'] for r in inr])
            ss = np.array([r['slope_standard'] for r in inr])
            P(f"  slope at 1-3 Mpc: data, weighted mean {np.sum(w * sd) / np.sum(w):+.2f} +- {1 / math.sqrt(np.sum(w)):.2f}; law continuous median {np.median(sl):+.2f},"
              f" point-wise {np.median(sp):+.2f}; standard median {np.median(ss):+.2f}; chi2 of the data slopes against the law (continuous) {np.sum(((sd - sl) / se) ** 2):.1f},"
              f" against the standard {np.sum(((sd - ss) / se) ** 2):.1f}, for {len(inr)} bins")
    else:
        P('')
        P('4. The model comparison was not run: the validation failed (section 3).')
    with open(RESULTS, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')
    d3s = {k: v for k, v in d3.items() if k != 'tables'}
    lc.dump(FIGDATA, fig_keys(dict(profiles=d2, validation=d3s, models=d4)))
    save(5, dict(done=True, validation_passed=d3['passed']))
    log(f'stage 5: results in {os.path.basename(RESULTS)}, figure data in {os.path.basename(FIGDATA)}')


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description='The GAMA groups stacked in the KiDS-1000 shear, and the law against them')
    ap.add_argument('data', nargs='?', default=runs.DATA, help='the data folder (default data/ at the repository root)')
    ap.add_argument('--stage', type=int, default=None, help='run one stage from the checkpoints before it')
    ap.add_argument('--workers', type=int, default=12, help='the processes of stages 2 and 4')
    a = ap.parse_args()
    os.makedirs(CK, exist_ok=True)
    todo = [a.stage] if a.stage is not None else list(STAGES)
    run = {1: stage1, 2: lambda: stage2(a.workers), 3: stage3, 4: lambda: stage4(a.workers), 5: stage5}
    for n in todo:
        if n == 4 and not load(3)['passed']:
            log('stage 4 not run: the validation failed')
            continue
        log(f'stage {n} start: {STAGES[n]}')
        run[n]()
        log(f'stage {n} end: checkpoint {CKFILE[n]}')


if __name__ == '__main__':
    main()
