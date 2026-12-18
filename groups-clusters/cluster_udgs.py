r"""Ultra-diffuse members of the Perseus and Hydra I clusters under the drive on the whole field and the rule's drive,
beside Coma's.

What it computes. The criterion F-II.3 of Paper II (the drive inside a system) rests on cluster members with measured
stellar dispersions. Coma's eleven ultra-diffuse galaxies (Freundlich et al. 2022) stand at the dispersions of isolated
galaxies and against the drive on the whole field (coma_udgs.py). Two further clusters have members with stellar
dispersions:
  Perseus, five galaxies with Keck/KCWI dispersions (Gannon et al. 2022, MNRAS 510, 946; arXiv:2111.06007v1, Tables 1-2);
  Hydra I, seven ultra-diffuse galaxies with VLT/MUSE dispersions (Buttitta et al. 2025, LEWIS II, arXiv:2501.16190v1,
  Table 2), with stellar masses from LEWIS V (arXiv:2512.11710v1, Table 1) and positions, radii, Sersic indices and axis
  ratios from Iodice et al. (2020, A&A 642, A48; arXiv:2007.11533v1, Table 2).
The dispersions agree with the compilation of Gannon et al. (2024).

The predictions. As in coma_udgs.py, whose functions this script imports unchanged: a galaxy of mass M, half of it
within the 3D half-mass radius R, at the distance r from a cluster whose hydrostatic mass within r is M_sys with log
slope s. The law's isolated dispersion is sigma_iso = sqrt(g_iso(R) R / 3), the estimator of Wolf et al. (2010), with
g_iso the law's field of M/2 at R. Under the whole field the member's drive holds the cluster's field with the ambient
field of 0.0100 a_MOND, and the function member gives its dispersion over sigma_iso, with its tidal edge and the
cluster's own mass within R. Under the rule's drive, on gathered mass, the drive holds the gathered fields alone, the
member's own and an ambient field of gathered mass of 0.0002 of the law's scale (0.00016 a_MOND), while the cluster's
mass within R adds its field unboosted and the tidal edge is taken with the member's boosted mass.

The clusters. Isothermal beta models of the hot gas from HIFLUGCS (Reiprich and Boehringer 2002, ApJ 567, 716;
arXiv:astro-ph/0111285v1, Table 3), in units of h50 there and converted at h = 0.70, the convention of the beta models
that Sanders (2003) took for Coma: Perseus beta 0.540, core radius 64 h50^-1 kpc, kT 6.79 keV, r200 2.66 h50^-1 Mpc;
Hydra I (A1060) beta 0.607, core radius 94 h50^-1 kpc, kT 3.24 keV, r200 1.95 h50^-1 Mpc. The mean molecular weight is
0.61, as for Coma. Distances: Perseus 75 Mpc (Gannon et al.), Hydra I 51 Mpc (Iodice et al.). Centres: NGC 1275 for
Perseus, from which Gannon et al. give their cluster-centric distances, and the X-ray centre of HIFLUGCS for Hydra I.
Coma enters as in coma_udgs.py, with Freundlich et al.'s eleven galaxies and Sanders' beta model.

The chi-squared. Each drive's prediction is set against the data, chi2 = sum_i [(sigma_i - p_i) / e_i]^2, with e_i the
statistical error or that error with f sigma_i added in quadrature, f = 0.1 or 0.2. A positive difference, whole field
minus gathered mass, favors the rule's drive. Because the stellar masses rest on mass-to-light ratios from colours or
spectra, a further test fits each cluster's masses by one common factor k for each drive and compares the best fits
and the factors they need, and a last part puts twelve galaxies on one V-band mass-to-light ratio.

It supports Paper II §5.2 and Table 3: Coma's eleven at 32.6 under the rule's drive; Hydra I's five galaxies without a
warning on their dispersions at 13.2 under the rule's drive and 26.0 under the whole field; Perseus's five at 45.9 and
24.5, three of them 3.0 to 4.9 standard deviations below the isolated prediction; and, at one V-band mass-to-light
ratio of 2 for twelve galaxies, four in each cluster, the three clusters favoring the rule's drive by 17 to 40, with the
whole field matching only near a ratio of 5 against the median of 1.8 that the sources' masses imply.

Known answers, returned first.
  1. Coma, anchored on the law at the projected distances: 34.0 for the isolated prediction and 146.5 for the whole
     field (coma_udgs-results.txt), from the imported functions.
  2. Gannon et al.'s cluster-centric distances, 0.51, 0.76, 0.49, 0.66 and 0.78 Mpc, from the coordinates.
  3. Gannon et al.'s Wolf masses, 930 sigma^2 R_e,circ, and Buttitta et al.'s M_dyn = 4 R_eff,c sigma^2 / G for the
     galaxies without rotation, from the inputs, with R_e,circ = R_e sqrt(b/a).

Inputs, under the data folder given as the first argument (default data/ at the repository root):
    gannon2024-udg-spectroscopic/udg_data.csv   the compilation of Gannon et al. (2024)
Output: groups-clusters/cluster_udgs-results.txt, also printed.
Command, from the repository root (about 2.5 min):
    python -I -B groups-clusters/cluster_udgs.py data
Needs numpy and scipy.
"""
import csv
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
import coma_udgs as cm  # noqa: E402
import runs  # noqa: E402

OUTFILE = os.path.join(HERE, 'cluster_udgs-results.txt')
CATALOGUE = os.path.join(runs.data_folder(sys.argv), 'gannon2024-udg-spectroscopic', 'udg_data.csv')

G, MSUN, MPC, KEV, MP = cm.G, cm.MSUN, cm.MPC, cm.KEV, cm.MP
A0, E_AMB = cm.A0, cm.E_AMB
E_GATH = 0.0002 * A0                       # the ambient field of gathered mass under the rule's drive
MU = 0.61
H70 = 0.70
FLOORS = (0.0, 0.1, 0.2)
NDRAW, SEED = 100_000, 20261201

# Perseus, Gannon et al. (2022): name, RA, Dec (deg), R_clust (Mpc), R_e,maj (kpc), b/a, M* (1e8), sigma, error (km/s)
PERSEUS = (
    ('PUDG-R16', 49.65202, 41.19229, 0.51, 4.2, 0.70, 5.75, 12.0, 3.0),
    ('PUDG-R15', 49.26584, 41.24856, 0.76, 2.5, 0.97, 2.59, 10.0, 4.0),
    ('PUDG-R24', 49.64830, 41.80890, 0.49, 3.6, 0.81, 3.91, 20.0, 5.0),
    ('PUDG-R84', 49.35375, 41.73929, 0.66, 2.0, 0.97, 2.20, 19.0, 3.0),
    ('PUDG-S74', 49.29835, 41.16787, 0.78, 3.8, 0.86, 7.85, 22.0, 2.0),
)
WOLF_PERSEUS = {'PUDG-R16': 4.70, 'PUDG-R15': 2.25, 'PUDG-R24': 11.9, 'PUDG-R84': 6.74, 'PUDG-S74': 16.0}  # 1e8, Table 2
NGC1275 = (49.95067, 41.51169)
# Hydra I: name, RA (h, m, s), Dec (d, m, s, sign), R_e (kpc), Sersic n, axis ratio q (Iodice et al. 2020, Table 2),
# M* (1e8; LEWIS V, Table 1, or Iodice et al. for UDG7), sigma_eff and error (km/s), V_rms and error or None
# (Buttitta et al. 2025, Table 2), rotation class, and a flag where Buttitta et al. warn that sigma may be overestimated
HYDRA = (
    ('Hydra I-UDG1', (10, 37, 54.12), (27, 9, 37.50, -1), 1.75, 0.621, 0.766, 1.73, 23.0, 6.0, (40.0, 18.0), 'R', False),
    ('Hydra I-UDG4', (10, 37, 2.64), (27, 12, 15.01, -1), 2.64, 0.597, 0.748, 9.07, 13.0, 6.0, None, 'NR', False),
    ('Hydra I-UDG7', (10, 36, 37.16), (27, 22, 54.93, -1), 1.66, 1.32, 0.73, 0.49, 61.0, 9.0, None, 'R', True),
    ('Hydra I-UDG8', (10, 38, 14.59), (27, 24, 27.07, -1), 1.40, 0.98, 0.578, 0.71, 24.0, 4.0, (24.0, 3.0), 'IR', False),
    ('Hydra I-UDG9', (10, 37, 22.85), (27, 36, 2.80, -1), 3.46, 1.38, 0.54, 2.62, 21.0, 7.0, None, 'NR', False),
    ('Hydra I-UDG11', (10, 35, 4.16), (27, 26, 17.26, -1), 1.66, 0.80, 0.92, 1.41, 20.0, 8.0, None, 'NR', False),
    ('Hydra I-UDG12', (10, 34, 59.55), (27, 25, 37.95, -1), 1.64, 0.67, 0.72, 1.25, 38.0, 9.0, None, 'IR', True),
)
MDYN_HYDRA = {'Hydra I-UDG4': 0.36, 'Hydra I-UDG9': 1.04, 'Hydra I-UDG11': 0.59}     # 1e9, non-rotating, Table 2
A1060 = (159.1784, -27.5212)
CLUSTERS = {
    'Perseus': dict(beta=0.540, rc=0.064 * 0.5 / H70, kT=6.79, r200=2.66 * 0.5 / H70, D=75.0),
    'Hydra I': dict(beta=0.607, rc=0.094 * 0.5 / H70, kT=3.24, r200=1.95 * 0.5 / H70, D=51.0),
}


def sep_deg(ra1, de1, ra2, de2):
    """Angular separation in degrees, by the haversine formula."""
    r1, d1, r2, d2 = map(math.radians, (ra1, de1, ra2, de2))
    h = math.sin((d2 - d1) / 2) ** 2 + math.cos(d1) * math.cos(d2) * math.sin((r2 - r1) / 2) ** 2
    return math.degrees(2 * math.asin(math.sqrt(h)))


def beta_model(r, c, tail='iso', scale=1.0):
    """The cluster's hydrostatic mass within r (Mpc) in solar masses, its log slope and its field in m/s^2."""
    r = np.asarray(r, float)
    m0 = c['kT'] * KEV * c['rc'] * MPC / (G * MU * MP) / MSUN
    x = r / c['rc']
    M = 3.0 * c['beta'] * m0 * x ** 3 / (1.0 + x * x)
    s = (3.0 + x * x) / (1.0 + x * x)
    if tail == 'held':
        xh = c['r200'] / c['rc']
        M = np.where(r > c['r200'], 3.0 * c['beta'] * m0 * xh ** 3 / (1.0 + xh * xh), M)
        s = np.where(r > c['r200'], 0.0, s)
    M = scale * M
    return M, s, G * M * MSUN / (r * MPC) ** 2


def iso_sigma(M, R):
    """The law's isolated dispersion in km/s, sqrt(g_iso(R) R / 3)."""
    gi = float(cm.field(np.array([G * M / 2 * MSUN / (R * MPC) ** 2]))[0])
    return math.sqrt(gi * R * MPC / 3.0) / 1e3


def member_gathered(M, R, r, msys, s):
    """The dispersion over the isolated one under the drive on gathered mass: the drive holds the member's own field and the
    ambient gathered field; the cluster's mass within R adds its field unboosted; the tidal edge with the boosted mass."""
    r, msys, s = (np.atleast_1d(np.asarray(v, float)) for v in (r, msys, s))
    gi = float(cm.field(np.array([G * M / 2 * MSUN / (R * MPC) ** 2]))[0])
    rt = cm.tidal(M, np.full(r.shape, E_GATH), r, msys, s)
    Mg = np.maximum(M / 2 - M * (R / rt) ** 3, 0.0)
    gN = G * Mg * MSUN / (R * MPC) ** 2
    gstep = G * (s * msys * (R / r) ** 3 / 3.0) * MSUN / (R * MPC) ** 2
    g = cm.field(gN, 0.0, E_GATH) + gstep
    return np.sqrt(g / gi)


def ratios(gx, r, model):
    """The whole field's and the gathered drive's dispersion over the isolated one at the distances r (Mpc)."""
    Mc, sc, gc = model(r)
    rw = cm.member(gx['M'], gx['R'], r, np.hypot(gc, E_AMB), Mc, sc)[0]
    rg = member_gathered(gx['M'], gx['R'], r, Mc, sc)
    return rw, rg


def chi2(sig, err, pred, f):
    e = np.hypot(err, f * sig)
    return float(np.sum(((sig - pred) / e) ** 2))


def main():
    L = []

    def P(s=''):
        L.append(s)
        print(s, flush=True)

    P('Ultra-diffuse members of Perseus and Hydra I under the two drives, beside Coma (cluster_udgs.py)')
    P(f'law: free volume {cm.DFV}, scale {A0:g} m/s^2; ambient field in the drive {E_AMB / A0:.4f} of the scale under the whole '
      f'field and {E_GATH / A0:.4f} under gathered mass')

    # ---------------------------------------------------------------- 1. known answers
    P('')
    P('1. Known answers')
    gal_coma = []
    for t in cm.TABLE1:
        name, d, dmean, Lum, Re, n, ML, sig, err = t
        gal_coma.append(dict(name=name, d=d / 1e3, M=Lum * 1e8 * ML, R=cm.sersic_half_mass(Re, n) / 1e3, sig=sig, err=err))
    sig_c = np.array([g['sig'] for g in gal_coma])
    err_c = np.array([g['err'] for g in gal_coma])
    siso_c = np.array([iso_sigma(g['M'], g['R']) for g in gal_coma])
    rw_c = np.array([float(cm.member(g['M'], g['R'], g['d'], math.hypot(float(cm.coma(g['d'])[2]), E_AMB),
                                     float(cm.coma(g['d'])[0]), float(cm.coma(g['d'])[1]))[0][0]) for g in gal_coma])
    ci, cw = chi2(sig_c, err_c, siso_c, 0.0), chi2(sig_c, err_c, rw_c * siso_c, 0.0)
    P(f'1a. Coma, anchored on the law at the projected distances: chi2 of the isolated prediction {ci:.1f}, of the whole field '
      f'{cw:.1f} (coma_udgs-results.txt: 34.0 and 146.5)')
    assert abs(ci - 34.0) < 0.1 and abs(cw - 146.5) < 0.1

    gal = {'Perseus': [], 'Hydra I': []}
    P('1b. Perseus: cluster-centric distance from NGC 1275 at 75 Mpc against Gannon et al.\'s, and their Wolf mass')
    for name, ra, de, rcl, re, ba, ms, sig, err in PERSEUS:
        d = 75.0 * math.radians(sep_deg(ra, de, *NGC1275))
        rec = re * math.sqrt(ba)
        wolf = 930.0 * sig ** 2 * rec * 1e3 / 1e8
        P(f'    {name}: {d:.3f} Mpc against {rcl:.2f};  Wolf mass {wolf:.2f}e8 against {WOLF_PERSEUS[name]:.2f}e8')
        assert abs(d - rcl) < 0.011 and abs(wolf / WOLF_PERSEUS[name] - 1.0) < 0.02
        gal['Perseus'].append(dict(name=name, d=d, M=ms * 1e8, R=cm.sersic_half_mass(rec, 1.0) / 1e3, Rec=rec, sig=sig, err=err,
                                   flag=False, vrms=None, rot=''))
    P('1c. Hydra I: Buttitta et al.\'s dynamical masses of the galaxies without rotation, 4 R_eff,c sigma^2 / G, from the inputs')
    for name, ra_h, de_d, re, n, q, ms, sig, err, vrms, rot, flag in HYDRA:
        ra = 15.0 * (ra_h[0] + ra_h[1] / 60.0 + ra_h[2] / 3600.0)
        de = de_d[3] * (de_d[0] + de_d[1] / 60.0 + de_d[2] / 3600.0)
        d = 51.0 * math.radians(sep_deg(ra, de, *A1060))
        rec = re * math.sqrt(q)
        if name in MDYN_HYDRA:
            mdyn = 4.0 * rec * 1e3 * 3.0857e16 * (sig * 1e3) ** 2 / G / MSUN / 1e9
            P(f'    {name}: {mdyn:.2f}e9 against {MDYN_HYDRA[name]:.2f}e9')
            assert abs(mdyn - MDYN_HYDRA[name]) < 0.006
        gal['Hydra I'].append(dict(name=name, d=d, M=ms * 1e8, R=cm.sersic_half_mass(rec, n) / 1e3, Rec=rec, sig=sig, err=err,
                                   flag=flag, vrms=vrms, rot=rot))
    P('1d. The dispersions against the compilation of Gannon et al. (stellar sigma)')
    with open(CATALOGUE, encoding='utf-8') as fh:
        rows = {r['Name'].replace('_', '-').replace(' ', ''): r for r in csv.DictReader(fh)}
    for cl in gal:
        for g in gal[cl]:
            key = g['name'].replace(' ', '').replace('HydraI-UDG', 'Hydra-IUDG')
            row = rows.get(key)
            if row is None:
                P(f'    {g["name"]}: not in the compilation')
                continue
            P(f'    {g["name"]}: {float(row["stellar_sigma"]):.0f} +- {float(row["stellar_sigma_up"]):.0f} against {g["sig"]:.0f} +- {g["err"]:.0f}')
            assert abs(float(row['stellar_sigma']) - g['sig']) < 0.5

    # ---------------------------------------------------------------- 2. the clusters
    P('')
    P('2. The clusters\' beta models (HIFLUGCS at h = 0.70): field in units of the law\'s scale, with the whole field\'s ambient field')
    models = {cl: (lambda r, c=c, tail='iso', scale=1.0: beta_model(r, c, tail, scale)) for cl, c in CLUSTERS.items()}
    for cl, c in CLUSTERS.items():
        rs_ = np.array([0.1, 0.3, 0.5, 0.8, 1.0, c['r200']])
        M_, s_, g_ = beta_model(rs_, c)
        P(f'    {cl}: core radius {c["rc"] * 1e3:.1f} kpc, r200 {c["r200"]:.2f} Mpc; at r = ' + ', '.join(f'{x:.2f}' for x in rs_)
          + ' Mpc: mass ' + ', '.join(f'{x / 1e14:.2f}' for x in M_) + ' e14; field ' + ', '.join(f'{x:.2f}' for x in np.hypot(g_, E_AMB) / A0))

    # ---------------------------------------------------------------- 3. face value
    P('')
    P('3. Each galaxy at its projected distance. M in 1e8, R the 3D half-mass radius, e the cluster\'s field (law\'s scale),')
    P('   sigma_iso the law\'s isolated dispersion, r_w and r_g the whole field\'s and the gathered drive\'s dispersion over it, and')
    P('   each prediction\'s pull (data - prediction) / error')
    res = {}
    for cl in ('Perseus', 'Hydra I'):
        P(f'   {cl}')
        for g in gal[cl]:
            rw, rg = ratios(g, np.array([g['d']]), models[cl])
            g['siso'] = iso_sigma(g['M'], g['R'])
            g['rw'], g['rg'] = float(rw[0]), float(rg[0])
            e = float(np.hypot(models[cl](np.array([g['d']]))[2], E_AMB)[0]) / A0
            pw = (g['sig'] - g['rw'] * g['siso']) / g['err']
            pg = (g['sig'] - g['rg'] * g['siso']) / g['err']
            fl = '  (sigma may be overestimated)' if g['flag'] else ''
            P(f"     {g['name']:15s} d {g['d']:.3f} Mpc  M {g['M'] / 1e8:5.2f}  R {g['R'] * 1e3:5.2f} kpc  sigma {g['sig']:4.0f} +-{g['err']:3.0f}  "
              f"e {e:.2f}  sigma_iso {g['siso']:5.1f}  r_w {g['rw']:.2f}  r_g {g['rg']:.2f}  pull whole {pw:+.1f}  gathered {pg:+.1f}{fl}")
    for g, rwv in zip(gal_coma, rw_c):
        g['siso'] = iso_sigma(g['M'], g['R'])
        g['rw'] = float(rwv)
        Mc, sc, gc = cm.coma(g['d'])
        g['rg'] = float(member_gathered(g['M'], g['R'], g['d'], float(Mc), float(sc))[0])

    samples = {
        'Coma, eleven (Freundlich et al.)': gal_coma,
        'Perseus, five': gal['Perseus'],
        'Perseus without R24, four': [g for g in gal['Perseus'] if g['name'] != 'PUDG-R24'],
        'Hydra I, five unflagged': [g for g in gal['Hydra I'] if not g['flag']],
        'Hydra I, seven with the two flagged': gal['Hydra I'],
    }

    def table(title, key_pred_w='rw', key_pred_g='rg', vrms=False):
        P(title)
        P(f"   {'sample':38s}{'floor':>6s}{'chi2 gathered':>15s}{'chi2 whole':>12s}{'whole - gathered':>18s}")
        out = {}
        for lab, gs in samples.items():
            sig = np.array([(g['vrms'][0] if (vrms and g.get('vrms')) else g['sig']) for g in gs])
            err = np.array([(g['vrms'][1] if (vrms and g.get('vrms')) else g['err']) for g in gs])
            pw = np.array([g[key_pred_w] * g['siso'] for g in gs])
            pg = np.array([g[key_pred_g] * g['siso'] for g in gs])
            for f in FLOORS:
                a, b = chi2(sig, err, pg, f), chi2(sig, err, pw, f)
                out[(lab, f)] = (a, b)
                P(f'   {lab:38s}{int(f * 100):5d}%{a:15.1f}{b:12.1f}{b - a:18.1f}')
        return out

    P('')
    face = table('4. Chi-squared of each drive against the data at the projected distances (positive difference favors gathered mass)')
    P('')
    table('4b. The same with V_rms in place of sigma for the rotating galaxies that have it (Hydra I-UDG1 and UDG8)', vrms=True)

    # ---------------------------------------------------------------- 5. deprojected
    P('')
    P(f'5. Deprojected: each galaxy\'s offset along the line of sight from the Einasto profile of the members (van der Burg et al.')
    P(f'   2016, concentration {cm.C_EIN}, index {cm.A_EIN}) scaled to each cluster\'s r200; {NDRAW:,} joint draws; the median chi2')
    rng = np.random.default_rng(SEED)
    ZG = cm.ZGRID
    for cl, tail in (('Perseus', 'iso'), ('Perseus', 'held'), ('Hydra I', 'iso'), ('Hydra I', 'held')):
        c = CLUSTERS[cl]
        rm2 = c['r200'] / cm.C_EIN
        dens = lambda r: np.exp(-2.0 / cm.A_EIN * ((r / rm2) ** cm.A_EIN - 1.0))
        gs = gal[cl]
        U = rng.random((NDRAW, len(gs)))
        RW = np.empty((NDRAW, len(gs)))
        RG = np.empty((NDRAW, len(gs)))
        for i, g in enumerate(gs):
            r = np.sqrt(g['d'] ** 2 + ZG ** 2)
            w = dens(r)
            cdf = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(ZG))])
            cdf /= cdf[-1]
            rd = np.interp(U[:, i], cdf, r)
            rgrid = np.geomspace(g['d'], cm.ZMAX * 1.01, 600)
            mod = lambda rr, c=c, tail=tail: beta_model(rr, c, tail)
            rwg, rgg = ratios(g, rgrid, mod)
            RW[:, i] = np.interp(np.log(rd), np.log(rgrid), rwg)
            RG[:, i] = np.interp(np.log(rd), np.log(rgrid), rgg)
        for lab, sel in (('all', [True] * len(gs)), ('unflagged', [not g['flag'] for g in gs])):
            if cl == 'Perseus' and lab == 'unflagged':
                continue
            idx = np.array(sel)
            sig = np.array([g['sig'] for g in gs])[idx]
            err = np.array([g['err'] for g in gs])[idx]
            siso = np.array([g['siso'] for g in gs])[idx]
            cells = []
            for f in FLOORS:
                e = np.hypot(err, f * sig)
                cw = np.sum(((sig - RW[:, idx] * siso) / e) ** 2, axis=1)
                cg = np.sum(((sig - RG[:, idx] * siso) / e) ** 2, axis=1)
                dd = cw - cg
                cells.append(f'{int(f * 100)}%: gathered {np.median(cg):.1f}, whole {np.median(cw):.1f}, difference {np.median(dd):.1f} '
                             f'({np.percentile(dd, 16):.1f} to {np.percentile(dd, 84):.1f})')
            P(f'   {cl}, {"isothermal tail" if tail == "iso" else "mass held beyond r200"}, {lab}: ' + ';  '.join(cells))
        P(f'      median ratios under the whole field: ' + ', '.join(f'{np.median(RW[:, i]):.2f}' for i in range(len(gs)))
          + ';  under gathered mass: ' + ', '.join(f'{np.median(RG[:, i]):.2f}' for i in range(len(gs))))

    # ---------------------------------------------------------------- 6. a common mass factor per cluster and drive
    P('')
    P('6. One common factor k on each cluster\'s masses, fitted for each drive at the projected distances, no floor and 10%:')
    P('   the best k and the chi2 there; the factor is the mass-to-light ratio each drive needs relative to the published one')
    ks = np.geomspace(0.05, 30.0, 121)
    fits = {}
    curves = {}
    for lab, gs in samples.items():
        model = None
        for cl in ('Perseus', 'Hydra I'):
            if gs and gs[0]['name'] in [g['name'] for g in gal[cl]]:
                model = models[cl]
        sig = np.array([g['sig'] for g in gs])
        err = np.array([g['err'] for g in gs])
        pred = {'w': np.empty((len(ks), len(gs))), 'g': np.empty((len(ks), len(gs)))}
        for j, k in enumerate(ks):
            for i, g in enumerate(gs):
                M = k * g['M']
                si = iso_sigma(M, g['R'])
                if model is None:
                    Mc, sc, gc = cm.coma(g['d'])
                else:
                    Mc, sc, gc = model(np.array([g['d']]))
                Mc, sc, gc = float(np.atleast_1d(Mc)[0]), float(np.atleast_1d(sc)[0]), float(np.atleast_1d(gc)[0])
                rw = float(cm.member(M, g['R'], g['d'], math.hypot(gc, E_AMB), Mc, sc)[0][0])
                rg = float(member_gathered(M, g['R'], g['d'], Mc, sc)[0])
                pred['w'][j, i], pred['g'][j, i] = rw * si, rg * si
        cells = []
        for f in (0.0, 0.1):
            e = np.hypot(err, f * sig)
            for dr in ('g', 'w'):
                c2 = np.sum(((sig - pred[dr]) / e) ** 2, axis=1)
                curves[(lab, f, dr)] = c2
                jb = int(np.argmin(c2))
                fits[(lab, f, dr)] = (float(ks[jb]), float(c2[jb]))
            a, b = fits[(lab, f, 'g')], fits[(lab, f, 'w')]
            cells.append(f'{int(f * 100)}%: gathered k {a[0]:.2f} chi2 {a[1]:.1f}; whole k {b[0]:.2f} chi2 {b[1]:.1f}; difference {b[1] - a[1]:.1f}')
        P(f'   {lab:38s}' + ';  '.join(cells))

    # ---------------------------------------------------------------- 7. summary
    P('')
    P('7. Summary at the projected distances, the published masses: whole field minus gathered mass, chi2')
    for f in FLOORS:
        parts = []
        tot = 0.0
        for lab in ('Coma, eleven (Freundlich et al.)', 'Perseus, five', 'Hydra I, five unflagged'):
            a, b = face[(lab, f)]
            parts.append(f'{lab.split(",")[0]} {b - a:+.1f}')
            tot += b - a
        P(f'   floor {int(f * 100):2d}%: ' + ', '.join(parts) + f';  sum {tot:+.1f}')
    P('   with one fitted mass factor per cluster and drive, no floor / 10%:')
    for f in (0.0, 0.1):
        parts = []
        tot = 0.0
        for lab in ('Coma, eleven (Freundlich et al.)', 'Perseus, five', 'Hydra I, five unflagged'):
            d_ = fits[(lab, f, 'w')][1] - fits[(lab, f, 'g')][1]
            parts.append(f'{lab.split(",")[0]} {d_:+.1f} (k {fits[(lab, f, "g")][0]:.2f} / {fits[(lab, f, "w")][0]:.2f})')
            tot += d_
        P(f'   floor {int(f * 100):2d}%: ' + ', '.join(parts) + f';  sum {tot:+.1f}')
    P('   with one factor for all three clusters together, fitted for each drive, no floor / 10%:')
    trio = ('Coma, eleven (Freundlich et al.)', 'Perseus, five', 'Hydra I, five unflagged')
    pair = ('Perseus, five', 'Hydra I, five unflagged')
    for lab_set, name in ((trio, 'Coma, Perseus and Hydra I'), (pair, 'Perseus and Hydra I alone')):
        cells = []
        for f in (0.0, 0.1):
            best = {}
            for dr in ('g', 'w'):
                c2 = sum(curves[(lab, f, dr)] for lab in lab_set)
                jb = int(np.argmin(c2))
                best[dr] = (float(ks[jb]), float(c2[jb]))
            cells.append(f'{int(f * 100)}%: gathered k {best["g"][0]:.2f} chi2 {best["g"][1]:.1f}; whole k {best["w"][0]:.2f} chi2 '
                         f'{best["w"][1]:.1f}; difference {best["w"][1] - best["g"][1]:+.1f}')
        P(f'   {name}: ' + ';  '.join(cells))

    # ---------------------------------------------------------------- 8. one mass-to-light ratio for every galaxy
    P('')
    P('8. One V-band mass-to-light ratio for every galaxy, from the compilation\'s absolute magnitudes M_V and its radii and axis')
    P('   ratios, fitted for each drive across the three clusters. Coma: the four of Freundlich et al.\'s eleven that the')
    P('   compilation holds, at their projected distances; Perseus: the four in the compilation; Hydra I: the four unflagged')
    P('   in the compilation (UDG8 is not in it). Sersic index 1 where the source gives none.')
    with open(CATALOGUE, encoding='utf-8') as fh:
        cat = {r['Name']: r for r in csv.DictReader(fh)}
    coma_d = {g['name']: g['d'] for g in gal_coma}
    uni = []
    for cname, dkey in (('DF 44', 'DF44'), ('DFX1', 'DFX1'), ('J130026.26+272735.2', 'J130026.26+272735.2'),
                        ('Yagi275', 'J125929.89+274303.0')):
        uni.append(('Coma', cname, coma_d[dkey], None))
    for g in gal['Perseus']:
        if g['name'] != 'PUDG-R24':
            uni.append(('Perseus', g['name'].replace('-', '_'), g['d'], None))
    hyd = {g['name']: g for g in gal['Hydra I']}
    for nm in ('Hydra I-UDG1', 'Hydra I-UDG4', 'Hydra I-UDG9', 'Hydra I-UDG11'):
        uni.append(('Hydra I', nm.replace('Hydra I-UDG', 'Hydra-I UDG '), hyd[nm]['d'], None))
    ug = []
    for cl, cname, d, _ in uni:
        row = cat[cname]
        LV = 10 ** ((4.83 - float(row['M_V'])) / 2.5)
        ba = float(row['b/a'])
        rec = float(row['R_e']) * (math.sqrt(ba) if ba > 0 else 1.0)
        ug.append(dict(cl=cl, name=cname, d=d, LV=LV, R=cm.sersic_half_mass(rec, 1.0) / 1e3, sig=float(row['stellar_sigma']),
                       err=float(row['stellar_sigma_up']), ml_src=float(row['Stellar mass']) * 1e8 / LV))
    mls = np.geomspace(0.2, 40.0, 121)
    predu = {'g': np.empty((len(mls), len(ug))), 'w': np.empty((len(mls), len(ug)))}
    for j, ml in enumerate(mls):
        for i, g in enumerate(ug):
            M = ml * g['LV']
            si = iso_sigma(M, g['R'])
            if g['cl'] == 'Coma':
                Mc, sc, gc = cm.coma(g['d'])
            else:
                Mc, sc, gc = models[g['cl']](np.array([g['d']]))
            Mc, sc, gc = float(np.atleast_1d(Mc)[0]), float(np.atleast_1d(sc)[0]), float(np.atleast_1d(gc)[0])
            predu['w'][j, i] = float(cm.member(M, g['R'], g['d'], math.hypot(gc, E_AMB), Mc, sc)[0][0]) * si
            predu['g'][j, i] = float(member_gathered(M, g['R'], g['d'], Mc, sc)[0]) * si
    sigu = np.array([g['sig'] for g in ug])
    erru = np.array([g['err'] for g in ug])
    for g in ug:
        P(f"   {g['cl']:8s} {g['name']:22s} d {g['d']:.3f} Mpc  L_V {g['LV'] / 1e8:5.2f}e8  R {g['R'] * 1e3:5.2f} kpc  sigma {g['sig']:3.0f} +- {g['err']:.0f}"
          f"  M/L_V of the compilation's stellar mass {g['ml_src']:.2f}")
    mlv = np.array([g['ml_src'] for g in ug])
    P(f'   the compilation\'s stellar masses imply M/L_V of {mlv.min():.2f} to {mlv.max():.2f}, median {np.median(mlv):.2f}')
    for f in FLOORS:
        e = np.hypot(erru, f * sigu)
        cells = []
        for dr in ('g', 'w'):
            c2 = np.sum(((sigu - predu[dr]) / e) ** 2, axis=1)
            jb = int(np.argmin(c2))
            per = {cl: float(np.sum((((sigu - predu[dr][jb]) / e) ** 2)[[g['cl'] == cl for g in ug]])) for cl in ('Coma', 'Perseus', 'Hydra I')}
            cells.append((dr, float(mls[jb]), float(c2[jb]), per))
        (_, mg, cg, pg), (_, mw, cw, pw) = cells
        P(f'   floor {int(f * 100):2d}%: gathered M/L_V {mg:.2f}, chi2 {cg:.1f} (Coma {pg["Coma"]:.1f}, Perseus {pg["Perseus"]:.1f}, Hydra I {pg["Hydra I"]:.1f});  '
          f'whole M/L_V {mw:.2f}, chi2 {cw:.1f} (Coma {pw["Coma"]:.1f}, Perseus {pw["Perseus"]:.1f}, Hydra I {pw["Hydra I"]:.1f});  difference {cw - cg:+.1f}')
    for ml_fixed in (1.5, 2.0, 3.0):
        j = int(np.argmin(abs(mls - ml_fixed)))
        for f in (0.0, 0.1):
            e = np.hypot(erru, f * sigu)
            tg = ((sigu - predu['g'][j]) / e) ** 2
            tw = ((sigu - predu['w'][j]) / e) ** 2
            per = '; '.join(f"{cl} {float(np.sum(tw[[g['cl'] == cl for g in ug]]) - np.sum(tg[[g['cl'] == cl for g in ug]])):+.1f}"
                            for cl in ('Coma', 'Perseus', 'Hydra I'))
            P(f'   at M/L_V = {mls[j]:.2f}, floor {int(f * 100)}%: gathered {float(np.sum(tg)):.1f}, whole {float(np.sum(tw)):.1f}, '
              f'difference {float(np.sum(tw) - np.sum(tg)):+.1f} (by cluster, whole minus gathered: {per})')

    with open(OUTFILE, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
