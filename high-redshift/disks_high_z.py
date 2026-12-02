"""The shared parts of the tests of the law on disks at redshift 0.5 to 2.5: the law at the working pair, the mass
models of a disk with a bulge, and the readers of the four published tables.

RESULTS SUPPORTED
  None by itself. frozen_scale.py, frozen_scale_below_threshold.py and fractions_and_velocities.py import it for
  Paper I, Sect. 4.3.

WHAT IT HOLDS
  The law at the working pair of Papers I and II, a free volume of 0.19 and a scale a0 = 0.976e-10 m/s^2:
  nu = 1 + delta / (exp(lambda X) - 1) with lambda = ln(1 + delta), solved for the total field X = g/a0 at a given
  Newtonian field Y = g_N/a0 = X / nu by bisection in log X.
  The baryons at radius R (kpc): an exponential disk of scale R_d = R_e/1.68, either Freeman's thin disk or an oblate
  exponential spheroid of axis ratio 0.25 seen face-on (the thick disk), plus a Hernquist bulge of scale 0.1 R_e.
  The stellar-to-halo relation of Moster, Naab and White (2013), inverted for the halo mass M200c.
  The readers of Table B1 of Nestor Shachar et al. (2023), RC100; of Tables 1 and 3 of the MSA-3D paper; of Table 3 of
  the VizieR release of Ubler et al. (2017); and of Table 5 of the KMOS3D release of Wisnioski et al. (2019).

INPUTS
  The data folder given to the scripts, with the subfolders of data/README.md:
  nestorshachar2023-rc100-journal-tables-2026-11-07/tableB1_as_pasted.tsv, msa3d-2026/html_2606.27853v1.html,
  ubler2017-kmos3d-tfr/vizier_J_ApJ_842_121_table3.tsv and wisnioski2019-kmos3d/table5.tsv.
  Needs numpy and scipy, and astropy for the angular scale of the KMOS3D radii.
"""
import csv
import html as _html
import math
import os
import re

import numpy as np
from scipy import special

DELTA, A0 = 0.19, 0.976e-10                       # the working pair of Papers I and II (m/s^2 for a0)
LAM = math.log1p(DELTA)
KPC = 3.0856775814913673e19                       # m
G_KPC = 4.30091e-6                                # kpc (km/s)^2 / Msun
CONV = 1.0e6 / KPC                                # (km/s)^2/kpc -> m/s^2
RD_OVER_RE = 1.0 / 1.68                           # exponential disk
BULGE_A = 0.1                                     # Hernquist scale over R_e
Q0_THICK = 0.25                                   # intrinsic axis ratio of the thick disk
H0_OBS, OM_OBS = 70.0, 0.30                       # the cosmology of the KMOS3D catalogue's radii
DATA = 'data'                                     # set by the scripts


def path(*parts):
    return os.path.join(DATA, *parts)


# ----------------------------------------------------------------------------------------------
# the law
# ----------------------------------------------------------------------------------------------
def nu_of_y(y, delta=DELTA):
    """The boost at the Newtonian field y = g_N/a0, by bisection in the total field X: Y = X/nu."""
    y = np.atleast_1d(np.asarray(y, float))
    lam = math.log1p(delta)
    lo = np.full_like(y, -40.0)
    hi = np.full_like(y, 12.0)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        X = np.exp(mid)
        f = X / (1.0 + delta / np.expm1(np.minimum(lam * X, 700.0))) - y
        hi = np.where(f > 0, mid, hi)
        lo = np.where(f > 0, lo, mid)
    X = np.exp(0.5 * (lo + hi))
    return 1.0 + delta / np.expm1(np.minimum(lam * X, 700.0))


def law_nu(v2b, R):
    """The boost at radius R (kpc) for the baryons' V^2 (km/s)^2 there."""
    gN = np.maximum(np.asarray(v2b, float), 1e-12) / np.asarray(R, float) * CONV
    return nu_of_y(gN / A0).reshape(np.shape(gN))


# ----------------------------------------------------------------------------------------------
# the mass models
# ----------------------------------------------------------------------------------------------
def v2_disk(R, Md, Rd):
    """Freeman's thin exponential disk, V^2 in (km/s)^2 at R (kpc)."""
    y = np.asarray(R, float) / (2.0 * Rd)
    b = special.i0e(y) * special.k0e(y) - special.i1e(y) * special.k1e(y)
    return 2.0 * G_KPC * Md / Rd * y * y * b


def v2_bulge(R, Mb, a):
    R = np.asarray(R, float)
    return G_KPC * Mb * R / (R + a) ** 2


_THICK = {}


def _thick_table(q0=Q0_THICK):
    """F(x) of an oblate exponential spheroid seen face-on as an exponential disk of scale R_d, axis ratio q0
    (Noordermeer 2008; Binney and Tremaine Eq. 2.132): V^2(R) = (G M_d / R_d) F(R/R_d),
    F(x) = (2/pi) int_0^x K0(u) u^2 / sqrt(x^2 - e^2 u^2) du, e^2 = 1 - q0^2. The thin limit is Freeman's."""
    if q0 in _THICK:
        return _THICK[q0]
    from scipy.integrate import quad
    e = math.sqrt(1.0 - q0 * q0)
    xs = np.geomspace(1e-3, 60.0, 320)
    F = np.array([2.0 / math.pi * quad(lambda u: special.k0(u) * u * u / math.sqrt(x * x - e * e * u * u), 0.0, x,
                                       limit=400)[0] for x in xs])
    _THICK[q0] = (np.log(xs), np.log(F))
    return _THICK[q0]


def v2_disk_thick(R, Md, Rd, q0=Q0_THICK):
    lx, lF = _thick_table(q0)
    x = np.asarray(R, float) / np.asarray(Rd, float)
    F = np.where(x < 60.0, np.exp(np.interp(np.log(np.maximum(x, 1e-3)), lx, lF)), 1.0 / np.maximum(x, 1e-3))
    return G_KPC * np.asarray(Md, float) / np.asarray(Rd, float) * F


def vb2_model(model, logMbar, BT, Re, R=None):
    """V_b^2 (km/s)^2 at R (default R_e): 'thin' (Freeman) or 'thick' (q0 = 0.25), plus the bulge."""
    R = Re if R is None else R
    Mbar = 10 ** np.asarray(logMbar, float)
    Re = np.asarray(Re, float)
    if model == 'thin':
        vd = v2_disk(R, Mbar * (1.0 - BT), Re * RD_OVER_RE)
    else:
        vd = v2_disk_thick(R, Mbar * (1.0 - BT), Re * RD_OVER_RE)
    return vd + v2_bulge(R, Mbar * BT, BULGE_A * Re)


# ----------------------------------------------------------------------------------------------
# the stellar-to-halo relation
# ----------------------------------------------------------------------------------------------
def moster_mstar(Mh, z):
    """Moster, Naab and White (2013), the stellar mass of a halo of M200c Mh (Msun) at redshift z."""
    a = z / (1.0 + z)
    M1 = 10 ** (11.590 + 1.195 * a)
    N = 0.0351 - 0.0247 * a
    beta = 1.376 - 0.826 * a
    gamma = 0.608 + 0.329 * a
    return 2.0 * N * Mh / ((Mh / M1) ** (-beta) + (Mh / M1) ** gamma)


def moster_halo(mstar, z):
    """The relation inverted: the halo mass M200c (Msun) of a stellar mass."""
    lo, hi = 9.0, 16.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if moster_mstar(10 ** mid, z) > mstar:
            hi = mid
        else:
            lo = mid
    return 10 ** (0.5 * (lo + hi))


# ----------------------------------------------------------------------------------------------
# the tables
# ----------------------------------------------------------------------------------------------
RC100_COLS = ['n', 'galaxy', 'z', 'fwhm', 'tint', 'dsfr', 'logMstar', 'logMbar', 'e_logMbar', 'logMbulge', 'e_logMbulge',
              'Re', 'e_Re', 'fDM', 'e_fDM', 'Vc', 'e_Vc', 'sigma0', 'e_sigma0', 'logMvir', 'logSigSFR', 'logSigDM']


def parse_rc100_journal():
    """Table B1 of the RC100 article, tab-separated as copied from the article page: cells 'value (error)'."""
    out = []
    with open(path('nestorshachar2023-rc100-journal-tables-2026-11-07', 'tableB1_as_pasted.tsv'), encoding='utf-8') as f:
        for line in f:
            c = line.rstrip('\n').split('\t')
            if not re.fullmatch(r'\d+', c[0]):
                continue
            vals = [c[0], c[1].strip()]
            for cell in c[2:16]:
                m = re.fullmatch(r'\s*(-?[\d.]+)\s*(?:\(\s*(-?[\d.]+)\s*\))?\s*', cell)
                if not m:
                    raise ValueError(f'RC100 Table B1 row {c[0]}: unreadable cell {cell!r}')
                vals.append(m.group(1))
                if m.group(2) is not None:
                    vals.append(m.group(2))
            if len(vals) != len(RC100_COLS):
                raise ValueError(f'RC100 Table B1 row {c[0]}: {len(vals)} fields')
            d = {k: (v if k == 'galaxy' else float(v)) for k, v in zip(RC100_COLS, vals)}
            d['n'] = int(d['n'])
            out.append(d)
    return out


def _isnum(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def _pm(cell):
    """A cell 'x - a + b' or 'x + b - a' (minus first or plus first, '⋯' for missing): (x, a, b)."""
    s = cell.replace('†', '').replace('‡', '').strip()
    m = re.match(r'([\d.]+)', s)
    if not m:
        return None, None, None
    x = float(m.group(1))
    mi = re.search(r'−\s*([\d.]+|⋯)', s)
    pl = re.search(r'\+\s*([\d.]+|⋯)', s)
    f = lambda q: None if (q is None or q.group(1) == '⋯') else float(q.group(1))
    return x, f(mi), f(pl)


def parse_msa3d():
    """Tables 1 and 3 of the MSA-3D paper (arXiv:2606.27853v1, HTML): redshift, sample, R_e, sigma0, V_rot and f_DM at
    R_e, with V_c(R_e)^2 = V_rot^2 + 2 sigma0^2 R/R_d at R = R_e, R_d = R_e/1.678 (their Eq. 4)."""
    with open(path('msa3d-2026', 'html_2606.27853v1.html'), encoding='utf-8', errors='replace') as f:
        t = f.read()

    def clean(s):
        s = re.sub(r'<annotation[^>]*>.*?</annotation>', '', s, flags=re.S)
        return re.sub(r'\s+', ' ', _html.unescape(re.sub(r'<[^>]+>', ' ', s))).strip()
    tabs = re.findall(r'<figure[^>]*class="ltx_table"[^>]*>(.*?)</figure>', t, re.S)
    rows_of = []
    for tb in tabs:
        rr = []
        for r in re.findall(r'<tr[^>]*>(.*?)</tr>', tb, re.S):
            rr.append([clean(c) for c in re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>', r, re.S)])
        rows_of.append(rr)
    t1 = {}
    sample = None
    for c in rows_of[0]:
        if len(c) == 1 and 'sample' in c[0]:
            sample = 'golden' if 'Golden' in c[0] else 'good'
        if len(c) == 7 and re.match(r'\d+', c[0]) and _isnum(c[1]):
            gid = re.match(r'(\d+)', c[0]).group(1)
            t1[gid] = dict(id=gid, sample=sample, z=float(c[1]))
    out = []
    for c in rows_of[2]:
        if len(c) == 11 and re.match(r'\d+', c[0]) and _isnum(c[1]):
            gid = re.match(r'(\d+)', c[0]).group(1)
            d = dict(t1[gid])
            Re, _, _ = _pm(c[4])
            s0, _, _ = _pm(c[5])
            V, _, _ = _pm(c[6])
            f, _, _ = _pm(c[8])
            d.update(Re=Re, sigma0=s0, Vrot=V, fDM=f, Vc=math.sqrt(V * V + 2.0 * 1.678 * s0 * s0))
            out.append(d)
    return out


def parse_ubler():
    """Table 3 of the VizieR release of Ubler et al. (2017), J/ApJ/842/121: redshift, log M*, log M_bar, v_circ,max."""
    rows = []
    with open(path('ubler2017-kmos3d-tfr', 'vizier_J_ApJ_842_121_table3.tsv'), encoding='utf-8') as f:
        for ln in f:
            if ln.startswith('#') or not ln.strip():
                continue
            c = ln.rstrip('\n').split('\t')
            if len(c) < 7 or not c[0].strip().isdigit():
                continue
            rows.append(dict(seq=int(c[1]), z=float(c[2]), logMstar=float(c[3]), logMbar=float(c[4]), Vc=float(c[5])))
    return rows


def _num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float('nan')


def parse_kmos3d():
    """Table 5 of the KMOS3D release of Wisnioski et al. (2019), J/ApJ/886/124: ID, redshift, log M* and the H-band
    effective radius (arcsec)."""
    rows, hdr = [], None
    with open(path('wisnioski2019-kmos3d', 'table5.tsv'), encoding='utf-8') as f:
        for ln in f:
            if ln.startswith('#') or not ln.strip():
                continue
            c = [x.strip() for x in ln.rstrip('\n').split('\t')]
            if hdr is None:
                hdr = c
                continue
            if not c[0] or c[0].startswith('-'):
                continue
            r = dict(zip(hdr, c))
            rows.append(dict(ID=r['ID'], z=_num(r['z']), m=_num(r['M*']), reh=_num(r['ReffH'])))
    return rows


def kpc_per_arcsec(z):
    """Proper kpc per arcsec in the catalogue's cosmology (flat, Omega_m = 0.3, H0 = 70 km/s/Mpc)."""
    import warnings
    warnings.filterwarnings('ignore')
    from astropy.cosmology import FlatLambdaCDM
    return float(FlatLambdaCDM(H0=H0_OBS, Om0=OM_OBS).kpc_proper_per_arcmin(z).value) / 60.0


def match_ubler_kmos3d(ub, k3d):
    """Ubler et al. release no survey IDs, so each galaxy is matched to the KMOS3D catalogue on the measured redshift and
    log M*. Pairs within |dz| <= 0.002 and |dlogM*| <= 0.10 dex are ranked by d = sqrt((dz/0.001)^2 + (dlogM*/0.02)^2)
    and assigned one to one, best first. A match is ambiguous when another candidate lies within 1 in d or two Ubler
    galaxies share z and M*."""
    pairs = []
    for u in ub:
        for k in k3d:
            if not math.isfinite(k['z']) or not math.isfinite(k['m']):
                continue
            dz, dm = k['z'] - u['z'], k['m'] - u['logMstar']
            if abs(dz) <= 0.002 and abs(dm) <= 0.10:
                pairs.append((math.hypot(dz / 0.001, dm / 0.02), u['seq'], k['ID'], dz, dm))
    pairs.sort()
    used_u, used_k, match = set(), set(), {}
    for d, s, kid, dz, dm in pairs:
        if s in used_u or kid in used_k:
            continue
        used_u.add(s)
        used_k.add(kid)
        cands = sorted(p[0] for p in pairs if p[1] == s)
        twins = [u['seq'] for u in ub if u['seq'] != s and abs(u['z'] - next(x['z'] for x in ub if x['seq'] == s)) < 1e-9
                 and abs(u['logMstar'] - next(x['logMstar'] for x in ub if x['seq'] == s)) < 1e-9]
        amb = (len(cands) > 1 and cands[1] - cands[0] < 1.0) or bool(twins)
        match[s] = dict(id=kid, ambiguous=amb)
    return match
