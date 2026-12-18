r"""The halo model of the web with the bodies' boosted masses in their own ambient field, solved to a fixed point
(Paper II §4.2 and Appendix A).

Every bound system of the web is a body that holds its baryons, boosted by the law in the ambient field of the web,
out to a radius at which the boost ends. The script builds the bodies, tabulates their boosted profiles on a grid of
ambient fields, sums them into a halo model of the lensing power, solves for the ambient field that the bodies
themselves produce, and computes the web's lensing against Planck 2018, ACT DR6 and the KiDS-1000 shear. Run directly
it makes the run 'base' (runs.py): the law on the baryons of every body, without end, held beyond its binding radius
(Paper II Eq. 8) or ended there, with the field of the whole effective power in the drive. The scripts of web/ change
the bodies' profiles and the drive and make the other runs.

Stages.
1. The bodies. At 16 redshifts from 0 to 3, the mass function of Tinker et al. (2008, ApJ 688, 709) at 200 times the
   critical density (Delta_m = 200/Omega_m(z), their Table 2 interpolated in log Delta, with its redshift evolution)
   over M200c = 1e9 to 1e15.5 Msun, from the linear power of the Planck 2018 fit (law_common.LinearPower.sigma); the
   halo bias of Tinker et al. (2010) at the same Delta. Stars from Moster, Naab and White (2013): the central's in a
   Hernquist sphere of scale R50/1.815 with R50 of Shen et al. (2003, late types) times (1+z)^-0.75 (van der Wel et al.
   2014), and the satellites' at their infall masses from the unevolved subhalo mass function of Jiang and van den
   Bosch (2016, Table 1), in the host's NFW shape. Cold gas 0.0006/0.0027 of the stars (the inventory of Fukugita and
   Peebles 2004, law_common.OMEGA_COLD_GAS and OMEGA_STARS) in a Hernquist sphere of three times the stellar scale.
   Hot gas in halos above 1e13 Msun from f_gas,500 = 0.1 h70^-1.5 10^-0.122 (M500 h70 / 5e13 Msun)^0.16 (Lovisari, Reiprich and
   Schellenberger 2015, A&A 573, A118, Table 4, Y|X, groups and HIFLUGCS), in a beta model with beta = 2/3 and core
   0.1 r500, truncated at r200, with M500 from the NFW halo of Duffy et al. (2008); the baryons of a body are capped at
   Omega_b/Omega_m of its M200c. The Sheth and Tormen (1999) mass function is computed beside it as a check of the
   normalization.
2. The bodies' fields under the law. On a grid of ambient fields e (EGRID, in a_MOND = 1.2e-10 m/s^2), for every mass
   and redshift: the Newtonian field of the baryons, the field boosted with e in the drive
   (law_common.internal_boost_unboosted_external), the effective mass M_eff = g r^2/G, the binding radius of that
   profile at the rate H(z) (binding.binding_radius), and the profile in three forms: the boost without end, the
   boosted mass held beyond the binding radius ('continuous'), and the boost ended there ('point-wise', binding.end_boost,
   with the body's baryons as the Newtonian mass). The transform of each profile, u(k) = int j0(k r) dM, is exact for a
   piecewise-constant dM/dr: the sum over shells of (dM/dr)(Si(k r2) - Si(k r1))/k.
3. The effective lensing power. The halo model of a reading is
       P_hm,law = [f_d A T(k) + f_b + F(k)]^2 P_lin + Q(k),
   with f_d = 1 - f_b, f_b = Omega_b/Omega_m, T the cap's transfer of Paper II Eq. (10), A the pattern's amplitude,
   F(k) = int n b (u_eff - u_b) dM / rho_m the bodies' phantom mass weighted by bias and profile, and
   Q(k) = int n u_eff^2 dM / rho_m^2 the one-halo term of the bodies' whole effective profiles (baryons and phantom),
   all relative to rho_m = Omega_m rho_crit of the Planck 2018 background. The dark sessile mass holds its capped linear
   pattern only, and the baryons enter the two-halo term as f_b with no profile. The standard halo model is the same
   code with the standard matter in NFW halos at 200c and no pattern: P_hm,std = I^2 P_lin + S, with I(k) the two-halo
   amplitude (the mass below 1e9 Msun at unit bias) and S the one-halo term. The validation: P_hm,std - P_lin against
   the template's P_nl - P_lin at z = 0.3 and k = 0.3 to 3 h/Mpc, which must agree within a factor of 2.5; it gives 0.43
   to 0.89 (Paper II Appendix A).
   The default construction. The halo model is not used directly: it corrects a reference,
       P_law(k, z) = P_ref(k, z) x P_hm,law(k, z) / D(k, z),
   with P_ref = comp^2 P_lin + max(P_nl - P_lin, 0) on each grid of samples.Web, comp = f_b + f_d A T, the pattern's
   linear power and the standard nonlinear excess for the bound systems, and D = comp^2 P_lin + (P_hm,std - P_lin), its
   halo-model analog, so that the halo model's own shortfall cancels. With every body given its standard NFW halo the
   correction is 1 to about 1 percent at k up to 10 h/Mpc (the identity test). Two other constructions are computed beside it
   (Appendix A): the ratio to the standard halo model's own power, D = P_hm,std (prefix 'lit:'), and the direct halo
   model at 200 times the mean density, with no ratio (prefix 'm200:').
   The readings: the law on every body, with no end, held beyond the binding radius or ended there ('none',
   'continuous', 'point-wise'); the law on the bodies below a mass threshold in M200c (1e13, and 10^12.5 and 10^13.5)
   and standard NFW halos above it ('gal<threshold>:<form>'; the standard bodies enter the two-halo term as u - 1,
   since their mass is already in the linear pattern); standard halos on every body ('std-bodies', the identity test);
   and the pattern alone with no bodies ('faults').
3a. The phantom mass by slices of M200c (below 1e12, 1e12 to 1e13, above 1e13), net and within the binding radius, with
   its bias-weighted large-scale content, at the field of sessile mass, 0.0100 a_MOND (law_common.E_WHOLE_FIELD), and at
   the fixed point in stage 4.
3b. The cluster outskirts: bodies of 1e13 and 1e14 Msun of baryons at z = 0.2, the law's enclosed effective mass at 1,
   2, 5 and 10 Mpc in each form, against the standard enclosed mass, the NFW halo at M_b/f_b (and at the body's
   M200c) plus the two-halo term from the linear power and the Tinker bias.
3c. The readings with the mass threshold, at the field of sessile mass.
3m. The tables at 200m of the direct halo model: the same bodies weighted by the Tinker 2008 function at 200m (each
   M200c mapped to its M200m through its NFW profile), and the standard halo model at 200m.
4. The fixed point of the ambient field. The field a body sits in is the rms Newtonian-equivalent acceleration of the
   effective density field, e(z) = (3/2) Omega_m H0^2 (1+z)^2 [int P_eff(k, z) exp(-k^2 R^2) dk / 2 pi^2]^(1/2), where
   the two-halo term gives the field of the correlated neighbours and the one-halo term, for a Poisson population, that
   of the uncorrelated ones. R is calibrated so that the pattern alone, comp^2 P_lin, gives the field of sessile mass,
   0.0100 a_MOND, at redshift 0.25. The power in the operator is the reading's own, P_law. The bodies' tables are
   interpolated in log e, and e(z) is iterated at every redshift until it changes by less than 0.1 percent. The bodies
   sit in one field per redshift; the prefix 'spread:' evaluates them at 0.724 of it, the harmonic mean of a Maxwell
   distribution over its rms, which the population's phantom follows in the deep regime.
5. The web. The effective power on the two grids of samples.Web, and Web.stats against Planck 2018, ACT DR6 and the
   shear, for the reference and every reading at its fixed point, with the reference above z = 3 and the field of
   sessile mass as variants; then the fixed-point field at the lenses' redshift against the ceilings of Paper II §3.1,
   0.024 a_MOND (flat to 300 kpc) and 0.011 a_MOND (flat to 1 Mpc).

Assumptions beyond the reference: the bodies are host halos, each one body with its central's and its satellites'
baryons (a satellite inside a host sits in the host's field, far above the ambient one, so its own phantom is small);
bodies sit in one mean field per redshift; above z = 3 the correction factor holds its z = 3 value (a variant sets it
to 1); the halo model has no exclusion and no transition smoothing. The standard relations (mass function, bias,
Moster, Duffy, Shen, Lovisari) are inputs.

The grid of ambient fields. EGRID holds 21 fields from 0.002 to 0.4 a_MOND. Under the rule's drive, the drive on the
field of gathered mass, the bodies give an ambient field of 0.00003 to 0.00005 a_MOND, below that grid; a script that
computes under that drive calls extend_ambient_grid() before stage 2, which extends the grid downward at the same
logarithmic step to 1e-5 a_MOND, 20 fields more, and keeps the 21 fields bit for bit as its last points (EGRID_OFFSET
is the index of the first of them). A run's stage 2 stores the grid on which it was made ('egrid' in stage2.npz), and
use_run, which the module calls on import for the run RUN_NAME, takes EGRID from it.

The stages' files key each reading as '<reading>|0.5' (KEY). The suffix is a fixed label, the comoving cutoff in h/Mpc
of the windowed pattern that Paper II §4.3 tests, on which none of these computations depend. Other keys of the files:
'reach' and 'mreach' (stage 2) hold the binding radius and the boosted mass within it, and 'om_reach' and 'bw_reach'
(stage 3) the phantom mass within it; in stage 5, 'record' holds the standard model ('LCDM'), the pattern alone
('faults') and the reference ('restored_1'), and the suffixes '|above-z3-record' and '|record-field' mark a reading with
the reference above z = 3 and at the field of sessile mass.

Inputs, under the data folder given as the first argument (default data/ at the repository root): those of
samples.Web (planck2018-lensing/, act-dr6/v1.2/, kids1000/xipm_k1000.fits).
Outputs, in the run folder runs/<run>/halos/ (RUN_NAME, default base): the stages in checkpoints/, progress.log and
status.json, and halo_model-results.txt, written from the stages after every run.
Commands, from the repository root:
    python -I -B common/halo_model.py data --workers 8      the run base, about 25 minutes on 8 workers, most of it stage 2
    python -I -B common/halo_model.py data --report         the results file from the stored stages, a few seconds
Options: --resume skips every stage whose checkpoint exists; --stage N runs one stage (1, 2, 3, 3a, 3b, 3c, 3m, 4 or 5)
from the stages before it; --workers N sets the pool of stage 2 (default 8). Needs numpy, scipy, astropy and camb.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
from scipy import special
from scipy.optimize import brentq

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import law_common as lc  # noqa: E402
import galaxies as gal  # noqa: E402
import binding as bnd  # noqa: E402
import runs  # noqa: E402

DATA = gal.DATA


H = lc.H_PLANCK
OM, OB, FB = lc.OM, lc.OB, lc.FB
FF = 1.0 - FB                                 # the dark sessile mass's share of the matter
RHO_C = lc.RHO_CRIT0_H2                       # (Msun/h) / (Mpc/h)^3, comoving
RHO_M = OM * RHO_C
ZTAB = np.array([0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0])
LOGM = np.round(np.arange(9.0, 15.5001, 0.1), 2)           # log10 M200c / Msun
EGRID = np.geomspace(0.002, 0.4, 21)                       # ambient field, a_MOND
EGRID_OFFSET = 0                                           # index of the first of the 21 fields in EGRID


def extend_ambient_grid(lowest=1e-5):
    """Extend EGRID below 0.002 a_MOND at its logarithmic step down to the field lowest (a_MOND); the 21 fields stay,
    bit for bit, its last points."""
    global EGRID, EGRID_OFFSET
    base = np.geomspace(0.002, 0.4, 21)
    step = math.log(base[1] / base[0])
    EGRID_OFFSET = int(math.ceil(math.log(base[0] / float(lowest)) / step - 1e-9))
    assert EGRID_OFFSET > 0, f'{lowest} does not lie below 0.002 a_MOND'
    EGRID = np.concatenate([base[0] * np.exp(-step * np.arange(EGRID_OFFSET, 0, -1)), base])


def use_run(name=None):
    """Point the stages, the progress files and the results file at the halos stage of the run name (RUN_NAME when
    none is given). If the run's stage 2 exists, EGRID becomes the grid of ambient fields on which it was made."""
    global RUN, CK, RESULTS, TABLES3, VALID3, TABLES3M, EGRID, EGRID_OFFSET
    RUN = runs.folder('halos', name)
    CK = runs.checkpoints('halos', name)
    RESULTS = os.path.join(RUN, 'halo_model-results.txt')
    TABLES3 = os.path.join(CK, 'stage3_tables.npz')
    VALID3 = os.path.join(CK, 'stage3_validation.json')
    TABLES3M = os.path.join(CK, 'stage3m_tables.npz')
    p = os.path.join(CK, 'stage2.npz')
    if os.path.exists(p):
        with np.load(p, allow_pickle=False) as d:
            EGRID = d['egrid']
        EGRID_OFFSET = EGRID.size - 21


use_run()

KTAB = np.geomspace(1e-4, 100.0, 141)                      # h/Mpc, comoving
KOP = np.geomspace(1e-4, 50.0, 4000)                       # h/Mpc, the field operator's grid
RGRID = np.geomspace(1e-4, 500.0, 1200)                    # Mpc, physical
MODES = ('none', 'continuous', 'point-wise')               # the boost without end, held beyond the binding radius, ended there
E_AMB = lc.E_WHOLE_FIELD                                   # a_MOND, the field of sessile mass at the lenses, 0.0100
Z_CAL = 0.25
Z_LENS = gal.Z_LENS
KEY = '0.5'                                                # the fixed suffix of the stages' keys
A_REC = lc.A_PATTERN                                       # the pattern's amplitude, 1
CEIL = (0.024, 0.011)
F_COLD = lc.OMEGA_COLD_GAS / lc.OMEGA_STARS
M_HOT = 1e13
DELTA_C = 1.686
REPORT_Z = (0.0, 0.3, 1.0)
VALID_FACTOR = 2.5           # the validation of stage 3: the standard halo model's excess within this factor of the template's
THRESHOLDS = (12.5, 13.0, 13.5)
SLICES = (('below 1e12', None, 12.0), ('1e12 to 1e13', 12.0, 13.0), ('above 1e13', 13.0, None))
SPREAD = 1.2533141 / math.sqrt(3.0)   # <1/e>^-1 over the rms for a Maxwell distribution of the field


def zi(z):
    return int(np.argmin(np.abs(ZTAB - z)))


# Tinker et al. (2008) Table 2: Delta_m -> (A, a, b, c)
T08 = {200: (0.186, 1.47, 2.57, 1.19), 300: (0.200, 1.52, 2.25, 1.27), 400: (0.212, 1.56, 2.05, 1.34),
       600: (0.218, 1.61, 1.87, 1.45), 800: (0.248, 1.87, 1.59, 1.58), 1200: (0.255, 2.13, 1.51, 1.80),
       1600: (0.260, 2.30, 1.46, 1.97), 2400: (0.260, 2.53, 1.44, 2.24), 3200: (0.260, 2.66, 1.41, 2.44)}

STAGES = {'1': 'The bodies: mass function, stars, cold and hot gas at 16 redshifts; the stellar density and the halo content',
          '2': "The bodies' fields under the law on the grid of ambient fields: boosted profiles, binding radii, the three forms, transforms (pool)",
          '3': 'The halo-model tables of every reading and the standard halo model; validation against P_nl - P_lin at z = 0.3 within 2.5; the identity test',
          '3a': 'The phantom mass by halo mass at the field of sessile mass',
          '3b': 'The cluster outskirts, the law against the standard enclosed mass at 1 to 10 Mpc',
          '3c': 'The readings with the mass threshold (law below 1e13, 10^12.5, 10^13.5; standard halos above)',
          '3m': 'The tables at 200m of the direct halo model',
          '4': 'The fixed point of the ambient field for every reading, A = 1',
          '5': 'The web: Planck, ACT and KiDS-1000 shear for every reading; the ambient-field condition'}


# ----------------------------------------------------------------------------------------------
# progress and status
# ----------------------------------------------------------------------------------------------
def now():
    return time.strftime('%Y-%m-%d %H:%M')


def log(msg):
    os.makedirs(RUN, exist_ok=True)
    with open(os.path.join(RUN, 'progress.log'), 'a', encoding='utf-8') as f:
        f.write(f'{now()}  {msg}\n')
    print(f'[{now()}] {msg}', flush=True)


def status(stage, state, note):
    with open(os.path.join(RUN, 'status.json'), 'w', encoding='utf-8') as f:
        json.dump({'stage': stage, 'state': state, 'updated': now(), 'note': note}, f)


def ck_path(n, ext='npz'):
    return os.path.join(CK, f'stage{n}.{ext}')


def save_npz(path, **kw):
    tmp = path + '.tmp.npz'
    np.savez_compressed(tmp, **kw)
    os.replace(tmp, path)


def save_json(path, obj):
    tmp = path + '.tmp'
    lc.dump(tmp, obj)
    os.replace(tmp, path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


# ----------------------------------------------------------------------------------------------
# halo relations
# ----------------------------------------------------------------------------------------------
def omega_m_z(z):
    a = OM * (1.0 + z) ** 3
    return a / (a + 1.0 - OM)


def tinker08_f(sigma, z, delta_m):
    ld = np.log10(np.array(list(T08), float))
    vals = np.array(list(T08.values()))
    x = math.log10(delta_m)
    A0, a0, b0, c = (float(np.interp(x, ld, vals[:, i])) for i in range(4))
    alpha = 10 ** (-(0.75 / math.log10(delta_m / 75.0)) ** 1.2)
    A = A0 * (1.0 + z) ** -0.14
    a = a0 * (1.0 + z) ** -0.06
    b = b0 * (1.0 + z) ** -alpha
    return A * ((sigma / b) ** -a + 1.0) * np.exp(-c / sigma ** 2)


def st_f(sigma):
    A, a, p = 0.3222, 0.707, 0.3
    nu = DELTA_C / np.asarray(sigma)
    return A * math.sqrt(2.0 * a / math.pi) * (1.0 + (a * nu * nu) ** -p) * nu * np.exp(-a * nu * nu / 2.0)


def shen_r50(mstar):
    """Shen et al. (2003) late types: R50 = 0.1 M^0.14 (1 + M/3.98e10)^0.25 kpc."""
    return 0.1 * mstar ** 0.14 * (1.0 + mstar / 3.98e10) ** (0.39 - 0.14)


def satellite_mstar(M, z):
    """Stars of the satellites of a host of mass M (Msun): the unevolved subhalo mass function of all orders of Jiang
    and van den Bosch (2016, MNRAS 458, 2848, Table 1), dN/dln psi = 0.22 psi^-0.91 exp(-6 psi^3), psi = m_acc/M,
    populated with Moster's relation at the subhalo's infall mass, as Moster et al. (2013) populate satellites. The
    infall redshift is taken as the host's and stripping is neglected."""
    lpsi = np.linspace(math.log(1e-7), 0.0, 400)
    psi = np.exp(lpsi)
    dn = 0.22 * psi ** -0.91 * np.exp(-6.0 * psi ** 3)
    M = np.atleast_1d(M)
    return np.array([float(np.trapezoid(dn * lc.moster_mstar(psi * m, z), lpsi)) for m in M])


def f_gas500(M500):
    h70 = H / 0.70
    return 0.1 * h70 ** -1.5 * 10 ** -0.122 * (M500 * h70 / 5e13) ** 0.16


def m500_of(M200, z):
    r200, c, rs = lc.nfw_params(M200, z, h=H, om=OM)
    rc = lc.rho_crit_phys(z, h=H, om=OM)
    m = lambda x: math.log1p(x) - x / (1.0 + x)
    f = lambda r: M200 * m(r / rs) / m(c) - 500.0 * rc * 4.0 / 3.0 * math.pi * r ** 3
    r500 = brentq(f, 0.05 * r200, r200)
    return M200 * m(r500 / rs) / m(c), r500, r200, c


class _LP(lc.LinearPower):
    """law_common.LinearPower on a shared template (one CAMB run for every redshift)."""

    def __init__(self, tpl, z):
        self.z = z
        self.tpl = tpl
        self.k = np.geomspace(1e-4, 4e2, 6000)
        self.P = tpl.P(np.full_like(self.k, z), self.k, nonlinear=False)
        self.h = tpl.h


def baryon_mass(r, b):
    """Enclosed baryonic mass (Msun) of every body on the radii r (Mpc, physical): the central's Hernquist stars and
    cold gas, the satellites' stars and cold gas in the host's NFW shape, and the beta-model hot gas, all truncated
    at r200 except the central."""
    rr = r[None, :]
    Ms = b['mstar'][:, None] * rr ** 2 / (rr + b['a_star'][:, None]) ** 2
    Mc = b['mcold'][:, None] * rr ** 2 / (rr + 3.0 * b['a_star'][:, None]) ** 2
    c = b['c200'][:, None]
    y = np.minimum(rr, b['r200'][:, None]) * c / b['r200'][:, None]
    Msat = b['msat'][:, None] * (1.0 + F_COLD) * (np.log1p(y) - y / (1.0 + y)) / (np.log1p(c) - c / (1.0 + c))
    x = np.minimum(rr, b['r200'][:, None]) / b['rc_gas'][:, None]
    Mg = b['gas_norm'][:, None] * (x - np.arctan(x))
    return Ms + Mc + Msat + Mg


def transform_matrix(z):
    """D[k, i] = (Si(k r_{i+1}) - Si(k r_i)) / (k (r_{i+1} - r_i)), physical k from KTAB (h/Mpc comoving)."""
    kp = KTAB * H * (1.0 + z)
    S = special.sici(np.outer(kp, RGRID))[0] / kp[:, None]
    return np.diff(S, axis=1) / np.diff(RGRID)[None, :]


def transform(M, D):
    """u(k) = int j0(k r) dM for enclosed masses M[..., r] (dM/dr constant on each shell, the inner mass a point)."""
    return M[..., :1] + np.diff(M, axis=-1) @ D.T


# ----------------------------------------------------------------------------------------------
# stage 1: the bodies
# ----------------------------------------------------------------------------------------------
def stage1(args):
    import lensing_common as lens
    tpl = lens.Template(zs=np.unique(np.concatenate([ZTAB, [0.05]])), kmax=50.0)
    nz, nm = ZTAB.size, LOGM.size
    M = 10 ** LOGM                                      # Msun
    Mh = M * H                                          # Msun/h
    R = (3.0 * Mh / (4.0 * math.pi * RHO_M)) ** (1.0 / 3.0)
    out = {k: np.zeros((nz, nm)) for k in ('sigma', 'dlns', 'n_t08', 'n_st', 'bias', 'mstar', 'mcold', 'msat', 'mgas500', 'mgas',
                                             'm500', 'r500', 'r200', 'c200', 'a_star', 'rc_gas', 'gas_norm', 'mbar')}
    Plin = np.zeros((nz, KTAB.size))
    Pnl = np.zeros((nz, KTAB.size))
    Plin_op = np.zeros((nz, KOP.size))
    content = {}
    for iz, z in enumerate(ZTAB):
        lp = _LP(tpl, z)
        s = np.array([lp.sigma(x) for x in R])
        sp = np.array([lp.sigma(x * 10 ** (0.01 / 3.0)) for x in R])
        sm = np.array([lp.sigma(x * 10 ** (-0.01 / 3.0)) for x in R])
        dlns = -(np.log(sp) - np.log(sm)) / (0.02 * math.log(10.0))        # d ln sigma^-1 / d ln M
        dm = 200.0 / omega_m_z(z)
        out['sigma'][iz], out['dlns'][iz] = s, dlns
        out['n_t08'][iz] = tinker08_f(s, z, dm) * RHO_M / Mh * dlns         # dn/dlnM, (h/Mpc)^3
        out['n_st'][iz] = st_f(s) * RHO_M / Mh * dlns
        out['bias'][iz] = np.array([lc.tinker_bias(DELTA_C / x, Delta=dm) for x in s])
        ms = lc.moster_mstar(M, z)
        out['mstar'][iz] = ms
        out['mcold'][iz] = F_COLD * ms
        out['msat'][iz] = satellite_mstar(M, z)
        out['a_star'][iz] = shen_r50(ms) * (1.0 + z) ** -0.75 / 1.8153 / 1e3    # Mpc
        for im, m in enumerate(M):
            m500, r500, r200, c = m500_of(m, z)
            out['m500'][iz, im], out['r500'][iz, im], out['r200'][iz, im], out['c200'][iz, im] = m500, r500, r200, c
            rc = 0.1 * r500
            out['rc_gas'][iz, im] = rc
            if m >= M_HOT:
                mg5 = f_gas500(m500) * m500
                x5, x2 = r500 / rc, r200 / rc
                norm = mg5 / (x5 - math.atan(x5))
                mg2 = norm * (x2 - math.atan(x2))
                cap = FB * m - (ms[im] + out['msat'][iz, im]) * (1.0 + F_COLD)
                if mg2 > cap:
                    norm *= max(cap, 0.0) / mg2
                    mg2 = max(cap, 0.0)
                out['mgas500'][iz, im] = mg5
                out['mgas'][iz, im] = mg2
                out['gas_norm'][iz, im] = norm
        out['mbar'][iz] = (out['mstar'][iz] + out['msat'][iz]) * (1.0 + F_COLD) + out['mgas'][iz]
        Plin[iz] = tpl.P(np.full_like(KTAB, z), KTAB, nonlinear=False)
        Pnl[iz] = tpl.P(np.full_like(KTAB, z), KTAB, nonlinear=True)
        Plin_op[iz] = tpl.P(np.full_like(KOP, z), KOP, nonlinear=False)
        w = np.full(nm, 0.1 * math.log(10.0))
        w[0] = w[-1] = 0.05 * math.log(10.0)
        rho_cen = float(np.sum(w * out['n_t08'][iz] * ms * H))
        rho_star = float(np.sum(w * out['n_t08'][iz] * (ms + out['msat'][iz]) * H))     # Msun/h (h/Mpc)^3
        rho_cold = F_COLD * rho_star
        rho_gas = float(np.sum(w * out['n_t08'][iz] * out['mgas'][iz] * H))
        frac_t08 = float(np.sum(w * out['n_t08'][iz] * Mh)) / RHO_M
        frac_st = float(np.sum(w * out['n_st'][iz] * Mh)) / RHO_M
        bnorm = float(np.sum(w * out['n_t08'][iz] * out['bias'][iz] * Mh)) / RHO_M
        content[f'{z:g}'] = dict(omega_star=rho_star / RHO_C, omega_star_centrals=rho_cen / RHO_C, omega_cold=rho_cold / RHO_C,
                                 omega_hot=rho_gas / RHO_C,
                                 halo_fraction_t08=frac_t08, halo_fraction_st=frac_st, bias_weighted_fraction_t08=bnorm)
        log(f'stage 1 z = {z:g}: Omega_star {rho_star / RHO_C:.5f}, Omega_hot {rho_gas / RHO_C:.5f}, halo content '
            f'{frac_t08:.3f} of Omega_m (Tinker 2008), {frac_st:.3f} (Sheth-Tormen)')
    # the units of the mass function: the Sheth-Tormen multiplicity integrated in nu over the same range must equal the
    # sum over the mass grid, and over all nu it is 1 by construction, so the rest lies in halos below 1e9 Msun
    nu_g = np.geomspace(1e-12, 30.0, 60000)
    fst = st_f(DELTA_C / nu_g)
    st_total = float(np.trapezoid(fst, np.log(nu_g)))
    nu_lo, nu_hi = DELTA_C / out['sigma'][0, 0], DELTA_C / out['sigma'][0, -1]
    sel = (nu_g >= nu_lo) & (nu_g <= nu_hi)
    st_range = float(np.trapezoid(fst[sel], np.log(nu_g[sel])))
    st_below = float(np.trapezoid(fst[nu_g < nu_lo], np.log(nu_g[nu_g < nu_lo])))
    sig_lo, sig_hi = out['sigma'][0, -1], out['sigma'][0, 0]
    sg = np.geomspace(sig_lo, sig_hi, 4000)
    t08_range = float(np.trapezoid(tinker08_f(sg, 0.0, 200.0 / OM), np.log(sg)))
    val = dict(omega_star_z0=content['0']['omega_star'], omega_star_ref=lc.OMEGA_STARS,
               omega_star_ratio=content['0']['omega_star'] / lc.OMEGA_STARS,
               halo_fraction_z0=content['0']['halo_fraction_t08'], halo_fraction_st_z0=content['0']['halo_fraction_st'],
               st_all_masses=st_total, st_range_in_nu=st_range, st_below_1e9=st_below, t08_range_in_sigma=t08_range,
               sigma_1e9_z0=float(sig_hi), sigma_1e15p5_z0=float(sig_lo))
    val['pass_stars'] = bool(abs(val['omega_star_ratio'] - 1.0) <= 0.30)
    save_npz(ck_path(1), ztab=ZTAB, logm=LOGM, ktab=KTAB, kop=KOP, Plin=Plin, Pnl=Pnl, Plin_op=Plin_op, h=np.array(tpl.h),
             **out)
    save_json(ck_path(1, 'json'), dict(content=content, validation=val))
    log(f"stage 1 validation: Omega_star(z=0) {val['omega_star_z0']:.5f} = {val['omega_star_ratio']:.2f} of 0.0027; halo content "
        f"{val['halo_fraction_z0']:.3f} of Omega_m over 1e9-1e15.5 (Tinker 2008 in sigma {t08_range:.3f}; Sheth-Tormen {val['halo_fraction_st_z0']:.3f}, "
        f"in nu {st_range:.3f}, below 1e9 {st_below:.3f}, all nu {st_total:.3f})")
    return val['pass_stars'], 'stellar density' if not val['pass_stars'] else ''


# ----------------------------------------------------------------------------------------------
# stage 2: the bodies' fields under the law (pool over redshift and ambient field)
# ----------------------------------------------------------------------------------------------
def _task2(a):
    """One redshift and one ambient field: the transforms of the three forms of every body's profile, the net mass at
    the grid's edge, the binding radius, the boosted mass within it, and the radius of 0.9 of the saturated mass."""
    iz, ie, z, e, b = a
    r = RGRID
    Mb = baryon_mass(r, b)
    rm = r * lc.MPC
    gN = lc.G * Mb * lc.MSUN / rm[None, :] ** 2
    g = lc.internal_boost_unboosted_external(gN, e * lc.A_MOND)
    Meff = g * rm[None, :] ** 2 / lc.G / lc.MSUN
    nm = Mb.shape[0]
    r_b = np.array([bnd.binding_radius(r, Meff[i], 'H0', z) for i in range(nm)])
    prof = np.empty((3, nm, r.size))
    prof[0] = Meff
    for i in range(nm):
        prof[1, i] = bnd.end_boost(Meff[i], Mb[i], r, r_b[i], 'continuous')
        prof[2, i] = bnd.end_boost(Meff[i], Mb[i], r, r_b[i], 'point-wise')
    D = transform_matrix(z)
    u = transform(prof, D)                                   # (3, nm, nk), Msun
    m_rb = np.array([np.interp(r_b[i], r, Meff[i]) for i in range(nm)])
    # radius at which the law's halo reaches 90 percent of its saturated mass
    r90 = np.array([float(np.interp(0.9 * Meff[i, -1], Meff[i], r)) for i in range(nm)])
    return iz, ie, u, prof[:, :, -1], r_b, m_rb, r90


def bodies_at(s1, iz):
    return {k: np.ascontiguousarray(s1[k][iz]) for k in ('mstar', 'mcold', 'msat', 'a_star', 'r200', 'c200', 'rc_gas', 'gas_norm')}


def stage2(args):
    s1 = load_npz(ck_path(1))
    nz, ne, nm, nk = ZTAB.size, EGRID.size, LOGM.size, KTAB.size
    todo = []
    for iz, z in enumerate(ZTAB):
        p = os.path.join(CK, f'stage2_z{iz:02d}.npz')
        if os.path.exists(p):
            continue
        b = bodies_at(s1, iz)
        for ie, e in enumerate(EGRID):
            todo.append((iz, ie, float(z), float(e), b))
    log(f'stage 2: {len(todo)} tasks of (redshift, ambient field) on {args.workers} workers')
    part = {}
    if todo:
        import multiprocessing as mp
        os.environ['OPENBLAS_NUM_THREADS'] = '1'
        os.environ['OMP_NUM_THREADS'] = '1'
        os.environ['MKL_NUM_THREADS'] = '1'
        t0 = time.time()
        with mp.Pool(args.workers) as pool:
            done = 0
            for iz, ie, u, mnet, r_b, m_rb, r90 in pool.imap_unordered(_task2, todo, chunksize=1):
                d = part.setdefault(iz, dict(u=np.zeros((3, ne, nm, nk)), mnet=np.zeros((3, ne, nm)),
                                             reach=np.zeros((ne, nm)), mreach=np.zeros((ne, nm)), r90=np.zeros((ne, nm)), n=0))
                d['u'][:, ie], d['mnet'][:, ie], d['reach'][ie], d['mreach'][ie], d['r90'][ie] = u, mnet, r_b, m_rb, r90
                d['n'] += 1
                done += 1
                if d['n'] == ne:
                    # the file keys: 'reach' holds the binding radius and 'mreach' the boosted mass within it
                    save_npz(os.path.join(CK, f'stage2_z{iz:02d}.npz'), u=d['u'], mnet=d['mnet'], reach=d['reach'],
                             mreach=d['mreach'], r90=d['r90'])
                    log(f'stage 2 z = {ZTAB[iz]:g} done ({done}/{len(todo)} tasks, {(time.time() - t0) / 60:.1f} min)')
                    del part[iz]
    # assemble, with the baryons' own transforms
    U = np.zeros((3, nz, ne, nm, nk))
    MN = np.zeros((3, nz, ne, nm))
    RE = np.zeros((nz, ne, nm))
    MR = np.zeros((nz, ne, nm))
    R90 = np.zeros((nz, ne, nm))
    UB = np.zeros((nz, nm, nk))
    for iz, z in enumerate(ZTAB):
        d = load_npz(os.path.join(CK, f'stage2_z{iz:02d}.npz'))
        U[:, iz], MN[:, iz], RE[iz], MR[iz], R90[iz] = d['u'], d['mnet'], d['reach'], d['mreach'], d['r90']
        UB[iz] = transform(baryon_mass(RGRID, bodies_at(s1, iz)), transform_matrix(z))
    save_npz(ck_path(2), u=U, mnet=MN, reach=RE, mreach=MR, r90=R90, ub=UB, egrid=EGRID)
    return True, ''


# ----------------------------------------------------------------------------------------------
# stage 3: the effective power tables and the validation of the halo model
# ----------------------------------------------------------------------------------------------
def mass_weights():
    w = np.full(LOGM.size, 0.1 * math.log(10.0))
    w[0] = w[-1] = 0.05 * math.log(10.0)
    return w


def st_bias(nu):
    """Sheth, Mo and Tormen (2001) bias of the Sheth and Tormen (1999) mass function."""
    a, p = 0.707, 0.3
    return 1.0 + (a * nu * nu - 1.0) / DELTA_C + 2.0 * p / DELTA_C / (1.0 + (a * nu * nu) ** p)


def validation_configs(s1, iz, ks=(0.3, 0.5, 1.0, 2.0, 3.0)):
    """The standard matter in NFW halos, no pattern, for two mass functions and three halo definitions: 200c (the
    bodies' definition, Duffy c200), 200m (Duffy c_mean) and the virial overdensity of Bryan and Norman (1998, Duffy
    c_vir). Returns the halo model's P - P_lin over the template's P_nl - P_lin."""
    z = ZTAB[iz]
    M = 10 ** LOGM
    Mh = M * H
    w = mass_weights()
    s, dlns = s1['sigma'][iz], s1['dlns'][iz]
    D = transform_matrix(z)
    omz = omega_m_z(z)
    x = omz - 1.0
    dvir_c = 18.0 * math.pi ** 2 + 82.0 * x - 39.0 * x * x
    rho_m_phys = OM * RHO_C * H * H * (1.0 + z) ** 3
    exc_t = s1['Pnl'][iz] - s1['Plin'][iz]
    sel = (KTAB >= 0.3) & (KTAB <= 3.0)
    rows = []
    for mf in ('Tinker 2008', 'Sheth-Tormen 1999'):
        for lab, dm, cfun in (('200c', 200.0 / omz, lambda m: lc.duffy_c200(m, z, h=H)),
                              ('200m', 200.0, lambda m: 10.14 * (m / (2e12 / H)) ** -0.081 * (1.0 + z) ** -1.01),
                              ('virial', dvir_c / omz, lambda m: 7.85 * (m / (2e12 / H)) ** -0.081 * (1.0 + z) ** -0.71)):
            if mf.startswith('Tinker'):
                n = tinker08_f(s, z, dm) * RHO_M / Mh * dlns
                b = np.array([lc.tinker_bias(DELTA_C / x_, Delta=dm) for x_ in s])
            else:
                n = st_f(s) * RHO_M / Mh * dlns
                b = st_bias(DELTA_C / s)
            r = (3.0 * M / (4.0 * math.pi * dm * rho_m_phys)) ** (1.0 / 3.0)
            c = np.array([cfun(m) for m in M])
            Mn = np.array([lc.nfw_mass(RGRID, m, r[i], c[i]) for i, m in enumerate(M)])
            u = transform(Mn, D) / M[:, None]
            I2 = (w * n * b * Mh) @ u / RHO_M + (1.0 - float(np.sum(w * n * b * Mh)) / RHO_M)
            P1 = (w * n * Mh ** 2) @ u ** 2 / RHO_M ** 2
            rat = (I2 ** 2 * s1['Plin'][iz] + P1 - s1['Plin'][iz]) / exc_t
            at = [float(np.interp(math.log(kk), np.log(KTAB), rat)) for kk in ks]
            rows.append(dict(mass_function=mf, definition=lab, delta_m=dm, p1h_k0=float(P1[0]),
                             ratio_at=dict(zip([f'{kk:g}' for kk in ks], at)),
                             ratio_min=float(rat[sel].min()), ratio_max=float(rat[sel].max()),
                             k_at_min=float(KTAB[sel][np.argmin(rat[sel])]),
                             passes=bool(rat[sel].min() >= 1.0 / 1.5 and rat[sel].max() <= 1.5)))
    return rows


def stage3(args):
    s1 = load_npz(ck_path(1))
    s2 = load_npz(ck_path(2))
    nz, nm = ZTAB.size, LOGM.size
    M = 10 ** LOGM
    unfw = np.array([transform(nfw_profiles(s1, iz), transform_matrix(ZTAB[iz])) / M[:, None] for iz in range(nz)])
    n, b = s1['n_t08'], s1['bias']
    Mstd = np.broadcast_to(M, (nz, nm))
    allm, nonem = np.ones(nm, bool), np.zeros(nm, bool)
    T = {'law': content_tables(s1, s2, n, b, unfw, Mstd, allm, nonem), 'std': content_tables(s1, s2, n, b, unfw, Mstd, nonem, allm)}
    for thr in THRESHOLDS:
        T[f'gal{thr:g}'] = content_tables(s1, s2, n, b, unfw, Mstd, LOGM < thr - 1e-9, LOGM >= thr - 1e-9)
    I2 = 1.0 + T['std']['F0']
    S = T['std']['Q0']
    Pstd = I2 ** 2 * s1['Plin'] + S
    iz3 = zi(0.3)
    exc_t = s1['Pnl'][iz3] - s1['Plin'][iz3]
    exc_h = Pstd[iz3] - s1['Plin'][iz3]
    rows = []
    for kk in (0.3, 0.5, 1.0, 2.0, 3.0):
        et, eh, e1 = (float(np.exp(np.interp(math.log(kk), np.log(KTAB), np.log(np.maximum(x, 1e-30))))) for x in (exc_t, exc_h, S[iz3]))
        rows.append(dict(k=kk, excess_template=et, excess_halo_model=eh, ratio=eh / et, one_halo_only_ratio=e1 / et))
    sel = (KTAB >= 0.3) & (KTAB <= 3.0)
    ratio = exc_h[sel] / exc_t[sel]
    u_an = np.array([lc.nfw_uk(KTAB * H * 1.3, s1['r200'][iz3, i], s1['c200'][iz3, i]) for i in range(nm)])
    u_err = float(np.max(np.abs(unfw[iz3] - u_an)[:, KTAB < 30.0]))
    val = dict(z=0.3, rows=rows, ratio_min=float(ratio.min()), ratio_max=float(ratio.max()), u_transform_max_error=u_err,
               two_halo_amplitude_k0=float(I2[iz3, 0]), factor=VALID_FACTOR)
    val['pass'] = bool(ratio.min() >= 1.0 / VALID_FACTOR and ratio.max() <= VALID_FACTOR)
    val['configs'] = {f'{z:g}': validation_configs(s1, zi(z)) for z in (0.3, 0.0)}
    # the identity test of the two constructions: the law's bodies replaced by the standard halos must return the reference
    comp = FB + FF * A_REC * lc.pattern_transfer(KTAB, ZTAB[iz3])
    Pl = s1['Plin'][iz3]
    Pb = (comp + I2[iz3] - 1.0) ** 2 * Pl + S[iz3]
    Drec = comp ** 2 * Pl + Pstd[iz3] - Pl
    ident = dict(k=KTAB, record_denominator=Pb / Drec, literal_denominator=Pb / Pstd[iz3])
    val['identity'] = {KEY: {nm_: {f'{kk:g}': float(np.interp(math.log(kk), np.log(KTAB), ident[nm_])) for kk in (0.01, 0.1, 0.3, 0.5, 1.0, 3.0, 10.0)}
                             for nm_ in ('record_denominator', 'literal_denominator')}}
    flat = {f'{g}__{k}': v for g, d in T.items() for k, v in d.items()}
    save_npz(TABLES3, I2=I2, S=S, Pstd=Pstd, unfw=unfw, exc_t=exc_t, exc_h=exc_h, **flat)
    save_json(VALID3, dict(validation=val))
    log(f"stage 3 validation at z = 0.3: the standard halo model of this code gives {val['ratio_min']:.2f} to {val['ratio_max']:.2f} of the template's "
        f"P_nl - P_lin at k = 0.3 to 3 h/Mpc (200c); within {VALID_FACTOR}: {val['pass']}")
    d = val['identity'][KEY]
    log("stage 3 identity test: standard bodies over the reference, default denominator "
        + ', '.join(f'{v:.3f}' for v in d['record_denominator'].values()) + '; ratio to the standard halo model '
        + ', '.join(f'{v:.3f}' for v in d['literal_denominator'].values()) + ' at k = 0.01, 0.1, 0.3, 0.5, 1, 3, 10')
    if val['pass']:
        save_json(ck_path(3, 'json'), dict(validation=val, tables=os.path.basename(TABLES3)))
    why = f"the standard halo model gives {val['ratio_min']:.2f} to {val['ratio_max']:.2f} of the template's excess, outside {VALID_FACTOR}"
    return val['pass'], '' if val['pass'] else why


def nfw_profiles(s1, iz, trunc=None):
    """Enclosed masses (Msun) of the bodies' NFW halos (Duffy c200c) on RGRID, truncated at r200c or at the radii trunc."""
    M = 10 ** LOGM
    out = np.empty((M.size, RGRID.size))
    mm = lambda x: np.log1p(x) - x / (1.0 + x)
    for i, m in enumerate(M):
        r200, c = s1['r200'][iz, i], s1['c200'][iz, i]
        rt = r200 if trunc is None else trunc[i]
        out[i] = m * mm(np.minimum(RGRID, rt) * c / r200) / mm(c)
    return out


def content_tables(s1, s2, n, b, unfw, Mstd, law, std):
    """The two-halo and one-halo terms of a reading, relative to rho_m. Bodies in the mask law hold the law's
    effective profiles (stage 2, per form and ambient field); bodies in the mask std hold the standard matter, NFW halos
    of mass Mstd with normalized transforms unfw. F_e and Q_e depend on the field, F_0 and Q_0 do not:
      two-halo amplitude added to the pattern's comp:  F = sum_law n b (u_eff - u_b) / rho_m + sum_std n b M (u - 1) / rho_m
      one-halo term:                                   Q = sum_law n u_eff^2 / rho_m^2 + sum_std n M^2 u^2 / rho_m^2
    The standard bodies' mass is already in the linear pattern on large scales, so their two-halo part enters as u - 1.
    Also the phantom mass (net, and within the binding radius) in units of the critical density and its bias-weighted
    content relative to rho_m."""
    w = mass_weights()
    nz, ne, nk = ZTAB.size, EGRID.size, KTAB.size
    Fe, Qe = np.zeros((3, nz, ne, nk)), np.zeros((3, nz, ne, nk))
    F0, Q0 = np.zeros((nz, nk)), np.zeros((nz, nk))
    on, bn = np.zeros((3, nz, ne)), np.zeros((3, nz, ne))
    orc, br = np.zeros((nz, ne)), np.zeros((nz, ne))
    wl, ws = w * law, w * std
    for iz in range(nz):
        ub, mb = s2['ub'][iz], s1['mbar'][iz]
        Mh = Mstd[iz] * H
        F0[iz] = (ws * n[iz] * b[iz] * Mh) @ (unfw[iz] - 1.0) / RHO_M
        Q0[iz] = (ws * n[iz] * Mh ** 2) @ unfw[iz] ** 2 / RHO_M ** 2
        for im in range(3):
            u = s2['u'][im, iz]                                       # (ne, nm, nk), Msun
            Fe[im, iz] = np.einsum('m,emk->ek', wl * n[iz] * b[iz], (u - ub[None]) * H) / RHO_M
            Qe[im, iz] = np.einsum('m,emk->ek', wl * n[iz], (u * H) ** 2) / RHO_M ** 2
            ph = (s2['mnet'][im, iz] - mb[None]) * H                  # (ne, nm)
            on[im, iz] = ph @ (wl * n[iz]) / RHO_C
            bn[im, iz] = ph @ (wl * n[iz] * b[iz]) / RHO_M
        pr = (s2['mreach'][iz] - mb[None]) * H
        orc[iz] = pr @ (wl * n[iz]) / RHO_C
        br[iz] = pr @ (wl * n[iz] * b[iz]) / RHO_M
    return dict(Fe=Fe, Qe=Qe, F0=F0, Q0=Q0, om_net=on, om_reach=orc, bw_net=bn, bw_reach=br)


def unpack_tables(d):
    out = {}
    for k, v in d.items():
        if '__' in k:
            g, name = k.split('__', 1)
            out.setdefault(g, {})[name] = v
    return out


# ----------------------------------------------------------------------------------------------
# stage 3a: the phantom mass by halo mass
# ----------------------------------------------------------------------------------------------
def e_interp(arr, e):
    """Interpolate a quantity tabulated on EGRID (first axis) that falls about as 1/e: e times it, linearly in log e."""
    le = np.log(EGRID)
    x = min(max(math.log(e), le[0]), le[-1])
    j = min(max(int(np.searchsorted(le, x)) - 1, 0), le.size - 2)
    t = (x - le[j]) / (le[j + 1] - le[j])
    return ((1.0 - t) * EGRID[j] * arr[j] + t * EGRID[j + 1] * arr[j + 1]) / e


def phantom_split(s1, s2, e_of_z, zs=(0.0, 0.3)):
    """The phantom mass by slices of M200c at the fields e_of_z (a_MOND, on ZTAB): the net phantom and the phantom within
    the binding radius, in units of the critical density today, and their bias-weighted large-scale content relative to
    rho_m."""
    w = mass_weights()
    out = {}
    for z in zs:
        iz = zi(z)
        e = float(e_of_z[iz])
        n, b, mb = s1['n_t08'][iz], s1['bias'][iz], s1['mbar'][iz]
        net = np.array([e_interp(s2['mnet'][im, iz] - mb[None], e) for im in range(3)])     # (3, nm)
        rch = e_interp(s2['mreach'][iz] - mb[None], e)
        row = {}
        for lab, lo, hi in SLICES:
            m = np.ones(LOGM.size, bool)
            if lo is not None:
                m &= LOGM >= lo - 1e-9
            if hi is not None:
                m &= LOGM < hi - 1e-9
            wm = w * m * n * H
            d = dict(baryons=float(np.sum(wm * mb)) / RHO_C)
            for im, mode in enumerate(MODES):
                d[f'{mode}:net'] = float(np.sum(wm * net[im])) / RHO_C
                d[f'{mode}:net_bias_weighted'] = float(np.sum(wm * b * net[im])) / RHO_M
            d['reach'] = float(np.sum(wm * rch)) / RHO_C
            d['reach_bias_weighted'] = float(np.sum(wm * b * rch)) / RHO_M
            row[lab] = d
        out[f'{z:g}'] = dict(e=e, slices=row)
    return out


def stage3a(args):
    s1, s2 = load_npz(ck_path(1)), load_npz(ck_path(2))
    out = dict(record_field=phantom_split(s1, s2, np.full(ZTAB.size, E_AMB)))
    for z, r in out['record_field'].items():
        for lab, d in r['slices'].items():
            log(f"stage 3a z = {z}, {lab}: baryons {d['baryons']:.5f}; net phantom, no end {d['none:net']:.3f}, held {d['continuous:net']:.3f}, "
                f"ended {d['point-wise:net']:.4f}; within the binding radius {d['reach']:.3f}; bias-weighted, no end {d['none:net_bias_weighted']:.3f}, "
                f"held {d['continuous:net_bias_weighted']:.3f}, within the binding radius {d['reach_bias_weighted']:.3f}")
    save_json(ck_path('3a', 'json'), out)
    return True, ''


# ----------------------------------------------------------------------------------------------
# stage 3b: the cluster outskirts
# ----------------------------------------------------------------------------------------------
def body_params(M200, z):
    """One body at M200c (Msun) and z, built as stage 1 builds the grid's bodies."""
    ms = float(lc.moster_mstar(M200, z))
    msat = float(satellite_mstar(M200, z)[0])
    m500, r500, r200, c = m500_of(M200, z)
    rc = 0.1 * r500
    norm = 0.0
    mg2 = 0.0
    if M200 >= M_HOT:
        mg5 = f_gas500(m500) * m500
        x5, x2 = r500 / rc, r200 / rc
        norm = mg5 / (x5 - math.atan(x5))
        mg2 = norm * (x2 - math.atan(x2))
        cap = FB * M200 - (ms + msat) * (1.0 + F_COLD)
        if mg2 > cap:
            norm *= max(cap, 0.0) / mg2
            mg2 = max(cap, 0.0)
    a = shen_r50(ms) * (1.0 + z) ** -0.75 / 1.8153 / 1e3
    b = {k: np.array([v]) for k, v in dict(mstar=ms, mcold=F_COLD * ms, msat=msat, a_star=a, r200=r200, c200=c, rc_gas=rc, gas_norm=norm).items()}
    return b, (ms + msat) * (1.0 + F_COLD) + mg2


def m200_of_baryons(Mb, z):
    lo, hi = 13.0, 15.8
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if body_params(10 ** mid, z)[1] > Mb:
            hi = mid
        else:
            lo = mid
    return 10 ** (0.5 * (lo + hi))


def law_profiles(b, z, e):
    """Enclosed masses (Msun) of one body on RGRID: baryons, the law's effective mass, and its two ends at the binding
    radius."""
    Mb = baryon_mass(RGRID, b)[0]
    rm = RGRID * lc.MPC
    g = lc.internal_boost_unboosted_external(lc.G * Mb * lc.MSUN / rm ** 2, e * lc.A_MOND)
    Meff = g * rm ** 2 / lc.G / lc.MSUN
    rg = bnd.binding_radius(RGRID, Meff, 'H0', z)
    return dict(baryons=Mb, none=Meff, continuous=bnd.end_boost(Meff, Mb, RGRID, rg, 'continuous'),
                **{'point-wise': bnd.end_boost(Meff, Mb, RGRID, rg, 'point-wise')}), rg


def outskirts(e, lp, z=0.2, Mbs=(1e13, 1e14), radii=(1.0, 2.0, 5.0, 10.0)):
    out = {}
    rr = np.array(radii)
    for Mb_t in Mbs:
        M200 = m200_of_baryons(Mb_t, z)
        b, mbar = body_params(M200, z)
        prof, rg = law_profiles(b, z, e)
        row = dict(M200_inventory=M200, baryons=mbar, reach=rg, radii=radii)
        for k, v in prof.items():
            row[k] = np.interp(np.log(rr), np.log(RGRID), v).tolist()
        for lab, Ms in (('standard, M200 = M_b / f_b', mbar / FB), ('standard, the inventory M200', M200)):
            r200, c, _ = lc.nfw_params(Ms, z, h=H, om=OM)
            one = lc.nfw_mass(rr, Ms, r200, c)
            _, f2h, b2h, bias = lc.standard_pattern_mass(rr, Ms, z, lp, standard=True, A=1.0, fb=FB, f2h=1.0, h_halo=H, om_halo=OM,
                                                         with_bias=True)
            row[lab] = dict(M200=Ms, one_halo=one.tolist(), two_halo=(f2h + b2h).tolist(), total=(one + f2h + b2h).tolist(), bias=bias)
        out[f'{Mb_t:.0e}'] = row
    return out


def stage3b(args):
    import lensing_common as lens
    tpl = lens.Template(zs=np.array([0.0, 0.2, 0.25, 0.5]), kmax=50.0)
    lp = _LP(tpl, 0.2)
    s1 = load_npz(ck_path(1))
    # the body builder against the grid's bodies of stage 1
    iz = zi(0.2)
    chk = []
    for lm in (13.5, 14.5):
        im = int(np.argmin(np.abs(LOGM - lm)))
        chk.append(body_params(10 ** LOGM[im], 0.2)[1] / s1['mbar'][iz, im])
    out = dict(record_field=outskirts(E_AMB, lp), builder_check=chk)
    for key, r in out['record_field'].items():
        st = r['standard, M200 = M_b / f_b']['total']
        log(f"stage 3b body of {key} Msun in baryons (M200c {r['M200_inventory']:.3e}, binding radius {r['reach']:.1f} Mpc) at the field of "
            "sessile mass: " + '; '.join(f"{x:g} Mpc: law, no end {r['none'][i]:.2e}, held {r['continuous'][i]:.2e}, ended {r['point-wise'][i]:.2e}, "
                                         f"standard {st[i]:.2e}" for i, x in enumerate(r['radii'])))
    save_json(ck_path('3b', 'json'), out)
    return True, ''


# ----------------------------------------------------------------------------------------------
# stage 3c: the readings with the mass threshold
# ----------------------------------------------------------------------------------------------
def stage3c(args):
    t = unpack_tables(load_npz(TABLES3))
    out = {}
    for thr in THRESHOLDS:
        g = t[f'gal{thr:g}']
        for z in (0.0, 0.3, 1.0):
            iz = zi(z)
            for im, mode in enumerate(MODES):
                F = e_interp(g['Fe'][im, iz], E_AMB) + g['F0'][iz]
                on = e_interp(g['om_net'][im, iz], E_AMB)
                orc = e_interp(g['om_reach'][iz], E_AMB)
                out.setdefault(f'{thr:g}', {}).setdefault(f'{z:g}', {})[mode] = dict(
                    two_halo_k0=float(F[0]), omega_net=float(on), omega_reach=float(orc),
                    one_halo_std_k0=float(g['Q0'][iz, 0]), two_halo_std_profile_k1=float(np.interp(0.0, np.log(KTAB), g['F0'][iz])))
        r = out[f'{thr:g}']['0.3']
        log(f"stage 3c threshold 10^{thr:g}: at the field of sessile mass and z = 0.3, the bias-weighted large-scale content of the phantom "
            f"below the threshold is {r['continuous']['two_halo_k0']:.3f} (held) and {r['point-wise']['two_halo_k0']:.3f} (ended); Omega_ph net "
            f"{r['continuous']['omega_net']:.3f}, within the binding radius {r['continuous']['omega_reach']:.3f}")
    save_json(ck_path('3c', 'json'), dict(record_field=out))
    return True, ''


# ----------------------------------------------------------------------------------------------
# stage 3m: the tables at 200m of the direct halo model
# ----------------------------------------------------------------------------------------------
def stage3m(args):
    s1, s2 = load_npz(ck_path(1)), load_npz(ck_path(2))
    nz, nm = ZTAB.size, LOGM.size
    M = 10 ** LOGM
    lnM = np.log(M)
    n = np.zeros((nz, nm))
    b = np.zeros((nz, nm))
    M200m = np.zeros((nz, nm))
    r200m = np.zeros((nz, nm))
    mm = lambda x: math.log1p(x) - x / (1.0 + x)
    for iz, z in enumerate(ZTAB):
        rho_m = OM * RHO_C * H * H * (1.0 + z) ** 3                          # Msun/Mpc^3 physical
        for i, m in enumerate(M):
            r200, c = s1['r200'][iz, i], s1['c200'][iz, i]
            rs = r200 / c
            f = lambda r: m * mm(r / rs) / mm(c) - 200.0 * rho_m * 4.0 / 3.0 * math.pi * r ** 3
            r200m[iz, i] = brentq(f, r200, 6.0 * r200)
            M200m[iz, i] = m * mm(r200m[iz, i] / rs) / mm(c)
        lnMm = np.log(M200m[iz])
        ls = np.log(s1['sigma'][iz])
        slope = (ls[-1] - ls[-2]) / (lnM[-1] - lnM[-2])
        lsm = np.where(lnMm <= lnM[-1], np.interp(lnMm, lnM, ls), ls[-1] + slope * (lnMm - lnM[-1]))
        sm = np.exp(lsm)
        dls = np.interp(lnMm, lnM, s1['dlns'][iz])
        jac = np.gradient(lnMm, lnM)
        n[iz] = tinker08_f(sm, z, 200.0) * RHO_M / (M200m[iz] * H) * dls * jac       # per ln M200c
        b[iz] = np.array([lc.tinker_bias(DELTA_C / x, Delta=200.0) for x in sm])
    unfw = np.array([transform(nfw_profiles(s1, iz, trunc=r200m[iz]), transform_matrix(ZTAB[iz])) / M200m[iz][:, None] for iz in range(nz)])
    allm, nonem = np.ones(nm, bool), np.zeros(nm, bool)
    T = {'law': content_tables(s1, s2, n, b, unfw, M200m, allm, nonem), 'std': content_tables(s1, s2, n, b, unfw, M200m, nonem, allm),
         'gal13': content_tables(s1, s2, n, b, unfw, M200m, LOGM < 13.0 - 1e-9, LOGM >= 13.0 - 1e-9)}
    I2 = 1.0 + T['std']['F0']
    S = T['std']['Q0']
    Pstd = I2 ** 2 * s1['Plin'] + S
    iz3 = zi(0.3)
    exc_t = s1['Pnl'][iz3] - s1['Plin'][iz3]
    rat = (Pstd[iz3] - s1['Plin'][iz3]) / exc_t
    sel = (KTAB >= 0.3) & (KTAB <= 3.0)
    w = mass_weights()
    val = dict(ratio_min=float(rat[sel].min()), ratio_max=float(rat[sel].max()),
               ratio_at={f'{kk:g}': float(np.interp(math.log(kk), np.log(KTAB), rat)) for kk in (0.3, 0.5, 1.0, 2.0, 3.0)},
               omega_star_z0=float(np.sum(w * n[0] * (s1['mstar'][0] + s1['msat'][0]) * H)) / RHO_C,
               halo_fraction_z0=float(np.sum(w * n[0] * M200m[0] * H)) / RHO_M, M200m_over_M200c_1e12_z0=float(M200m[0, int(np.argmin(np.abs(LOGM - 12)))] / 1e12))
    flat = {f'{g}__{k}': v for g, d in T.items() for k, v in d.items()}
    save_npz(TABLES3M, I2=I2, S=S, Pstd=Pstd, n=n, b=b, M200m=M200m, **flat)
    save_json(ck_path('3m', 'json'), dict(validation=val))
    log(f"stage 3m: the standard halo model at 200m gives {val['ratio_min']:.2f} to {val['ratio_max']:.2f} of the template's excess at z = 0.3; "
        f"Omega_star(z=0) with the 200m mass function {val['omega_star_z0']:.5f}; halo content {val['halo_fraction_z0']:.3f}")
    return True, ''


# ----------------------------------------------------------------------------------------------
# the model at a given field: interpolation, the constructions, the field operator, the fixed point
# ----------------------------------------------------------------------------------------------
class Model:
    def __init__(self):
        self.s1 = load_npz(ck_path(1))
        self.tab = {'200c': unpack_tables(load_npz(TABLES3))}
        t3 = load_npz(TABLES3)
        self.std = {'200c': (t3['I2'], t3['S'])}
        if os.path.exists(TABLES3M):
            t3m = load_npz(TABLES3M)
            self.tab['200m'] = unpack_tables(t3m)
            self.std['200m'] = (t3m['I2'], t3m['S'])
        # tables made on another grid of ambient fields would be read at the wrong fields
        assert self.tab['200c']['law']['Fe'].shape[2] == EGRID.size, (TABLES3, EGRID.size)
        self.le = np.log(EGRID)
        self.lk = np.log(KTAB)
        self.lkop = np.log(KOP)
        s1 = self.s1
        self.Plin = s1['Plin']
        self.Plin_op = s1['Plin_op']
        self.Pnl_op = np.array([np.exp(np.interp(self.lkop, self.lk, np.log(s1['Pnl'][iz]))) for iz in range(ZTAB.size)])
        self.exc_op = np.clip(self.Pnl_op - self.Plin_op, 0.0, None)
        self.pref = np.array([1.5 * OM * H * 1e10 / lc.MPC * (1.0 + z) ** 2 for z in ZTAB]) / lc.A_MOND

    @staticmethod
    def parse(var):
        """A reading's construction ('default', 'literal' the ratio to the standard halo model, 'direct' at
        200m), its tables, the scale of its ambient field and its core reading."""
        p = dict(tabset='200c', construction='default', escale=1.0)
        while ':' in var and var.split(':', 1)[0] in ('lit', 'm200', 'spread'):
            pre, var = var.split(':', 1)
            if pre == 'lit':
                p['construction'] = 'literal'
            elif pre == 'm200':
                p['tabset'], p['construction'] = '200m', 'direct'
            else:
                p['escale'] = SPREAD
        p['core'] = var
        return p

    def _ej(self, e):
        x = min(max(math.log(e), self.le[0]), self.le[-1])
        j = min(max(int(np.searchsorted(self.le, x)) - 1, 0), self.le.size - 2)
        return j, (x - self.le[j]) / (self.le[j + 1] - self.le[j])

    def parts(self, core, tabset, iz, e):
        """The two-halo amplitude F(k) added to the pattern's comp and the one-halo term Q(k) on KTAB."""
        T = self.tab[tabset]
        if core == 'faults':
            return np.zeros(KTAB.size), np.zeros(KTAB.size)
        if core == 'std-bodies':
            return T['std']['F0'][iz], T['std']['Q0'][iz]
        if core in MODES:
            g, mode = T['law'], core
        else:
            thr, mode = core[3:].split(':')
            g = T[f'gal{float(thr):g}']
        im = MODES.index(mode)
        j, t = self._ej(e)
        E = EGRID
        F = ((1 - t) * E[j] * g['Fe'][im, iz, j] + t * E[j + 1] * g['Fe'][im, iz, j + 1]) / e + g['F0'][iz]
        Qe = np.exp((1 - t) * np.log(np.maximum(g['Qe'][im, iz, j], 1e-300)) + t * np.log(np.maximum(g['Qe'][im, iz, j + 1], 1e-300)))
        return F, Qe + g['Q0'][iz]

    def omega(self, var, iz, e):
        """The phantom mass (net, within the binding radius) and its bias-weighted content of a reading at field e."""
        p = self.parse(var)
        core, T = p['core'], self.tab[p['tabset']]
        e = e * p['escale']
        if core in ('faults', 'std-bodies'):
            return 0.0, 0.0, 0.0
        if core in MODES:
            g, mode = T['law'], core
        else:
            thr, mode = core[3:].split(':')
            g = T[f'gal{float(thr):g}']
        im = MODES.index(mode)
        return (float(e_interp(g['om_net'][im, iz], e)), float(e_interp(g['om_reach'][iz], e)), float(e_interp(g['bw_net'][im, iz], e)))

    def ratio_tab(self, var, iz, e, A):
        """On KTAB: the corrected reading's factor on the reference (default or literal construction), or the direct
        power."""
        p = self.parse(var)
        F, Q = self.parts(p['core'], p['tabset'], iz, e * p['escale'])
        comp = FB + FF * A * lc.pattern_transfer(KTAB, ZTAB[iz])
        Pl = self.Plin[iz]
        Phm = (comp + F) ** 2 * Pl + Q
        if p['construction'] == 'direct':
            return Phm, True
        I2, S = self.std[p['tabset']]
        Pstd = I2[iz] ** 2 * Pl + S[iz]
        D = comp ** 2 * Pl + Pstd - Pl if p['construction'] == 'default' else Pstd
        return Phm / D, False

    def p_op(self, var, iz, e, A):
        """The reading's effective power on the field operator's grid KOP."""
        r, direct = self.ratio_tab(var, iz, e, A)
        ro = np.exp(np.interp(self.lkop, self.lk, np.log(np.maximum(r, 1e-300))))
        if direct:
            return ro
        comp = FB + FF * A * lc.pattern_transfer(KOP, ZTAB[iz])
        return (comp ** 2 * self.Plin_op[iz] + self.exc_op[iz]) * ro

    def _field(self, P, iz, R):
        return self.pref[iz] * math.sqrt(float(np.trapezoid(P * np.exp(-(KOP * R) ** 2) / (2.0 * math.pi ** 2), KOP)))

    def field(self, var, iz, e, A, R):
        """The rms field (a_MOND) of the reading's effective power at redshift ZTAB[iz], smoothed on R (Mpc/h)."""
        return self._field(self.p_op(var, iz, e, A), iz, R)

    def field_pattern(self, iz, A, R):
        """The rms field (a_MOND) of the pattern alone, comp^2 P_lin."""
        comp = FB + FF * A * lc.pattern_transfer(KOP, ZTAB[iz])
        return self._field(comp ** 2 * self.Plin_op[iz], iz, R)

    def calibrate(self, A, z=Z_CAL, target=E_AMB):
        """The smoothing R (Mpc/h) at which the pattern alone gives the field target at redshift z."""
        iz = zi(z)
        return brentq(lambda R: self.field_pattern(iz, A, R) - target, 0.0, 60.0, xtol=1e-6)

    def fixed_point(self, var, A, R, tol=1e-3, maxit=100, logger=None):
        """The ambient field at every redshift of ZTAB that the reading's own power produces."""
        e = np.array([self.field_pattern(iz, A, R) for iz in range(ZTAB.size)])
        e_f = e.copy()
        it1 = None
        res = np.zeros(ZTAB.size)
        for it in range(1, maxit + 1):
            F = np.array([self.field(var, iz, e[iz], A, R) for iz in range(ZTAB.size)])
            res = np.abs(F / e - 1.0)
            if logger:
                logger(it, e, F, res)
            if res.max() < 0.01 and it1 is None:
                it1 = it
            if res.max() < tol:
                e = F
                break
            e = np.sqrt(e * F)
        return dict(e=e, e_faults=e_f, it=it, it1=it1, res=float(res.max()))

    def tables(self, var, e, A):
        r = np.zeros((ZTAB.size, KTAB.size))
        direct = False
        for iz in range(ZTAB.size):
            r[iz], direct = self.ratio_tab(var, iz, e[iz], A)
        return r, direct


def grid_interp(tab, grid_k, grid_z, above='hold', fill=1.0):
    """A (ZTAB, KTAB) table, positive, interpolated in log to a Limber grid (k[ell, z], z), clamped in k. Above
    ZTAB[-1] it holds its last row ('hold') or takes the value fill ('fill')."""
    out = np.empty_like(grid_k)
    lk = np.log(KTAB)
    T = np.log(np.maximum(tab, 1e-300))
    for j in range(grid_z.size):
        z = grid_z[j]
        if z > ZTAB[-1]:
            if above == 'fill':
                out[:, j] = fill
                continue
            row = T[-1]
        else:
            i = min(max(int(np.searchsorted(ZTAB, z)) - 1, 0), ZTAB.size - 2)
            t = (z - ZTAB[i]) / (ZTAB[i + 1] - ZTAB[i])
            row = (1 - t) * T[i] + t * T[i + 1]
        out[:, j] = np.exp(np.interp(np.log(grid_k[:, j]), lk, row))
    return out


class WebGrid:
    """The effective power on the CMB-lensing and shear grids of samples.Web."""

    def __init__(self, web, model):
        self.web = web
        self.m = model
        self.zc = web.grid.z
        self.zs = web.sm.z

    def restored(self, A):
        """The reference: comp^2 P_lin + max(P_nl - P_lin, 0) on both grids."""
        w = self.web
        cc = FB + FF * A * lc.pattern_transfer(w.grid.k, self.zc[None, :])
        cs = FB + FF * A * lc.pattern_transfer(w.sm.grid.k, self.zs[None, :])
        return cc ** 2 * w.Pl + w.exc_c, cs ** 2 * w.Psl + w.exc_s

    def power(self, var, e, A, above='hold'):
        """The reading's effective power at the fields e on both grids; above z = 3 the correction holds its last
        value ('hold') or is 1 ('fill')."""
        if var == 'restored':
            return self.restored(A)
        w = self.web
        r, direct = self.m.tables(var, e, A)
        if direct:
            r = r / self.m.Plin                                       # the direct power as a ratio to the linear power
        rc = grid_interp(r, w.grid.k, self.zc, above='hold' if direct or above == 'hold' else 'fill')
        rs = grid_interp(r, w.sm.grid.k, self.zs, above='hold' if direct or above == 'hold' else 'fill')
        if direct:
            return rc * w.Pl, rs * w.Psl
        Pc, Ps = self.restored(A)
        return Pc * rc, Ps * rs


# ----------------------------------------------------------------------------------------------
# stage 4: the fixed point
# ----------------------------------------------------------------------------------------------
VARIANTS_MAIN = ['none', 'continuous', 'point-wise', 'gal13:continuous', 'gal13:point-wise']
VARIANTS_SENS = ['gal12.5:continuous', 'gal12.5:point-wise', 'gal13.5:continuous', 'gal13.5:point-wise']
VARIANTS_CTRL = ['faults', 'std-bodies']
VARIANTS_LIT = ['lit:' + v for v in VARIANTS_MAIN] + ['lit:std-bodies']
VARIANTS_200M = ['m200:' + v for v in VARIANTS_MAIN] + ['m200:std-bodies', 'm200:faults']
VARIANTS_SPREAD = ['spread:' + v for v in VARIANTS_MAIN]
FORM = {'none': 'no end', 'continuous': 'held beyond the binding radius', 'point-wise': 'ended at the binding radius'}
THRESHOLD_LABEL = {'13': '1e13', '12.5': '10^12.5', '13.5': '10^13.5'}


def label(v):
    """The label of a reading in the results files."""
    p = Model.parse(v)
    core = p['core']
    if core == 'faults':
        lab = 'the pattern alone, no bodies'
    elif core == 'std-bodies':
        lab = 'standard halos on every body'
    elif core == 'restored':
        lab = 'the reference'
    elif core in MODES:
        lab = 'law on every body, ' + FORM[core]
    elif core.startswith('gal') and ':' in core:
        thr, mode = core[3:].split(':')
        lab = f'law below {THRESHOLD_LABEL.get(thr, thr)}, {FORM[mode]}; standard halos above'
    else:
        lab = core
    if p['tabset'] == '200m':
        lab = 'direct halo model at 200m: ' + lab
    if p['construction'] == 'literal':
        lab = 'ratio to the standard halo model: ' + lab
    if p['escale'] != 1.0:
        lab = 'spread of fields: ' + lab
    return lab


def stage4(args):
    m = Model()
    s1, s2 = load_npz(ck_path(1)), load_npz(ck_path(2))
    R = m.calibrate(A_REC)
    out = dict(R=R, calibration={KEY: dict(R=R, faults_field_z_cal=m.field_pattern(zi(Z_CAL), A_REC, R),
                                           faults_field_R0=m.field_pattern(zi(Z_CAL), A_REC, 0.0))},
               fixed={}, spread_factor=SPREAD)
    log(f'stage 4 calibration: smoothing R = {R:.3f} Mpc/h comoving gives the pattern alone {E_AMB} a_MOND at z = {Z_CAL}')
    variants = VARIANTS_CTRL + VARIANTS_MAIN + VARIANTS_SENS + VARIANTS_LIT + VARIANTS_200M + VARIANTS_SPREAD
    if '200m' not in m.tab:
        variants = [v for v in variants if not v.startswith('m200')]
    for var in variants:
        def logger(it, e, F, res, var=var):
            on, _, _ = m.omega(var, 0, e[0])
            log(f'stage 4 {var} iteration {it}: field {e[zi(Z_CAL)]:.4f} a_MOND at z = {Z_CAL}, {e[0]:.4f} at z = 0, '
                f'Omega_ph(z=0) {on:.3f}, largest change {100 * res.max():.2f} percent')
        fp = m.fixed_point(var, A_REC, R, logger=logger)
        om = [m.omega(var, iz, fp['e'][iz]) for iz in range(ZTAB.size)]
        out['fixed'][f'{var}|{KEY}'] = dict(e=fp['e'], e_faults=fp['e_faults'], iterations=fp['it'], iterations_1pc=fp['it1'], residual=fp['res'],
                                            omega_net=[x[0] for x in om], omega_reach=[x[1] for x in om], bias_weighted=[x[2] for x in om])
        log(f"stage 4 {var}: fixed point after {fp['it']} iterations (1 percent after {fp['it1']}); field at z = 0, 0.25, 0.3, 1: "
            + ', '.join(f"{fp['e'][zi(z)]:.4f}" for z in (0.0, 0.25, 0.3, 1.0)) + f" a_MOND; Omega_ph(z=0) {om[0][0]:.3f}")
    # the diagnostics at the fixed point
    out['split'] = {v: phantom_split(s1, s2, np.array(out['fixed'][f'{v}|{KEY}']['e'])) for v in MODES}
    import lensing_common as lens
    lp = _LP(lens.Template(zs=np.array([0.0, 0.2, 0.25, 0.5]), kmax=50.0), 0.2)
    out['outskirts'] = {v: outskirts(float(out['fixed'][f'{v}|{KEY}']['e'][zi(0.2)]), lp) for v in MODES}
    save_json(ck_path(4, 'json'), out)
    return True, ''


# ----------------------------------------------------------------------------------------------
# stage 5: the web
# ----------------------------------------------------------------------------------------------
def stage5(args):
    import samples as smp
    m = Model()
    s4 = json.load(open(ck_path(4, 'json'), encoding='utf-8'))
    p5 = ck_path(5, 'partial.json')
    out = json.load(open(p5, encoding='utf-8')) if os.path.exists(p5) else {}
    web = smp.Web()
    wg = WebGrid(web, m)

    def keep():
        save_json(p5, out)

    fixed = {k: v for k, v in s4['fixed'].items() if k.endswith('|' + KEY)}
    if 'record' not in out:
        r = web.at()
        out['record'] = {'LCDM': web.lcdm(), KEY: {'faults': r['pattern'], 'restored_1': r['restored']}}
        keep()
    if 'fixed' not in out:
        fx = {}
        for key, rec in fixed.items():
            var = key.split('|')[0]
            e = np.array(rec['e'])
            fx[key] = web.stats(*wg.power(var, e, A_REC))
            if var in VARIANTS_MAIN:
                fx[key + '|above-z3-record'] = web.stats(*wg.power(var, e, A_REC, above='fill'))
                fx[key + '|record-field'] = web.stats(*wg.power(var, np.full(ZTAB.size, E_AMB), A_REC))
            s = fx[key]
            log(f"stage 5 {var}: Planck {s['pl_alpha']:.3f}/{s['pl_chi2']:.1f}, ACT {s['act_alpha']:.3f}/{s['act_chi2']:.1f}, "
                f"shear {s['sh_alpha']:.3f}/{s['sh_chi2']:.1f}")
        out['fixed'] = fx
        keep()
    amb = {}
    for key, rec in fixed.items():
        e = np.array(rec['e'])
        for zl in (Z_CAL, Z_LENS):
            iz = zi(zl)
            amb.setdefault(key, {})[f'{zl:g}'] = dict(e=float(e[iz]), over_300kpc=float(e[iz] / CEIL[0]), over_1Mpc=float(e[iz] / CEIL[1]))
    out['ambient'] = amb
    save_json(ck_path(5, 'json'), out)
    return True, ''


# ----------------------------------------------------------------------------------------------
# the results file, from the stages
# ----------------------------------------------------------------------------------------------
def _row(P, lab, s, w=46):
    P(f"  {lab:{w}s}  {s['pl_alpha']:7.4f}  {s['pl_chi2']:8.1f}   {s['act_alpha']:7.4f}  {s['act_chi2']:8.1f}   {s['sh_alpha']:7.4f}  {s['sh_chi2']:8.1f}")


def report():
    L = []
    P = L.append
    P("The web under the law's own halos: a halo model of the bodies' boosted masses in their own ambient field")
    P(f'data folder: {DATA}')
    if os.path.exists(ck_path(1, 'json')):
        j1 = json.load(open(ck_path(1, 'json'), encoding='utf-8'))
        s1 = load_npz(ck_path(1))
        v = j1['validation']
        P('\n1. The bodies (Tinker 2008 at 200c, Tinker 2010 bias, Moster 2013 stars of centrals and satellites, cold gas 0.0006/0.0027 of the'
          ' stars, hot gas of Lovisari 2015 above 1e13 Msun)')
        P(f"  validation: Omega_star(z = 0) = {v['omega_star_z0']:.5f}, {v['omega_star_ratio']:.2f} of 0.0027 (within 30 percent: "
          f"{'yes' if v['pass_stars'] else 'NO'}); the centrals alone {j1['content']['0']['omega_star_centrals']:.5f}")
        P(f"  validation: halo content over 1e9 to 1e15.5 Msun = {v['halo_fraction_z0']:.3f} of Omega_m for Tinker 2008 ({v['t08_range_in_sigma']:.3f}"
          f" integrated in sigma), {v['halo_fraction_st_z0']:.3f} for Sheth-Tormen ({v['st_range_in_nu']:.3f} integrated in nu); the Sheth-Tormen"
          f" multiplicity integrates to {v['st_all_masses']:.3f} over all nu, of which {v['st_below_1e9']:.3f} lies below 1e9 Msun")
        P('  z      Omega_star   Omega_cold   Omega_hot    halo content (T08, ST)   bias-weighted content (T08)')
        for z in ZTAB:
            c = j1['content'][f'{z:g}']
            P(f"  {z:4.2f}   {c['omega_star']:.5f}      {c['omega_cold']:.5f}      {c['omega_hot']:.5f}      {c['halo_fraction_t08']:.3f}, "
              f"{c['halo_fraction_st']:.3f}             {c['bias_weighted_fraction_t08']:.3f}")
        iz = zi(0.25)
        P('  bodies at z = 0.25: log M200c   M_baryons (Msun)   M_star central   M_star satellites   M_hot gas   r200 (Mpc)   bias')
        for lm in (9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0):
            im = int(np.argmin(np.abs(LOGM - lm)))
            P(f"    {lm:5.1f}        {s1['mbar'][iz, im]:.3e}        {s1['mstar'][iz, im]:.3e}        {s1['msat'][iz, im]:.3e}        "
              f"{s1['mgas'][iz, im]:.3e}   {s1['r200'][iz, im]:.3f}   {s1['bias'][iz, im]:.2f}")
    if os.path.exists(ck_path(2)):
        s2 = load_npz(ck_path(2))
        s1 = load_npz(ck_path(1))
        egrid = s2['egrid']
        P("\n2. The bodies' fields under the law: net effective mass over the baryons at large radius, and the binding radius, at z = 0.25")
        iz = zi(0.25)
        for e in (E_AMB, 0.02):
            ie = int(np.argmin(np.abs(egrid - e)))
            P(f'  ambient field {egrid[ie]:.4f} a_MOND (grid point nearest {e:g})')
            P('    log M200c   M_b (Msun)   no end: M_net/M_b   held   ended   binding radius (Mpc)   law reaches 0.9 of saturation at (Mpc)')
            for lm in (10.0, 11.0, 12.0, 13.0, 14.0, 15.0):
                im = int(np.argmin(np.abs(LOGM - lm)))
                mb = s1['mbar'][iz, im]
                P(f"    {lm:5.1f}      {mb:.3e}     {s2['mnet'][0, iz, ie, im] / mb:7.1f}        {s2['mnet'][1, iz, ie, im] / mb:7.1f}"
                  f"      {s2['mnet'][2, iz, ie, im] / mb:5.2f}       {s2['reach'][iz, ie, im]:7.2f}        {s2['r90'][iz, ie, im]:7.2f}")
    if os.path.exists(VALID3) and os.path.exists(TABLES3):
        j3 = json.load(open(VALID3, encoding='utf-8'))
        v = j3['validation']
        P('\n3. The effective lensing power. Validation: the standard halo model of this code (Tinker 2008, Tinker bias, NFW at 200c, the'
          ' standard matter in halos, no pattern) against the template\'s P_nl - P_lin at z = 0.3')
        P('  k (h/Mpc)   template P_nl - P_lin   halo model P - P_lin   ratio   one-halo term alone / template')
        for r_ in v['rows']:
            P(f"   {r_['k']:5.2f}       {r_['excess_template']:9.1f}            {r_['excess_halo_model']:9.1f}        {r_['ratio']:5.2f}    {r_['one_halo_only_ratio']:5.2f}")
        P(f"  ratio over k = 0.3 to 3 h/Mpc: {v['ratio_min']:.2f} to {v['ratio_max']:.2f}; within a factor of {v.get('factor', VALID_FACTOR)}:"
          f" {'yes' if v['pass'] else 'NO'}. The shortfall limits the precision of the ratio construction. Transform against the analytic"
          f" NFW: largest error {v['u_transform_max_error']:.1e}; two-halo amplitude at k -> 0: {v['two_halo_amplitude_k0']:.3f}")
        for zz, cfgs in v['configs'].items():
            P(f'  the same comparison for two mass functions and three halo definitions, z = {zz}: P - P_lin over the template at'
              ' k = 0.3, 0.5, 1, 2, 3 h/Mpc')
            for c in cfgs:
                P(f"    {c['mass_function']:18s} {c['definition']:6s} (Delta_m {c['delta_m']:5.0f}): P_1h(k -> 0) = {c['p1h_k0']:6.1f} (Mpc/h)^3;  "
                  + '  '.join(f'{x:.2f}' for x in c['ratio_at'].values()) + f";  range {c['ratio_min']:.2f} to {c['ratio_max']:.2f}")
        if 'identity' in v and KEY in v['identity']:
            P(f'  the identity test of the ratio construction, z = 0.3, A = {A_REC:g}: every body given its standard NFW halo, the corrected power over the'
              ' reference at k = 0.01, 0.1, 0.3, 0.5, 1, 3, 10 h/Mpc')
            d = v['identity'][KEY]
            for nm_, lab in (('record_denominator', 'denominator comp^2 P_lin + (P_hm,std - P_lin), the default construction'),
                             ('literal_denominator', 'denominator P_hm,std, the ratio to the standard halo model')):
                P(f"    {lab:78s} " + '  '.join(f'{x:.3f}' for x in d[nm_].values()))
        m = Model()
        iz = zi(0.3)
        cols = VARIANTS_MAIN + ['std-bodies', 'lit:none']
        names = ['no end', 'held', 'ended', 'below 1e13, held', 'below 1e13, ended', 'standard halos', 'ratio, no end']
        P(f"  the correction factor P_hm,law / D at z = 0.3, the field of sessile mass, A = {A_REC:g} (D the default denominator; the ratio to the"
          ' standard halo model for the law without end in the last column)')
        P('    k (h/Mpc)   ' + '   '.join(f'{v_:>16s}' for v_ in names))
        rt = {v_: m.ratio_tab(v_, iz, E_AMB, A_REC)[0] for v_ in cols}
        for kk in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
            j = int(np.argmin(np.abs(KTAB - kk)))
            P(f'    {KTAB[j]:7.3f}     ' + '   '.join(f'{rt[v_][j]:16.3f}' for v_ in rt))
    if os.path.exists(ck_path('3a', 'json')):
        j = json.load(open(ck_path('3a', 'json'), encoding='utf-8'))
        P("\n3a. The phantom mass by halo mass (M200c) at the field of sessile mass: net phantom and phantom within the binding radius in units"
          ' of the critical density today, and their bias-weighted large-scale content relative to Omega_m')
        P('  z     slice           baryons    net: no end  held       ended        within binding radius | bias-weighted: no end  held  within binding radius')
        for z, r in j['record_field'].items():
            for lab, d in r['slices'].items():
                P(f"  {z:4s}  {lab:14s}  {d['baryons']:.5f}    {d['none:net']:7.3f}   {d['continuous:net']:7.3f}    {d['point-wise:net']:8.4f}     {d['reach']:7.3f}"
                  f"    |   {d['none:net_bias_weighted']:7.3f}     {d['continuous:net_bias_weighted']:7.3f}     {d['reach_bias_weighted']:7.3f}")
    if os.path.exists(ck_path('3b', 'json')):
        j = json.load(open(ck_path('3b', 'json'), encoding='utf-8'))
        P("\n3b. The cluster outskirts at z = 0.2 and the field of sessile mass: the enclosed effective mass (Msun) under the law against the standard"
          f" enclosed mass (NFW at the standard mass plus the two-halo term); body builder against the grid: {', '.join(f'{x:.3f}' for x in j['builder_check'])}")
        for key, r in j['record_field'].items():
            sa, sb = r['standard, M200 = M_b / f_b'], r['standard, the inventory M200']
            P(f"  baryons {key} Msun (inventory M200c {r['M200_inventory']:.3e}, M200 = M_b/f_b {sa['M200']:.3e}, binding radius {r['reach']:.1f} Mpc)")
            P('    r (Mpc)   baryons      no end       held         ended        standard (M_b/f_b)   standard (inventory)   held / standard (M_b/f_b)')
            for i, x in enumerate(r['radii']):
                P(f"    {x:5.1f}    {r['baryons'][i]:.3e}   {r['none'][i]:.3e}   {r['continuous'][i]:.3e}   {r['point-wise'][i]:.3e}     {sa['total'][i]:.3e}"
                  f"            {sb['total'][i]:.3e}              {r['continuous'][i] / sa['total'][i]:.2f}")
    if os.path.exists(ck_path('3c', 'json')):
        j = json.load(open(ck_path('3c', 'json'), encoding='utf-8'))
        P("\n3c. The bodies below the mass threshold under the law and standard NFW halos above it, at the field of sessile mass")
        P('  threshold   z     end          bias-weighted content k -> 0   Omega_ph net   within binding radius')
        for thr, r in j['record_field'].items():
            for z, rz in r.items():
                for mode, mlab in (('continuous', 'held'), ('point-wise', 'ended')):
                    d = rz[mode]
                    P(f"  10^{thr:5s}   {z:4s}  {mlab:11s}  {d['two_halo_k0']:10.3f}                   {d['omega_net']:7.3f}        {d['omega_reach']:7.3f}")
    if os.path.exists(ck_path('3m', 'json')):
        j = json.load(open(ck_path('3m', 'json'), encoding='utf-8'))['validation']
        P('\n3m. The tables at 200m of the direct halo model: the bodies of the 200c grid weighted by the Tinker 2008 function at'
          f" 200m; the standard halo model at 200m gives {j['ratio_min']:.2f} to {j['ratio_max']:.2f} of the template's excess at z = 0.3 ("
          + ', '.join(f'{k}: {x:.2f}' for k, x in j['ratio_at'].items()) + f"); Omega_star(z = 0) {j['omega_star_z0']:.5f}; halo content {j['halo_fraction_z0']:.3f}")
    if os.path.exists(ck_path(4, 'json')):
        j4 = json.load(open(ck_path(4, 'json'), encoding='utf-8'))
        P('\n4. The fixed point of the ambient field (the rms field of the effective power, its smoothing calibrated on the pattern alone)')
        c = j4['calibration'][KEY] if KEY in j4['calibration'] else next(iter(j4['calibration'].values()))
        P(f"  R = {c['R']:.3f} Mpc/h comoving; the pattern alone gives {c['faults_field_z_cal']:.4f} a_MOND at z = {Z_CAL} (unsmoothed {c['faults_field_R0']:.4f})")
        P('  reading                                                    iterations (1%, 0.1%)   field (a_MOND) at z = 0, 0.3, 1      '
          'Omega_ph net at z = 0, 0.3, 1    within the binding radius z = 0    bias-weighted z = 0.3')
        for key, r_ in j4['fixed'].items():
            var, kc = key.split('|')
            if kc != KEY:
                continue
            P(f"  {label(var):58s}  {str(r_['iterations_1pc']):>4s}, {r_['iterations']:3d}               "
              + ', '.join(f"{r_['e'][zi(z)]:.4f}" for z in REPORT_Z) + '      '
              + ', '.join(f"{r_['omega_net'][zi(z)]:.3f}" for z in REPORT_Z) + f"        {r_['omega_reach'][0]:.3f}                    {r_['bias_weighted'][zi(0.3)]:.3f}")
        P(f"  caveat: the bodies sit in one mean field per redshift. The phantom of a population follows the mean of 1/e, which for a Maxwell"
          f" distribution of the field is {j4['spread_factor']:.3f} of the rms; the rows 'spread of fields' evaluate the bodies at that field")
        P('\n  the phantom mass by halo mass at the fixed point: net and within the binding radius (critical density today), bias-weighted net')
        for var, sp in j4['split'].items():
            for z, r in sp.items():
                P(f"    {label(var):48s} z = {z:4s} field {r['e']:.4f} a_MOND: " + '; '.join(
                    f"{lab} net {d[var + ':net']:.3f} (bias-weighted {d[var + ':net_bias_weighted']:.3f}), within the binding radius {d['reach']:.3f}"
                    for lab, d in r['slices'].items()))
        P('\n  the cluster outskirts at the fixed point (z = 0.2): the law\'s enclosed mass over the standard (M_b/f_b)')
        for var, o in j4['outskirts'].items():
            for key, r in o.items():
                sa = r['standard, M200 = M_b / f_b']['total']
                P(f"    {label(var):48s} baryons {key}: " + ', '.join(f"{x:g} Mpc {r[var][i] / sa[i]:.2f}" for i, x in enumerate(r['radii'])))
    if os.path.exists(ck_path(5, 'json')):
        j5 = json.load(open(ck_path(5, 'json'), encoding='utf-8'))
        rec = j5['record']
        P('\n5. The web: the amplitude of the data relative to the model (alpha) and chi2 at alpha = 1, Planck 2018 (9 bins), ACT DR6 (10 bins),'
          ' KiDS-1000 shear (225 points, intrinsic alignment off). Every reading of the law is the reference times the correction factor at its'
          ' own fixed point.')
        P(f"  {'reading':46s}  Planck alpha  chi2     ACT alpha  chi2     shear alpha  chi2")
        _row(P, 'standard model (template)', rec['LCDM'])
        groups = [VARIANTS_MAIN, VARIANTS_CTRL, VARIANTS_SENS, VARIANTS_LIT, VARIANTS_SPREAD]
        P(f'  the pattern at the amplitude A = {A_REC:g}')
        _row(P, 'the reference', rec[KEY]['restored_1'])
        _row(P, 'the pattern alone (P_nl under the cap)', rec[KEY]['faults'])
        for vs in groups:
            for var in vs:
                key = f'{var}|{KEY}'
                if key in j5['fixed']:
                    _row(P, label(var), j5['fixed'][key])
        for var in VARIANTS_MAIN:
            key = f'{var}|{KEY}'
            if key + '|above-z3-record' in j5['fixed']:
                _row(P, label(var) + ', the reference above z = 3', j5['fixed'][key + '|above-z3-record'])
                _row(P, label(var) + ', at the field of sessile mass', j5['fixed'][key + '|record-field'])
        P('\n  the direct halo model at 200m, no ratio, each at its own fixed point')
        for var in VARIANTS_200M:
            key = f'{var}|{KEY}'
            if key in j5['fixed']:
                _row(P, label(var), j5['fixed'][key], w=60)
        P('\n  the ambient-field condition: the fixed-point field at the lenses against the ceilings 0.024 a_MOND (flat to 300 kpc) and 0.011 a_MOND (to 1 Mpc)')
        for key, a in j5['ambient'].items():
            var, kc = key.split('|')
            if kc != KEY:
                continue
            P(f"    {label(var):58s} " + '   '.join(f"z = {zl}: {v_['e']:.4f} a_MOND, {v_['over_300kpc']:.2f} of 0.024, {v_['over_1Mpc']:.2f} of 0.011"
                                                    for zl, v_ in a.items()))
    with open(RESULTS, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data', nargs='?', default=runs.DATA)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--stage', type=str, default=None)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    os.makedirs(CK, exist_ok=True)
    if args.report:
        report()
        return
    funcs = {'1': stage1, '2': stage2, '3': stage3, '3a': stage3a, '3b': stage3b, '3c': stage3c, '3m': stage3m,
             '4': stage4, '5': stage5}
    exist = {'1': ck_path(1, 'json'), '2': ck_path(2), '3': ck_path(3, 'json'), '3a': ck_path('3a', 'json'),
             '3b': ck_path('3b', 'json'), '3c': ck_path('3c', 'json'), '3m': ck_path('3m', 'json'), '4': ck_path(4, 'json'), '5': ck_path(5, 'json')}
    stages = [args.stage] if args.stage is not None else list(funcs)
    for n in stages:
        if args.resume and os.path.exists(exist[n]):
            log(f'stage {n}: checkpoint {os.path.basename(exist[n])} exists, skipped')
            continue
        status(n, 'running', STAGES[n])
        log(f'stage {n} start: {STAGES[n]}')
        try:
            ok, why = funcs[n](args)
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            status(n, 'failed', f'{type(exc).__name__}: {exc}')
            log(f'stage {n} failed: {type(exc).__name__}: {exc}')
            report()
            raise
        if not ok:
            status(n, 'failed', f'validation failed: {why}')
            log(f'stage {n} validation failed: {why}; stopping')
            report()
            return
        status(n, 'done', os.path.basename(exist[n]))
        log(f'stage {n} end')
    report()


if __name__ == '__main__':
    main()
