"""The ceilings that the flat lensing profiles of isolated galaxies set on the ambient field in a lens's drive:
Paper II §3.1.

Paper II §3.1: "In the stacked isolated lenses of KiDS-1000, Mistele, McGaugh, Lelli, Schombert and Li find the
lensing circular velocities flat to about 1 Mpc, and reliably so to 300 kpc. ... Under a law with the external-field
effect, an ambient field in the drive truncates that phantom halo where the galaxy's own Newtonian field falls to the
ambient field's Newtonian equivalent. Flat profiles therefore bound the field in an isolated lens's drive. Jointly
over the four bins of Mistele et al., with their fitted flat velocities, that field must stay below 0.024 a_MOND for
flatness to 300 kpc and below 0.011 a_MOND for flatness to 1 Mpc. With each bin's baryonic mass in place of its
fitted velocity the bound to 1 Mpc is 0.007 to 0.019 a_MOND, the lightest bin's the lowest." This script computes
those ceilings (Section 2(c): the joint bounds 0.0242 and 0.0106, AQUAL with the full covariance, and the column
"AQUAL Mb rM") and validates the computation (Section 1).

The law of the bound is MOND's, a point mass in a uniform external field e, with MOND's scale a0 = a_MOND =
1.2e-10 m/s^2, the unit in which e and every field of the output are given; r_M = sqrt(G M / a0) is the MOND radius.
It uses the RAR function of McGaugh, Lelli and Schombert and the simple function (Desmond et al. 2024 Eqs. 4 and 6).
Mistele et al. number their Appendix B equations differently in two versions; this script cites the published
version (ApJL 969, L3), which numbers the deprojection B1, the covariances B2 and B3, and the coefficients B4 to B7
(arXiv v1 numbers the same equations B3 to B9).

What it computes:
  1. Validation and the truncation law.
     (a) r_M for 1e11 Msun, and r_M/e at e = 0.01 and 0.03.
     (b) The asymptotic external-field factors (Banik et al. 2024 Eqs. 37 and 38, which are Desmond et al. 2024 Eqs.
         14 and 15, and Famaey and McGaugh 2012 Eqs. 61 to 64), checked against Banik et al. 2024 Table 4.
     (c) An axisymmetric AQUAL solver for a point mass in a uniform external field (finite volumes in ln r and theta,
         Picard iteration), validated against Banik Table 4, the isolated spherical solution and its own grid.
     (d) The exact angle-averaged QUMOND lensing mass of a point mass in a uniform external field (the flux of
         nu(|g_N|) g_N through a sphere, the structure of Desmond et al. 2024 Eq. 12), validated against Banik Table 4.
     (e) The truncation law: where the angle-averaged circular velocity of the deep halo falls below the isolated
         curve, in units of r_M/e, in AQUAL and in QUMOND.
     (f) The one-dimensional formulas (Famaey and McGaugh Eqs. 59 and 60, Brouwer et al. 2021 Eq. 13) against the
         angle-averaged result.
  2. The ceilings from Mistele et al. 2024 and Brouwer et al. 2021, bin by bin.
     (a) Their plotted points, read from the vector paths of their PDF figures, checked against the five printed rows
         of Mistele Table 1, against Mistele Table 2, and against the whole of Mistele's machine-readable Table 1 (all
         189 points read); the embedded copy of the machine-readable table is checked against the data folder's.
     (b) Mistele's covariance, rebuilt from their deprojection (Appendix B, Eqs. B1 to B7), checked against the errors
         of Table 2.
     (c) The largest e consistent with flatness in each bin, AQUAL and QUMOND; the best-fit e and the fall in chi^2
         from e = 0 in each bin; and the joint bounds under other treatments of the errors, with the radii rescaled to
         H0 = 70, and with the machine-readable values in place of the readings. Brouwer's points carry diagonal
         errors.
The lensing data are embedded below with their provenance: the points of Mistele et al.'s Figures 1 and 2 and Brouwer
et al.'s Figure 3, read from the vector paths of the arXiv PDFs, and Mistele et al.'s Tables 1 and 2.

Input, under the data folder given as the first argument (default data/ at the repository root):
    mistele2024-lensing-vc-2026-11-27/table1.tsv    the machine-readable Table 1 of Mistele et al. (2024), for the
                                                    check of Section 2(a), which is skipped if the file is absent
Output: lenses/ambient_ceiling-results.txt, also printed (UTF-8, LF line endings). Its second line states the versions
of Python and numpy, and its last the run time.
Command, from the repository root (about a minute and a half, most of it the AQUAL solves and the fits of Section 2):
    python -I -B lenses/ambient_ceiling.py data
Needs numpy.
"""
import math, os, sys, time
import numpy as np

T_START = time.time()
OUT = []


def out(s=""):
    OUT.append(s)
    print(s, flush=True)


# ---------------------------------------------------------------- constants (SI)
G = 6.67430e-11
MSUN = 1.98847e30
KPC = 3.0856775814913673e19
A0 = 1.2e-10          # MOND's scale a0 = a_MOND, the unit of the ambient field e


def r_M_kpc(M_msun, a0=A0):
    return math.sqrt(G * M_msun * MSUN / a0) / KPC


# ---------------------------------------------------------------- interpolating functions
def nu_rar(y):
    """The RAR (McGaugh-Lelli-Schombert) function, Desmond et al. 2024 Eq. 6."""
    y = np.asarray(y, float)
    return 1.0 / (-np.expm1(-np.sqrt(y)))


def nu_simple(y):
    """The simple function, Desmond et al. 2024 Eq. 4."""
    y = np.asarray(y, float)
    return 0.5 + np.sqrt(0.25 + 1.0 / y)


class IF:
    """An interpolating function given as nu(y); mu(x) is built by inverting x = y nu(y)."""

    def __init__(self, name, nu):
        self.name, self.nu = name, nu
        ly = np.linspace(-34.0, 18.0, 26001)
        y = np.exp(ly)
        self._lx = np.log(y * nu(y))
        self._lmu = -np.log(nu(y))
        self._ly = ly

    def mu(self, x):
        x = np.maximum(np.asarray(x, float), 1e-300)
        return np.exp(np.interp(np.log(x), self._lx, self._lmu, right=0.0))

    def yN_of_x(self, x):
        """Newtonian argument y with y nu(y) = x (QUMOND external field e_N from total e)."""
        x = np.maximum(np.asarray(x, float), 1e-300)
        return np.exp(np.interp(np.log(x), self._lx, self._ly))

    def L(self, x, h=1e-4):
        """d ln mu / d ln x."""
        return (np.log(self.mu(x * math.exp(h))) - np.log(self.mu(x * math.exp(-h)))) / (2 * h)

    def K(self, y, h=1e-4):
        """d ln nu / d ln y."""
        return (np.log(self.nu(y * math.exp(h))) - np.log(self.nu(y * math.exp(-h)))) / (2 * h)


RAR = IF("RAR (MLS)", nu_rar)
SIMPLE = IF("simple", nu_simple)


def eta_aqual(e, f):
    """Angle-averaged asymptotic boost in AQUAL, Banik et al. 2024 Eq. 38 (Desmond Eq. 15)."""
    Le = float(f.L(e))
    return math.atan(math.sqrt(Le)) / (float(f.mu(e)) * math.sqrt(Le))


def eta_qumond(e, f):
    """Angle-averaged asymptotic boost in QUMOND, Banik et al. 2024 Eq. 37 (Desmond Eq. 14)."""
    yN = float(f.yN_of_x(e))
    return float(f.nu(yN)) * (1.0 + float(f.K(yN)) / 3.0)


# ---------------------------------------------------------------- AQUAL solver
def _block_tridiag(Ld, Dm, Ud, rhs):
    n = len(Dm)
    Dp, yp, invs = [None] * n, [None] * n, [None] * n
    Dp[0], yp[0] = Dm[0], rhs[0]
    for i in range(1, n):
        inv = np.linalg.inv(Dp[i - 1])
        invs[i - 1] = inv
        Dp[i] = Dm[i] - (Ld[i][:, None] * inv) * Ud[i - 1][None, :]
        yp[i] = rhs[i] - Ld[i] * (inv @ yp[i - 1])
    x = [None] * n
    x[n - 1] = np.linalg.solve(Dp[n - 1], yp[n - 1])
    for i in range(n - 2, -1, -1):
        x[i] = invs[i] @ (yp[i] - Ud[i] * x[i + 1])
    return np.array(x)


def solve_aqual(e, f, rmin=0.01, rmax_rt=200.0, ds=0.05, nt=48, iters=400, tol=1e-9, omega=0.7):
    """AQUAL for a point mass in a uniform external field of total value e (units a0 = 1,
    r_M = 1, so GM = 1 and V_inf = 1).  Equation: div[mu(|grad Phi|) grad Phi] = 4 pi delta.
    Phi = e z + psi.  Inner face: the exact AQUAL Gauss flux 4 pi (with the dipole of the
    external field); outer face: Dirichlet from the asymptotic solution, Famaey and McGaugh
    2012 Eqs. 61-62.  Returns the angle-averaged V_c^2 = r <d psi/dr> at the radial faces and
    the angle-averaged potential at the cell centres (zero at infinity)."""
    rt = 1.0 / e
    s0, s1 = math.log(rmin), math.log(rmax_rt * rt)
    ns = int(math.ceil((s1 - s0) / ds))
    ds = (s1 - s0) / ns
    sf = s0 + ds * np.arange(ns + 1)
    sc = 0.5 * (sf[:-1] + sf[1:])
    rf, rc = np.exp(sf), np.exp(sc)
    dth = math.pi / nt
    tf = dth * np.arange(nt + 1)
    tc = 0.5 * (tf[:-1] + tf[1:])
    cf, sft = np.cos(tf), np.sin(tf)
    ct, st = np.cos(tc), np.sin(tc)
    dmu = cf[:-1] - cf[1:]
    csint = 0.5 * (sft[1:] ** 2 - sft[:-1] ** 2)
    mu_e, Le = float(f.mu(e)), float(f.L(e))

    def psi_far(r, th):
        return -1.0 / (mu_e * r * np.sqrt(1.0 + Le * np.sin(th) ** 2))

    psi = psi_far(rc[:, None], tc[None, :])
    ghost = psi_far(math.exp(s1 + 0.5 * ds), tc)
    Fin = 2 * math.pi * (dmu + e * rmin ** 2 * csint)
    Ar = 2 * math.pi * rf[:, None] ** 2 * dmu[None, :]
    Ath = math.pi * (rf[1:] ** 2 - rf[:-1] ** 2)
    idx = np.arange(nt)
    dmax = 1.0
    for it in range(iters):
        P = np.vstack([psi, ghost[None, :]])
        dpr = (P[1:] - P[:-1]) / (rf[1:, None] * ds)
        Pp = np.concatenate([P[:, :1], P, P[:, -1:]], axis=1)
        dtc = (Pp[:, 2:] - Pp[:, :-2]) / (2 * dth)
        gt = 0.5 * (dtc[1:] + dtc[:-1]) / rf[1:, None]
        mu_r = np.maximum(f.mu(np.hypot(dpr + e * ct[None, :], gt - e * st[None, :])), 1e-12)
        dpt = (psi[:, 1:] - psi[:, :-1]) / (rc[:, None] * dth)
        grc = np.empty_like(psi)
        grc[1:-1] = (psi[2:] - psi[:-2]) / (2 * ds * rc[1:-1, None])
        grc[0] = (psi[1] - psi[0]) / (ds * rc[0])
        grc[-1] = (ghost - psi[-2]) / (2 * ds * rc[-1])
        mu_t = np.maximum(f.mu(np.hypot(0.5 * (grc[:, 1:] + grc[:, :-1]) + e * cf[None, 1:-1], dpt - e * sft[None, 1:-1])), 1e-12)
        ar = mu_r * Ar[1:] / (rf[1:, None] * ds)
        br = mu_r * e * 2 * math.pi * rf[1:, None] ** 2 * csint[None, :]
        at = mu_t * sft[None, 1:-1] * Ath[:, None] / (rc[:, None] * dth)
        bt = mu_t * (-e * sft[None, 1:-1]) * sft[None, 1:-1] * Ath[:, None]
        Dm, Ld, Ud, rhs = [], [], [], []
        for i in range(ns):
            diag = -ar[i].copy()
            rh = -br[i].copy()
            if i == ns - 1:
                rh -= ar[i] * ghost
            if i == 0:
                rh += Fin
            else:
                diag -= ar[i - 1]
                rh += br[i - 1]
            diag[:-1] -= at[i]
            diag[1:] -= at[i]
            rh[:-1] -= bt[i]
            rh[1:] += bt[i]
            D = np.zeros((nt, nt))
            D[idx, idx] = diag
            D[idx[:-1], idx[1:]] = at[i]
            D[idx[1:], idx[:-1]] = at[i]
            Dm.append(D)
            rhs.append(rh)
            Ld.append(ar[i - 1] if i > 0 else np.zeros(nt))
            Ud.append(ar[i] if i < ns - 1 else np.zeros(nt))
        new = _block_tridiag(Ld, Dm, Ud, rhs)
        dmax = float(np.max(np.abs(new - psi)) / np.max(np.abs(new)))
        psi = omega * new + (1 - omega) * psi
        if dmax < tol:
            break
    P = np.vstack([psi, ghost[None, :]])
    w = 0.5 * dmu
    rF = rf[1:]
    Vc2 = rF * (((P[1:] - P[:-1]) / (rF[:, None] * ds)) * w[None, :]).sum(axis=1)
    return {"e": e, "rF": rF, "Vc2": Vc2, "rc": rc, "psibar": (psi * w[None, :]).sum(axis=1),
            "mu_e": mu_e, "Le": Le, "iters": it + 1, "dmax": dmax, "ns": ns, "nt": nt, "ds": ds}


# ---------------------------------------------------------------- QUMOND exact angle average
_XG, _WG = np.polynomial.legendre.leggauss(600)


def qumond_vc2(r, e, f):
    """Exact angle-averaged V_c^2 (units GM = a0 = 1) of a point mass in a uniform external
    field of total value e in QUMOND: the flux of nu(|g_N|) g_N through the sphere of radius r,
    which equals the flux of the QUMOND field (the two differ by a divergence-free field)."""
    eN = float(f.yN_of_x(e)) if e > 0 else 0.0
    r = np.atleast_1d(np.asarray(r, float))
    gN = 1.0 / r ** 2
    tot = np.zeros_like(r)
    for a, b in ((-1.0, 0.0), (0.0, 0.9), (0.9, 1.0)):
        xi = 0.5 * (b - a) * _XG + 0.5 * (b + a)
        w = 0.5 * (b - a) * _WG
        g = np.sqrt(np.maximum(gN[:, None] ** 2 + eN ** 2 - 2 * gN[:, None] * eN * xi[None, :], 1e-300))
        tot += (f.nu(g) * (gN[:, None] - eN * xi[None, :]) * w[None, :]).sum(axis=1)
    return 0.5 * r * tot


def iso_vc2(r, f):
    """Isolated point mass (AQUAL = QUMOND in spherical symmetry): V^2 = nu(1/r^2)/r."""
    r = np.asarray(r, float)
    return f.nu(1.0 / r ** 2) / r


# ---------------------------------------------------------------- truncation tables
class AqualTable:
    """AQUAL truncation T(u; e) = V_c^2 / V_iso^2 at u = r e, from solves on a grid of e,
    interpolated linearly in ln e at fixed u (T is nearly universal in u in the deep regime)."""

    def __init__(self, f, egrid, **kw):
        self.f = f
        self.egrid = np.array(egrid, float)
        self.sol = {}
        self.uu = np.exp(np.linspace(math.log(1e-3), math.log(150.0), 1500))
        self.T = []
        self.P = []
        for e in self.egrid:
            s = solve_aqual(e, f, **kw)
            self.sol[e] = s
            u = s["rF"] * e
            T = s["Vc2"] / iso_vc2(s["rF"], f)
            self.T.append(np.exp(np.interp(np.log(self.uu), np.log(u), np.log(T))))
            # angle-averaged potential, as a function of u, in units of V_inf^2
            self.P.append(np.interp(np.log(self.uu), np.log(s["rc"] * e), s["psibar"]))
        self.T = np.array(self.T)
        self.P = np.array(self.P)

    def Tfun(self, u, e):
        u = np.asarray(u, float)
        if e <= 0:
            return np.ones_like(u)
        le = math.log(e)
        lg = np.log(self.egrid)
        if le <= lg[0]:
            row = self.T[0]
        elif le >= lg[-1]:
            row = self.T[-1]
        else:
            k = int(np.searchsorted(lg, le)) - 1
            t = (le - lg[k]) / (lg[k + 1] - lg[k])
            row = np.exp((1 - t) * np.log(self.T[k]) + t * np.log(self.T[k + 1]))
        lu = np.log(np.clip(u, self.uu[0], self.uu[-1]))
        val = np.exp(np.interp(lu, np.log(self.uu), np.log(row)))
        return np.where(u < self.uu[0], 1.0, val)

    def vc2(self, r, e):
        """V_c^2 / V_inf^2 at r (units r_M)."""
        r = np.asarray(r, float)
        return iso_vc2(r, self.f) * self.Tfun(r * e, e)


def qumond_T(u, e, f):
    u = np.asarray(u, float)
    if e <= 0:
        return np.ones_like(u)
    r = u / e
    return qumond_vc2(r, e, f) / iso_vc2(r, f)


def radius_of_drop(Tfun, frac, ulo=1e-3, uhi=100.0):
    """Smallest u at which T falls to (1 - frac) (T is V^2 ratio; frac on V means T = (1-frac)^2)."""
    target = (1.0 - frac) ** 2
    uu = np.exp(np.linspace(math.log(ulo), math.log(uhi), 4000))
    T = Tfun(uu)
    k = np.argmax(T < target)
    if T[k] >= target:
        return float("nan")
    a, b = uu[k - 1], uu[k]
    for _ in range(60):
        m = math.sqrt(a * b)
        if Tfun(np.array([m]))[0] < target:
            b = m
        else:
            a = m
    return math.sqrt(a * b)


def one_d_ratio(gN, e, f):
    """One-dimensional external-field formula, Famaey and McGaugh 2012 Eq. 59 (AQUAL) and
    Eq. 60 (QUMOND), which coincide in 1D: g = (g_N + e_N) nu(g_N + e_N) - e, with e the
    total external field and e_N its Newtonian value; returned as g / g_iso."""
    eN = float(f.yN_of_x(e)) if e > 0 else 0.0
    gN = np.asarray(gN, float)
    g = (gN + eN) * f.nu(gN + eN) - e
    return g / (gN * f.nu(gN))


def chae_nu(z, e):
    """Brouwer et al. 2021 Eq. 13 (Chae et al. 2020 Eq. 6)."""
    A = e * (1 + e / 2) / (1 + e)
    B = 1 + e
    return 0.5 - A / z + np.sqrt((0.5 - A / z) ** 2 + B / z)


EGRID = [0.002, 0.003, 0.005, 0.007, 0.01, 0.014, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5]


def section1():
    out("=" * 100)
    out("SECTION 1. VALIDATION AND THE TRUNCATION LAW")
    out("=" * 100)
    out("Constants: G = %.5e, Msun = %.5e kg, kpc = %.6e m, a0 = %.2e m/s^2." % (G, MSUN, KPC, A0))
    out("")
    out("1(a) The MOND radius r_M and the radius r_M/e at which an ambient field e truncates the phantom halo.")
    rM = r_M_kpc(1e11)
    out("  r_M = sqrt(G M / a0) for M = 1e11 Msun: %.3f kpc" % rM)
    for e in (0.01, 0.03):
        out("  r_M / e at e = %.2f: %.3f Mpc" % (e, rM / e / 1000))
    out("  At r = r_M/e the internal Newtonian field is e^2 a0 and the deep-MOND field sqrt(a0 g_N) equals e a0:")
    for e in (0.003, 0.01, 0.03, 0.1):
        out("    e = %-6g  g_N(r_M/e) = e^2 a0 = %.3e m/s^2" % (e, e * e * A0))
    out("  The h70 convention: lensing masses scale as h^-2 and radii as h^-1, so r_M/R and g_N = GM/R^2 do not")
    out("  depend on H0 when r_M comes from the baryonic mass. A measured velocity does not depend on h, so when")
    out("  r_M = V_flat^2/a0 is used instead (the baseline of Section 2), the bound on e scales approximately as H0;")
    out("  Section 2(c) computes the factor by rescaling the radii.")
    out("")
    out("1(b) The asymptotic external-field factors against Banik et al. 2024 Table 4.")
    ge = (232.8e3) ** 2 / (8.2 * KPC) / A0
    out("  Banik's field: v_c = 232.8 km/s at R0 = 8.2 kpc gives g_e = %.4f a0 (Banik: 1.785 a0)." % ge)
    tab4 = {("simple", "AQUAL"): 1.4056, ("simple", "QUMOND"): 1.4228, ("RAR (MLS)", "AQUAL"): 1.3508, ("RAR (MLS)", "QUMOND"): 1.3692}
    a4 = {("simple", "AQUAL"): 0.96, ("simple", "QUMOND"): 1.0, ("RAR (MLS)", "AQUAL"): 0.84, ("RAR (MLS)", "QUMOND"): 0.88}
    for f in (SIMPLE, RAR):
        for th, fn in (("AQUAL", eta_aqual), ("QUMOND", eta_qumond)):
            eta = fn(ge, f)
            ag = (math.sqrt(eta) - 1) / 0.193
            out("    %-10s %-7s eta = %.4f (Table 4: %.4f), alpha_grav = %.2f (Table 4: %.2f)" % (f.name, th, eta, tab4[(f.name, th)], ag, a4[(f.name, th)]))
    out("  Check of (1+L_e)(1+K_e) = 1 (Banik): simple %.6f, RAR %.6f" % (
        (1 + SIMPLE.L(ge)) * (1 + SIMPLE.K(SIMPLE.yN_of_x(ge))), (1 + RAR.L(ge)) * (1 + RAR.K(RAR.yN_of_x(ge)))))
    out("    simple function: AQUAL %.4f, QUMOND %.4f at 0.1 a0; AQUAL %.4f, QUMOND %.4f at 1.8 a0" % (
        eta_aqual(0.1, SIMPLE), eta_qumond(0.1, SIMPLE), eta_aqual(1.8, SIMPLE), eta_qumond(1.8, SIMPLE)))
    out("  Deep-regime limits: eta_AQUAL -> (pi/4)/e and eta_QUMOND -> (5/6)/e, so the Keplerian asymptote")
    out("  V^2 = eta GM/r meets V_inf^2 = sqrt(G M a0) at r_x = eta r_M = (pi/4) r_M/e (AQUAL) or (5/6) r_M/e (QUMOND).")
    for e in (0.003, 0.01, 0.03, 0.1):
        out("    e = %-6g  RAR function: e*eta_AQUAL = %.4f, e*eta_QUMOND = %.4f   (pi/4 = %.4f, 5/6 = %.4f)" % (
            e, e * eta_aqual(e, RAR), e * eta_qumond(e, RAR), math.pi / 4, 5 / 6))
    out("")
    out("1(c) The AQUAL solver: validation.")
    for f, ref in ((SIMPLE, 1.4056), (RAR, 1.3508)):
        t0 = time.time()
        s = solve_aqual(1.785, f, rmin=0.01, rmax_rt=300.0, ds=0.05, nt=48)
        k = np.searchsorted(s["rF"], [10.0, 30.0, 100.0])
        out("  (i) %-10s at e = 1.785: r V_c^2 at r = 10, 30, 100 r_M = %s; Banik Table 4 AQUAL %.4f; %d iterations, %.1f s" % (
            f.name, np.round(s["rF"][k] * s["Vc2"][k], 4), ref, s["iters"], time.time() - t0))
    s = solve_aqual(1e-4, RAR, rmin=0.01, rmax_rt=100.0, ds=0.05, nt=48)
    probe = np.array([0.3, 1.0, 3.0, 10.0, 30.0])
    v = np.interp(np.log(probe), np.log(s["rF"]), s["Vc2"])
    out("  (ii) isolated limit, e = 1e-4 (r_t = 1e4 r_M), V_c^2 / V_iso^2 at r = %s r_M: %s" % (probe, np.round(v / iso_vc2(probe, RAR), 6)))
    out("       (agreement to 1.5e-4 or better, the largest departure sitting next to the inner boundary; the")
    out("       external-field deficit expected at these radii, second order in r/r_t, is below 2e-6)")
    base = None
    for (ds, nt, rmin, rmx) in ((0.05, 48, 0.01, 200.0), (0.03, 72, 0.01, 200.0), (0.05, 48, 0.003, 1000.0)):
        s = solve_aqual(0.01, RAR, rmin=rmin, rmax_rt=rmx, ds=ds, nt=nt)
        uu = np.array([0.3, 0.5, 1.0, 2.0, 5.0])
        T = np.interp(np.log(uu / 0.01), np.log(s["rF"]), s["Vc2"]) / iso_vc2(uu / 0.01, RAR)
        if base is None:
            base = T
        out("  (iii) grid: ds = %.2f, n_theta = %d, r_min = %.3f r_M, r_max = %g r_t: T(u = 0.3, 0.5, 1, 2, 5) = %s  (max change %.1e)" % (
            ds, nt, rmin, rmx, np.round(T, 5), np.max(np.abs(T - base))))
    s = solve_aqual(0.01, RAR)
    k = np.searchsorted(s["rF"] * 0.01, [20.0, 50.0])
    out("  (iv) far field at e = 0.01: r V_c^2 at u = 20, 50 = %s; eta_AQUAL (Eq. 38) = %.3f" % (np.round(s["rF"][k] * s["Vc2"][k], 3), eta_aqual(0.01, RAR)))
    out("")
    out("1(d) The exact angle-averaged QUMOND lensing mass: validation.")
    for f, ref in ((SIMPLE, 1.4228), (RAR, 1.3692)):
        rr = np.array([30.0, 100.0])
        out("  %-10s e = 1.785: r V_c^2 at r = 30, 100 r_M = %s; Banik Table 4 QUMOND %.4f" % (f.name, np.round(rr * qumond_vc2(rr, 1.785, f), 4), ref))
    rr = np.array([20.0, 50.0]) / 0.01
    out("  RAR e = 0.01: r V_c^2 at u = 20, 50 = %s; eta_QUMOND (Eq. 37) = %.3f" % (np.round(rr * qumond_vc2(rr, 0.01, RAR), 3), eta_qumond(0.01, RAR)))
    out("  Small-u expansion in the deep regime: T = 1 - (5/24) u^4 (derived here); at u = 0.2, 0.3, e = 0.003: T - 1 = %s, -(5/24)u^4 = %s" % (
        np.round(qumond_T(np.array([0.2, 0.3]), 0.003, RAR) - 1, 6), np.round(-(5 / 24) * np.array([0.2, 0.3]) ** 4, 6)))
    out("")
    t0 = time.time()
    tab = AqualTable(RAR, EGRID)
    out("AQUAL tables solved for e = %s (RAR function), %.0f s; worst final relative change %.1e." % (
        EGRID, time.time() - t0, max(tab.sol[e]["dmax"] for e in EGRID)))
    out("")
    out("1(e) The truncation law. u = r/(r_M/e). T = V_c^2/V_iso^2 (angle-averaged lensing velocity, RAR function).")
    out("  %-7s %-7s %8s %8s %8s %8s %8s %8s   u at which V falls by 2%%, 5%%, 10%%, 20%%" % ("e", "law", "T(0.1)", "T(0.3)", "T(0.5)", "T(1)", "T(2)", "u_x"))
    for e in (0.003, 0.01, 0.03, 0.1):
        for law in ("AQUAL", "QUMOND"):
            if law == "AQUAL":
                Tf = lambda u, e=e: tab.Tfun(u, e)
                ux = e * eta_aqual(e, RAR)
            else:
                Tf = lambda u, e=e: qumond_T(u, e, RAR)
                ux = e * eta_qumond(e, RAR)
            Tv = Tf(np.array([0.1, 0.3, 0.5, 1.0, 2.0]))
            drops = [radius_of_drop(Tf, q) for q in (0.02, 0.05, 0.10, 0.20)]
            out("  %-7g %-7s %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f   %s" % (e, law, *Tv, ux, "  ".join("%.3f" % d for d in drops)))
    out("  For M = 1e11 Msun (r_M = %.2f kpc), the radii (kpc) at which the lensing velocity falls by 5%% and 10%%:" % rM)
    for e in (0.01, 0.03):
        for law in ("AQUAL", "QUMOND"):
            Tf = (lambda u, e=e: tab.Tfun(u, e)) if law == "AQUAL" else (lambda u, e=e: qumond_T(u, e, RAR))
            d5, d10 = radius_of_drop(Tf, 0.05), radius_of_drop(Tf, 0.10)
            out("    e = %.2f %-7s r_M/e = %6.0f kpc; 5%% drop at %6.0f kpc, 10%% drop at %6.0f kpc" % (e, law, rM / e, d5 * rM / e, d10 * rM / e))
    ua, ub = 0.1, 0.2
    for law, Tf in (("AQUAL", lambda u: tab.Tfun(u, 0.003)), ("QUMOND", lambda u: qumond_T(u, 0.003, RAR))):
        da, db = 1 - float(Tf(np.array([ua]))[0]), 1 - float(Tf(np.array([ub]))[0])
        out("  Onset of the deficit, e = 0.003: 1 - T = %.2e at u = 0.1 and %.2e at u = 0.2, a local power of %.2f (%s)" % (
            da, db, math.log(db / da) / math.log(ub / ua), law))
    out("  The AQUAL deficit begins at second order in u, the QUMOND deficit at fourth order, so the AQUAL halo")
    out("  falls off earlier; both reach their Keplerian asymptotes beyond u of a few.")
    out("")
    out("1(f) One-dimensional formulas against the angle average (e = 0.01, RAR function; Brouwer Eq. 13 uses the simple function).")
    e = 0.01
    uu = np.array([0.1, 0.3, 0.5, 1.0, 2.0])
    rr = uu / e
    gN = 1.0 / rr ** 2
    out("  u                       %s" % "  ".join("%7.2f" % u for u in uu))
    out("  1D (Eqs. 59 = 60), V^2  %s" % "  ".join("%7.4f" % v for v in one_d_ratio(gN, e, RAR)))
    out("  3D AQUAL, V^2           %s" % "  ".join("%7.4f" % v for v in tab.Tfun(uu, e)))
    out("  3D QUMOND, V^2          %s" % "  ".join("%7.4f" % v for v in qumond_T(uu, e, RAR)))
    z = gN
    eNs = float(SIMPLE.yN_of_x(e))
    ratio = chae_nu(z, e) * z / ((z + eNs) * SIMPLE.nu(z + eNs) - e)
    out("  Brouwer Eq. 13 divided by the 1D simple-function law with e the total field: %s" % np.round(ratio, 10))
    out("  The 1D formula subtracts the external field linearly and overstates the suppression of the angle-averaged")
    out("  lensing mass inside r_M/e, where the true deficit is of second (AQUAL) or fourth (QUMOND) order.")
    return tab


# ---------------------------------------------------------------- embedded data
# Mistele et al. 2024 (ApJL 969, L3), arXiv v1 PDF. Read from the vector paths of Figure 1
# (page 4) and Figure 2 (page 5) by scripts that parse the PDF (not part of the deposit); the readings
# reproduce the printed Table 1 and Table 2 and the machine-readable Table 1 of the published
# version, embedded further below (Section 2(a)). R in kpc and V in km/s at H0 = 73.
# MISTELE_FIG1[(sample, bin)] = [(R, V, sigma_stat, kind)], kind: open (R < 50 kpc, not yet a point
# mass), fill (isolation certain), light (R > 300 kpc, isolation less certain).
MISTELE_FIG1 = {
    ('All', 1): [(33.9, 117.61, 24.66, 'open'), (46.1, 115.19, 23.9, 'open'), (62.7, 129.49, 20.53, 'fill'), (85.3, 134.26, 19.29, 'fill'), (115.9, 137.72, 18.55, 'fill'), (157.5, 153.63, 16.51, 'fill'), (214.1, 129.24, 19.63, 'fill'), (291.1, 132.43, 19.23, 'fill'), (395.7, 121.4, 21.13, 'light'), (537.8, 133.66, 19.38, 'light'), (731.1, 150.06, 17.53, 'light'), (993.8, 118.76, 22.63, 'light')],
    ('All', 2): [(33.9, 114.28, 33.11, 'open'), (46.1, 148.83, 23.92, 'open'), (62.7, 161.46, 20.98, 'fill'), (85.3, 164.38, 19.91, 'fill'), (115.9, 196.02, 16.34, 'fill'), (157.5, 182.87, 17.37, 'fill'), (214.1, 200.65, 15.75, 'fill'), (291.1, 169.05, 18.72, 'fill'), (395.7, 180.78, 17.59, 'light'), (537.8, 158.59, 20.22, 'light'), (731.1, 157.9, 20.54, 'light'), (993.8, 141.45, 23.41, 'light')],
    ('All', 3): [(33.9, 167.26, 19.68, 'open'), (46.1, 207.9, 14.86, 'open'), (62.7, 204.21, 14.36, 'fill'), (85.3, 202.25, 14.08, 'fill'), (115.9, 211.52, 13.16, 'fill'), (157.5, 199.4, 13.78, 'fill'), (214.1, 186.21, 14.66, 'fill'), (291.1, 218.48, 12.49, 'fill'), (395.7, 223.61, 12.26, 'light'), (537.8, 231.3, 11.93, 'light'), (731.1, 214.61, 13.01, 'light'), (993.8, 201.4, 14.15, 'light')],
    ('All', 4): [(33.9, 234.57, 13.73, 'open'), (46.1, 219.0, 13.65, 'open'), (62.7, 266.01, 10.59, 'fill'), (85.3, 267.78, 10.21, 'fill'), (115.9, 242.26, 11.02, 'fill'), (157.5, 254.91, 10.33, 'fill'), (214.1, 259.28, 10.08, 'fill'), (291.1, 267.78, 9.77, 'fill'), (395.7, 256.97, 10.21, 'light'), (537.8, 267.74, 9.87, 'light'), (731.1, 253.16, 10.55, 'light'), (993.8, 253.43, 10.75, 'light')],
    ('ETG', 2): [(33.9, 119.59, 54.38, 'open'), (46.1, 152.77, 40.25, 'open'), (62.7, 207.46, 28.75, 'fill'), (85.2, 203.17, 28.28, 'fill'), (115.9, 179.99, 31.54, 'fill'), (157.5, 143.29, 39.34, 'fill'), (214.1, 222.01, 25.34, 'fill'), (291.1, 193.08, 29.29, 'fill'), (395.7, 212.01, 26.84, 'light'), (537.9, 177.32, 32.38, 'light'), (731.1, 208.65, 27.9, 'light'), (993.8, 203.46, 29.18, 'light')],
    ('ETG', 3): [(33.9, 148.53, 30.21, 'open'), (46.1, 198.92, 21.47, 'open'), (62.7, 216.15, 18.82, 'fill'), (85.2, 211.61, 18.67, 'fill'), (115.9, 230.9, 16.84, 'fill'), (157.5, 193.6, 19.94, 'fill'), (214.1, 166.03, 23.11, 'fill'), (291.1, 223.09, 17.24, 'fill'), (395.7, 239.15, 16.21, 'light'), (537.9, 250.53, 15.57, 'light'), (731.1, 246.68, 16.02, 'light'), (993.8, 242.86, 16.63, 'light')],
    ('ETG', 4): [(33.9, 243.22, 14.45, 'open'), (46.1, 217.42, 15.08, 'open'), (62.7, 271.99, 11.38, 'fill'), (85.2, 267.83, 11.26, 'fill'), (115.9, 243.93, 12.1, 'fill'), (157.5, 260.76, 11.19, 'fill'), (214.1, 276.12, 10.51, 'fill'), (291.1, 273.04, 10.65, 'fill'), (395.7, 264.62, 11.02, 'light'), (537.9, 270.35, 10.86, 'light'), (731.1, 256.6, 11.59, 'light'), (993.8, 254.51, 11.92, 'light')],
    ('LTG', 1): [(33.9, 102.67, 29.48, 'open'), (46.1, 104.84, 27.43, 'open'), (62.7, 130.66, 21.2, 'fill'), (85.2, 134.04, 20.12, 'fill'), (115.9, 134.54, 19.78, 'fill'), (157.5, 152.86, 17.29, 'fill'), (214.1, 130.26, 20.29, 'fill'), (291.1, 136.33, 19.45, 'fill'), (395.7, 111.53, 23.95, 'light'), (537.9, 124.26, 21.73, 'light'), (731.2, 132.89, 20.62, 'light'), (993.8, 99.54, 28.15, 'light')],
    ('LTG', 2): [(33.9, 111.48, 41.72, 'open'), (46.1, 146.81, 29.74, 'open'), (62.7, 134.16, 30.65, 'fill'), (85.2, 142.04, 28.03, 'fill'), (115.9, 203.04, 19.1, 'fill'), (157.5, 198.6, 19.36, 'fill'), (214.1, 190.02, 20.1, 'fill'), (291.1, 156.88, 24.34, 'fill'), (395.7, 164.65, 23.3, 'light'), (537.9, 149.33, 25.88, 'light'), (731.2, 128.66, 30.36, 'light'), (993.8, 101.73, 39.2, 'light')],
    ('LTG', 3): [(33.9, 186.77, 25.94, 'open'), (46.1, 217.34, 20.6, 'open'), (62.7, 190.39, 22.23, 'fill'), (85.2, 191.66, 21.4, 'fill'), (115.9, 188.98, 21.11, 'fill'), (157.5, 205.23, 19.1, 'fill'), (214.1, 204.83, 18.96, 'fill'), (291.1, 213.71, 18.12, 'fill'), (395.7, 206.88, 18.74, 'light'), (537.9, 210.29, 18.56, 'light'), (731.2, 176.97, 22.3, 'light'), (993.8, 149.28, 26.93, 'light')],
    ('LTG', 4): [(33.9, 183.23, 43.71, 'open'), (46.1, 226.73, 32.08, 'open'), (62.7, 235.38, 28.74, 'fill'), (85.2, 267.62, 24.12, 'fill'), (115.9, 234.63, 26.76, 'fill'), (157.5, 227.53, 26.85, 'fill'), (214.1, 168.39, 35.8, 'fill'), (291.1, 243.97, 24.68, 'fill'), (395.7, 221.53, 27.14, 'light'), (537.9, 256.32, 23.58, 'light'), (731.2, 238.15, 25.62, 'light'), (993.8, 248.82, 25.01, 'light')],
}
# MISTELE_FIG2[bin] = [(R, V, sigma_stat, sigma_sys)] for the whole sample, all 15 radial bins that
# are plotted (bins with negative stacked acceleration are absent); sigma_sys is the half-width of
# the grey systematic band.
MISTELE_FIG2 = {
    1: [(33.9, 117.6, 24.66, 2.77), (46.1, 115.18, 23.89, 1.23), (62.7, 129.47, 20.53, 5.03), (85.2, 134.23, 19.28, 2.23), (115.9, 137.71, 18.55, 1.88), (157.5, 153.59, 16.51, 3.43), (214.1, 129.21, 19.63, 7.02), (291.0, 132.42, 19.21, 1.82), (395.7, 121.38, 21.13, 6.56), (537.8, 133.63, 19.38, 2.91), (731.1, 150.04, 17.52, 5.14), (993.8, 118.75, 22.63, 12.11), (1351.0, 70.89, 39.64, 9.13)],
    2: [(33.9, 114.27, 33.09, 18.05), (46.1, 148.81, 23.91, 0.74), (62.7, 161.42, 20.97, 4.78), (85.2, 164.35, 19.92, 2.65), (115.9, 195.97, 16.34, 0.74), (157.5, 182.82, 17.37, 5.2), (214.1, 200.62, 15.74, 1.82), (291.0, 169.0, 18.72, 7.8), (395.7, 180.74, 17.59, 4.36), (537.8, 158.56, 20.21, 8.73), (731.1, 157.86, 20.53, 5.27), (993.8, 141.42, 23.4, 8.68), (1351.0, 110.53, 31.3, 14.56), (1836.5, 132.34, 30.07, 35.83)],
    3: [(33.9, 167.26, 19.68, 5.83), (46.1, 207.9, 14.85, 6.25), (62.7, 204.2, 14.35, 6.86), (85.2, 202.25, 14.08, 4.89), (115.9, 211.51, 13.15, 0.21), (157.5, 199.41, 13.79, 3.39), (214.1, 186.22, 14.66, 4.47), (291.0, 218.47, 12.49, 7.12), (395.7, 223.59, 12.26, 5.77), (537.8, 231.3, 11.93, 5.14), (731.1, 214.59, 13.0, 11.59), (993.8, 201.38, 14.15, 17.72), (1351.0, 189.38, 15.72, 29.8), (1836.5, 155.52, 22.01, 66.3), (2496.3, 151.66, 31.7, 110.96)],
    4: [(33.9, 234.59, 13.73, 0.62), (46.1, 219.03, 13.65, 0.24), (62.7, 266.04, 10.59, 2.78), (85.2, 267.81, 10.2, 1.68), (115.9, 242.28, 11.02, 4.53), (157.5, 254.94, 10.33, 2.36), (214.1, 259.31, 10.09, 4.97), (291.0, 267.81, 9.78, 2.48), (395.7, 257.0, 10.21, 6.72), (537.8, 267.76, 9.86, 6.16), (731.1, 253.17, 10.56, 16.0), (993.8, 253.45, 10.77, 20.26), (1351.0, 241.96, 11.78, 41.19), (1836.5, 232.89, 14.06, 72.54), (2496.3, 227.03, 20.28, 150.57)],
}
# Brouwer et al. 2021 (A&A 650, A113), arXiv v1 PDF, Figure 3 (page 13), lensing rotation curves
# of isolated KiDS-bright lenses in four stellar-mass bins labelled by log <M_gal / (h70^-2 Msun)>.
# BROUWER_FIG3[(method, logMgal)] = [(R in h70^-1 Mpc, V, sigma_lo, sigma_hi)], H0 = 70.
# SIS: black points with 1 sigma errors; PPL: blue points, 16th to 84th percentiles, plotted with
# a small horizontal offset for legibility.
BROUWER_FIG3 = {
    ('PPL', 10.14): [(0.03804, 98.96, 17.09, 46.53), (0.05172, 113.95, 9.56, 29.35), (0.0703, 127.16, 10.53, 18.1), (0.09556, 130.43, 11.85, 16.15), (0.1299, 127.48, 10.71, 13.79), (0.17659, 122.68, 9.4, 11.94), (0.24005, 119.56, 8.46, 10.34), (0.32631, 120.9, 8.1, 9.41), (0.44357, 127.58, 8.94, 9.74), (0.60297, 135.49, 9.64, 9.32), (0.81966, 136.24, 10.02, 9.6), (1.11424, 129.99, 9.9, 9.68), (1.51457, 121.32, 9.92, 9.82), (2.05884, 112.53, 10.43, 11.12), (2.79877, 103.73, 11.2, 13.63)],
    ('PPL', 10.57): [(0.03804, 129.01, 25.27, 61.43), (0.05172, 144.8, 13.48, 40.56), (0.0703, 161.16, 12.03, 24.54), (0.09556, 171.15, 13.03, 19.56), (0.1299, 179.09, 11.14, 15.71), (0.17659, 190.11, 10.01, 12.83), (0.24005, 199.05, 9.77, 11.17), (0.32631, 201.15, 9.17, 10.01), (0.44357, 197.3, 8.72, 9.51), (0.60297, 190.38, 8.56, 9.02), (0.81966, 181.19, 9.08, 9.36), (1.11424, 168.46, 9.81, 9.82), (1.51457, 153.73, 10.06, 10.21), (2.05884, 139.53, 10.34, 11.14), (2.79877, 126.25, 10.92, 12.9)],
    ('PPL', 10.78): [(0.03804, 135.99, 23.63, 61.3), (0.05172, 156.22, 12.13, 38.96), (0.0703, 174.5, 11.34, 23.94), (0.09556, 184.62, 12.54, 19.81), (0.1299, 191.27, 11.45, 16.0), (0.17659, 195.39, 10.28, 13.23), (0.24005, 201.86, 9.7, 11.47), (0.32631, 209.2, 9.39, 10.3), (0.44357, 213.98, 8.96, 9.5), (0.60297, 216.32, 8.7, 9.12), (0.81966, 214.98, 8.63, 8.84), (1.11424, 208.87, 8.97, 8.98), (1.51457, 198.71, 9.95, 9.91), (2.05884, 185.88, 11.51, 11.93), (2.79877, 171.4, 13.2, 15.09)],
    ('PPL', 10.96): [(0.03804, 146.02, 18.6, 41.48), (0.05172, 175.13, 9.4, 23.14), (0.0703, 203.17, 10.28, 13.52), (0.09556, 212.91, 11.08, 13.18), (0.1299, 217.15, 9.43, 10.95), (0.17659, 228.3, 8.58, 9.4), (0.24005, 232.09, 8.37, 8.77), (0.32631, 230.03, 7.93, 8.11), (0.44357, 231.29, 8.19, 8.13), (0.60297, 230.82, 8.21, 8.29), (0.81966, 227.17, 8.22, 8.08), (1.11424, 219.63, 8.61, 8.57), (1.51457, 206.73, 9.37, 9.44), (2.05884, 191.72, 10.59, 11.37), (2.79877, 176.49, 12.64, 15.28)],
    ('SIS', 10.14): [(0.03539, 123.64, 17.65, 17.65), (0.04811, 137.88, 15.79, 15.79), (0.0654, 141.53, 15.4, 15.4), (0.0889, 153.83, 14.26, 14.26), (0.12084, 147.07, 14.99, 14.99), (0.16427, 136.9, 16.25, 16.25), (0.2233, 116.53, 19.24, 19.24), (0.30354, 99.24, 22.78, 22.78), (0.41262, 103.59, 22.05, 22.05), (0.5609, 136.12, 17.0, 17.0), (0.76246, 164.41, 14.33, 14.33), (1.0365, 151.14, 15.9, 15.9), (1.4089, 132.51, 18.59, 18.59), (1.9152, 102.42, 24.45, 24.45), (2.6035, 106.36, 23.85, 23.85)],
    ('SIS', 10.57): [(0.03539, 142.6, 20.78, 20.78), (0.04811, 153.25, 19.17, 19.17), (0.0654, 162.44, 18.12, 18.12), (0.0889, 172.85, 17.1, 17.1), (0.12084, 173.17, 17.21, 17.21), (0.16427, 171.39, 17.53, 17.53), (0.2233, 208.25, 14.55, 14.55), (0.30354, 200.33, 15.26, 15.26), (0.41262, 215.88, 14.32, 14.32), (0.5609, 183.87, 17.01, 17.01), (0.76246, 193.26, 16.43, 16.43), (1.0365, 217.74, 14.85, 14.85), (1.4089, 164.0, 20.09, 20.09), (1.9152, 145.65, 23.01, 23.01), (2.6035, 107.19, 31.55, 31.55)],
    ('SIS', 10.78): [(0.03539, 142.76, 22.18, 22.18), (0.04811, 184.07, 16.99, 16.99), (0.0654, 191.64, 16.3, 16.3), (0.0889, 182.41, 17.33, 17.33), (0.12084, 194.7, 16.34, 16.34), (0.16427, 210.22, 15.23, 15.23), (0.2233, 169.16, 19.13, 19.13), (0.30354, 228.06, 14.31, 14.31), (0.41262, 200.87, 16.43, 16.43), (0.5609, 226.55, 14.73, 14.73), (0.76246, 214.54, 15.79, 15.79), (1.0365, 228.44, 15.05, 15.05), (1.4089, 203.07, 17.26, 17.26), (1.9152, 228.31, 15.6, 15.6), (2.6035, 163.17, 22.1, 22.1)],
    ('SIS', 10.96): [(0.03539, 167.5, 19.13, 19.13), (0.04811, 192.54, 16.26, 16.26), (0.0654, 212.54, 14.68, 14.68), (0.0889, 241.29, 13.06, 13.06), (0.12084, 199.55, 15.99, 15.99), (0.16427, 224.5, 14.35, 14.35), (0.2233, 259.16, 12.53, 12.53), (0.30354, 218.79, 15.0, 15.0), (0.41262, 235.72, 14.08, 14.08), (0.5609, 243.1, 13.82, 13.82), (0.76246, 227.8, 14.96, 14.96), (1.0365, 237.02, 14.62, 14.62), (1.4089, 241.58, 14.6, 14.6), (1.9152, 198.95, 18.05, 18.05), (2.6035, 186.53, 19.5, 19.5)],
}


# ---------------------------------------------------------------- Mistele et al. 2024: tables and deprojection
MISTELE_TABLE1 = {   # the printed Table 1: All sample, first five rows: V (stat, sys), bins 1-4
    1: [(117.6, 24.7, 2.8), (115.2, 23.9, 1.2), (129.5, 20.5, 5.0), (134.2, 19.3, 2.2), (137.7, 18.6, 1.9)],
    2: [(114.3, 33.1, 18.1), (148.8, 23.9, 0.7), (161.4, 21.0, 4.8), (164.4, 19.9, 2.7), (196.0, 16.3, 0.7)],
    3: [(167.3, 19.7, 5.8), (207.9, 14.9, 6.2), (204.2, 14.4, 6.9), (202.3, 14.1, 4.9), (211.5, 13.2, 0.2)],
    4: [(234.6, 13.7, 0.6), (219.0, 13.6, 0.2), (266.0, 10.6, 2.8), (267.8, 10.2, 1.7), (242.3, 11.0, 4.5)],
}
MISTELE_TABLE1_LOGR = [1.53, 1.66, 1.80, 1.93, 2.06]
# Table 2: (sample, bin) -> (log Mb, Vflat<300, err, Vflat<1000, err); log Mb from the R<1000 rows
MISTELE_TABLE2 = {
    ("All", 1): (10.11, 137.3, 11.5, 135.8, 9.6), ("All", 2): (10.66, 182.1, 10.8, 175.3, 9.3),
    ("All", 3): (10.96, 204.7, 8.2, 211.0, 6.6), ("All", 4): (11.29, 260.2, 6.2, 259.4, 5.1),
    ("LTG", 1): (10.08, 137.4, 11.9, 131.8, 10.4), ("LTG", 2): (10.66, 180.1, 13.6, 169.4, 12.1),
    ("LTG", 3): (10.95, 200.5, 11.9, 197.5, 10.1), ("LTG", 4): (11.23, 236.1, 15.9, 238.9, 12.8),
    ("ETG", 2): (10.68, 197.4, 17.7, 199.4, 14.5), ("ETG", 3): (10.97, 211.0, 11.3, 227.2, 8.7),
    ("ETG", 4): (11.30, 266.5, 6.7, 264.7, 5.6),
}
H0_MISTELE, H0_BROUWER = 73.0, 70.0
# Mistele et al. 2024, the machine-readable Table 1 of the published version (the publisher's file
# apjlad54b0t1_mrt.txt), which the data folder holds as mistele2024-lensing-vc-2026-11-27/table1.tsv.
# The 45 rows of the All, LTG and ETG samples are copied here verbatim; the two samples not split by mass
# are not used. Columns: sample, R (kpc, H0 = 73), then V_c, its statistical and its systematic error
# (km/s) for mass bins 1 to 4. Blank cells are radial bins without a measurement.
MISTELE_MRT = """
| All | 33.94 | 117.60 | 24.66 | 2.77 | 114.28 | 33.10 | 18.05 | 167.29 | 19.68 | 5.82 | 234.59 | 13.73 | 0.61 |
| All | 46.13 | 115.20 | 23.89 | 1.23 | 148.82 | 23.91 | 0.74 | 207.91 | 14.86 | 6.25 | 219.03 | 13.65 | 0.24 |
| All | 62.71 | 129.48 | 20.53 | 5.03 | 161.44 | 20.97 | 4.78 | 204.22 | 14.36 | 6.86 | 266.03 | 10.58 | 2.78 |
| All | 85.24 | 134.24 | 19.29 | 2.23 | 164.37 | 19.91 | 2.66 | 202.28 | 14.07 | 4.89 | 267.80 | 10.21 | 1.68 |
| All | 115.88 | 137.72 | 18.55 | 1.88 | 195.99 | 16.34 | 0.74 | 211.54 | 13.16 | 0.22 | 242.28 | 11.02 | 4.53 |
| All | 157.52 | 153.61 | 16.51 | 3.43 | 182.84 | 17.37 | 5.20 | 199.42 | 13.79 | 3.39 | 254.93 | 10.33 | 2.36 |
| All | 214.12 | 129.24 | 19.63 | 7.02 | 200.63 | 15.75 | 1.82 | 186.23 | 14.66 | 4.47 | 259.31 | 10.09 | 4.97 |
| All | 291.07 | 132.43 | 19.22 | 1.81 | 169.03 | 18.72 | 7.81 | 218.50 | 12.49 | 7.13 | 267.81 | 9.78 | 2.48 |
| All | 395.66 | 121.39 | 21.12 | 6.56 | 180.77 | 17.60 | 4.37 | 223.62 | 12.26 | 5.77 | 256.99 | 10.21 | 6.72 |
| All | 537.85 | 133.65 | 19.38 | 2.91 | 158.57 | 20.21 | 8.73 | 231.32 | 11.93 | 5.14 | 267.75 | 9.86 | 6.16 |
| All | 731.13 | 150.06 | 17.52 | 5.14 | 157.88 | 20.54 | 5.26 | 214.62 | 13.01 | 11.59 | 253.18 | 10.56 | 15.99 |
| All | 993.86 | 118.75 | 22.63 | 12.11 | 141.44 | 23.40 | 8.69 | 201.41 | 14.15 | 17.72 | 253.44 | 10.76 | 20.25 |
| All | 1351.01 | 70.90 | 39.65 | 9.13 | 110.54 | 31.30 | 14.57 | 189.40 | 15.72 | 29.80 | 241.96 | 11.78 | 41.18 |
| All | 1836.51 |   |   |   | 132.34 | 30.08 | 35.83 | 155.53 | 22.01 | 66.31 | 232.89 | 14.07 | 72.54 |
| All | 2496.47 |   |   |   |   |   |   | 151.68 | 31.70 | 110.98 | 227.03 | 20.28 | 150.56 |
| LTG | 33.94 | 102.67 | 29.48 | 1.75 | 111.47 | 41.71 | 25.30 | 186.77 | 25.95 | 0.08 | 183.25 | 43.71 | 13.71 |
| LTG | 46.13 | 104.83 | 27.43 | 0.48 | 146.80 | 29.73 | 0.10 | 217.35 | 20.59 | 9.83 | 226.75 | 32.09 | 9.87 |
| LTG | 62.71 | 130.66 | 21.19 | 3.55 | 134.16 | 30.65 | 9.86 | 190.42 | 22.24 | 8.98 | 235.40 | 28.73 | 6.79 |
| LTG | 85.24 | 134.03 | 20.13 | 2.39 | 142.03 | 28.04 | 0.40 | 191.68 | 21.41 | 7.47 | 267.65 | 24.11 | 6.88 |
| LTG | 115.88 | 134.53 | 19.77 | 0.99 | 203.03 | 19.10 | 3.38 | 188.99 | 21.11 | 5.26 | 234.65 | 26.75 | 0.80 |
| LTG | 157.52 | 152.85 | 17.29 | 3.27 | 198.58 | 19.36 | 3.20 | 205.24 | 19.10 | 3.36 | 227.55 | 26.85 | 1.95 |
| LTG | 214.12 | 130.24 | 20.29 | 7.41 | 189.99 | 20.10 | 2.07 | 204.85 | 18.96 | 0.87 | 168.41 | 35.80 | 16.54 |
| LTG | 291.07 | 136.31 | 19.45 | 3.06 | 156.86 | 24.34 | 5.08 | 213.73 | 18.12 | 5.52 | 243.98 | 24.69 | 10.94 |
| LTG | 395.66 | 111.52 | 23.95 | 9.81 | 164.64 | 23.30 | 1.99 | 206.89 | 18.75 | 7.55 | 221.55 | 27.14 | 15.56 |
| LTG | 537.85 | 124.24 | 21.73 | 4.59 | 149.31 | 25.88 | 4.09 | 210.32 | 18.56 | 6.66 | 256.35 | 23.58 | 12.88 |
| LTG | 731.13 | 132.87 | 20.62 | 4.68 | 128.65 | 30.35 | 3.30 | 176.99 | 22.29 | 15.75 | 238.18 | 25.63 | 25.07 |
| LTG | 993.86 | 99.54 | 28.14 | 13.54 | 101.73 | 39.20 | 2.93 | 149.29 | 26.94 | 26.32 | 248.84 | 25.00 | 29.73 |
| LTG | 1351.01 | 12.07 | 242.65 | 79.45 |   |   |   | 155.24 | 27.06 | 33.89 | 255.97 | 25.41 | 55.60 |
| LTG | 1836.51 |   |   |   | 52.47 | 91.39 | 105.32 | 107.62 | 44.86 | 98.50 | 251.25 | 29.81 | 104.73 |
| LTG | 2496.47 |   |   |   |   |   |   | 132.65 | 51.12 | 102.10 | 278.10 | 37.88 | 179.31 |
| ETG | 33.94 |   |   |   | 119.58 | 54.37 | 4.89 | 148.54 | 30.22 | 12.09 | 243.24 | 14.46 | 1.34 |
| ETG | 46.13 |   |   |   | 152.76 | 40.23 | 2.30 | 198.93 | 21.47 | 2.70 | 217.43 | 15.08 | 1.91 |
| ETG | 62.71 |   |   |   | 207.45 | 28.75 | 2.05 | 216.17 | 18.81 | 5.16 | 272.01 | 11.38 | 2.06 |
| ETG | 85.24 |   |   |   | 203.14 | 28.28 | 7.20 | 211.63 | 18.68 | 2.74 | 267.84 | 11.26 | 3.44 |
| ETG | 115.88 |   |   |   | 179.98 | 31.55 | 6.25 | 230.92 | 16.83 | 4.03 | 243.94 | 12.10 | 5.32 |
| ETG | 157.52 |   |   |   | 143.28 | 39.34 | 11.38 | 193.62 | 19.93 | 9.57 | 260.78 | 11.19 | 2.44 |
| ETG | 214.12 |   |   |   | 221.99 | 25.34 | 8.31 | 166.05 | 23.12 | 9.14 | 276.14 | 10.51 | 3.41 |
| ETG | 291.07 |   |   |   | 193.07 | 29.29 | 12.78 | 223.12 | 17.25 | 8.66 | 273.06 | 10.65 | 4.47 |
| ETG | 395.66 |   |   |   | 211.98 | 26.84 | 8.51 | 239.18 | 16.21 | 4.27 | 264.64 | 11.02 | 4.99 |
| ETG | 537.85 |   |   |   | 177.30 | 32.37 | 17.42 | 250.55 | 15.57 | 3.90 | 270.38 | 10.86 | 5.73 |
| ETG | 731.13 |   |   |   | 208.64 | 27.89 | 16.49 | 246.70 | 16.03 | 8.87 | 256.61 | 11.59 | 14.00 |
| ETG | 993.86 |   |   |   | 203.44 | 29.17 | 22.66 | 242.89 | 16.62 | 13.20 | 254.53 | 11.92 | 18.05 |
| ETG | 1351.01 |   |   |   | 203.20 | 30.52 | 32.02 | 218.53 | 19.31 | 28.02 | 238.52 | 13.29 | 37.53 |
| ETG | 1836.51 |   |   |   | 224.14 | 31.85 | 61.31 | 192.16 | 25.25 | 52.15 | 228.33 | 15.95 | 66.53 |
| ETG | 2496.47 |   |   |   | 172.16 | 58.27 | 121.20 | 168.75 | 40.41 | 119.46 | 213.20 | 24.01 | 142.97 |
"""
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), "data")
MRT_DATA = os.path.join(DATA, "mistele2024-lensing-vc-2026-11-27", "table1.tsv")


def parse_mrt(text):
    """Rows of the machine-readable table: {sample: [(R, [12 values, nan where blank])]}, R ascending."""
    rows = {}
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] not in ("All", "LTG", "ETG"):
            continue
        rows.setdefault(cells[0], []).append((float(cells[1]), [float(c) if c else float("nan") for c in cells[2:]]))
    return rows


MRT_ROWS = parse_mrt(MISTELE_MRT)


def mrt_data_check():
    """Compare the embedded rows with the machine-readable table in the data folder. Returns None if the file is
    absent, else (rows embedded, rows in the file, identical)."""
    if not os.path.exists(MRT_DATA):
        return None
    rows = {}
    with open(MRT_DATA, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            cells = line.rstrip("\n").split("\t")
            if cells[0] in ("All", "LTG", "ETG"):
                rows.setdefault(cells[0], []).append((float(cells[1]), [float(c) if c.strip() else float("nan") for c in cells[2:]]))

    def same(a, b):
        return len(a) == len(b) and all(x == y or (math.isnan(x) and math.isnan(y)) for x, y in zip(a, b))

    n_e = sum(len(v) for v in MRT_ROWS.values())
    n_d = sum(len(v) for v in rows.values())
    ident = sorted(MRT_ROWS) == sorted(rows) and all(
        len(MRT_ROWS[k]) == len(rows[k]) and all(ra == rb and same(va, vb) for (ra, va), (rb, vb) in zip(MRT_ROWS[k], rows[k]))
        for k in MRT_ROWS)
    return n_e, n_d, ident


def mistele_bin_centres():
    """15 logarithmic bins between 0.03 and 3 Mpc/h70 (Mistele Sect. 3.1 prints 0.3; the plotted radii
    and Table 1 show the lower edge is 0.03), at H0 = 73; centres are the arithmetic means of the edges
    (the convention of Brouwer et al. 2021, footnote 18)."""
    h70 = H0_MISTELE / 70.0
    edges = 30.0 / h70 * 10 ** (np.arange(16) * (2.0 / 15.0))
    return 0.5 * (edges[:-1] + edges[1:]), edges


def deprojection_matrix(R):
    """Mistele et al. 2024 Eqs. B1 and B4-B7 of the published version (B3 and B6-B9 in arXiv v1):
    g(R_a) = 4G sum_i C[a, i] DeltaSigma_i, with linear interpolation between bin centres and an SIS
    extrapolation beyond the last one."""
    N = len(R)
    C = np.zeros((N, N))
    for a in range(N):
        th = lambda i: math.asin(min(1.0, R[a] / R[i]))
        cs = lambda i: math.sqrt(max(0.0, 1.0 - (R[a] / R[i]) ** 2))
        dth = {}
        fv = {}
        for i in range(a, N - 1):
            dth[i] = th(i) - th(i + 1)
            fv[i] = (R[a] * (-math.atanh(cs(i)) + math.atanh(cs(i + 1))) - R[i] * dth[i]) / (R[i + 1] - R[i])
        fcont = (R[N - 1] / R[a]) * (1.0 - math.sqrt(max(0.0, 1.0 - (R[a] / R[N - 1]) ** 2)))
        if a == N - 1:
            C[a, a] = fcont
            continue
        for i in range(a, N):
            if i == a:
                C[a, i] = dth[a] - fv[a]
            elif i < N - 1:
                C[a, i] = dth[i] - fv[i] + fv[i - 1]
            else:
                C[a, i] = fcont + fv[N - 2]
    return C


def mistele_panel(sample, b, source="read"):
    """Return (R, V, sig_stat, sig_sys, kind) arrays over the 15 bins (nan where not plotted).
    source 'read': the figure readings (the baseline); 'mrt': the machine-readable Table 1."""
    Rc, _ = mistele_bin_centres()
    V = np.full(15, np.nan); sst = np.full(15, np.nan); ssy = np.full(15, np.nan)
    kind = [""] * 15
    if source == "mrt":
        for k, (R, vals) in enumerate(MRT_ROWS[sample]):
            v, s, sy = vals[3 * (b - 1):3 * b]
            if np.isfinite(v):
                V[k], sst[k], ssy[k] = v, s, sy
            kind[k] = "open" if R < 50 else ("fill" if R < 300 else "light")
        return Rc, V, sst, ssy, kind
    if sample == "All":
        rows = MISTELE_FIG2[b]
        for (R, v, s, sy) in rows:
            k = int(np.argmin(np.abs(np.log(Rc / R))))
            V[k], sst[k], ssy[k] = v, s, sy
        for (R, v, s, kd) in MISTELE_FIG1[(sample, b)]:
            k = int(np.argmin(np.abs(np.log(Rc / R))))
            kind[k] = kd
    else:
        for (R, v, s, kd) in MISTELE_FIG1[(sample, b)]:
            k = int(np.argmin(np.abs(np.log(Rc / R))))
            V[k], sst[k], kind[k] = v, s, kd
    return Rc, V, sst, ssy, kind


def mistele_covariance(sample, b, C, source="read"):
    """Covariance of the stacked V_c, rebuilt from the deprojection (Mistele Eqs. B2 and B3 of the published
    version, B4 and B5 in arXiv v1) with independent DeltaSigma errors whose sizes are solved from the
    plotted sigma(V) by back-substitution from the outermost bin inward.  Unplotted outer bins take the
    radial pattern of the All sample of bin 4 (the one panel with all 15 bins), scaled to the panel over
    its last three plotted bins."""
    Rc, V, sst, ssy, kind = mistele_panel(sample, b, source)
    sg = 2 * V * sst / Rc                       # sigma of g in (km/s)^2/kpc (4G = 1 units)
    Rr, Vr, sr, _, _ = mistele_panel("All", 4, source)
    sg_ref = 2 * Vr * sr / Rr
    have = np.where(np.isfinite(sg))[0]
    last = have[-3:]
    scale = float(np.median(sg[last] / sg_ref[last]))
    filled = []
    for k in range(15):
        if not np.isfinite(sg[k]):
            sg[k] = scale * sg_ref[k]
            filled.append(k)
    N = 15
    s2 = np.zeros(N)
    clipped = 0
    for a in range(N - 1, -1, -1):
        rest = float(np.sum(C[a, a + 1:] ** 2 * s2[a + 1:]))
        v = (sg[a] ** 2 - rest) / C[a, a] ** 2
        if v <= 0:
            clipped += 1
            v = 1e-6 * sg[a] ** 2 / C[a, a] ** 2
        s2[a] = v
    covg = (C * s2[None, :]) @ C.T
    with np.errstate(invalid="ignore"):
        J = Rc / (2 * V)
    covV = covg * J[:, None] * J[None, :]
    return {"R": Rc, "V": V, "sst": sst, "ssy": ssy, "kind": kind, "covV": covV, "filled": filled, "clipped": clipped}


def vflat(R, V, sig, lo, hi):
    m = (R > lo) & (R < hi) & np.isfinite(V)
    w = 1.0 / sig[m] ** 2
    return float(np.sum(w * V[m]) / np.sum(w)), m, w / np.sum(w)


# ---------------------------------------------------------------- lensing models: projection and fits
XG_GRID = np.exp(np.linspace(math.log(1e-3), math.log(1e6), 3000))   # 3D radius, units r_M
RT_GRID = np.exp(np.linspace(math.log(0.3), math.log(3000.0), 420))   # projected radius, units r_M
_T_GRID = np.linspace(0.0, 1.0, 1601)


class LensModel:
    """Angle-averaged lensing model of a point mass with external field e (units r_M = 1, V_inf = 1,
    M = 1): enclosed mass M(x) = x V_c^2(x), projected to DeltaSigma(R) (in units M/r_M^2)."""
    cache = {}

    def __init__(self, law, e, tab):
        x = XG_GRID
        if e <= 0:
            v2 = iso_vc2(x, RAR)
        elif law == "AQUAL":
            v2 = tab.vc2(x, e)
            umax = tab.uu[-1]
            k = np.searchsorted(x * e, umax)
            if k < len(x):            # beyond the table: Keplerian, constant enclosed mass
                v2[k:] = v2[k - 1] * x[k - 1] / x[k:]
        else:
            v2 = qumond_vc2(x, e, RAR)
        M = x * v2
        lx = np.log(x)
        dM = np.gradient(M, lx) / x       # dM/dx
        self.dM_tail = dM[-1]
        self.lx, self.dM, self.Mx = lx, dM, M
        DS = np.empty_like(RT_GRID)
        for j, Rt in enumerate(RT_GRID):
            tmax = math.acosh(x[-1] / Rt)
            t = tmax * _T_GRID ** 2         # cluster points near t = 0
            dt = np.gradient(t)
            r = Rt * np.cosh(t)
            dMr = np.interp(np.log(r), lx, dM)
            Sig = np.sum(dMr / np.cosh(t) * dt) / (2 * math.pi * Rt)
            Sig += self.dM_tail * 2 * math.exp(-tmax) / (2 * math.pi * Rt)
            Mcyl = float(np.interp(math.log(Rt), lx, M)) + np.sum(dMr * (1 - np.tanh(t)) * Rt * np.sinh(t) * dt)
            Mcyl += self.dM_tail * Rt * math.exp(-tmax)
            DS[j] = Mcyl / (math.pi * Rt ** 2) - Sig
        self.lDS = np.log(DS)

    def dsig(self, Rt):
        return np.exp(np.interp(np.log(Rt), np.log(RT_GRID), self.lDS))

    def v_sis(self, Rt):
        """SIS-inferred velocity (Brouwer Eq. 25), units V_inf."""
        return np.sqrt(4 * Rt * self.dsig(Rt))

    @classmethod
    def get(cls, law, e, tab):
        key = (law, round(float(e), 10))
        if key not in cls.cache:
            cls.cache[key] = cls(law, e, tab)
        return cls.cache[key]


def model_curve(kind, law, e, A, R_kpc, tab, Cmat=None, Rbins=None, rM_kpc=None):
    """Model velocities (km/s) at R_kpc.  kind 'mistele': forward-model the deprojection (Mistele Eq. B1)
    over the 15 bins Rbins; kind 'sis': Brouwer's SIS conversion; kind '3d': the 3D V_c.
    rM_kpc: MOND radius; default the one implied by the amplitude, A^2/a0."""
    rM = rM_kpc if rM_kpc is not None else (A * 1e3) ** 2 / A0 / KPC
    lm = LensModel.get(law, e, tab)
    if kind == "sis":
        return A * lm.v_sis(np.asarray(R_kpc) / rM)
    if kind == "3d":
        x = np.asarray(R_kpc) / rM
        return A * np.sqrt(np.interp(np.log(x), lm.lx, lm.Mx) / x)
    Rt = Rbins / rM
    g = 4.0 * (Cmat @ lm.dsig(Rt))
    V = A * np.sqrt(g * Rt)
    idx = [int(np.argmin(np.abs(Rbins - r))) for r in np.atleast_1d(R_kpc)]
    return V[idx]


def chi2_min_A(Vd, icov, fmodel, A0guess):
    """Minimise chi^2 over the amplitude A by golden-section search in ln A."""
    def chi2(lA):
        r = Vd - fmodel(math.exp(lA))
        return float(r @ icov @ r)
    a, b = math.log(0.6 * A0guess), math.log(1.6 * A0guess)
    gr = (math.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = chi2(c), chi2(d)
    for _ in range(40):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = chi2(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = chi2(d)
    lA = 0.5 * (a + b)
    return chi2(lA), math.exp(lA)


E_FINE = np.exp(np.linspace(math.log(1e-3), math.log(0.5), 121))


def bound_e(chi2_of_e, thr=4.0):
    """Largest e with chi2(e) - chi2_min <= thr, chi2_min over e in [0, 0.5] (e = 0 included).
    chi2 is evaluated on a fixed log grid of 121 values (steps of 5.3 percent) and the crossing
    is interpolated linearly in ln e."""
    grid = E_FINE
    vals = np.array([chi2_of_e(e) for e in grid])
    c0 = chi2_of_e(0.0)
    cmin = min(c0, float(vals.min()))
    ebest = 0.0 if c0 <= vals.min() else float(grid[int(np.argmin(vals))])
    above = [k for k in np.where(vals - cmin > thr)[0] if grid[k] > ebest]
    if not above:
        return float("inf"), ebest, cmin, c0
    k = above[0]
    if k == 0:
        return float(grid[0]), ebest, cmin, c0
    d0, d1 = vals[k - 1] - cmin, vals[k] - cmin
    t = (thr - d0) / (d1 - d0) if d1 != d0 else 0.5
    return float(math.exp(math.log(grid[k - 1]) + t * (math.log(grid[k]) - math.log(grid[k - 1])))), ebest, cmin, c0


def section2(tab):
    out("")
    out("=" * 100)
    out("SECTION 2. THE CEILINGS FROM LENSING: MISTELE ET AL. 2024 AND BROUWER ET AL. 2021, BIN BY BIN")
    out("=" * 100)
    out("2(a) The readings of the vector figures against the printed tables.")
    worst = 0.0
    for b in (1, 2, 3, 4):
        Rc, V, sst, ssy, kind = mistele_panel("All", b)
        for k, (v, s, sy) in enumerate(MISTELE_TABLE1[b]):
            worst = max(worst, abs(V[k] - v), abs(sst[k] - s), abs(ssy[k] - sy))
    out("  Mistele Table 1 as printed (All sample, log R = 1.53 to 2.06, four bins): 60 numbers (V, stat, sys);")
    out("  largest difference between the reading and the printed value: %.3f km/s (print precision 0.05)." % worst)
    out("  Mistele machine-readable Table 1 of the published version, embedded above (%d rows for the All, LTG and" % sum(len(v) for v in MRT_ROWS.values()))
    chk = mrt_data_check()
    if chk is None:
        out("  ETG samples). The machine-readable table was not found in the data folder, so the embedded copy was not checked against it.")
    else:
        out("  ETG samples). The embedded copy against the machine-readable table in the data folder: %d rows here, %d there, identical: %s." % chk)
    Rm = np.array([r for r, _ in MRT_ROWS["All"]])
    n1, w1 = 0, {"V": 0.0, "s": 0.0, "R": 0.0}
    for (sample, b), pts in MISTELE_FIG1.items():
        for (R, v, s, kd) in pts:
            k = int(np.argmin(np.abs(np.log(Rm / R))))
            Rt, vals = MRT_ROWS[sample][k]
            w1["V"] = max(w1["V"], abs(v - vals[3 * (b - 1)]))
            w1["s"] = max(w1["s"], abs(s - vals[3 * (b - 1) + 1]))
            w1["R"] = max(w1["R"], abs(R - Rt) / Rt)
            n1 += 1
    n2, w2, same = 0, {"V": 0.0, "s": 0.0, "y": 0.0, "R": 0.0}, True
    for b, pts in MISTELE_FIG2.items():
        got = []
        for (R, v, s, sy) in pts:
            k = int(np.argmin(np.abs(np.log(Rm / R))))
            got.append(k)
            Rt, vals = MRT_ROWS["All"][k]
            w2["V"] = max(w2["V"], abs(v - vals[3 * (b - 1)]))
            w2["s"] = max(w2["s"], abs(s - vals[3 * (b - 1) + 1]))
            w2["y"] = max(w2["y"], abs(sy - vals[3 * (b - 1) + 2]))
            w2["R"] = max(w2["R"], abs(R - Rt) / Rt)
            n2 += 1
        have = [k for k, (R, vals) in enumerate(MRT_ROWS["All"]) if np.isfinite(vals[3 * (b - 1)])]
        same = same and sorted(got) == have
    out("    Figure 1, %d points (11 panels, to 994 kpc): largest |dV| = %.3f km/s, |d stat| = %.3f km/s, relative dR = %.4f" % (
        n1, w1["V"], w1["s"], w1["R"]))
    out("    Figure 2, %d points (All sample, 4 bins): largest |dV| = %.3f km/s, |d stat| = %.3f, |d sys| = %.3f, relative dR = %.4f" % (
        n2, w2["V"], w2["s"], w2["y"], w2["R"]))
    out("      (the radii read from Figure 2 are exactly the bins that carry values in the table: %s)" % same)
    out("    In all, the %d points read agree with the table within %.2f km/s in V and %.2f km/s in the errors." % (
        n1 + n2, max(w1["V"], w2["V"]), max(w1["s"], w2["s"], w2["y"])))
    ent1 = {(smp, bn, int(np.argmin(np.abs(np.log(Rm / p[0]))))) for (smp, bn), pts in MISTELE_FIG1.items() for p in pts}
    ent2 = {("All", bn, int(np.argmin(np.abs(np.log(Rm / p[0]))))) for bn, pts in MISTELE_FIG2.items() for p in pts}
    out("    They cover %d distinct table entries (sample, bin, radius), since %d of Figure 1's points repeat Figure 2's." % (
        len(ent1 | ent2), len(ent1 & ent2)))
    dvm = 0.0
    for (sample, b), (lmb, v3, e3, v10, e10) in MISTELE_TABLE2.items():
        Rr, Vr, Sr, _, _ = mistele_panel(sample, b, source="mrt")
        for (lo, hi, vq) in ((50, 300, v3), (50, 1000, v10)):
            dvm = max(dvm, abs(vflat(Rr, Vr, Sr, lo, hi)[0] - vq))
    out("    Table 2's 22 flat velocities recomputed from the machine-readable values: largest difference %.2f km/s." % dvm)
    out("    The table also holds LTG and ETG values beyond 1 Mpc, which Figure 1 does not show; the fits below use")
    out("    the readings, and Section 2(c) repeats the joint fits with the machine-readable values.")
    Rc, edges = mistele_bin_centres()
    out("  Bin edges at H0 = 73: %.1f to %.0f kpc. Bin centres implied by 15 log bins from 0.03 to 3 Mpc/h70 (kpc): %s" % (edges[0], edges[-1], np.round(Rc, 1)))
    out("  log10 of the first five: %s (Table 1: 1.53, 1.66, 1.80, 1.93, 2.06). Sect. 3.1 prints the lower edge as 0.3 Mpc/h70." % np.round(np.log10(Rc[:5]), 3))
    out("  Mistele Table 2, V_flat as the inverse-variance mean over 50 < R < 300 and 50 < R < 1000 kpc:")
    Cm = deprojection_matrix(Rc)
    out("    %-8s %6s  %8s %8s %8s %8s   %8s %8s %8s %8s" % ("panel", "logMb", "V<300", "Table2", "sig_cov", "Table2", "V<1000", "Table2", "sig_cov", "Table2"))
    panels = {}
    rcov, rdiag, dv = [], [], []
    for key, (lmb, v3, e3, v10, e10) in MISTELE_TABLE2.items():
        P = mistele_covariance(key[0], key[1], Cm)
        panels[key] = P
        row = []
        for (lo, hi, vq, eq) in ((50, 300, v3, e3), (50, 1000, v10, e10)):
            vf, msk, w = vflat(P["R"], P["V"], P["sst"], lo, hi)
            sig = math.sqrt(w @ P["covV"][np.ix_(msk, msk)] @ w)
            sd = math.sqrt(np.sum(w ** 2 * P["sst"][msk] ** 2))
            row.append((vf, sig, sd))
            rcov.append(sig / eq); rdiag.append(sd / eq); dv.append(abs(vf - vq))
        out("    %-8s %6.2f  %8.1f %8.1f %8.2f %8.1f   %8.1f %8.1f %8.2f %8.1f   (diagonal-only errors %.2f, %.2f)" % (
            "%s %d" % key, lmb, row[0][0], v3, row[0][1], e3, row[1][0], v10, row[1][1], e10, row[0][2], row[1][2]))
    rcov, rdiag = np.array(rcov), np.array(rdiag)
    out("  V_flat: largest difference from Table 2 %.2f km/s over the 22 entries (print precision 0.05)." % max(dv))
    out("  Errors: the rebuilt covariance gives %.3f to %.3f times the quoted error (mean %.3f); diagonal errors alone" % (rcov.min(), rcov.max(), rcov.mean()))
    out("  give %.3f to %.3f times (mean %.3f). The covariance is rebuilt from Mistele's deprojection (Eqs. B1 to B7" % (rdiag.min(), rdiag.max(), rdiag.mean()))
    out("  of the published version, B3 to B9 in arXiv v1) with independent DeltaSigma errors solved from the plotted")
    out("  sigma(V). Unplotted outer bins (negative stacked acceleration, and the LTG and ETG bins beyond the 994 kpc")
    out("  that Figure 1 shows) take the radial pattern of the All sample of bin 4.")
    sis_test = (Cm @ (1.0 / Rc)) * Rc
    out("  Discretization of the deprojection (linear interpolation, SIS beyond the last bin): an exact SIS")
    out("  returns g R = %.4f to %.4f instead of 1; the models below are passed through the same matrix." % (sis_test.min(), sis_test.max()))
    # Brouwer validation
    diffs = []
    for lm_ in (10.14, 10.57, 10.78, 10.96):
        s = BROUWER_FIG3[("SIS", lm_)]
        p = BROUWER_FIG3[("PPL", lm_)]
        diffs += [math.log10(a[1] / b_[1]) for a, b_ in zip(s, p)]
    out("  Brouwer Figure 3: 4 bins x 15 radii (SIS and PPL). Mean log10(v_SIS/v_PPL) over the 60 pairs = %.3f dex" % float(np.mean(diffs)))
    out("  (Brouwer Sect. 5.1: 0.017 dex). The SIS radii are the arithmetic bin centres from 0.03 to 3 Mpc/h70:")
    out("  %s" % [a[0] for a in BROUWER_FIG3[("SIS", 10.14)]])
    out("")
    out("2(b) The models. Each bin is fitted with V(R) = A F(R/r_M; e), the angle-averaged lensing curve of a point")
    out("  mass in a uniform external field e (AQUAL from the solver, QUMOND exact), projected to DeltaSigma;")
    out("  Mistele's points are forward-modelled through their deprojection matrix, Brouwer's through the SIS")
    out("  conversion v^2 = 4 G DeltaSigma R. The amplitude A is free, so only the shape is tested.")
    out("  Baseline r_M = A^2/a0 (the MOND radius of the fitted flat velocity, which sets the internal field")
    out("  V^2/r that the external field must exceed). Variant: r_M = sqrt(G M_b/a0) from the stated baryonic mass.")
    out("  With the baseline the bound scales approximately as H0 (V does not depend on h and R scales as 1/h, but the")
    out("  shape of the isolated curve also depends on R/r_M). Section 2(c) computes the factor by rescaling Mistele's")
    out("  radii to H0 = 70, against the naive 70/73 = %.4f. The variant with r_M from M_b does not depend on h." % (70 / 73))
    out("  Brouwer's SIS points beyond 1 Mpc/h70 (R, v in km/s):")
    for lm_ in (10.14, 10.57, 10.78, 10.96):
        pts = [p for p in BROUWER_FIG3[("SIS", lm_)] if p[0] > 1.0]
        out("    %.2f: %s; from the first to the last, %.0f percent lower" % (
            lm_, ", ".join("%.2f Mpc %.0f" % (p[0], p[1]) for p in pts), 100 * (1 - pts[-1][1] / pts[0][1])))
    lm0 = LensModel.get("AQUAL", 0.0, tab)
    xs = np.array([3.0, 10.0, 30.0, 100.0, 300.0])
    out("  Isolated model check: SIS-inferred v/V_inf at R/r_M = %s: %s; 3D V_c/V_inf: %s" % (
        xs, np.round(lm0.v_sis(xs), 4), np.round(np.sqrt(np.interp(np.log(xs), lm0.lx, lm0.Mx) / xs), 4)))
    out("")
    out("2(c) The largest e consistent with flatness, bin by bin (Delta chi^2 = 4 above the best fit over e >= 0).")
    results = {}
    def run_mistele(key, hi, law, cov_mode, rm_mode):
        P = panels[key]
        msk = (P["R"] > 50) & (P["R"] < hi) & np.isfinite(P["V"])
        Vd = P["V"][msk]
        Rd = P["R"][msk]
        if cov_mode == "full":
            cov = P["covV"][np.ix_(msk, msk)]
        elif cov_mode == "diag":
            cov = np.diag(P["sst"][msk] ** 2)
        else:
            cov = np.diag(P["sst"][msk] ** 2 + P["ssy"][msk] ** 2)
        icov = np.linalg.inv(cov)
        lmb = MISTELE_TABLE2[key][0]
        rMb = r_M_kpc(10 ** lmb) if rm_mode == "Mb" else None
        A0g = float(np.mean(Vd))
        def c2(e):
            fm = lambda A: model_curve("mistele", law, e, A, Rd, tab, Cmat=Cm, Rbins=P["R"], rM_kpc=rMb)
            return chi2_min_A(Vd, icov, fm, A0g)[0]
        eb, ebest, cmin, c0 = bound_e(c2)
        _, Afit = chi2_min_A(Vd, icov, lambda A: model_curve("mistele", law, 0.0, A, Rd, tab, Cmat=Cm, Rbins=P["R"], rM_kpc=rMb), A0g)
        return eb, ebest, c0, len(Vd), Afit, cmin
    hdr = "    %-8s %5s %6s %7s | %-24s | %-24s | %-11s | %-11s" % ("panel", "logMb", "A", "r_M", "AQUAL full cov  <300 <1000", "QUMOND full cov <300 <1000", "AQUAL diag", "AQUAL Mb rM")
    out("  Mistele et al. 2024 (H0 = 73; R in kpc; flatness tested from 50 kpc to 300 kpc and to 1 Mpc):")
    out(hdr)
    for key in MISTELE_TABLE2:
        rr = {}
        for hi in (300, 1000):
            for law in ("AQUAL", "QUMOND"):
                rr[(hi, law, "full", "A")] = run_mistele(key, hi, law, "full", "A")
            rr[(hi, "AQUAL", "diag", "A")] = run_mistele(key, hi, "AQUAL", "diag", "A")
            rr[(hi, "AQUAL", "full", "Mb")] = run_mistele(key, hi, "AQUAL", "full", "Mb")
            if key[0] == "All":
                rr[(hi, "AQUAL", "sys", "A")] = run_mistele(key, hi, "AQUAL", "sys", "A")
        results[("M",) + key] = rr
        A = rr[(1000, "AQUAL", "full", "A")][4]
        rMk = (A * 1e3) ** 2 / A0 / KPC
        f = lambda t: ("%.3f" % t) if np.isfinite(t) else " >0.5"
        out("    %-8s %5.2f %6.1f %7.1f | %-11s %-12s | %-11s %-12s | %-5s %-5s | %-5s %-5s" % (
            "%s %d" % key, MISTELE_TABLE2[key][0], A, rMk,
            f(rr[(300, "AQUAL", "full", "A")][0]), f(rr[(1000, "AQUAL", "full", "A")][0]),
            f(rr[(300, "QUMOND", "full", "A")][0]), f(rr[(1000, "QUMOND", "full", "A")][0]),
            f(rr[(300, "AQUAL", "diag", "A")][0]), f(rr[(1000, "AQUAL", "diag", "A")][0]),
            f(rr[(300, "AQUAL", "full", "Mb")][0]), f(rr[(1000, "AQUAL", "full", "Mb")][0])))
    out("    Statistical plus systematic errors (diagonal; All sample only), AQUAL, <300 and <1000 kpc:")
    for b in (1, 2, 3, 4):
        rr = results[("M", "All", b)]
        out("      All %d: %.3f  %.3f" % (b, rr[(300, "AQUAL", "sys", "A")][0], rr[(1000, "AQUAL", "sys", "A")][0]))
    out("    Best-fit e (the minimum of chi^2 over e >= 0) and chi^2 at e = 0, AQUAL full covariance, <1000 kpc:")
    for key in MISTELE_TABLE2:
        eb, ebest, c0, n, A, cmin = results[("M",) + key][(1000, "AQUAL", "full", "A")]
        out("      %-8s e_best = %.4f, chi^2 = %.2f at e = 0 and %.2f at e_best (Delta %.2f), %d points, 1 amplitude" % (
            "%s %d" % key, ebest, c0, cmin, c0 - cmin, n))
    out("    Best-fit e and the fall in chi^2 from e = 0 to e_best, AQUAL full covariance, <300 kpc:")
    d300 = []
    for key in MISTELE_TABLE2:
        eb, ebest, c0, n, A, cmin = results[("M",) + key][(300, "AQUAL", "full", "A")]
        d300.append((c0 - cmin, "%s %d" % key))
        out("      %-8s e_best = %.4f, Delta chi^2 = %.2f, %d points" % ("%s %d" % key, ebest, c0 - cmin, n))
    out("      largest Delta chi^2 of the eleven panels inside 300 kpc: %.2f (%s)" % max(d300))
    # joint bound over the four independent All bins
    def joint(hi, law, cov_mode, hscale=1.0, pset=None):
        """Joint bound of the four All bins with one common e. cov_mode: 'full' (rebuilt covariance),
        'sys' (diagonal statistical plus systematic errors), 'diag' (diagonal statistical errors) or
        'full+sys' (rebuilt covariance plus the systematic errors on the diagonal). hscale multiplies
        every radius (73/70 rescales to H0 = 70, keeping the same points). pset: the panels (default:
        the figure readings)."""
        pset = panels if pset is None else pset
        fns = []
        for b in (1, 2, 3, 4):
            P = pset[("All", b)]
            msk = (P["R"] > 50) & (P["R"] < hi) & np.isfinite(P["V"])
            Vd, Rd = P["V"][msk], P["R"][msk]
            if cov_mode == "full":
                cov = P["covV"][np.ix_(msk, msk)]
            elif cov_mode == "diag":
                cov = np.diag(P["sst"][msk] ** 2)
            elif cov_mode == "full+sys":
                cov = P["covV"][np.ix_(msk, msk)] + np.diag(P["ssy"][msk] ** 2)
            else:
                cov = np.diag(P["sst"][msk] ** 2 + P["ssy"][msk] ** 2)
            icov = np.linalg.inv(cov)
            fns.append((Vd, Rd * hscale, icov, P["R"] * hscale))
        def c2(e):
            tot = 0.0
            for (Vd, Rd, icov, Rb) in fns:
                tot += chi2_min_A(Vd, icov, lambda A: model_curve("mistele", law, e, A, Rd, tab, Cmat=Cm, Rbins=Rb), float(np.mean(Vd)))[0]
            return tot
        return bound_e(c2)
    out("    Joint bound, the four independent All bins with one common e:")
    for hi in (300, 1000):
        for law in ("AQUAL", "QUMOND"):
            eb, ebest, cmin, c0 = joint(hi, law, "full")
            results[("Mjoint", hi, law)] = (eb, ebest, c0 - cmin)
            out("      R < %4d kpc, %-6s full covariance: e_max = %.4f (best e %.4f; chi^2 %.1f at e = 0, %.1f at best, %d points)" % (
                hi, law, eb, ebest, c0, cmin, 24 if hi == 300 else 40))
        eb, ebest, cmin, c0 = joint(hi, "AQUAL", "sys")
        results[("Mjoint_sys", hi)] = (eb, ebest, c0 - cmin)
        out("      R < %4d kpc, AQUAL  stat+sys diagonal: e_max = %.4f (best e %.4f, Delta chi^2 at e = 0: %.2f)" % (hi, eb, ebest, c0 - cmin))
    out("    Joint bound, other treatments of the errors, of H0 and of the data (AQUAL; best e, and the fall in chi^2")
    out("    from e = 0 to the best fit):")
    panels_mrt = {("All", b): mistele_covariance("All", b, Cm, source="mrt") for b in (1, 2, 3, 4)}
    variants = (("diagonal statistical errors", dict(cov_mode="diag")),
                ("rebuilt covariance plus systematics on the diagonal", dict(cov_mode="full+sys")),
                ("radii rescaled to H0 = 70 (times 73/70)", dict(cov_mode="full", hscale=73.0 / 70.0)),
                ("machine-readable values in place of the readings", dict(cov_mode="full", pset=panels_mrt)))
    for hi in (300, 1000):
        for lab, kw in variants:
            eb, ebest, cmin, c0 = joint(hi, "AQUAL", **kw)
            results[("Mvar", hi, lab)] = (eb, ebest, c0 - cmin)
            out("      R < %4d kpc, %-52s e_max = %.4f (best e %.4f, Delta chi^2 %.2f)" % (hi, lab + ":", eb, ebest, c0 - cmin))
    for hi in (300, 1000):
        r70 = results[("Mvar", hi, variants[2][0])][0] / results[("Mjoint", hi, "AQUAL")][0]
        out("      bound at H0 = 70 over the bound at H0 = 73, R < %4d kpc: %.4f, %.1f percent lower (70/73 = %.4f)" % (
            hi, r70, 100 * (1 - r70), 70 / 73))
    # Table 2 cross-check: the ratio V<1000 / V<300
    out("  Cross-check from Table 2 alone: the ratio V_flat(<1000)/V_flat(<300) and its error from the rebuilt")
    out("  covariance, against the AQUAL model ratio (same weights); e_max where (ratio - model)^2/sigma^2 rises by 4")
    out("  above its minimum over e >= 0:")
    for key in MISTELE_TABLE2:
        P = panels[key]
        v3, m3, w3 = vflat(P["R"], P["V"], P["sst"], 50, 300)
        v10, m10, w10 = vflat(P["R"], P["V"], P["sst"], 50, 1000)
        W3 = np.zeros(15); W3[m3] = w3
        W10 = np.zeros(15); W10[m10] = w10
        cv = np.nan_to_num(P["covV"])
        dv = W10 - W3
        sdiff = math.sqrt(dv @ cv @ dv)
        ratio = v10 / v3
        sr = sdiff / v3
        def mr(e, A=v3):
            Vm = model_curve("mistele", "AQUAL", e, A, P["R"], tab, Cmat=Cm, Rbins=P["R"])
            return float((W10 @ np.nan_to_num(Vm)) / (W3 @ np.nan_to_num(Vm)))
        ecross, ebest_r, cmin_r, c0_r = bound_e(lambda e: ((ratio - mr(e)) / sr) ** 2)
        out("    %-8s ratio %.4f +/- %.4f (model at e = 0: %.4f, pull %+.1f sigma); e_max = %.3f" % (
            "%s %d" % key, ratio, sr, mr(0.0), (ratio - mr(0.0)) / sr, ecross))
    out("")
    out("  Brouwer et al. 2021 (H0 = 70; R in h70^-1 Mpc; SIS points from 50 kpc; diagonal errors. Their Sect. 5")
    out("  points to a KiDS release of the profile tables behind their figures, whose README lists for Figure 3 the")
    out("  four ESD profiles and a covariance matrix; that release is not used here. Isolation: no neighbour above")
    out("  10% of the lens stellar mass within 3 h70^-1 Mpc, reliable to about 0.3 h70^-1 Mpc):")
    out("    %-6s %6s %7s | %-26s | %-26s | %-14s" % ("bin", "A", "r_M", "AQUAL  R<=0.3   R<=2.6 Mpc", "QUMOND R<=0.3   R<=2.6 Mpc", "AQUAL Mgal rM"))
    bjoint = {}
    for lm_ in (10.14, 10.57, 10.78, 10.96):
        pts = BROUWER_FIG3[("SIS", lm_)]
        Rk = np.array([p[0] for p in pts]) * 1000.0
        Vk = np.array([p[1] for p in pts])
        Sk = np.array([0.5 * (p[2] + p[3]) for p in pts])
        res = {}
        for hi in (0.31, 2.7):
            msk = (Rk > 50) & (Rk < hi * 1000)
            icov = np.diag(1.0 / Sk[msk] ** 2)
            for law in ("AQUAL", "QUMOND"):
                for rmm in ("A", "Mb"):
                    if law == "QUMOND" and rmm == "Mb":
                        continue
                    rMb = r_M_kpc(10 ** lm_) if rmm == "Mb" else None
                    def c2(e, msk=msk, icov=icov, law=law, rMb=rMb):
                        return chi2_min_A(Vk[msk], icov, lambda A: model_curve("sis", law, e, A, Rk[msk], tab, rM_kpc=rMb), float(np.mean(Vk[msk])))[0]
                    res[(hi, law, rmm)] = bound_e(c2)
                    bjoint.setdefault((hi, law, rmm), []).append((Vk[msk], Rk[msk], icov, rMb))
        msk = (Rk > 50)
        _, Afit = chi2_min_A(Vk[msk], np.diag(1 / Sk[msk] ** 2), lambda A: model_curve("sis", "AQUAL", 0.0, A, Rk[msk], tab), float(np.mean(Vk[msk])))
        results[("B", lm_)] = res
        f = lambda t: ("%.3f" % t) if np.isfinite(t) else " >0.5"
        out("    %-6.2f %6.1f %7.1f | %-12s %-13s | %-12s %-13s | %-6s %-6s" % (
            lm_, Afit, (Afit * 1e3) ** 2 / A0 / KPC, f(res[(0.31, "AQUAL", "A")][0]), f(res[(2.7, "AQUAL", "A")][0]),
            f(res[(0.31, "QUMOND", "A")][0]), f(res[(2.7, "QUMOND", "A")][0]), f(res[(0.31, "AQUAL", "Mb")][0]), f(res[(2.7, "AQUAL", "Mb")][0])))
    out("    Best-fit e and chi^2 at e = 0 (AQUAL, R <= 2.6 Mpc):")
    for lm_ in (10.14, 10.57, 10.78, 10.96):
        eb, ebest, cmin, c0 = results[("B", lm_)][(2.7, "AQUAL", "A")]
        n = int(np.sum(np.array([p[0] for p in BROUWER_FIG3[("SIS", lm_)]]) > 0.05))
        out("      %.2f: e_best = %.4f, chi^2 = %.2f at e = 0 and %.2f at e_best (Delta %.2f), %d points" % (lm_, ebest, c0, cmin, c0 - cmin, n))
    out("    Best-fit e and the fall in chi^2 from e = 0 to e_best, R <= 0.3 Mpc:")
    for lm_ in (10.14, 10.57, 10.78, 10.96):
        ra = results[("B", lm_)][(0.31, "AQUAL", "A")]
        rq = results[("B", lm_)][(0.31, "QUMOND", "A")]
        out("      %.2f: AQUAL e_best = %.4f, Delta chi^2 = %.2f; QUMOND e_best = %.4f, Delta chi^2 = %.2f" % (
            lm_, ra[1], ra[3] - ra[2], rq[1], rq[3] - rq[2]))
    out("      The 10.14 bin's SIS points from 0.06 to 0.8 Mpc (R in Mpc, v in km/s): %s" % ", ".join(
        "%.3f %.0f" % (p[0], p[1]) for p in BROUWER_FIG3[("SIS", 10.14)] if 0.06 < p[0] < 0.8))
    out("    Joint bound, the four Brouwer bins with one common e:")
    for (hi, law, rmm), lst in sorted(bjoint.items()):
        def c2(e, lst=lst, law=law):
            return sum(chi2_min_A(Vd, ic, lambda A: model_curve("sis", law, e, A, Rd, tab, rM_kpc=rMb), float(np.mean(Vd)))[0] for (Vd, Rd, ic, rMb) in lst)
        eb, ebest, cmin, c0 = bound_e(c2)
        results[("Bjoint", hi, law, rmm)] = (eb, ebest, c0 - cmin)
        out("      R <= %.1f Mpc, %-6s r_M from %-2s: e_max = %.4f (best e %.4f; chi^2 %.1f at e = 0, %.1f at best)" % (
            min(hi, 2.6), law, rmm, eb, ebest, c0, cmin))
    for law in ("AQUAL", "QUMOND"):
        eb, ebest, dc = results[("Bjoint", 0.31, law, "A")]
        out("      R <= 0.3 Mpc, %-6s all four bins: Delta chi^2 = %.2f between e = 0 and the best fit (best e %.4f)" % (law, dc, ebest))
    for law in ("AQUAL", "QUMOND"):
        lst = bjoint[(0.31, law, "A")][1:]          # the bins 10.57, 10.78 and 10.96
        def c2(e, lst=lst, law=law):
            return sum(chi2_min_A(Vd, ic, lambda A: model_curve("sis", law, e, A, Rd, tab, rM_kpc=rMb), float(np.mean(Vd)))[0] for (Vd, Rd, ic, rMb) in lst)
        eb, ebest, cmin, c0 = bound_e(c2)
        results[("Bjoint_no1014", law)] = (eb, ebest, c0 - cmin)
        out("      R <= 0.3 Mpc, %-6s without the 10.14 bin: e_max = %.4f, best e %.4f, Delta chi^2 = %.2f between e = 0 and the best fit" % (
            law, eb, ebest, c0 - cmin))
    return results


# ---------------------------------------------------------------- main
def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    out("The ceilings that flat lensing profiles set on the ambient field of isolated lenses (ambient_ceiling.py)")
    out("Python %s, numpy %s" % (sys.version.split()[0], np.__version__))
    tab = section1()
    section2(tab)
    out("")
    out("Run time %.0f s." % (time.time() - T_START))
    dest = os.path.join(HERE, "ambient_ceiling-results.txt")
    with open(dest, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(OUT) + "\n")
    print("wrote " + dest)


if __name__ == "__main__":
    main()
