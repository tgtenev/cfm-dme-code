"""The three cores of the Bullet Cluster: the strong-lensing mass that a law needs, against the baryons of Zhang et al.

What it computes. The method and the data of Zhang et al. (2026, Phys. Rev. D 114, 023001, arXiv:2606.19454, section
II and Tables 1-4), reproduced here:
  - The lens is a spherical Plummer sphere, M(<r) = M r^3/(r^2 + a^2)^(3/2), with projected mass
    M_p(<R) = M R^2/(R^2 + a^2) (their Eqs. 4-5).
  - The light deflection follows the field felt by slow bodies, as in General Relativity (their Eq. 1). The weighted
    gravity at impact parameter b is gbar(b) = int_b^inf g(r) dr / sqrt(r^2 - b^2) (their Eq. 6), evaluated with
    r = b cosh(theta) (their Eq. 9) out to r = 1e4 b, plus a power-law tail.
  - General Relativity gives gbar_obs(b) = G M_GR(b)/b^2 (their Eq. 3), with M_GR the strong-lensing mass of Table 1.
  - (M, a) are solved so that the law's gbar matches gbar_obs at two apertures (b_in, 250 kpc), b_in = 80, 100 or
    150 kpc; the predicted M_p at both apertures is the strong-lensing mass that the law needs. The 250 kpc value is
    taken from the (150, 250) pair, as in their Table 2 caption.
  - Errors: a 2x2 Jacobian dM_p/dM_GR by finite differences, with independent errors of the lensing masses; the
    quoted error is the projection sqrt(sum_j J_ij^2 sigma_j^2). They also symmetrize a cost matrix; the difference
    is of second order and is not reproduced.

The laws, g as a function of the Newtonian field g_N in spherical symmetry, where the algebraic relation is exact:
  - MOND's simple function, their Eq. 7: g = g_N/2 + sqrt((g_N/2)^2 + g_N a0), a0 = 1.2e-10 m/s^2, which checks the
    reproduction against Zhang et al.'s M_lens,MOND rows;
  - the same function at the scale at which it fits the SPARC rotation curves, a0 = 1.0796e-10 m/s^2 (Paper I §5.1,
    rotation-curves/constrained_fit-results.txt), which isolates the change of scale from the change of shape;
  - the boost law of Paper I, nu = 1 + delta/(exp(lambda X) - 1), lambda = ln(1 + delta), X = g/a0 the total field,
    solved with g = nu g_N, at two pairs of its constants: the two-constant minimum of the rotation curves (Paper I §5.1),
    delta = 0.2953 with a0 = 0.9246e-10 m/s^2, and delta = 0.188 with a0 = 0.970e-10 m/s^2, near the working pair.
The cores are 80 to 250 kpc across, far above the catchment length, and a residence time of order (100 kpc)/(4700
km/s) = 21 Myr is far above the equilibration time, so neither of Paper I's screens acts. The external field is
neglected, as in the source. The lensing follows the boosted field at linear order (Paper II §2.1).

The script prints, per core and aperture, Zhang et al.'s strong-lensing mass of General Relativity, their baryons with
a canonical IMF and with the IGIMF (constant metallicity, MZR, and enriched, evo), and the mass each law needs, with the
IGIMF baryons as a percentage of it and the distance from the IGIMF interval in standard deviations. It supports Paper
II §5.3: with dark stellar remnants counted, Zhang et al.'s IGIMF baryons are 0.52 to 0.86 of each core's
strong-lensing mass within 250 kpc (the rows of their tables printed here).

Inputs: none (the tables of Zhang et al. are typed below). Output: groups-clusters/bullet_cores-results.txt, also
printed.
Command, from the repository root (a few seconds):
    python -I groups-clusters/bullet_cores.py
Needs numpy and scipy.
"""
import math
import os
import sys

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, fsolve

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
LINES = []


def P(s=""):
    LINES.append(s)
    print(s, flush=True)

G_SI = 6.67430e-11
MSUN = 1.98892e30
KPC = 3.085677581e19
UNIT_M = 1e14 * MSUN  # masses in 1e14 Msun


def g_newton_point(m14, r_kpc):
    return G_SI * m14 * UNIT_M / (r_kpc * KPC) ** 2


# --- the laws ------------------------------------------------------------------------------------

def law_simple(a0):
    def g(gn):
        return 0.5 * gn + math.sqrt(0.25 * gn * gn + gn * a0)
    return g


def law_boost(delta, a0):
    lam = math.log1p(delta)

    def g_exact(gn):
        # g = gn (1 + delta/(exp(lam g/a0) - 1)); f increasing in g, root in [gn, gn (1 + delta/expm1(lam gn/a0))]
        if lam * gn / a0 > 600:
            return gn
        boost = delta / math.expm1(lam * gn / a0)
        if boost < 1e-10:  # strong field: the boost is below the precision the lens needs
            return gn * (1.0 + boost)
        # solve for w = nu - 1 on [0, boost]: f(0) = -boost < 0 and f(boost) > 0
        y = gn / a0
        f = lambda w: w - delta / math.expm1(min(lam * y * (1.0 + w), 600.0))
        w = brentq(f, 0.0, boost, xtol=boost * 1e-14, rtol=1e-13, maxiter=200)
        return gn * (1.0 + w)

    # tabulate ln g against ln g_N for speed; the table is checked against the exact root below
    lgn = np.linspace(math.log(1e-16 * a0), math.log(1e8 * a0), 12001)
    lg = np.array([math.log(g_exact(math.exp(x))) for x in lgn])

    def g(gn):
        x = math.log(gn)
        if x < lgn[0]:  # deep regime beyond the table: g = sqrt((delta/lam) a0 g_N)
            return math.sqrt(delta / lam * a0 * gn)
        if x > lgn[-1]:
            return g_exact(gn)
        return math.exp(np.interp(x, lgn, lg))
    g.exact = g_exact
    return g


# --- the lens --------------------------------------------------------------------------------------

def plummer_menc(m14, a, r):
    return m14 * r ** 3 / (r * r + a * a) ** 1.5


def plummer_mproj(m14, a, R):
    return m14 * R * R / (R * R + a * a)


def gbar(law, m14, a, b):
    """Weighted gravity at impact parameter b (kpc) for a Plummer sphere (M in 1e14 Msun, a in kpc)."""
    def g_r(r):
        return law(g_newton_point(plummer_menc(m14, a, r), r))
    tmax = math.acosh(1e4)
    val, _ = quad(lambda t: g_r(b * math.cosh(t)), 0.0, tmax, limit=400, epsabs=0, epsrel=1e-9)
    # power-law tail beyond R = 1e4 b, with the source's expansion 1/sqrt(r^2-b^2) ~ (1 + b^2/2r^2)/r
    R = 1e4 * b
    eps = 1e-4
    alpha = (math.log(g_r(R * (1 + eps))) - math.log(g_r(R * (1 - eps)))) / (math.log(1 + eps) - math.log(1 - eps))
    gR = g_r(R)
    tail = gR * (1.0 / (-alpha) + (b * b / (2 * R * R)) / (2.0 - alpha))
    return val + tail


def solve_lens(law, b_in, b_out, mgr_in, mgr_out):
    """Find (M, a) matching the GR-observed gbar at both apertures; return the projected masses."""
    obs = np.array([g_newton_point(mgr_in, b_in), g_newton_point(mgr_out, b_out)])

    def resid(p):
        lm, la = p
        m, a = math.exp(lm), math.exp(la)
        return [gbar(law, m, a, b_in) / obs[0] - 1.0, gbar(law, m, a, b_out) / obs[1] - 1.0]

    best = None
    for m0, a0_ in ((0.6 * mgr_out, 150.0), (0.4 * mgr_out, 80.0), (1.0 * mgr_out, 300.0), (0.3 * mgr_out, 40.0)):
        sol, info, ier, msg = fsolve(resid, [math.log(m0), math.log(a0_)], full_output=True, xtol=1e-12)
        r = max(abs(x) for x in resid(sol))
        if best is None or r < best[1]:
            best = (sol, r)
        if r < 1e-9:
            break
    sol, r = best
    m, a = math.exp(sol[0]), math.exp(sol[1])
    return plummer_mproj(m, a, b_in), plummer_mproj(m, a, b_out), m, a, r


def lens_with_errors(law, b_in, mgr_in, s_in, mgr_out, s_out, b_out=250.0):
    p_in, p_out, m, a, r = solve_lens(law, b_in, b_out, mgr_in, mgr_out)
    J = np.zeros((2, 2))
    for j, (dm_in, dm_out) in enumerate(((s_in, 0.0), (0.0, s_out))):
        q_in, q_out, *_ = solve_lens(law, b_in, b_out, mgr_in + dm_in, mgr_out + dm_out)
        sig = s_in if j == 0 else s_out
        J[0, j] = (q_in - p_in) / sig
        J[1, j] = (q_out - p_out) / sig
    s_p_in = math.sqrt((J[0, 0] * s_in) ** 2 + (J[0, 1] * s_out) ** 2)
    s_p_out = math.sqrt((J[1, 0] * s_in) ** 2 + (J[1, 1] * s_out) ** 2)
    return p_in, s_p_in, p_out, s_p_out, m, a, r


# --- data: Zhang et al. 2026, Tables 1-4 (units 1e14 Msun) ---------------------------------------------

RADII = (80.0, 100.0, 150.0, 250.0)
GR = {  # Table 1: GR strong-lensing mass and 1-sigma
    "south": ((0.338, 0.018), (0.475, 0.035), (0.842, 0.086), (1.670, 0.140)),
    "north": ((0.338, 0.012), (0.486, 0.024), (0.898, 0.070), (1.590, 0.140)),
    "sub":   ((0.311, 0.014), (0.409, 0.025), (0.579, 0.067), (0.870, 0.130)),
}
MOND_SRC = {  # Tables 2-4, row M_lens,MOND
    "south": ((0.210, 0.017), (0.288, 0.033), (0.479, 0.086), (0.862, 0.089)),
    "north": ((0.212, 0.012), (0.301, 0.023), (0.541, 0.070), (0.823, 0.070)),
    "sub":   ((0.203, 0.014), (0.256, 0.025), (0.281, 0.027), (0.400, 0.030)),
}
BAR_IG = {  # Tables 2-4, row M_bar,IG: [constant-metallicity (MZR), enriched (evo)]
    "south": ((0.159, 0.310), (0.196, 0.357), (0.391, 0.606), (0.868, 1.175)),
    "north": ((0.127, 0.207), (0.189, 0.294), (0.369, 0.523), (0.960, 1.362)),
    "sub":   ((0.101, 0.201), (0.127, 0.235), (0.217, 0.350), (0.480, 0.650)),
}
DBAR_IG = {  # Tables 2-4, row Delta M_bar,IG per aperture: ((MZR up, MZR down), (evo up, evo down))
    "south": (((0.026, 0.026), (0.029, 0.028)), ((0.037, 0.036), (0.040, 0.037)),
              ((0.089, 0.089), (0.091, 0.090)), ((0.230, 0.228), (0.236, 0.228))),
    "north": (((0.027, 0.027), (0.028, 0.027)), ((0.042, 0.041), (0.043, 0.042)),
              ((0.091, 0.091), (0.093, 0.091)), ((0.239, 0.238), (0.243, 0.238))),
    "sub":   (((0.013, 0.013), (0.015, 0.013)), ((0.020, 0.019), (0.021, 0.020)),
              ((0.044, 0.044), (0.045, 0.044)), ((0.124, 0.122), (0.129, 0.122))),
}
DBAR_IG_250 = {core: rows[3] for core, rows in DBAR_IG.items()}
BAR_IMF = {  # Tables 2-4, row M_bar,IMF (canonical IMF)
    "south": (0.094, 0.127, 0.297, 0.731),
    "north": (0.091, 0.140, 0.297, 0.774),
    "sub":   (0.052, 0.075, 0.153, 0.399),
}

LAWS = [
    ("MOND simple, a0 = 1.20 (the check on the source)", law_simple(1.20e-10)),
    ("MOND simple at its SPARC fit, a0 = 1.0796", law_simple(1.0796e-10)),
    ("the law at the two-constant minimum: delta 0.2953, a0 = 0.9246", law_boost(0.2953, 0.9246e-10)),
    ("the law near the working pair: delta 0.188, a0 = 0.970", law_boost(0.188, 0.970e-10)),
]


def main():
    P("Bullet Cluster cores: strong-lensing mass needed under each law (units 1e14 Msun)")
    P("method and data: Zhang et al. 2026, PRD 114, 023001, section II and Tables 1-4\n")

    # table accuracy of the boost laws
    for name, law in LAWS[2:]:
        worst = 0.0
        for y in np.logspace(-14, 6, 241) * 1.000731:  # offset from the table nodes
            a0 = 0.9246e-10 if "0.2953" in name else 0.970e-10
            gn = y * a0
            worst = max(worst, abs(law(gn) / law.exact(gn) - 1))
        P(f"  table check, {name}: largest relative error of the interpolated g {worst:.1e}")
    P()

    results = {}
    for core in ("south", "north", "sub"):
        results[core] = {}
        for name, law in LAWS:
            row = [None] * 4
            for k, b_in in enumerate(RADII[:3]):
                (mi, si), (mo, so) = GR[core][k], GR[core][3]
                p_in, s_p_in, p_out, s_p_out, m, a, r = lens_with_errors(law, b_in, mi, si, mo, so)
                row[k] = (p_in, s_p_in, m, a, r)
                if k == 2:
                    row[3] = (p_out, s_p_out, m, a, r)
            results[core][name] = row

    for core in ("south", "north", "sub"):
        P(f"=== {core} core ===")
        P("  aperture (kpc)                                      80              100             150             250")
        P("  GR strong-lensing mass (Table 1)             " + "".join(f"  {m:.3f}+/-{s:.3f}" for m, s in GR[core]))
        P("  M_lens,MOND as published (Tables 2-4)        " + "".join(f"  {m:.3f}+/-{s:.3f}" for m, s in MOND_SRC[core]))
        for name, _ in LAWS:
            row = results[core][name]
            P(f"  {name:45s}" + "".join(f"  {p:.3f}+/-{s:.3f}" for p, s, *_ in row))
        P("  canonical-IMF baryons (Tables 2-4)           " + "".join(f"  {x:.3f}          " for x in BAR_IMF[core]))
        P("  IGIMF baryons [MZR, evo] (Tables 2-4)        " + "".join(f"  [{lo:.3f},{hi:.3f}]  " for lo, hi in BAR_IG[core]))
        ref = results[core][LAWS[0][0]]
        dev = max(abs(ref[k][0] / MOND_SRC[core][k][0] - 1) for k in range(4))
        P(f"  the check on the source: largest deviation from the published MOND masses {100 * dev:.1f} percent")
        for name, _ in LAWS[1:]:
            row = results[core][name]
            ratios = "  ".join(f"{row[k][0] / ref[k][0]:.3f}" for k in range(4))
            P(f"  needed mass relative to MOND simple a0 1.20, {name:45s}: {ratios}")
        P("  Plummer fits (M, a kpc) for the (150, 250) pair: " +
              "; ".join(f"{nm.split(',')[0]}: ({results[core][nm][2][2]:.3f}, {results[core][nm][2][3]:.1f})" for nm, _ in LAWS))
        P()

    P("=== the IGIMF baryons as a percentage of the mass each law needs (central values) ===")
    P("    the source quotes, within 250 kpc against its MOND masses: south [101, 136], north [117, 165], sub [120, 163]")
    for core in ("south", "north", "sub"):
        for name, _ in LAWS:
            row = results[core][name]
            cells = []
            for k in range(4):
                need = row[k][0]
                lo, hi = BAR_IG[core][k]
                tag = "inside" if lo <= need <= hi else ("below range" if need < lo else "above range")
                cells.append(f"[{100 * lo / need:5.1f},{100 * hi / need:5.1f}] {tag:11s}")
            P(f"  {core:5s} {name:45s} " + "  ".join(cells))
        P()

    P("=== the 250 kpc percentages with errors ===")
    P("    'source form': the baryon error over the needed mass, which reproduces the source's quoted errors;")
    P("    'combined': the needed mass's own lensing error added in quadrature")
    for core in ("south", "north", "sub"):
        for name, _ in LAWS:
            need, s_need = results[core][name][3][0], results[core][name][3][1]
            out = []
            for x, (up, dn) in zip(BAR_IG[core][3], DBAR_IG_250[core]):
                rr = x / need
                comb = math.hypot(up / x, s_need / need) * rr
                out.append(f"{100 * rr:5.1f} +{100 * up / need:4.1f}/-{100 * dn / need:4.1f} (combined +/-{100 * comb:4.1f})")
            P(f"  {core:5s} {name:45s} MZR {out[0]}   evo {out[1]}")
        P()

    P("=== distance of the needed mass from the IGIMF interval, in combined standard deviations ===")
    P("    0 inside [MZR, evo]; positive: the law needs more than the enriched (evo) budget, (need - evo)/sqrt(s_need^2 + evo_up^2);")
    P("    negative: the law needs less than the constant-metallicity (MZR) budget, (need - MZR)/sqrt(s_need^2 + MZR_down^2)")
    P("    aperture (kpc)                                        80      100      150      250")
    for core in ("south", "north", "sub"):
        for name, _ in LAWS:
            row = results[core][name]
            cells = []
            for k in range(4):
                need, s_need = row[k][0], row[k][1]
                lo, hi = BAR_IG[core][k]
                (lo_up, lo_dn), (hi_up, hi_dn) = DBAR_IG[core][k]
                if need > hi:
                    t = (need - hi) / math.hypot(s_need, hi_up)
                elif need < lo:
                    t = (need - lo) / math.hypot(s_need, lo_dn)
                else:
                    t = 0.0
                cells.append(f"{t:+6.2f}")
            P(f"  {core:5s} {name:45s}  " + "   ".join(cells))
        P()
    P("  the same for the source's own published M_lens,MOND rows, with their quoted errors:")
    for core in ("south", "north", "sub"):
        cells = []
        for k in range(4):
            need, s_need = MOND_SRC[core][k]
            lo, hi = BAR_IG[core][k]
            (lo_up, lo_dn), (hi_up, hi_dn) = DBAR_IG[core][k]
            t = (need - hi) / math.hypot(s_need, hi_up) if need > hi else ((need - lo) / math.hypot(s_need, lo_dn) if need < lo else 0.0)
            cells.append(f"{t:+6.2f}")
        P(f"  {core:5s} {'published M_lens,MOND':45s}  " + "   ".join(cells))
    P()

    P("=== the subclump's (150, 250) pair: the published MOND masses tested against the lensing equations ===")
    law = LAWS[0][1]
    mp150, mp250 = MOND_SRC["sub"][2][0], MOND_SRC["sub"][3][0]
    # Plummer sphere implied by the published projected masses at 150 and 250 kpc
    ratio = mp250 / mp150
    A = (ratio * 150 ** 2 * 250 ** 2 - 250 ** 2 * 150 ** 2) / (250 ** 2 - ratio * 150 ** 2)
    a_impl = math.sqrt(A)
    m_impl = mp250 * (250 ** 2 + A) / 250 ** 2
    for label, (mm, aa) in (("implied by the published 0.281, 0.400", (m_impl, a_impl)),
                            ("this script's solution", (results["sub"][LAWS[0][0]][2][2], results["sub"][LAWS[0][0]][2][3]))):
        r150 = gbar(law, mm, aa, 150.0) / g_newton_point(GR["sub"][2][0], 150.0)
        r250 = gbar(law, mm, aa, 250.0) / g_newton_point(GR["sub"][3][0], 250.0)
        P(f"  {label:40s} M = {mm:.3f}, a = {aa:6.1f} kpc: MOND gbar / GR-observed gbar = {r150:.4f} at 150 kpc, {r250:.4f} at 250 kpc")
    for b_in in (80.0, 100.0):
        k = RADII.index(b_in)
        p_in, p_out, mm, aa, _ = solve_lens(law, b_in, 250.0, GR["sub"][k][0], GR["sub"][3][0])
        P(f"  the ({b_in:.0f}, 250) pair gives M_p(250) = {p_out:.3f} (published 250 kpc value 0.400, from the (150, 250) pair)")


if __name__ == "__main__":
    main()
    with open(os.path.join(HERE, "bullet_cores-results.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(LINES) + "\n")
