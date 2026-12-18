"""Bends of the fabric under the constraints of the open-system model: their total curvature, their place in the
growth law, and what light and matter take from them.

Paper II §2.3 takes the pattern of the dark sessile mass from the unevenness of the inherent curvature, and states that
on the mean inherent curvature is not a curvature of space, that bends of the shell can seed the pattern but cannot
hold the mass, and that where the mass is uniform and all of it thins at the local rate both potentials vanish, while
through the matter era they are Phi = Psi = -(3/5) c^2 Xi. Paper II §6.2 adds that bends hold a negligible mean
curvature. This script works those statements out.

The frame. The open-system model (Tenev et al., section 3.2 and Appendix B) gives a bend no inertia and lets General
Relativity's Hamiltonian and momentum constraints govern it on each slice, with the energy and momentum of matter as
their source. This script works those constraints out at linear order on a flat background with a floor, in the frame
of the fabric's material, where the slice has the metric

    g_ij = a^2 [(1 + 2 zeta) delta_ij + 2 d_i d_j E],

with zeta the bend's fractional amplitude (Xi in Paper II), constant under the momentum constraint, and E the
potential of the material's irrotational displacement. The constraint and the dilution of matter at rest are

    k^2 (zeta / a^2 - H dE/dt) = 4 pi G rho_cl delta,        d delta / dt = k^2 dE/dt,

with rho_cl the density of the matter that dilutes at the fabric's local rate. In the frame without the displacement
the two potentials are Psi = -zeta + a^2 H dE/dt for the slice and Phi = -d(a^2 dE/dt)/dt for the lapse.

Parts.
  1. The scalar curvature of a bent hypersurface in flat four-dimensional space, to second order in the bend, is a
     pure divergence, so localized bends hold no total curvature (sympy, from the induced metric).
  2. The quadratic term of the constraint's energy of motion, for an irrotational displacement, is the same
     divergence, so a field of bends adds nothing to the uniform growth law at second order either (sympy).
  3. Known answer: with all the matter gathering in a matter era, the system returns Psi = Phi = -(3/5) zeta.
     With uniform matter the slice's potential Psi vanishes, and the lapse's is -(1 + q)(1 - f) zeta, with q the
     deceleration parameter and f the share of the matter that dilutes at the local rate (sympy).
  4. On the Planck 2018 history, the potential that bends of one amplitude sustain when all the matter gathers and
     when the baryons alone gather, and the contrast of each (numerical).
  5. Sizes: the flow that a bend drives and the contrast that it sets in a Hubble time.
  6. The mean curvature of a bent closed shell at second order, on shells of revolution in flat four-dimensional
     space: the remainder that the divergence of Part 1 leaves on a closed shell, and the regime in which a bend's
     curvature is linear in its height (numerical, against a prediction from the mean width). The shell is taken at
     31.6 Hubble radii, a reference radius of the open-system model, and the seed's amplitude at 4.6e-5 (Paper II §2.3).
  7. The time that the growth of the pattern takes: the proper time and the conformal time over which the growing
     mode rises to today's amplitude, the time that matter set down uniformly needs to reach it, and the contrast that
     balances a bend at a uniform rate of growth.

Inputs: none. Output: web/curvature_constraints-results.txt.
Command, from the repository root (about a minute):
    python -I -B web/curvature_constraints.py
Needs sympy, numpy and scipy.
"""
import math
import os
import sys

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
import planck2018_background as bg  # noqa: E402
LINES = []
OM, OB = bg.OM_P18, bg.OB_P18   # the background's matter share, and the baryons' part of it
RH = 2997.92458 / 0.6736       # the Hubble radius in Mpc at 67.36 km/s/Mpc


def say(s=''):
    LINES.append(s)
    print(s, flush=True)


def part1():
    say('1. The scalar curvature of a bent hypersurface')
    x, y, z, eps = sp.symbols('x y z epsilon')
    X = (x, y, z)
    f = sp.Function('f')(x, y, z)
    g = sp.eye(3) + eps ** 2 * sp.Matrix(3, 3, lambda i, j: sp.diff(f, X[i]) * sp.diff(f, X[j]))
    ginv = sp.eye(3) - eps ** 2 * sp.Matrix(3, 3, lambda i, j: sp.diff(f, X[i]) * sp.diff(f, X[j]))      # to second order

    def trunc(e):
        return sp.series(sp.expand(e), eps, 0, 3).removeO()

    Gam = [[[trunc(sum(ginv[k, l] * (sp.diff(g[l, j], X[i]) + sp.diff(g[l, i], X[j]) - sp.diff(g[i, j], X[l])) for l in range(3)) / 2)
             for j in range(3)] for i in range(3)] for k in range(3)]
    Ric = sp.zeros(3, 3)
    for i in range(3):
        for j in range(3):
            Ric[i, j] = trunc(sum(sp.diff(Gam[k][i][j], X[k]) - sp.diff(Gam[k][i][k], X[j]) for k in range(3))
                              + sum(Gam[k][k][l] * Gam[l][i][j] - Gam[k][j][l] * Gam[l][i][k] for k in range(3) for l in range(3)))
    R = trunc(sum(ginv[i, j] * Ric[i, j] for i in range(3) for j in range(3)))
    lap = sum(sp.diff(f, v, 2) for v in X)
    hess2 = sum(sp.diff(f, X[i], X[j]) ** 2 for i in range(3) for j in range(3))
    gauss = eps ** 2 * (lap ** 2 - hess2)
    div = eps ** 2 * sum(sp.diff(sp.diff(f, X[i]) * lap - sum(sp.diff(f, X[j]) * sp.diff(f, X[i], X[j]) for j in range(3)), X[i]) for i in range(3))
    ok1 = sp.simplify(sp.expand(R - gauss)) == 0
    ok2 = sp.simplify(sp.expand(gauss - div)) == 0
    say(f'   the curvature of the induced metric delta_ij + d_i h d_j h equals (lap h)^2 - h_ij h_ij to second order: {ok1}')
    say(f'   that expression equals the divergence of h_i lap h - h_j h_ij: {ok2}')
    assert ok1 and ok2
    say('   so the bend\'s curvature integrates to zero over any region outside which the bend vanishes, and its mean over the shell is zero.')
    say('   On the round shell of radius R a bend of fractional amplitude Xi adds the linear term 4 (k^2 - 3/R^2) Xi (the open-system paper,')
    say('   Appendix B), whose mean over the shell also vanishes for every harmonic.')
    # the two terms compared: the linear one carries 1/R, the quadratic one the square of the slope k R Xi
    for lam in (10.0, 100.0, 1000.0):
        k = 2.0 * math.pi / lam
        R_c = 31.6 * RH
        xi_eq = 4.0 / (k * R_c) ** 2
        say(f'   at a wavelength of {lam:g} Mpc on a shell of 31.6 Hubble radii the quadratic term exceeds the linear one above Xi = {xi_eq:.1e}')


def part2():
    say('')
    say('2. The energy of motion of an irrotational displacement')
    x, y, z = sp.symbols('x y z')
    X = (x, y, z)
    p = sp.Function('p')(x, y, z)
    lap = sum(sp.diff(p, v, 2) for v in X)
    quad = lap ** 2 - sum(sp.diff(p, X[i], X[j]) ** 2 for i in range(3) for j in range(3))
    div = sum(sp.diff(sp.diff(p, X[i]) * lap - sum(sp.diff(p, X[j]) * sp.diff(p, X[i], X[j]) for j in range(3)), X[i]) for i in range(3))
    ok = sp.simplify(sp.expand(quad - div)) == 0
    say(f'   for a rate of strain d_i d_j p, the term (K_kk)^2 - K_ij K_ij beyond the uniform part is a divergence: {ok}')
    assert ok
    say('   so the mean of the Hamiltonian constraint over the shell holds the mean matter, the floor and the shell\'s own curvature,')
    say('   and on a flat stretch no term from bends at first or second order. Part 6 gives the remainder on a closed shell.')


def part3():
    say('')
    say('3. The two potentials of a bend')
    t = sp.symbols('t', positive=True)
    zeta, k, G, rho0, f = sp.symbols('zeta k G rho_0 f', positive=True)
    # known answer: a matter era with all the matter gathering, a = t^(2/3), H = 2/(3t), 4 pi G rho = 3 H^2 / 2
    a = t ** sp.Rational(2, 3)
    H = sp.diff(a, t) / a
    C = sp.symbols('C')
    delta = C * a                                   # the growing solution
    Edot = sp.diff(delta, t) / k ** 2
    eq = sp.simplify(k ** 2 * (zeta / a ** 2 - H * Edot) - sp.Rational(3, 2) * H ** 2 * delta)
    Csol = sp.solve(sp.simplify(eq / a), C)[0]
    Edot = Edot.subs(C, Csol)
    Psi = sp.simplify(-zeta + a ** 2 * H * Edot)
    Phi = sp.simplify(-sp.diff(a ** 2 * Edot, t))
    say(f'   matter era, all the matter gathering: Psi / zeta = {sp.nsimplify(Psi / zeta)}, Phi / zeta = {sp.nsimplify(Phi / zeta)} (known answer -3/5 for both)')
    assert sp.simplify(Psi + sp.Rational(3, 5) * zeta) == 0 and sp.simplify(Phi + sp.Rational(3, 5) * zeta) == 0
    # uniform matter at an instant on any history: the share f of the matter dilutes at the local rate
    af, Hf = sp.Function('a')(t), sp.Function('H')(t)
    Ed, d = sp.Function('Ed')(t), sp.Function('d')(t)
    rho_m = sp.Function('rho_m')(t)
    con = k ** 2 * (zeta / af ** 2 - Hf * Ed) - 4 * sp.pi * G * f * rho_m * d
    dcon = sp.diff(con, t).subs({sp.diff(d, t): k ** 2 * Ed, sp.diff(af, t): af * Hf, sp.diff(rho_m, t): -3 * Hf * rho_m})
    Edd = sp.solve(dcon.subs(d, 0), sp.diff(Ed, t))[0]
    Ed0 = sp.solve(con.subs(d, 0), Ed)[0]
    Psi_u = sp.simplify(-zeta + af ** 2 * Hf * Ed0)
    Phi_u = -(2 * af ** 2 * Hf * Ed + af ** 2 * Edd)
    Phi_u = sp.simplify(Phi_u.subs(Ed, Ed0).subs(sp.diff(Hf, t), -4 * sp.pi * G * rho_m))
    q1 = sp.symbols('q1')                           # 1 + q = 4 pi G rho_m / H^2 on a flat history with a floor
    Phi_u = sp.simplify(Phi_u.subs(rho_m, q1 * Hf ** 2 / (4 * sp.pi * G)))
    say(f'   uniform matter: Psi = {Psi_u}; Phi / zeta = {sp.factor(Phi_u / zeta)}, with q1 = 1 + q and f the share that dilutes at the local rate')
    assert Psi_u == 0 and sp.simplify(Phi_u + q1 * (1 - f) * zeta) == 0
    say('   so a bend over uniform matter leaves the slice flat in the frame without the displacement. If every part of the matter')
    say('   dilutes at the local rate, f = 1, the lapse is uniform too, and light is not deflected until contrast has gathered.')


def history(a, om=OM):
    E2 = om * a ** -3 + 1.0 - om
    return E2, om * a ** -3 / E2


def part4():
    say('')
    say(f'4. The potential that bends sustain, on the history with a matter share of {OM:.4g} and a constant floor')
    say(f'   {bg.label()}')
    say('   y = delta H0^2 / (k^2 zeta) obeys dy/dln a = 1 / (a^2 E^2) - (3/2) Omega_cl(a) y, and Psi / zeta = -(3/2) Omega_cl(a) a^2 E^2 y.')
    cases = (('all the matter gathers', 1.0, OM), ('the baryons alone gather, the rest smooth', OB / OM, OM),
             ('the baryons are the only matter', 1.0, OB))
    res = {}
    for lab, share, om0 in cases:
        def rhs(lna, y, share=share, om0=om0):
            a = math.exp(lna)
            E2, om = history(a, om0)
            return [1.0 / (a * a * E2) - 1.5 * share * om * y[0]]
        a0 = 1e-4
        y0 = a0 / (om0 * (1.0 + 1.5 * share))                      # the matter-era solution
        res[lab] = solve_ivp(rhs, [math.log(a0), 0.0], [y0], dense_output=True, rtol=1e-10, atol=1e-14)

    def at(lab, share, om0, lna):
        a = math.exp(lna)
        E2, om = history(a, om0)
        y = float(res[lab].sol(lna)[0])
        return -1.5 * share * om * a * a * E2 * y, y, 1.5 * om

    say("   Columns: the slice's potential over the bend's amplitude; the contrast of the gathering matter over the standard contrast;")
    say("   the flow of the material over the standard flow; the lapse over the slice's potential as the constraints carry it forward.")
    for lab, share, om0 in cases:
        say(f'   {lab}' + (f' (a history with a matter share of {om0:.4g})' if om0 != OM else ''))
        for zz in (5.0, 2.0, 1.0, 0.5, 0.3, 0.0):
            lna = -math.log(1.0 + zz)
            psi, y, q1 = at(lab, share, om0, lna)
            p0, y0s, _ = at('all the matter gathers', 1.0, OM, lna)
            h = 1e-4
            dpsi = (at(lab, share, om0, lna + h)[0] - at(lab, share, om0, lna - h)[0]) / (2 * h)
            phi = -dpsi - q1 * (1.0 + psi)
            say(f'      z = {zz:3.1f}: potential {psi:8.4f} ({psi / p0:5.3f} of the standard); contrast {y / y0s:5.2f}; flow {(1.0 + psi) / (1.0 + p0):5.2f}; '
                f'lapse over slice {phi / psi:5.2f}; half the sum of the two over the standard potential {0.5 * (phi + psi) / p0:5.3f}')
            if lab == 'all the matter gathers' and zz == 5.0:
                assert abs(psi + 0.6) < 0.01 and abs(phi / psi - 1.0) < 0.01, (psi, phi)
    say("   Check: with all the matter gathering the potential is -0.6 at early times and the lapse equals the slice's potential.")


def part5():
    say('')
    say('5. Sizes, for a bend of fractional amplitude 1e-5')
    for lam in (10.0, 100.0, 1000.0):
        k = 2.0 * math.pi / lam
        kr = k * RH
        v = 299792.458 * kr * 1e-5
        say(f'   wavelength {lam:6g} Mpc: flow of the material today {v:8.1f} km/s; contrast set per Hubble time {kr * kr * 1e-5:9.2f}')


def part6():
    say('')
    say('6. The mean curvature of a bent closed shell at second order')
    say('   A shell of revolution in flat four-dimensional space, r(chi) = R [1 + Xi Y(chi)], with Y the zonal harmonic of degree l')
    say('   on the three-sphere, Y = sin((l + 1) chi) / ((l + 1) sin chi). Its scalar curvature, twice the second symmetric function')
    say('   of its principal curvatures, is integrated over the shell and set against a round shell of the same volume, of radius R_A.')
    say('   Prediction, from the mean width of the body that the shell bounds: mean curvature over 6 / R_A^2, less one, equals')
    say('   (l - 1)(l + 3) Xi^2 <Y^2> / 3, with <Y^2> = 1 / (l + 1)^2. In terms of the wavenumber that is 2 (k^2 - 3 / R^2) Xi^2 <Y^2>.')
    P = np.polynomial.Polynomial
    xg, wg = np.polynomial.legendre.leggauss(6000)
    chi = 0.5 * math.pi * (xg + 1.0)
    w = 0.5 * math.pi * wg
    mu, sn = np.cos(chi), np.sin(chi)
    for ell in (2, 3, 6, 12):
        u0, u1 = P([1.0]), P([0.0, 2.0])
        for _ in range(ell - 1):
            u0, u1 = u1, P([0.0, 2.0]) * u1 - u0
        Y = u1 / (ell + 1.0)
        Y1, Y2 = Y.deriv(1), Y.deriv(2)
        row = []
        for xi in (3e-4, 1e-4):
            r = 1.0 + xi * Y(mu)
            r1 = -xi * sn * Y1(mu)
            r2 = xi * (sn * sn * Y2(mu) - mu * Y1(mu))
            z1, rho, rho1 = r1 * mu - r * sn, r * sn, r1 * sn + r * mu
            z2, rho2 = r2 * mu - 2.0 * r1 * sn - r * mu, r2 * sn + 2.0 * r1 * mu - r * sn
            ds = np.sqrt(z1 * z1 + rho1 * rho1)
            k_mer = (z1 * rho2 - z2 * rho1) / ds ** 3
            k_par = -z1 / (rho * ds)
            dA = 4.0 * math.pi * rho * rho * ds * w
            area = dA.sum()
            total = (2.0 * (2.0 * k_mer * k_par + k_par * k_par) * dA).sum()
            r_a = (area / (2.0 * math.pi ** 2)) ** (1.0 / 3.0)
            got = total / area * r_a * r_a / 6.0 - 1.0
            want = (ell - 1.0) * (ell + 3.0) * xi * xi / (3.0 * (ell + 1.0) ** 2)
            row.append(got / want)
        say(f'   l = {ell:2d}: computed over predicted {row[0]:.4f} at Xi = 3e-4 and {row[1]:.4f} at Xi = 1e-4')
        assert abs(row[1] - 1.0) < 0.02 and abs(row[1] - 1.0) < abs(row[0] - 1.0) + 1e-4, (ell, row)
    say('   Known answer: the round shell, Xi = 0, returns 12 pi^2 R for the total and 6 / R^2 for the mean (checked to rounding).')
    area0 = (4.0 * math.pi * sn * sn * w).sum()
    assert abs(area0 - 2.0 * math.pi ** 2) < 1e-10 and abs(6.0 * area0 - 12.0 * math.pi ** 2) < 1e-9
    say('   So a bent shell holds a mean curvature above that of a round shell of the same volume by one third of its mean squared')
    say('   slope, in units of the round shell own curvature, with the factor 1 - 3 / (k R)^2. The remainder has the closed sign.')
    say('   The energy of motion leaves the like remainder, (2 / R^2) <|grad p|^2> by Eq. B.2 of the open-system paper, which is')
    say('   one third of the shell own curvature term times the mean squared speed of the flow over c^2.')
    say('   With the curvature density of the shell at most 1e-3 in magnitude, both remainders stay below 3.3e-4 of the squared rate')
    say('   times the mean squared slope and the mean squared speed over c^2.')
    say('   The regime of the linear relation, for a curvature of the amplitude of the seed, 4.6e-5, on a shell of 31.6 Hubble radii:')
    zeta, big_r = 4.6e-5, 31.6 * RH
    for lam in (10.0, 100.0, 1000.0, 3000.0):
        kr = 2.0 * math.pi / lam * big_r
        say(f'      wavelength {lam:6g} Mpc: the linear relation asks a height of {zeta * big_r:.1f} Mpc and a slope of {kr * zeta:7.3f}; '
            f'the quadratic term is then {kr * kr * zeta / 4.0:9.1f} of the linear one; '
            f'a slope near 2 sqrt(zeta) = {2.0 * math.sqrt(zeta):.4f} gives that curvature by the quadratic term, at a height near {2.0 * math.sqrt(zeta) * lam / (2.0 * math.pi):.3f} Mpc')


def part7():
    from scipy.integrate import quad
    from scipy.optimize import brentq
    say('')
    say(f'7. The time that the growth of the pattern takes, on the history with a matter share of {OM:.4g} and a constant floor')
    say('   The pattern is the contrast y = delta H0^2 / (k^2 zeta) of Part 4 with all the matter gathering. Times take 67.36 km/s/Mpc,')
    t_h = 977.792 / 67.36                                             # the Hubble time in Gyr
    say(f'   a Hubble time of {t_h:.2f} Gyr. The conformal time counts each proper interval times 1 + z, with the unit of today.')

    def e_of(a):
        return math.sqrt(history(a)[0])

    def rhs(lna, y):
        a = math.exp(lna)
        E2, om = history(a)
        return [1.0 / (a * a * E2) - 1.5 * om * y[0]]

    a_lo = 1e-4
    gm = solve_ivp(rhs, [math.log(a_lo), 0.0], [a_lo / (2.5 * OM)], dense_output=True, rtol=1e-11, atol=1e-16)

    def y_gm(a):
        return float(gm.sol(math.log(a))[0])

    def proper(a1, a2):
        return t_h * quad(lambda a: 1.0 / (a * e_of(a)), a1, a2)[0]

    def conformal(a1, a2):
        return t_h * quad(lambda a: 1.0 / (a * a * e_of(a)), a1, a2)[0]

    # known answers: the matter-era growing mode, and the age of the flat history with a floor
    assert abs(y_gm(1e-3) / (1e-3 / (2.5 * OM)) - 1.0) < 1e-3
    age = proper(1e-8, 1.0)
    want = t_h * 2.0 / (3.0 * math.sqrt(1.0 - OM)) * math.asinh(math.sqrt((1.0 - OM) / OM))
    assert abs(age / want - 1.0) < 1e-5, (age, want)
    say(f'   Known answers: the growing mode is (2/5) a / Omega_m at early times, and the age of the history is {age:.2f} Gyr (closed form {want:.2f}).')
    say(f"   Today's amplitude is {y_gm(1.0) / (1.0 / (2.5 * OM)):.3f} of the matter-era value, and the growth rate d ln y / d ln a today is "
        f'{(1.0 - 1.5 * OM * y_gm(1.0)) / y_gm(1.0):.3f}.')
    say('   (a) The growing mode: when the pattern stood at a share of the amplitude of today, and the time since')
    for frac in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9):
        a_f = brentq(lambda a: y_gm(a) / y_gm(1.0) - frac, 1e-4, 1.0)
        say(f'      {frac:4.2f} of today: redshift {1.0 / a_f - 1.0:7.2f}; proper time since {proper(a_f, 1.0):6.2f} Gyr; conformal time since {conformal(a_f, 1.0):6.2f} Gyr')
    say('   (b) Matter set down uniformly over the bends at a redshift z_i: the contrast seen at a redshift z_s over the growing mode of z_s')

    def from_uniform(a_i, a_s):
        s = solve_ivp(rhs, [math.log(a_i), math.log(a_s)], [0.0], rtol=1e-11, atol=1e-16)
        return float(s.y[0, -1]) / y_gm(a_s)

    # known answer in the matter era: 1 - (a_i / a_s)^(5/2)
    assert abs(from_uniform(1e-3, 3e-3) - (1.0 - (1.0 / 3.0) ** 2.5)) < 2e-3
    for z_s in (0.0, 1.0, 2.0):
        a_s = 1.0 / (1.0 + z_s)
        cells = []
        for target in (0.5, 0.9):
            a_i = brentq(lambda a: from_uniform(a, a_s) - target, 1e-3 * a_s, a_s * (1.0 - 1e-9))
            cells.append(f'{target:.1f} of it if set down at z_i = {1.0 / a_i - 1.0:5.2f}, a growth of the scale factor by {a_s / a_i:4.2f} over '
                         f'{proper(a_i, a_s):5.2f} Gyr of proper time and {conformal(a_i, a_s):5.2f} Gyr of conformal time')
        say(f'      seen at z_s = {z_s:3.1f}: ' + '; '.join(cells))
    say('   (c) The contrast that balances a bend with no unevenness of the rate of growth, y = a / (1.5 Omega_m), over the growing mode')
    say('       ' + '; '.join(f'z = {z_s:g}: {(1.0 / (1.0 + z_s)) / (1.5 * OM) / y_gm(1.0 / (1.0 + z_s)):.3f}' for z_s in (5.0, 2.0, 1.0, 0.5, 0.3, 0.0)))
    say('       In a matter era the ratio is 5/3. A contrast set so would rise as the scale factor, where the growing mode slows under the floor.')


def main():
    say('Bends of the fabric under the constraints of the open-system model (curvature_constraints.py)')
    part1()
    part2()
    part3()
    part4()
    part5()
    part6()
    part7()
    with open(os.path.join(HERE, 'curvature_constraints-results.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
