r"""The curvature that matter adds to a slice of the fabric's material: the part present since the formation against the
acquired part.

Paper II §2.2 divides a body's potential into a part present since the fabric's formation, constant in the material's
frame, and an acquired part, whose source is the excess that moved in. This script derives that division from the
constraints of the open-system model (Tenev et al., the open-system model, section 3.2), at linear order, in the frame
of the fabric's material. It supports Paper II §2.2: for baryons of mean density rho_b that move through the material
with the velocity v, the momentum constraint is d_i(dzeta/dt) = 4 pi G rho_b a v_i / c^2, and integrated over time the
curvature that the motion adds obeys a Poisson equation whose source is the change that the motion made in the
density. constraint_derivations.py imports its Einstein tensor.

The frame. The dark sessile mass is at rest in the material, so the material's frame is its rest frame, with a
uniform lapse. The slice has the metric

    g_ij = a^2 [(1 + 2 zeta) delta_ij + 2 d_i d_j E],

with zeta the amplitude of the slice's curvature and E the potential of the material's irrotational displacement.
The baryons may move through the material with the velocity v.

Parts.
  1. The Einstein tensor of that metric at first order, by direct computation (sympy): the slice's scalar curvature
     is -4 lap(zeta) / a^2, the constraint of energy is
         -2 lap(zeta) / a^2 + 2 H (3 dzeta/dt + lap(dE/dt)) = 8 pi G (rho_c delta_c + rho_b delta_b),
     and the constraint of momentum is  d_i (dzeta/dt) = 4 pi G rho_b a v_i.
     Known answers: the background returns 3 H^2 = 8 pi G rho, and the first constraint is that of
     curvature_constraints.py, k^2 (zeta / a^2 - H dE/dt) = 4 pi G rho delta, when nothing moves.
  2. The conservation of each component at first order: matter at rest in the material thins at the local rate of
     growth, d delta_c / dt = -(3 dzeta/dt + lap(dE/dt)), and matter that moves through it obeys
     d delta_b / dt = d delta_c / dt - div(v) / a.
  3. The two together: the slice's curvature changes only as matter moves through the material,
         d (a^2 R) / dt = 16 pi G a^2 rho_b d (delta_b - delta_c) / dt,
     with R the perturbation of the slice's scalar curvature. With the scale factor held fixed this is
     R = 16 pi G rho_b (delta_b - delta_c): the curvature added equals the constraint's value for the density that
     the motion has gathered. While matter is at rest in the material the curvature stays as it was formed, and the
     unevenness of the growth takes up the contrast that such matter gains. A body that holds its size against the
     growth is not at rest in that sense, since the fabric grows through it, and its excess is balanced by curvature.
  4. The source of a body's bend if the bend holds that added curvature: the body less the baryons that the region
     round it lost (Paper II, Eq. 7). Its enclosed mass for a uniform loss inside R_h, and the radii R_bar and R_lag
     for bodies of 10^10 to 10^11 solar masses of baryons.

Inputs: none. Output: web/acquired_curvature-results.txt.
Command, from the repository root (about a minute):
    python -I -B web/acquired_curvature.py
Needs sympy.
"""
import math
import os

import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
LINES = []


def say(s=''):
    LINES.append(s)
    print(s, flush=True)


def einstein(g, xs):
    n = len(xs)
    gi = g.inv()
    Gam = [[[sum(gi[i, l] * (sp.diff(g[l, j], xs[k]) + sp.diff(g[l, k], xs[j]) - sp.diff(g[j, k], xs[l])) for l in range(n)) / 2
             for k in range(n)] for j in range(n)] for i in range(n)]
    Ric = sp.zeros(n, n)
    for j in range(n):
        for k in range(j, n):
            v = sum(sp.diff(Gam[i][j][k], xs[i]) - sp.diff(Gam[i][j][i], xs[k])
                    + sum(Gam[i][i][l] * Gam[l][j][k] - Gam[i][k][l] * Gam[l][j][i] for l in range(n)) for i in range(n))
            Ric[j, k] = Ric[k, j] = v
    Rs = sum(gi[i, j] * Ric[i, j] for i in range(n) for j in range(n))
    return Ric - g * Rs / 2, Rs


def first_order(expr, eps):
    return sp.simplify(sp.diff(expr, eps).subs(eps, 0))


def main():
    say('The curvature that matter adds to a slice of the material: the part present since the formation against the acquired part (acquired_curvature.py)')
    t, x, y, z, eps, G, k = sp.symbols('t x y z epsilon G k', positive=True)
    a = sp.Function('a', positive=True)(t)
    zeta = sp.Function('zeta')(t, x)
    E = sp.Function('E')(t, x)
    H = sp.diff(a, t) / a

    say('')
    say('1. The constraints at first order, in the frame of the material, for a perturbation that varies along x')
    gxx = a ** 2 * (1 + 2 * eps * zeta + 2 * eps * sp.diff(E, x, 2))
    gyy = a ** 2 * (1 + 2 * eps * zeta)
    g4 = sp.diag(-1, gxx, gyy, gyy)
    G4, _ = einstein(g4, (t, x, y, z))
    g3 = sp.diag(gxx, gyy, gyy)
    _, R3 = einstein(g3, (x, y, z))
    R3_1 = first_order(R3, eps)
    lap = lambda f: sp.diff(f, x, 2)
    assert sp.simplify(R3_1 + 4 * lap(zeta) / a ** 2) == 0, R3_1
    say("   the slice's scalar curvature:  R = -4 lap(zeta) / a^2   (checked; the displacement E adds none)")
    Gtt0 = sp.simplify(G4[0, 0].subs(eps, 0))
    assert sp.simplify(Gtt0 - 3 * H ** 2) == 0, Gtt0
    Gtt1 = first_order(G4[0, 0], eps)
    want = -2 * lap(zeta) / a ** 2 + 2 * H * (3 * sp.diff(zeta, t) + lap(sp.diff(E, t)))
    assert sp.simplify(Gtt1 - want) == 0, sp.simplify(Gtt1 - want)
    say('   the constraint of energy:      -2 lap(zeta) / a^2 + 2 H (3 dzeta/dt + lap(dE/dt)) = 8 pi G rho delta   (checked)')
    say('   known answers: the background gives G_tt = 3 H^2, and with dzeta/dt = 0 and a plane wave the constraint is')
    say('   k^2 (zeta / a^2 - H dE/dt) = 4 pi G rho delta, that of curvature_constraints.py')
    pw = {zeta: sp.Function('Z')(t) * sp.cos(k * x), E: sp.Function('F')(t) * sp.cos(k * x)}
    Zt, Ft = sp.Function('Z')(t), sp.Function('F')(t)
    chk = sp.simplify((want.subs(pw).doit() / sp.cos(k * x)).subs(sp.Derivative(Zt, t), 0) - 2 * k ** 2 * (Zt / a ** 2 - H * sp.diff(Ft, t)))
    assert chk == 0, chk
    Gtx1 = first_order(G4[0, 1], eps)
    assert sp.simplify(Gtx1 + 2 * sp.diff(zeta, t, x)) == 0, Gtx1
    say('   the constraint of momentum:    G_tx = -2 d_x(dzeta/dt) = 8 pi G T_tx, with T_tx = -rho_b a v for baryons of velocity v')
    say('   through the material, so       d_x(dzeta/dt) = 4 pi G rho_b a v   (checked)')

    say('')
    say('2. The conservation of a pressureless component with the velocity v through the material')
    rho0 = sp.Function('rho0', positive=True)(t)
    delta = sp.Function('delta')(t, x)
    v = sp.Function('v')(t, x)
    rho = rho0 * (1 + eps * delta)
    u = [1, eps * v / a, 0, 0]                                   # dx/dt = v / a, v the physical velocity
    sq = sp.sqrt(gxx * gyy * gyy)
    cons = sum(sp.diff(sq * rho * u[i], xi) for i, xi in enumerate((t, x, y, z))) / sq
    c0 = sp.simplify(cons.subs(eps, 0))
    assert sp.simplify(c0 - (sp.diff(rho0, t) + 3 * H * rho0)) == 0, c0
    c1 = first_order(cons, eps)
    c1 = sp.simplify(c1.subs(sp.Derivative(rho0, t), -3 * H * rho0) / rho0)
    want2 = sp.diff(delta, t) + sp.diff(v, x) / a + 3 * sp.diff(zeta, t) + lap(sp.diff(E, t))
    assert sp.simplify(c1 - want2) == 0, sp.simplify(c1 - want2)
    say('   d delta / dt = -div(v) / a - (3 dzeta/dt + lap(dE/dt))   (checked; the background gives rho a^3 constant)')
    say('   matter at rest in the material, v = 0, thins at the local rate of growth alone, so')
    say('   d (delta_b - delta_c) / dt = -div(v) / a')

    say('')
    say("3. The two together: the slice's curvature changes only as matter moves through the material")
    rb = sp.Function('rho_b', positive=True)(t)
    drel = sp.Function('delta_rel')(t, x)                         # delta_b - delta_c
    vsol = sp.Function('v')(t, x)
    # momentum: d_x zeta_t = 4 pi G rho_b a v; conservation: d_x v = -a d_t delta_rel
    lhs = sp.diff(a ** 2 * (-4 * lap(zeta) / a ** 2), t)          # d (a^2 R) / dt
    lhs = lhs.subs(sp.Derivative(zeta, (x, 2), t), sp.diff(4 * sp.pi * G * rb * a * vsol, x)).subs(sp.Derivative(zeta, t, (x, 2)), sp.diff(4 * sp.pi * G * rb * a * vsol, x))
    lhs = sp.simplify(lhs.doit().subs(sp.Derivative(vsol, x), -a * sp.diff(drel, t)))
    assert sp.simplify(lhs - 16 * sp.pi * G * a ** 2 * rb * sp.diff(drel, t)) == 0, lhs
    say('   d (a^2 R) / dt = 16 pi G a^2 rho_b d (delta_b - delta_c) / dt   (checked)')
    say('   With the scale factor held fixed, R = 16 pi G rho_b (delta_b - delta_c) = 2 kappa c^2 times the density gathered.')
    say('   While matter is at rest in the material the curvature stays as it was formed: the unevenness of the growth takes up the contrast')
    say('   that such matter gains. A body that holds its size against the growth is the other limit: the fabric grows through it,')
    say('   its matter moves through the material, and its whole excess density is balanced by curvature, as in the static field.')

    say('')
    say("4. The source of a body's bend if the bend holds the added curvature, for a uniform loss inside R_h")
    say('   enclosed source over the body: 1 - (r / R_h)^3 inside R_h and zero beyond it')
    say('   ' + ', '.join(f'r = {q:g} R_h: {1 - q ** 3:.3f}' for q in (0.1, 0.25, 0.5, 0.75, 0.9, 1.0)))
    h, om, ob, zl = 0.6736, 0.3152, 0.0493, 0.2
    rc = 2.77536627e11 * h * h
    say(f'   radii at redshift {zl:g} on the Planck 2018 background, physical Mpc: R_bar holds the baryons at the mean baryon density,')
    say('   and R_lag holds a halo of ten and of thirty times the baryons at the mean matter density')
    for lm in (10.0, 10.5, 11.0):
        mb = 10.0 ** lm
        rb_ = (3 * mb / (4 * math.pi * rc * ob)) ** (1 / 3) / (1 + zl)
        cells = [f'R_lag at {f:g} times the baryons {(3 * f * mb / (4 * math.pi * rc * om)) ** (1 / 3) / (1 + zl):.2f}' for f in (10.0, 30.0)]
        say(f'   10^{lm:g} solar masses of baryons: R_bar {rb_:.2f}; ' + '; '.join(cells))
    say("   The binding criterion for a point mass, 2 G M / r^3 > H^2, is r < (3 M / (4 pi rho_crit))^(1/3), the radius of the sphere that")
    say('   holds the mass at the critical density, so the binding radius and these radii scale alike, as the cube root of the mass.')
    with open(os.path.join(HERE, 'acquired_curvature-results.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
