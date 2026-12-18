r"""The division of the curvature derived: the curvature of sessile mass is held at each place, and that of gathered mass
is passed across the fabric.

Paper II's rule boosts the field of gathered mass alone (§2.2). The constraints of the open-system model, which hold on
each slice of the fabric (Tenev et al., the open-system model, section 3.2), fix how sessile mass gravitates; this
script derives from them the division of the field that the rule uses, and it states the source of the bend for a
spherical system, Paper II's Eq. (6).

Parts.
  1. Sessile mass at first order. In the frame of the fabric's material the slice has the metric
         g_ij = a^2 [(1 + 2 zeta) delta_ij + 2 d_i d_j E].
     With no mass moving through the material the constraint of momentum gives dzeta/dt = 0, and the constraint of
     energy with the conservation of mass at rest gives an equation with no derivative in space,
         d delta / dt = (R / 4 - 4 pi G rho delta) / H,        R = -4 lap(zeta) / a^2,
     so each element's contrast follows from the scalar curvature held in that element. In the matter era its
     growing solution is delta = R / (10 H^2). The script checks that the metric with zeta(x) and E = (9/10) a zeta
     solves the field equations for mass at rest, and that a change of coordinates takes it to the Newtonian form
     with both potentials equal to -(3/5) zeta at the same place. The potential of sessile mass at a place is
     therefore three fifths of the curvature potential held at that place. Nothing passes between elements.
  2. Sessile mass at every order, for a spherical region. For mass at rest in its material the metric is
         ds^2 = -dt^2 + R'^2 / (1 + 2 E(r)) dr^2 + R^2 dOmega^2,
     and the field equations hold when each shell obeys  (dR/dt)^2 = 2 G M(r) / R + 2 E(r),  with the mass M(r)
     within the shell and the curvature E(r) of the shell both fixed at the fabric's formation. The script checks that the
     mixed component G_tr vanishes identically, and that G_tt and G_rr are the radial and the time derivative of
     M = R ((dR/dt)^2 - 2 E) / 2. A shell's motion follows from two numbers set at its formation.
  3. Gathered mass. The constraint of momentum is elliptic in the mass current,
         lap(dzeta/dt) = 4 pi G rho_b a div(v),
     so the change of curvature at a place is set by mass that moves elsewhere. In the spherical case the field
     added at a shell of the material is that of the mass that has crossed the shell inward since the formation,
     and it vanishes beyond the outermost shell that mass has crossed.
  4. The law's conductivity. The operator of Paper I's field equation, d_i (C^ij d_j Phi) with the conductivity
     1 / l' along the layers' normal and l' across it, is the Laplace operator of the metric of the material's
     path, in which lengths along the normal are longer by l', times the root of that metric's determinant. The
     script checks it for a normal along one axis and for a radial normal.
  5. The source of the bend. The dark sessile mass marks the material, so the mass formed within the shell that
     now lies at the radius r is (1 + 1 / p) M_c(<r), with p the cosmic proportion. The mass that has crossed the
     shell inward is  M_b(<r) - M_c(<r) / p,  the baryons' excess over the proportion.

It supports Paper II §2.2 (with no mass moving through the material the momentum constraint gives dzeta/dt = 0, the
two potentials are -(3/5) c^2 zeta in the matter era, the equations hold at every order for a spherical region, the
field added at a shell is that of the mass that crossed it inward, and Eq. (6)) and §2.3 (Eq. (9) holds no derivative
in space, and its growing solution).

Inputs: none (acquired_curvature.py supplies the Einstein tensor). Output: web/constraint_derivations-results.txt.
Command, from the repository root (about a minute):
    python -I -B web/constraint_derivations.py
Needs sympy.
"""
import os
import sys

import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from acquired_curvature import einstein, first_order  # noqa: E402

LINES = []


def say(s=''):
    LINES.append(s)
    print(s, flush=True)


def main():
    say('The division of the curvature derived: the curvature of sessile mass is held at each place, and that of gathered mass is passed across the fabric (constraint_derivations.py)')
    t, x, y, z, eps, G = sp.symbols('t x y z epsilon G', positive=True)

    # ------------------------------------------------------------------ 1. sessile mass at first order
    say('')
    say('1. Sessile mass at first order, in the frame of the material, for a perturbation that varies along x')
    a = t ** sp.Rational(2, 3)                                  # the matter era
    H = sp.diff(a, t) / a
    zeta = sp.Function('zeta')(x)
    E = sp.Rational(9, 10) * a * zeta
    gxx = a ** 2 * (1 + 2 * eps * zeta + 2 * eps * sp.diff(E, x, 2))
    gyy = a ** 2 * (1 + 2 * eps * zeta)
    g4 = sp.diag(-1, gxx, gyy, gyy)
    G4, _ = einstein(g4, (t, x, y, z))
    for (i, j), name in (((0, 1), 'G_tx'), ((1, 1), 'G_xx'), ((2, 2), 'G_yy')):
        assert first_order(G4[i, j], eps) == 0, (name, first_order(G4[i, j], eps))
    say('   with zeta(x) fixed in time and E = (9/10) a zeta, the components G_tx, G_xx and G_yy vanish at first order (checked),')
    say('   so the metric solves the field equations for pressureless mass at rest in the material, in the matter era')
    rho8 = 3 * H ** 2                                           # 8 pi G rho of the background
    delta = sp.simplify(first_order(G4[0, 0], eps) / rho8)
    R = -4 * sp.diff(zeta, x, 2) / a ** 2
    assert sp.simplify(delta - R / (10 * H ** 2)) == 0, delta
    say('   the contrast of the mass:  delta = R / (10 H^2), with R = -4 lap(zeta) / a^2 the scalar curvature held in the element (checked)')
    lhs = sp.diff(delta, t) - (R / 4 - rho8 / 2 * delta) / H
    assert sp.simplify(lhs) == 0, sp.simplify(lhs)
    say('   it solves  d delta / dt = (R / 4 - 4 pi G rho delta) / H,  which holds no derivative of delta in space (checked)')
    # the change of coordinates to the Newtonian form
    phi = -sp.Rational(3, 5) * zeta
    alpha = -phi * t                                            # T = t + eps alpha
    beta = E                                                    # X = x + eps d_x beta
    T = t + eps * alpha
    X = x + eps * sp.diff(beta, x)
    aT = T ** sp.Rational(2, 3)
    phiX = phi.subs(x, X)
    GL = sp.diag(-(1 + 2 * eps * phiX), aT ** 2 * (1 - 2 * eps * phiX), aT ** 2 * (1 - 2 * eps * phiX), aT ** 2 * (1 - 2 * eps * phiX))
    new = (T, X, y, z)
    old = (t, x, y, z)
    J = sp.Matrix(4, 4, lambda i, j: sp.diff(new[i], old[j]))
    pulled = J.T * GL * J
    for i in range(4):
        for j in range(i, 4):
            d0 = sp.simplify(pulled[i, j].subs(eps, 0) - g4[i, j].subs(eps, 0))
            d1 = sp.simplify(sp.diff(pulled[i, j], eps).subs(eps, 0).doit() - sp.diff(g4[i, j], eps).subs(eps, 0))
            assert d0 == 0 and d1 == 0, (i, j, d0, d1)
    say('   the change of coordinates T = t - phi t, X = x + d_x E takes the Newtonian form with both potentials phi = -(3/5) zeta(x)')
    say('   to this metric at first order (checked): the potential of sessile mass at a place is three fifths of the curvature')
    say('   potential held at that place, and the Poisson equation that it obeys is the relation delta = R / (10 H^2) again')

    # ------------------------------------------------------------------ 2. sessile mass at every order, spherical
    say('')
    say('2. Sessile mass at every order, for a spherical region of mass at rest in its material')
    r, th, ph = sp.symbols('r theta phi_a', positive=True)
    Rf = sp.Function('R', positive=True)(t, r)
    Ef = sp.Function('E')(r)
    gL = sp.diag(-1, sp.diff(Rf, r) ** 2 / (1 + 2 * Ef), Rf ** 2, Rf ** 2 * sp.sin(th) ** 2)
    GLT, _ = einstein(gL, (t, r, th, ph))
    assert sp.simplify(GLT[0, 1]) == 0, sp.simplify(GLT[0, 1])
    M = Rf * (sp.diff(Rf, t) ** 2 - 2 * Ef) / 2
    c_tt = sp.simplify(GLT[0, 0] * Rf ** 2 * sp.diff(Rf, r) / 2 - sp.diff(M, r))
    c_rr = sp.simplify(GLT[1, 1] * (1 + 2 * Ef) / sp.diff(Rf, r) ** 2 * Rf ** 2 * sp.diff(Rf, t) / 2 + sp.diff(M, t))
    assert c_tt == 0 and c_rr == 0, (c_tt, c_rr)
    say('   G_tr vanishes identically; with M = R ((dR/dt)^2 - 2 E) / 2,  G_tt = 2 M\' / (R^2 R\')  and  G^r_r = -2 (dM/dt) / (R^2 dR/dt)  (checked)')
    say('   so for mass without pressure dM/dt = 0: each shell obeys (dR/dt)^2 = 2 M(r) / R + 2 E(r), with the mass within it and its')
    say('   curvature fixed at the formation. No field is established across the shells while no mass crosses them.')

    # ------------------------------------------------------------------ 3. gathered mass
    say('')
    say('3. Gathered mass')
    say('   the constraint of momentum, d_i(dzeta/dt) = 4 pi G rho_b a v_i (acquired_curvature.py, part 1), has the divergence')
    say('   lap(dzeta/dt) = 4 pi G rho_b a div(v): the change of the curvature at a place is the potential of the mass current everywhere.')
    say('   In the spherical case the mass within a shell of the material changes only by the mass that crosses the shell, so the field')
    say('   added at the shell is G [M(<shell) - M_formation(<shell)] / r^2, and it is zero beyond the outermost shell that mass has crossed.')

    # ------------------------------------------------------------------ 4. the conductivity as a Laplace operator
    say('')
    say("4. The law's conductivity as the Laplace operator of the material path's metric")
    ell = sp.Function('ell', positive=True)(x, y, z)
    Phi = sp.Function('Phi')(x, y, z)
    gam = sp.diag(ell ** 2, 1, 1)
    sq = sp.sqrt(gam.det())
    gi = gam.inv()
    xs = (x, y, z)
    lb = sum(sp.diff(sq * gi[i, i] * sp.diff(Phi, xs[i]), xs[i]) for i in range(3))
    cond = sp.diff(sp.diff(Phi, x) / ell, x) + sp.diff(ell * sp.diff(Phi, y), y) + sp.diff(ell * sp.diff(Phi, z), z)
    assert sp.simplify(lb - cond) == 0, sp.simplify(lb - cond)
    say('   normal along x, stretch l\'(x, y, z): sqrt(gamma) lap_gamma(Phi) = d_x(Phi_x / l\') + d_y(l\' Phi_y) + d_z(l\' Phi_z)  (checked)')
    lr = sp.Function('ell', positive=True)(r)
    Pr = sp.Function('Phi')(r)
    sqs = lr * r ** 2 * sp.sin(th)                              # the root of the determinant of diag(l'^2, r^2, r^2 sin^2 theta)
    lbr = sp.diff(sqs / lr ** 2 * sp.diff(Pr, r), r) / (r ** 2 * sp.sin(th))
    assert sp.simplify(lbr - sp.diff(r ** 2 * sp.diff(Pr, r) / lr, r) / r ** 2) == 0
    say("   radial normal: sqrt(gamma) lap_gamma(Phi) / (r^2 sin theta) = (r^2 Phi' / l')' / r^2, the flux law of Paper I's Eq. (7)  (checked)")
    say('   the mass per unit volume of the path, times the root of the determinant, is the mass per unit volume that rulers measure')

    # ------------------------------------------------------------------ 5. the source of the bend
    say('')
    say('5. The source of the bend in a spherical system')
    Mb, Mc, p = sp.symbols('M_b M_c p', positive=True)
    formed = Mc * (1 + 1 / p)
    crossed = sp.simplify(Mb + Mc - formed)
    assert sp.simplify(crossed - (Mb - Mc / p)) == 0
    say('   the dark sessile mass marks the material: the shell now at the radius r was formed with (1 + 1/p) M_c(<r) within it,')
    say('   so the mass that has crossed it inward is  M_b(<r) + M_c(<r) - (1 + 1/p) M_c(<r) = M_b(<r) - M_c(<r) / p  (checked)')
    rb, rc, db, dc_ = sp.symbols('rhobar_b rhobar_c delta_b delta_c')
    assert sp.simplify(rb * (db - dc_) - (rb * (1 + db) - rc * (1 + dc_) * rb / rc)) == 0
    say('   at first order the same source is rhobar_b (delta_b - delta_c) = rho_b - rho_c / p, with p = rhobar_c / rhobar_b  (checked)')
    say('   where that mass is negative the fabric holds no bend, since the volumetric strain of a bend, |grad w|^2 / 2, is never negative')

    with open(os.path.join(HERE, 'constraint_derivations-results.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
