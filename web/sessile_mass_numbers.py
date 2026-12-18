r"""The inherent curvature in numbers: its amount, its share of the scalar curvature by system, its variation and a
deficit under a body.

Paper II §2.2 states the Inherent Curvature postulate: the lattice of cells holds as inherent curvature the scalar
curvature of mass in the cosmic proportion, and matter acts on the fabric's material as an inclusion by its departure
from that proportion, whose curvature the bending supplies; a bend holds a shortfall only where an excess within the
same radius outweighs it. This script puts numbers to those statements.

What it computes.
1. The amounts in the cosmic proportion on the Planck 2018 background: the dark sessile mass, the baryons in the
   cosmic proportion and their sum, as densities, as the scalar curvature that General Relativity's constraint assigns
   to a static density, 16 pi G rho / c^2, as the radius of the sphere with that curvature, and as energy per photon of
   the microwave background. Then that curvature on a length r as the dimensionless product R r^2 and as the
   fractional volume deficit of a ball, R r^2 / 30.
2. The share of the scalar curvature that the lattice holds inside spheres round bodies and systems, in the static
   idealization: the amounts in the cosmic proportion at the mean inside the sphere over those amounts with the body's
   baryons, for round values of the bodies' baryons (ROWS) and for two isolated bodies inside their binding radii; and
   for a system whose dark mass stands at k times its baryons, the baryons' standing against the cosmic proportion.
3. The rms contrast of the pattern of the dark sessile mass under a top-hat of comoving radius R at redshifts 0 and 0.2,
   linear and under the cap of one of Paper II's Eq. (10).
4. A deficit under a body: for a radial bend of height w(r) Gauss's expression is (2/r^2) d(r w'^2)/dr, so with the
   bend's volumetric strain U = w'^2 / 2 = G M_g(<r) / (c^2 r) its scalar curvature is 16 pi G rho_g / c^2 and a bend
   exists only where the gathered mass within r is not negative (Paper II §2.2). The uniform loss of Paper II's Eq. (7)
   for the two isolated bodies, against the amounts in the cosmic proportion.
5. The temperature of a region's gas at the mass threshold in the law's own field.
6. A cluster's shortfall of baryons against the cosmic proportion inside the half-mass radius of an ultra-diffuse member,
   with the clusters' beta models of ../groups-clusters/cluster_udgs.py.
It supports Paper II §5.1: with dark mass at 6.6 times the baryons, the baryons stand at 0.81 of the cosmic proportion
to it.

Known answers. 16 pi G rho / c^2 = 6 Omega (H0/c)^2 and the radius is (c/H0) / sqrt(Omega). A ball of radius r in a
sphere of radius a has the volume 2 pi a^3 [r/a - sin(2r/a)/2], whose deficit is R r^2 / 30 at leading order. The rms
linear contrast in spheres of 8 Mpc/h today is 0.81 on the Planck 2018 template. Gauss's expression for three radial
heights is checked symbolically against the radial form. In the deep regime the boosted field is v^2/r with
v^4 = (delta/lambda) a0 G M, so the binding radius of a body alone is close to v/H0.

The bodies' baryons are round values that set the scale and are not fits: the Earth 5.972e24 kg; the Sun one solar
mass inside its own sphere and inside the spheres of the Earth's orbit, Neptune's orbit and 1 pc; a dwarf galaxy 1e8
solar masses inside 5 kpc; the Milky Way 5e10 inside the Sun's orbit at 8.2 kpc and 6e10 inside 30 and 300 kpc; the
Local Group 2e11 inside 1 Mpc; a rich cluster 1e14 inside 2 Mpc. The law is Paper I's at the working pair,
delta_fv = 0.19 and a0 = 0.976e-10 m/s^2.

Inputs: none (the clusters' tables of ../groups-clusters/cluster_udgs.py and coma_udgs.py).
Output: web/sessile_mass_numbers-results.txt.
Command, from the repository root (under a minute):
    python -I -B web/sessile_mass_numbers.py
Needs numpy, scipy, sympy and camb.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
import law_common as lc  # noqa: E402
import planck2018_background as bg  # noqa: E402

OUTFILE = os.path.join(HERE, 'sessile_mass_numbers-results.txt')

C = 299792458.0
K_B, HBAR, EV = 1.380649e-23, 1.054571817e-34, 1.602176634e-19
T_CMB = 2.7255
L_PLANCK = 1.616255e-35
G, MSUN, KPC, MPC, PC = lc.G, lc.MSUN, lc.KPC, lc.MPC, lc.PC
AU = 1.495978707e11
M_P = 1.67262192e-27
DELTA, A0 = lc.DELTA_FV, lc.A0                       # the working pair
LAM = math.log1p(DELTA)
DEEP = DELTA / LAM                                   # the deep regime's factor: g = sqrt(DEEP a0 gN)
H0 = bg.P18['H0'] * 1.0e3 / MPC                      # s^-1
HH = bg.P18['H0'] / 100.0
OB = bg.P18['ombh2'] / HH ** 2
P = bg.P18['omch2'] / bg.P18['ombh2']                # the cosmic proportion, omch2/ombh2
RHO_B = OB * 3.0 * H0 ** 2 / (8.0 * math.pi * G)     # the mean baryon density today, kg/m^3
OC = bg.P18['omch2'] / HH ** 2
RHO_C = P * RHO_B                                    # the dark sessile mass at the mean today, kg/m^3
RHO_L = RHO_B + RHO_C                                # the amounts in the cosmic proportion together
GLY = 9.4607304725808e24                             # 1e9 light-years, m

ROWS = (
    ('the Earth, inside its own sphere of 6,371 km', 6.371e6, 5.972e24),
    ('the Sun, inside its own sphere of 696,000 km', 6.957e8, MSUN),
    ("the Sun, inside the sphere of the Earth's orbit, 1 AU", AU, MSUN),
    ("the Sun, inside the sphere of Neptune's orbit, 30 AU", 30.07 * AU, MSUN),
    ('the Sun, inside 1 pc, about the outer reach of the Oort cloud', PC, MSUN),
    ('a dwarf galaxy of 1e8 solar masses, inside 5 kpc', 5.0 * KPC, 1.0e8 * MSUN),
    ("the Milky Way, inside the Sun's orbit, 8.2 kpc", 8.2 * KPC, 5.0e10 * MSUN),
    ('the Milky Way, inside 30 kpc', 30.0 * KPC, 6.0e10 * MSUN),
    ('the Milky Way, inside 300 kpc', 300.0 * KPC, 6.0e10 * MSUN),
    ('the Local Group, inside 1 Mpc', MPC, 2.0e11 * MSUN),
    ('a rich cluster of 1e14 solar masses of baryons, inside 2 Mpc', 2.0 * MPC, 1.0e14 * MSUN),
)


def law(gN):
    """Paper I's law at the working pair, g = nu(gN/a0) gN."""
    gN = np.atleast_1d(np.asarray(gN, float))
    return lc.nu_law(gN / A0, delta=DELTA) * gN


def binding_radius(M):
    """Largest radius (m) at which |dg/dr| of the body's boosted field exceeds H0^2, the body alone."""
    r = np.geomspace(0.05, 80.0, 40001) * MPC
    g = law(G * M / r ** 2)
    dg = np.abs(np.gradient(g, r))
    above = np.where(dg > H0 ** 2)[0]
    assert above.size and above[-1] < r.size - 1
    v = (DEEP * A0 * G * M) ** 0.25
    assert abs(float(r[above[-1]]) / (v / H0) - 1.0) < 0.02
    return float(r[above[-1]])


def curvature(rho):
    """The scalar curvature that the constraint assigns to a static density, 16 pi G rho / c^2, in m^-2."""
    return 16.0 * math.pi * G * rho / C ** 2


def tophat_sigma(lp, R_mpc, z, capped):
    """rms contrast of the pattern under a top-hat of comoving radius R (Mpc), linear or under the cap."""
    x = lp.k * R_mpc * lp.h
    W = 3.0 * (np.sin(x) - x * np.cos(x)) / x ** 3
    T = lc.cap_transfer(lp.k, z, cap=1.0) if capped else 1.0
    return math.sqrt(float(np.trapezoid(lp.P * (W * T) ** 2 * lp.k ** 3, np.log(lp.k)) / (2.0 * math.pi ** 2)))


def gauss_check():
    """Gauss's expression (lap w)^2 - w_ij w_ij for three radial heights against (2/r^2) d(r w'^2)/dr."""
    x, y, z, s = sp.symbols('x y z s', positive=True)
    r = sp.sqrt(x ** 2 + y ** 2 + z ** 2)
    X = (x, y, z)
    worst = 0
    for f in (s ** sp.Rational(1, 2), sp.exp(-s ** 2), sp.log(1 + s ** 2)):
        w = f.subs(s, r)
        hess = [[sp.diff(w, a, b) for b in X] for a in X]
        lap = sum(hess[i][i] for i in range(3))
        squares = sum(hess[i][j] ** 2 for i in range(3) for j in range(3))
        gauss = lap ** 2 - squares
        radial = (2 / s ** 2 * sp.diff(s * sp.diff(f, s) ** 2, s)).subs(s, r)
        diff = sp.lambdify(X, gauss - radial, 'mpmath')
        # the first height, the square root, is the bend outside a body, whose expression vanishes, so the difference
        # is measured against the two terms of the expression and not against their difference
        scale = sp.lambdify(X, lap ** 2 + squares, 'mpmath')
        for pt in ((0.3, 0.7, 1.1), (1.3, 0.2, 0.5), (2.0, 1.7, 0.4)):
            worst = max(worst, abs(diff(*pt)) / max(abs(scale(*pt)), 1e-30))
    return float(worst)


def main():
    L = ['The inherent curvature in numbers (sessile_mass_numbers.py)',
         f'Planck 2018 background: H0 = {bg.P18["H0"]} km/s/Mpc, ombh2 = {bg.P18["ombh2"]}, omch2 = {bg.P18["omch2"]}; '
         f'Omega_b = {OB:.5f}, Omega_c = {OC:.5f}, p = omch2/ombh2 = {P:.4f}; today unless a redshift is given', '']

    # ---- 1. the amounts
    rho_crit = 3.0 * H0 ** 2 / (8.0 * math.pi * G)
    n_gamma = 2.0 * 1.2020569031595942 / math.pi ** 2 * (K_B * T_CMB / (HBAR * C)) ** 3
    assert abs(n_gamma / 4.107e8 - 1.0) < 2e-3, n_gamma
    L.append('1. The amounts in the cosmic proportion')
    L.append('   part                                  share of critical   density, kg/m^3   Msun/kpc^3   16 pi G rho/c^2, m^-2   radius of the sphere with that curvature   eV per photon')
    for name, om, rho in (('the dark sessile mass', OC, RHO_C), ('the baryons in the cosmic proportion', OB, RHO_B),
                          ('both, mass in the cosmic proportion', OC + OB, RHO_L)):
        Rs = curvature(rho)
        assert abs(Rs / (6.0 * om * (H0 / C) ** 2) - 1.0) < 1e-9
        a = math.sqrt(6.0 / Rs)
        assert abs(a / (C / H0 / math.sqrt(om)) - 1.0) < 1e-9
        L.append(f'   {name:<36s}  {om:8.4f}            {rho:9.3e}        {rho * KPC ** 3 / MSUN:7.2f}      {Rs:9.3e}               '
                 f'{a / MPC / 1e3:6.2f} Gpc = {a / GLY:5.1f} billion light-years        {rho * C ** 2 / EV / n_gamma:6.3f}')
    RL = curvature(RHO_L)
    L.append(f'   critical density {rho_crit:.4e} kg/m^3; mass in the cosmic proportion holds {RHO_L / M_P:.2f} proton masses per m^3; '
             f'photons of the microwave background {n_gamma:.4e} per m^3 at {T_CMB} K.')
    L.append(f'   share of mass in the cosmic proportion that the dark sessile mass holds, p/(1+p) = {P / (1.0 + P):.4f}; the baryons\' share 1/(1+p) = {1.0 / (1.0 + P):.4f}.')
    L.append('   The amounts in the cosmic proportion thin as the cube of the scale factor: their curvature at redshift '
             + ', '.join(f'{z:g}: {RL * (1.0 + z) ** 3:.3e} m^-2' for z in (0.2, 1.0, 1090.0)) + '.')
    L.append('')
    L.append('   Their curvature today on a length r: the product R r^2, and the fractional volume deficit of a ball of radius r, R r^2 / 30')
    a_L = math.sqrt(6.0 / RL)
    r_test = 0.2 * a_L
    exact = 1.0 - 2.0 * math.pi * a_L ** 3 * (r_test / a_L - math.sin(2.0 * r_test / a_L) / 2.0) / (4.0 * math.pi / 3.0 * r_test ** 3)
    assert abs(exact / (RL * r_test ** 2 / 30.0) - 1.0) < 0.02, (exact, RL * r_test ** 2 / 30.0)
    for name, r in (('a cell of the order of the Planck length, 1.6e-35 m', L_PLANCK), ('1 m', 1.0), ('1 AU', AU),
                    ('a catchment length of 58 pc', 58.0 * PC), ('a catchment length of 200 pc', 200.0 * PC),
                    ('30 kpc', 30.0 * KPC), ('1 Mpc', MPC), ('100 Mpc', 100.0 * MPC), ('the Hubble radius, c/H0', C / H0)):
        L.append(f'   {name:<52s}  R r^2 = {RL * r * r:9.2e}   volume deficit {RL * r * r / 30.0:9.2e}')
    L.append('')

    # ---- 2. the lattice's share of the scalar curvature by system
    L.append('2. The share of the scalar curvature that the lattice holds inside a sphere, static idealization, the pattern at its mean')
    L.append('   the body or system, inside the sphere                            cosmic proportion, Msun    the body\'s baryons, Msun   the lattice\'s share   the bend\'s share')

    def share(M, r):
        # the body is compact, so its baryons count as the excess that the bend holds; the baryons in the cosmic
        # proportion inside the body's own volume are the first rows' tiny shares
        held = RHO_L * 4.0 * math.pi / 3.0 * r ** 3
        return held / MSUN, held / (held + M)

    rows = list(ROWS)
    for Mb in (6.0e10, 1.0e14):
        rb = binding_radius(Mb * MSUN)
        rows.append((f'an isolated body of {Mb:.0e} solar masses, inside its binding radius, {rb / MPC:.2f} Mpc', rb, Mb * MSUN))
    for name, r, M in rows:
        held, sh = share(M, r)
        L.append(f'   {name:<66s} {held:10.3e}                 {M / MSUN:10.3e}               {sh:10.3e}         {1.0 - sh:10.3e}')
    L.append('   The shares set the amounts in the cosmic proportion inside the sphere against those amounts with the body\'s baryons. Inside')
    L.append('   a binding radius the loss of Paper II\'s Eq. (7) balances the body\'s baryons, so the bend there holds an excess and an equal deficit.')
    L.append('   A system whose dark mass stands at k times its baryons in the shape of its halo: the lattice holds')
    for k in (P, 6.6, 7.6):
        cells = k + min(k / P, 1.0)
        L.append(f'      k = {k:5.2f}: {cells / (k + 1.0):6.4f} of the scalar curvature; the baryons stand at {P / k:5.3f} of the cosmic proportion, '
                 f'{"none in excess" if k >= P - 1e-9 else "in excess"}, a shortfall of {max(1.0 - P / k, 0.0):5.3f}')
    L.append('')

    # ---- 3. the variation
    L.append('3. The rms contrast of the pattern of the dark sessile mass under a top-hat of comoving radius R: linear, and under the cap of one')
    L.append('   R, Mpc       z = 0: linear   capped      z = 0.2: linear   capped      rms curvature of space at z = 0, capped, m^-2')
    lp0, lp2 = lc.LinearPower(0.0), lc.LinearPower(0.2)
    s8 = lp0.sigma(8.0)
    assert 0.79 < s8 < 0.83, s8
    for R in (1.0, 2.0, 5.0, 8.0 / lp0.h, 20.0, 50.0, 100.0, 300.0, 1000.0):
        a0, c0 = tophat_sigma(lp0, R, 0.0, False), tophat_sigma(lp0, R, 0.0, True)
        a2, c2 = tophat_sigma(lp2, R, 0.2, False), tophat_sigma(lp2, R, 0.2, True)
        L.append(f'   {R:7.2f}        {a0:8.4f}     {c0:8.4f}          {a2:8.4f}      {c2:8.4f}          {RL * c0:9.2e}')
    L.append(f'   Known answer: the rms linear contrast in spheres of 8 Mpc/h today is {s8:.3f}.')
    L.append('')

    # ---- 4. a deficit under a body
    worst = gauss_check()
    assert worst < 1e-9, worst
    L.append('4. A deficit under a body')
    L.append(f'   Gauss\'s expression for a radial height equals (2/r^2) d(r w\'^2)/dr: largest relative difference on three heights {worst:.1e}.')
    L.append('   With U = w\'^2/2 = G M_g(<r)/(c^2 r) the bend\'s scalar curvature is 16 pi G rho_g/c^2, of either sign, and the bend')
    L.append('   exists only where the gathered mass within r is not negative.')
    for Mb in (6.0e10, 1.0e14):
        M = Mb * MSUN
        rb = binding_radius(M)
        rho_loss = 3.0 * M / (4.0 * math.pi * rb ** 3)
        r = np.linspace(0.02, 1.0, 400) * rb
        U = G * M * (1.0 - (r / rb) ** 3) / (C ** 2 * r)
        assert U.min() >= 0.0
        L.append(f'   body of {Mb:.0e} solar masses of baryons, uniform loss inside its binding radius of {rb / MPC:.2f} Mpc: the loss is '
                 f'{rho_loss:.3e} kg/m^3, {rho_loss / RHO_B:.3f} of the baryons in the cosmic proportion at the mean and {rho_loss / RHO_L:.4f} of mass in the cosmic proportion;')
        L.append(f'      the bend\'s scalar curvature in the loss zone {-curvature(rho_loss):.3e} m^-2, the lattice\'s {RL:.3e} m^-2, their sum '
                 f'{RL - curvature(rho_loss):.3e} m^-2; the bend\'s volumetric strain stays positive, {U.max():.2e} at {r[0] / KPC:.0f} kpc falling to zero at the edge.')
    L.append('')

    # ---- 5. the gas temperature at the mass threshold
    L.append('5. The temperature of a region\'s gas at the mass threshold, in the law\'s own field')
    L.append('   The deep regime gives the flat speed v^4 = (delta/lambda) a0 G M_b, and gas in that field has k T = mu m_p v^2 / 2 with mu = 0.6.')
    for logMh in (12.8, 13.0):
        for lab, Mb in (('at 7.6 times its baryons', 10.0 ** logMh / 7.6), ('at the cosmic proportion', 10.0 ** logMh / (1.0 + P))):
            v = (DEEP * A0 * G * Mb * MSUN) ** 0.25
            kT = 0.6 * M_P * v * v / 2.0
            L.append(f'   a system of 10^{logMh:.1f} solar masses {lab}: baryons {Mb:.2e} solar masses, v = {v / 1e3:5.0f} km/s, '
                     f'T = {kT / K_B:.2e} K, k T = {kT / EV / 1e3:5.3f} keV')
    L.append('   This is a temperature only. Whether gas at that temperature cools within a free-fall time needs a cooling function and')
    L.append('   the gas density, and the script does not compute it.')
    L.append('')

    # ---- 6. a cluster's shortfall of baryons inside a member
    import importlib.util
    spec = importlib.util.spec_from_file_location('cluster_udgs', os.path.join(os.path.dirname(HERE), 'groups-clusters', 'cluster_udgs.py'))
    cu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cu)
    cm = cu.cm
    L.append('6. A cluster\'s shortfall of baryons against the cosmic proportion, inside the half-mass radius of an ultra-diffuse member')
    L.append('   With the cluster\'s dark mass at k times its baryons, the baryons stand at p/k of the cosmic proportion. By Paper II\'s Eq. (6) the shortfall')
    L.append('   inside a member\'s half-mass radius R counts against the member\'s gathered mass there, half its stars less its loss.')
    L.append('   The cluster\'s mass within R is s M_sys (R/r)^3 / 3 at the distance r, from the beta models of groups-clusters/cluster_udgs.py.')
    members = []
    for name, ra, de, rcl, re, ba, ms, sig, err in cu.PERSEUS:
        d = 75.0 * math.radians(cu.sep_deg(ra, de, *cu.NGC1275))
        Msys, s, _ = cu.beta_model(d, cu.CLUSTERS['Perseus'])
        members.append(('Perseus', name, d, ms * 1e8, cm.sersic_half_mass(re * math.sqrt(ba), 1.0) / 1e3, float(Msys), float(s)))
    for name, d, dmean, Lum, Re, n, ML, sig, err in cm.TABLE1:
        Msys, s, _ = cm.coma(d / 1e3)
        members.append(('Coma', name, d / 1e3, Lum * 1e8 * ML, cm.sersic_half_mass(Re, n) / 1e3, float(Msys), float(s)))
    for cl in ('Perseus', 'Coma'):
        rows6 = [m for m in members if m[0] == cl]
        inside = [m[6] * m[5] * (m[4] / m[2]) ** 3 / 3.0 for m in rows6]
        part = [x / (m[3] / 2.0) for x, m in zip(inside, rows6)]
        L.append(f'   {cl}, {len(rows6)} galaxies: the cluster\'s mass within R is {min(part):.3f} to {max(part):.3f} of half the member\'s stars;')
        for k in (6.6, 7.6):
            f = k / (1.0 + k) / P * (1.0 - P / k)
            L.append(f'      at k = {k}: the shortfall is {f:.4f} of the cluster\'s mass there, {min(part) * f:.2e} to {max(part) * f:.2e} of half the member\'s stars')
    L.append('   In the deep regime the boosted field goes as the root of the gathered mass and the dispersion as its fourth root.')
    text = '\n'.join(L) + '\n'
    with open(OUTFILE, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
