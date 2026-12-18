"""The turnaround of a spherical region at redshift 0.2, in the model's background and for matter alone.

A spherical shell of pressureless matter in the model's background, H^2 = H_dS^2 + (8 pi G/3) rho_m (Paper II, Eq. 1),
flat with Omega_m = 0.3152 and Omega_L = 0.6848 of the Planck 2018 fit. The script finds the initial overdensity whose
shell turns round exactly at redshift 0.2, and reports the mean density inside the shell at turnaround over the
background matter density then, the excess over the critical density, and the linear contrast extrapolated to z = 0.2
with the model's own linear growth. It supports Paper II §2.3: the cap of one lies near the linear contrast at which a
spherical region turns around at redshift 0.2, 1.06 for matter alone and 1.22 in the model's background, and a region
that turns around as a sphere limits the dark sessile mass to 5.55 times the mean density for matter alone, or 9.3
times at redshift 0.2 in the model's background.

Known answer: with Omega_L = 0 the same code must give (3 pi/4)^2 = 5.55 and a linear contrast of 1.062, which it
asserts.

Inputs: none. Output: web/turnaround-results.txt.
Command, from the repository root (under a minute):
    python -I -B web/turnaround.py
Needs scipy.
"""
import math
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq

def run(Om, OL, z_ta):
    # units: H0 = 1. Background scale factor a(t); shell radius R(t) with enclosed mass M = (1+d_i) Om a_i^3 / 2 in units where
    # Rddot = -M/R^2 + OL R  (G M -> Om/2 * (1+delta) * R_i^3 / a_i^3 ... keep it simple with comoving normalization)
    a_i = 1e-3
    E = lambda a: math.sqrt(Om / a ** 3 + OL + (1 - Om - OL) / a ** 2)
    t_of_a = lambda a: quad(lambda x: 1.0 / (x * E(x)), 0, a, limit=200)[0]
    t_i = t_of_a(a_i)
    t_ta = t_of_a(1.0 / (1.0 + z_ta))

    def shell(d_i):
        # initial radius a_i (comoving 1), velocity from the growing mode: Rdot = H_i R (1 - d_i/3)
        Hi = E(a_i)
        GM = 0.5 * Om * (1 + d_i)          # G M with R in units of the comoving radius 1 at a = 1 scaled: rho_m = 3 Om /(8 pi) / a^3
        R0, V0 = a_i, Hi * a_i * (1 - d_i / 3.0)
        f = lambda t, y: [y[1], -GM / y[0] ** 2 + OL * y[0]]
        ev = lambda t, y: y[1]
        ev.terminal, ev.direction = True, -1
        sol = solve_ivp(f, (t_i, 3 * t_ta), [R0, V0], events=ev, rtol=1e-10, atol=1e-13)
        return sol.t_events[0][0] if sol.t_events[0].size else 10 * t_ta, sol.y_events[0][0][0] if sol.t_events[0].size else None

    d = brentq(lambda d: shell(d)[0] - t_ta, 1e-4, 0.1, xtol=1e-12)
    t, R = shell(d)
    a = 1.0 / (1.0 + z_ta)
    ratio = (1 + d) * (a / R) ** 3            # mean density inside the shell over the background matter density
    Om_z = Om / a ** 3 / E(a) ** 2
    excess_over_crit = (ratio - 1) * Om_z
    # linear growth: D(a) proportional to E(a) * int da / (a E)^3
    D = lambda x: E(x) * quad(lambda y: 1.0 / (y * E(y)) ** 3, 0, x, limit=200)[0]
    lin = d * D(a) / D(a_i)                    # the shell starts on the growing mode's velocity, so all of d grows
    return ratio, excess_over_crit, lin, Om_z


lines = ['The turnaround of a spherical region at redshift 0.2 (turnaround.py)']
for Om, OL in ((1.0, 0.0), (0.3152, 0.6848)):
    r, ex, lin, Omz = run(Om, OL, 0.2)
    if OL == 0.0:
        assert abs(r - (3 * math.pi / 4) ** 2) < 0.01 and abs(lin - 1.062) < 0.005, (r, lin)
    lines.append(f'Omega_m {Om}, Omega_L {OL}: mean density at turnaround {r:.3f} x background, Omega_m(z=0.2) {Omz:.3f}, '
                 f'excess {ex:.3f} x critical, G M_excess/r^3 = {ex/2:.3f} H^2, linear contrast {lin:.3f}')
lines.append('Known answer: with Omega_L = 0 the mean density at turnaround is (3 pi/4)^2 = 5.55 times the background and the linear contrast 1.062.')
print('\n'.join(lines))
with open(__file__.replace('.py', '-results.txt'), 'w', encoding='utf-8', newline='\n') as f:
    f.write('\n'.join(lines) + '\n')
