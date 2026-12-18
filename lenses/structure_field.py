r"""The ambient field that the field of structure gives at galaxies, and the scales that set it: Paper I's Table 1 and
Paper II §3.1.

Isolated lenses bound the ambient field in a lens's drive: at most 0.024 a_MOND for circular velocities flat to 300 kpc
and at most 0.011 a_MOND for flatness to 1 Mpc (Paper II §3.1, ambient_ceiling.py). The ambient field is the field of
the mass round a system, beyond the lens's own halo and its isolation radius of 3 to 4 Mpc. This script computes that
field from the linear and nonlinear matter power of the Planck 2018 fit (lensing_common.Template), in three sections:
  1. the rms and median field of linear theory at redshifts 0 and 0.25 under Gaussian smoothings of 0 to 4 Mpc/h; at
     redshift 0.25 with 2 Mpc/h the matter gives a median of 0.0100 a_MOND, the field of Paper II §3.1 that the
     baryons' field of structure and that of the dark sessile mass give together;
  2. the scales that set the field: 99 percent of <g^2> comes from wavelengths above 13 Mpc/h and 10 percent from
     those above 524 Mpc/h at redshift 0.25, the window of the unbound web of Paper I's Table 1 (13 to 500 Mpc/h);
     the cap of Paper II §2.3, which leaves the pattern linear out to 0.61 h/Mpc at redshift 0.2, does not act there;
  3. the field of the baryons alone and of the matter, Newtonian and boosted by MOND's simple function, against the
     ceilings (Paper II §3.1: 0.0016 a_MOND for the baryons, 0.040 boosted, 1.67 times the 300 kpc ceiling; 0.0100 for
     the matter, 0.91 of the 1 Mpc ceiling), with patterns of a dark mass under a window beside them.
ambient_at_lenses.py takes its functions and gives the values of Paper II §3.1 at the lenses' redshift of 0.2 as well.

Conventions: the peculiar acceleration of linear theory, g(k) = (3/2) Omega_m H0^2 (1+z)^2 delta(k,z)/k (physical
units, comoving k), each Cartesian component Gaussian, so |g| follows a Maxwell distribution. The boost is MOND's
algebraic relation in the total field, e = nu(y) y with y = |g_N|/a_MOND and the simple interpolation function, whose
deep limit e = sqrt(y) holds here; fields are in units of a_MOND = 1.2e-10 m/s^2. A dark mass that follows the
matter's pattern under a window W at the wavenumber k_c: delta_tot = [f_b + (1-f_b) A W(k/k_c)] delta_m, with W
sharp or Gaussian (lensing_common.window).

Inputs: none (the CAMB run of lensing_common.Template). Output: lenses/structure_field-results.txt, also printed.
Command, from the repository root (a few seconds):
    python -I -B lenses/structure_field.py
Needs numpy, scipy and camb.
"""
import math
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '6')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np  # noqa: E402
from scipy import integrate, stats  # noqa: E402

import lensing_common as lens  # noqa: E402

E_ISO_300, E_ISO_1MPC = 0.024, 0.011
OUT = os.path.join(HERE, 'structure_field-results.txt')


def nu_simple(y):
    return 0.5 + np.sqrt(0.25 + 1.0 / y)


def boosted(y):
    return nu_simple(y) * y


def sigma_g(tpl, z, Tk=None, R=0.0, nonlinear=False, kmin=1e-4, kmax=50.0, cumulative=False):
    """3D rms Newtonian peculiar acceleration in m/s^2 (physical) for the contrast T(k) delta_m."""
    k = np.geomspace(kmin, kmax, 4000)
    P = tpl.P(np.full_like(k, z), k, nonlinear=nonlinear)
    if Tk is not None:
        P = P * Tk(k) ** 2
    if R > 0:
        P = P * np.exp(-(k * R) ** 2)
    integrand = P / (2.0 * math.pi ** 2)                       # (Mpc/h)^2 per (h/Mpc)
    h = tpl.h
    pref = 1.5 * lens.OM_MODEL * h * 1e10 / lens.MPC_M * (1.0 + z) ** 2   # H0^2 (Mpc/h in m) in s^-2 m
    cum = integrate.cumulative_trapezoid(integrand, k, initial=0.0)
    s = pref * math.sqrt(cum[-1])
    if cumulative:
        return s, k, cum / cum[-1]
    return s


def maxwell_quantiles(s3):
    s1 = s3 / math.sqrt(3.0)
    d = stats.maxwell(scale=s1)
    return d.ppf(0.16), d.median(), d.ppf(0.84)


def transfer(A, kc, kind):
    return lambda k: lens.FB + (1.0 - lens.FB) * A * lens.window(k / kc, kind)


def main():
    L = []

    def P(s=''):
        L.append(s)
        print(s, flush=True)

    P('THE AMBIENT FIELD OF THE FIELD OF STRUCTURE AT GALAXIES AND ITS SCALES')
    P()
    tpl = lens.Template(zs=np.linspace(0, 1, 11))
    a0 = lens.A_MOND
    # ------------------------------------------------------------------ 1
    P(f'1. THE AMBIENT FIELD OF LINEAR THEORY (Planck 2018 template, Omega_m = {lens.OM_MODEL:.4f} in the Poisson factor)')
    for z in (0.0, 0.25):
        for R in (0.0, 1.0, 2.0, 4.0):
            s3 = sigma_g(tpl, z, R=R)
            q16, q50, q84 = maxwell_quantiles(s3)
            P('   z = %.2f, Gaussian smoothing R = %.0f Mpc/h: rms 3D %.4f a_MOND; |g| median %.4f a_MOND (16-84%%: %.4f-%.4f)'
              % (z, R, s3 / a0, q50 / a0, q16 / a0, q84 / a0))
    s3nl = sigma_g(tpl, 0.25, R=2.0, nonlinear=True)
    P('   nonlinear HMcode-2020 power, z = 0.25, R = 2 Mpc/h: rms 3D %.4f a_MOND' % (s3nl / a0))
    H0 = 67.36e3 / lens.MPC_M
    f0 = lens.OM_MODEL ** 0.55
    P('   The local check: in linear theory v = (2 f / 3 Omega_m H0) g with f = Omega_m^0.55, so the')
    P('   Local Group\'s 600 km/s corresponds to a Newtonian field of %.4f a_MOND at H0 = 67.36'
      % (1.5 * lens.OM_MODEL * H0 * 600e3 / f0 / a0))
    P()
    # ------------------------------------------------------------------ 2
    P('2. THE SCALES THAT SET THE AMBIENT FIELD: cumulative share of the variance <g^2> from k < k\'')
    s3, k, cum = sigma_g(tpl, 0.25, R=2.0, cumulative=True)
    for frac in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
        kk = float(np.interp(frac, cum, k))
        P('   %2.0f%% of <g^2> from k < %.4f h/Mpc (wavelength 2 pi/k > %.0f Mpc/h)' % (100 * frac, kk, 2 * math.pi / kk))
    for kc in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
        P('   share of <g^2> below k_c = %.2f h/Mpc: %.3f' % (kc, float(np.interp(kc, k, cum))))
    P()
    # ------------------------------------------------------------------ 3
    P('3. PATTERNS OF A DARK MASS: THE AMBIENT FIELD WITH AND WITHOUT THE BOOST (z = 0.25, R = 2 Mpc/h, median |g|)')
    P('   case B: MOND\'s simple function boosts the field of large-scale structure, e the total field;')
    P('   case N: the field of structure beyond a few Mpc is Newtonian. Ceilings: 0.024 (300 kpc), 0.011 (1 Mpc).')
    rows = [('baryons alone (A = 0)', 0.0, 1e3, 'sharp'), ('dark mass clustered as the matter, A = 1', 1.0, 1e3, 'sharp'),
            ('A = 1.04, sharp k_c = 1 h/Mpc', 1.04, 1.0, 'sharp'), ('A = 1.04, Gaussian k_c = 1 h/Mpc', 1.04, 1.0, 'gauss'),
            ('A = 1.01, sharp k_c = 3.55 h/Mpc', 1.01, 3.55, 'sharp'), ('A = 1.01, Gaussian k_c = 6.31 h/Mpc', 1.01, 6.31, 'gauss'),
            ('A = 1.04, sharp k_c = 0.3 h/Mpc', 1.04, 0.3, 'sharp'), ('A = 1.04, sharp k_c = 0.1 h/Mpc', 1.04, 0.1, 'sharp'),
            ('A = 1.04, sharp k_c = 0.03 h/Mpc', 1.04, 0.03, 'sharp'), ('A = 0.05, no cutoff', 0.05, 1e3, 'sharp')]
    for lab, A, kc, kind in rows:
        s3 = sigma_g(tpl, 0.25, Tk=transfer(A, kc, kind), R=2.0)
        q16, q50, q84 = maxwell_quantiles(s3)
        eN = q50 / a0
        eB = boosted(eN)
        P('   %-40s Newtonian %.4f a_MOND (case N: %4.2f x 0.024, %4.2f x 0.011); boosted %.4f a_MOND (case B: %4.2f x 0.024)'
          % (lab, eN, eN / E_ISO_300, eN / E_ISO_1MPC, eB, eB / E_ISO_300))
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
