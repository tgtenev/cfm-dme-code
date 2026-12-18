r"""The ambient field at isolated lenses from the field of structure, at the lenses' redshift: Paper II §3.1.

Paper II §3.1 states the Newtonian field that the baryons of structure give around isolated lenses, its value boosted
by MOND's simple function and by the law, and the field of the baryons and the dark sessile mass together, against the
ceilings of 0.024 and 0.011 a_MOND that the flat lensing profiles set (ambient_ceiling.py): "Around isolated lenses
the baryons, tracing the standard field of structure, give a Newtonian field of 0.0016 a_MOND at redshift 0.25, near
the lenses' 0.2. MOND's simple function boosts it to 0.040 a_MOND, 1.67 times the 300 kpc ceiling, and the law to
0.038 a_MOND. ... the baryons' field of structure and that of the dark sessile mass give 0.0100 a_MOND. A drive on the
whole field would hold that field, 0.91 of the joint ceiling for flatness to 1 Mpc ... At the lenses' redshift of 0.2
each of these fields is 3 to 5 percent lower." This script gives those values at redshifts 0.2 and 0.25.

What it computes. With structure_field.py's functions: the rms Newtonian peculiar acceleration of linear theory under a
Gaussian smoothing of 2 Mpc/h, its Maxwell median |g|, for the baryons alone (the contrast f_b delta_m) and for the
matter (delta_m), and the baryons' field boosted by MOND's simple function at a_MOND = 1.2e-10 m/s^2 and by the law at
the working pair (free volume 0.19, scale 0.976e-10 m/s^2), each in units of a_MOND and as a multiple of the two
ceilings. The cap on the pattern's contrast leaves these fields unchanged: at redshift 0.2 the capped pattern is the
linear field out to 0.61 h/Mpc (Paper II §2.3), and 99 percent of <g^2> comes from k < 0.47 h/Mpc
(structure_field-results.txt, section 2). The background is the Planck 2018 fit.

Inputs: none (the CAMB run of lensing_common.Template). Output: lenses/ambient_at_lenses-results.txt, also printed.
Command, from the repository root (about a minute):
    python -I -B lenses/ambient_at_lenses.py
Needs numpy, scipy and camb.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np  # noqa: E402

import structure_field as sf  # noqa: E402
import law_common as lc  # noqa: E402

lens = sf.lens
LAM = math.log1p(lc.DELTA_FV)
OUT = os.path.join(HERE, 'ambient_at_lenses-results.txt')


def law(gN):
    """The algebraic relation at the working pair, g = nu(X) gN with nu evaluated at the total field X = g / a0, which
    solves X / nu(X) = gN / a0 (as law_common.nu_law does), by bisection in log X."""
    y = gN / lc.A0
    lo, hi = -40.0, 12.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        X = math.exp(mid)
        if X / (1.0 + lc.DELTA_FV / math.expm1(min(LAM * X, 700.0))) > y:
            hi = mid
        else:
            lo = mid
    X = math.exp(0.5 * (lo + hi))
    return X * lc.A0


def main():
    a = lens.A_MOND
    tpl = lens.Template(zs=np.linspace(0, 1, 11))
    L = ['The ambient field at isolated lenses from the field of structure (ambient_at_lenses.py)',
         f'background: Omega_m = {lens.OM_MODEL:.4f}, Omega_b = {lens.OB_MODEL:.4f}, f_b = {lens.FB:.4f}, h = {tpl.h:.4f}'
         ' (the Planck 2018 fit); Gaussian smoothing 2 Mpc/h;'
         ' median |g| of the Maxwell distribution; fields in units of a_MOND = 1.2e-10 m/s^2',
         'ceilings: 0.024 for flatness to 300 kpc, 0.011 for flatness to 1 Mpc', '']
    for z in (0.2, 0.25):
        sb = sf.sigma_g(tpl, z, Tk=sf.transfer(0.0, 1.0, 'sharp'), R=2.0)
        sm = sf.sigma_g(tpl, z, R=2.0)
        gb = sf.maxwell_quantiles(sb)[1]
        gm = sf.maxwell_quantiles(sm)[1]
        yb = gb / a
        mond = sf.boosted(yb)
        lw = law(gb) / a
        L.append(f'  z = {z:g}: the baryons alone, Newtonian {yb:.5f}; boosted by MOND\'s simple function {mond:.4f}'
                 f' ({mond / sf.E_ISO_300:.2f} x 0.024, {mond / sf.E_ISO_1MPC:.2f} x 0.011); by the law {lw:.4f}'
                 f' ({lw / sf.E_ISO_300:.2f} x 0.024)')
        L.append(f'           the matter, the baryons and the dark sessile mass, Newtonian {gm / a:.5f}'
                 f' ({gm / a / sf.E_ISO_300:.2f} x 0.024, {gm / a / sf.E_ISO_1MPC:.2f} x 0.011)')
    text = '\n'.join(L) + '\n'
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
