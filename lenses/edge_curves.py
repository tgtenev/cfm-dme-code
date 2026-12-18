r"""The data of Paper II's Figure 1: three radii of a body's edge against its baryonic mass, at the lenses' redshift.

What it computes. At the lenses' redshift of 0.2, in physical Mpc, for bodies of baryonic mass 10^9 to 10^11.5 solar
masses:
- the binding radius of a point mass in the web's own ambient field at that redshift, 4.05e-5 a_MOND (1.2e-10 m/s^2),
  under the rule's drive: the largest radius at which the gradient of the boosted field exceeds the square of the
  expansion rate (Paper II Eq. 8), where the computations put the edge;
- the Lagrangian radius of the halo that the stellar-to-halo relation of Moster et al. gives the body, the radius of
  the sphere that holds the halo's mass at the mean matter density;
- the radius of the sphere that holds the body's baryons at the mean baryon density, the smallest edge possible.
The figure's markers are the same three radii for the four bins of KiDS-1000 lenses, which lens_stacks.py writes into
its figure data; the script checks its Lagrangian radius and its sphere of the baryons against them and copies the
markers into its own figure data.

Inputs: lens_stacks-brouwer-figdata.json beside this script, and under the data folder given as the first argument
(default data/ at the repository root) brouwer2021-rar/ (the linear power at the lenses' redshift, through
samples.Kids). Outputs: lenses/edge_curves-figdata.json and lenses/edge_curves-results.txt, also printed.
Command, from the repository root, after lens_stacks.py's run of brouwer (under a minute):
    python -I -B lenses/edge_curves.py data
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8')
import lens_model as lm  # noqa: E402
import numpy as np  # noqa: E402

lc, gal, bnd = lm.lc, lm.gal, lm.bnd
import samples as smp  # noqa: E402

AMB = 0.0000405                 # the web's own ambient field at redshift 0.2, in units of 1.2e-10 m/s^2
LENS_FIGDATA = os.path.join(HERE, 'lens_stacks-brouwer-figdata.json')
OUT_JSON = os.path.join(HERE, 'edge_curves-figdata.json')
OUT_TXT = os.path.join(HERE, 'edge_curves-results.txt')


def main():
    lp = smp.Kids().lp
    rho_m = lc.RHO_CRIT0_H2 * lp.h ** 2 * lc.OM
    rho_b = lc.RHO_CRIT0_H2 * lp.h ** 2 * lc.OB
    sphere = lambda M, rho: (3.0 * M / (4.0 * math.pi * rho)) ** (1.0 / 3.0) / (1.0 + gal.Z_LENS)
    R, RM = lm.R, lm.R * lc.MPC
    logM = np.round(np.arange(9.0, 11.51, 0.1), 2)
    lag, bind, bar = [], [], []
    for lm_ in logM:
        M = 10.0 ** lm_
        Mh = lc.moster_halo(gal.mstar_from_mgal(M), gal.Z_LENS)
        lag.append(sphere(Mh, rho_m))
        bar.append(sphere(M, rho_b))
        g = lc.internal_boost_unboosted_external(lc.G * np.full_like(R, M) * lc.MSUN / RM ** 2, AMB * lc.A_MOND)
        bind.append(bnd.binding_radius(R, g * RM ** 2 / lc.G / lc.MSUN, 'H0', gal.Z_LENS))
    with open(LENS_FIGDATA, encoding='utf-8') as f:
        fd = json.load(f)
    worst_lag, worst_bar = 0.0, 0.0
    for lm_, a, b in zip(fd['logMgal'], fd['lagrangian'], fd['baryons_sphere']):
        Mh = lc.moster_halo(gal.mstar_from_mgal(10.0 ** lm_), gal.Z_LENS)
        worst_lag = max(worst_lag, abs(sphere(Mh, rho_m) / a - 1.0))
        worst_bar = max(worst_bar, abs(sphere(10.0 ** lm_, rho_b) / b - 1.0))
    assert worst_lag < 0.02 and worst_bar < 1e-6, (worst_lag, worst_bar)
    data = dict(redshift=gal.Z_LENS, ambient_field_a_MOND=AMB, logMgal=logM.tolist(), binding_Mpc=[float(x) for x in bind],
                lagrangian_Mpc=[float(x) for x in lag], baryons_sphere_Mpc=[float(x) for x in bar],
                lenses=dict(logMgal=fd['logMgal'], binding_Mpc=fd['binding'], lagrangian_Mpc=fd['lagrangian'],
                            baryons_sphere_Mpc=fd['baryons_sphere']))
    with open(OUT_JSON, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(data, f)
    L = ["The edge of a body's boost against its baryonic mass at redshift 0.2, in physical Mpc (edge_curves.py)",
         f"setup: {lc.bg.label()}; {lc.pattern_label()}; the ambient field {AMB:g} of 1.2e-10 m/s^2, the rule's drive, the drive on the field of gathered mass",
         '   log10 M_bar   binding radius   Lagrangian radius   sphere of the baryons']
    for lm_, b, a, s in zip(logM, bind, lag, bar):
        L.append(f'     {lm_:5.2f}        {b:6.3f}           {a:6.3f}             {s:6.3f}')
    L.append(f"   the lenses' Lagrangian radii and spheres of the baryons in lens_stacks.py's figure data agree to "
             f'{100 * worst_lag:.2f} and {100 * worst_bar:.1e} percent')
    text = '\n'.join(L) + '\n'
    with open(OUT_TXT, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
