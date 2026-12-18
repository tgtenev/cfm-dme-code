r"""The binding radius of Paper II's Eq. (8), and the capped pattern of the dark sessile mass near the isolated lenses
and on the web.

The binding radius. Baryons at rest in the growing fabric recede from a body at the distance r with the speed H r, so
in a static field that falls as the inverse square they are bound where |dg/dr| > H^2 (Paper II §2.2, Eq. 8), with H
the expansion rate at the body's redshift, H(z)^2 = H0^2 [(1 - Omega_m) + Omega_m (1 + z)^3] on the Planck 2018
background, or the de Sitter floor H_dS = 0.8275 H0 as an alternative rate (H2). A body's binding radius is the
largest radius at which its boosted field meets Eq. (8) (binding_radius). end_boost ends a body's boosted mass profile
at a radius in two ways: 'point-wise', where the boost ends abruptly and the mass beyond is the Newtonian one, and
'continuous', where the boosted mass inside the radius is held and the Newtonian growth beyond it is added. read and
band_mean read a radial-acceleration relation of Brouwer et al. (2021, Figure 4) and average a ratio over its points.
The scripts of lenses/, web/, groups-clusters/ and high-redshift/ and halo_model.py take these functions from here.

The script prints two sections (written to common/binding-results.txt), which support Paper II §2.3:
1. The field of the dark sessile mass near the four bins of KiDS-1000 lenses (samples.Kids): the gradient of its field
   at 0.3, 1 and 2 Mpc over H(z)^2, its mean density contrast within 0.3 Mpc, and its excess mass over the lens's
   baryons within 0.03 to 1 Mpc and within the binding radius of the lens's own boosted profile (the lens's baryons
   boosted in the ambient field of a drive on the whole field, 0.0100 a_MOND, galaxies.lens_mass_profiles, 'lens
   boosted'). Within 30 kpc of the lenses the capped pattern's excess is at most 0.5 percent of the baryons.
2. The pattern of the dark sessile mass on the web: its rms linear contrast under the cap's transfer with every
   wavenumber up to 50 h/Mpc counted, 2.5 at redshift 0.2, and the share of the mass, in the lognormal approximation,
   in regions whose contrast exceeds delta_c = H(z)^2 / (4 pi G rho_m(z)), the criterion of Eq. (8) applied by analogy
   to a uniform excess, or 3 delta_c for its largest component.

Inputs, under the data folder given as the first argument (default data/ at the repository root):
    brouwer2021-rar/extracted/   Figure 3 of Brouwer et al. (2021) and its covariance
Output: common/binding-results.txt, also printed.
Command, from the repository root (about 10 s, most of it the CAMB runs):
    python -I -B common/binding.py data
Needs numpy, scipy, astropy and camb.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, HERE)
import law_common as lc  # noqa: E402
import galaxies as gal  # noqa: E402
import samples as smp  # noqa: E402
import lensing_common as lens  # noqa: E402

DATA = gal.DATA
RESULTS = os.path.join(HERE, 'binding-results.txt')
GSI = lc.G * lc.MSUN / lc.MPC ** 2
KM_MPC = 1.0e3 / lc.MPC
H0_KMS = lc.bg.P18['H0']
H0 = H0_KMS * KM_MPC                                  # s^-1
H_DS = 0.8275 * H0                                    # the de Sitter floor, sqrt(Omega_Lambda) H0
OM = lc.OM
RHO_CRIT0 = 3.0 * H0 ** 2 / (8.0 * math.pi * lc.G)    # kg/m^3
M_REF = 10 ** 10.6                                    # Msun, the lens at which a relation of Figure 4 is placed
RBAND = (0.3, 2.0)                                    # Mpc, the band of radii of a relation's ratio


def H2(z, rate='H0'):
    """H(z)^2 (s^-2) at the model's rate, or the square of the de Sitter floor with rate='floor'."""
    base = H0 if rate == 'H0' else H_DS
    if rate == 'H0':
        return H0 ** 2 * ((1.0 - OM) + OM * (1.0 + z) ** 3)
    return base ** 2


def binding_radius(r, M, rate='H0', z=0.2):
    """The largest radius r (Mpc) at which |dg/dr| of the field of the enclosed mass M(<r) (Msun) exceeds H(z)^2."""
    g = GSI * M / r ** 2
    dg = np.abs(np.gradient(g, r * lc.MPC))
    above = np.where(dg > H2(z, rate))[0]
    return float(r[above[-1]]) if above.size else 0.0


def read(path):
    """A relation of Brouwer et al.'s Figure 4: g_bar, and g_obs and its error converted from Msun/pc^2 to m/s^2."""
    rows = []
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            try:
                rows.append([float(x) for x in line.split()])
            except ValueError:
                pass
    a = np.array(rows)
    conv = 4.0 * lc.G * lc.MSUN / lc.PC ** 2
    return dict(gbar=a[:, 0], gobs=a[:, 1] * conv, err=a[:, 3] * conv)


def band_mean(ratio, rerr, sel):
    """The weighted mean of ratio over the selected points and its error."""
    w = 1.0 / rerr[sel] ** 2
    return float(np.sum(w * ratio[sel]) / np.sum(w)), float(1.0 / math.sqrt(np.sum(w)))


def end_boost(M_eff, M_newt, r, r_e, mode):
    """The boosted mass profile M_eff ended at the radius r_e: 'continuous' holds the boosted mass enclosed at r_e and
    adds the Newtonian growth M_newt beyond it, 'point-wise' takes the Newtonian mass beyond it."""
    out = M_eff.copy()
    beyond = r > r_e
    if not np.any(beyond):
        return out
    i0 = np.where(beyond)[0][0]
    if mode == 'continuous':
        out[beyond] = M_eff[i0] + (M_newt[beyond] - M_newt[i0])
    else:
        out[beyond] = M_newt[beyond]
    return out


def main():
    L = []

    def P(s=''):
        L.append(s)
        print(s, flush=True)

    P('The capped pattern of the dark sessile mass near the isolated lenses and on the web')
    P(f'data folder: {DATA}')
    P(f'H0 = {H0_KMS:.4g} km/s/Mpc: H0^2 = {H0 ** 2:.3e} s^-2; the de Sitter floor: {H_DS ** 2:.3e} s^-2; the baryons at rest in the'
      ' fabric are bound where |d g / d r| > H^2')

    # 1. the dark sessile mass near the lenses
    kids = smp.Kids()
    r = gal.R_GRID
    P("\n1. The field of the dark sessile mass near the lenses: the gradient of its field at 0.3, 1 and 2 Mpc over H(z)^2,"
      ' and its mean density contrast')
    rho_m_z = OM * RHO_CRIT0 * (1.0 + gal.Z_LENS) ** 3
    for lm, (Mgal, Mh) in zip(gal.LOGMGAL, kids.halos):
        f1h, f2h, b2h = lc.standard_pattern_mass(r, Mh, gal.Z_LENS, kids.lp, f2h=1.0)
        c = dict(f1h=f1h, f2h=f2h, b2h=b2h)
        Mf = c['f1h'] + c['f2h']
        gf = GSI * Mf / r ** 2
        grad = np.abs(np.gradient(gf, r * lc.MPC))
        vals = [float(np.interp(x, r, grad)) / H2(gal.Z_LENS) for x in (0.3, 1.0, 2.0)]
        rho0 = float(np.interp(0.3, r, Mf)) * lc.MSUN / (4.0 / 3.0 * math.pi * (0.3 * lc.MPC) ** 3)
        P(f'  log M = {lm}: gradient over H^2 at 0.3, 1, 2 Mpc = ' + ', '.join(f'{v:.2f}' for v in vals)
          + f'; density contrast of the dark sessile mass within 0.3 Mpc = {rho0 / rho_m_z - 1.0:.2f}')
        # the pattern's excess against the lens's baryons, and its gradient at the binding radius of the lens's own
        # boosted profile
        rg = binding_radius(r, gal.lens_mass_profiles(Mgal, c, 'lens boosted'), 'H0', gal.Z_LENS)
        ex = {x: float(np.interp(x, r, Mf)) / Mgal for x in (0.03, 0.1, 0.3, 1.0)}
        ex['radius'] = float(np.interp(rg, r, Mf)) / Mgal
        g_r = float(np.interp(rg, r, grad)) / H2(gal.Z_LENS)
        P("      the dark sessile mass's excess over the lens's baryons within 0.03, 0.1, 0.3 and 1 Mpc: "
          + ', '.join(f'{ex[x]:.3f}' for x in (0.03, 0.1, 0.3, 1.0))
          + f'; within the binding radius of {rg:.2f} Mpc: {ex["radius"]:.2f}; gradient over H^2 at the binding radius: {g_r:.2f}')

    # 2. the pattern on the web
    P('\n2. The pattern of the dark sessile mass on the web: the share of the mass in regions whose contrast exceeds'
      ' delta_c = H(z)^2 / (4 pi G rho_m(z)) (trace criterion) or 3 delta_c (largest-component criterion)')
    tpl = lens.Template(zs=np.array([0.0, 0.2, 0.5, 1.0, 2.0]), kmax=50.0)
    k = np.geomspace(1e-4, 50.0, 4000)
    P('  z      delta_c (trace)   3 delta_c   rms contrast, linear   rms, nonlinear   share of the mass, trace    largest component   (lognormal, linear rms); collapse threshold 1.69')
    from scipy.stats import norm
    for z in (0.0, 0.2, 0.5, 1.0, 2.0):
        rho_m = OM * RHO_CRIT0 * (1.0 + z) ** 3
        dc_tr = H2(z) / (4.0 * math.pi * lc.G * rho_m)
        W2 = lc.pattern_transfer(k, z) ** 2
        sig = {}
        for nl in (False, True):
            Pk = tpl.P(np.full_like(k, z), k, nonlinear=nl)
            var = np.trapezoid(k ** 3 * Pk / (2.0 * math.pi ** 2) * W2, np.log(k))
            sig[nl] = math.sqrt(var)
        # the capped pattern is the linear field under its transfer, so its own rms contrast enters the lognormal estimate
        s2 = math.log(1.0 + sig[False] ** 2)
        s = math.sqrt(s2)
        fr = {}
        for lab, thr in (('trace', dc_tr), ('component', 3.0 * dc_tr)):
            fr[lab] = float(norm.sf((math.log(1.0 + thr) - s2 / 2.0) / s))        # mass-weighted lognormal
        P(f'  {z:4.1f}   {dc_tr:7.2f}          {3 * dc_tr:7.2f}      {sig[False]:6.2f}                 {sig[True]:6.2f}         {fr["trace"]:7.3f}'
          f'                     {fr["component"]:7.3f}')
    P('  the shares are those of the capped linear pattern, whose rms contrast is the column "linear"; the column "nonlinear"'
      ' applies the cap\'s transfer to the nonlinear power and is not used')
    P('  a region above the criterion would hold together as a body does; the web\'s computations count the collapsed regions,'
      ' the bound systems, as bodies, so a share at or below the collapsed share is consistent with them, and a share well'
      ' above it is not')
    with open(RESULTS, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
