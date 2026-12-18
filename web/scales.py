r"""The scales that turn the law on and off, as lengths, rates and contrasts, and the scale of the cap.

Paper II ends a body's boost at its binding radius (§2.2, Eq. 8), places the mass threshold near 10^13 solar masses in
M200c (§§4.2 and 5.1) and caps the pattern of the dark sessile mass (§2.3, Eq. 10). This script asks which of those
elements coincide with a scale that the model already holds. On the Planck 2018 background and with the bodies of the
web's halo model (the stage-1 arrays of the run base, common/halo_model.py) it computes:
 1. the scales that the model holds: the Hubble and de Sitter lengths, the law's scale and its length, the catchment
    length with its memory time and set-point strain, the field of sessile mass at the lenses, the densities;
 2. for bodies from 10^10 to 10^15 solar masses of halo mass at redshift 0.2: the baryons and their parts, the
    contrast on the body's own scale, and the lengths that the binding criterion of Eq. (8) gives for the baryons taken
    as a point, in the deep regime and with the boost saturated in the field of sessile mass;
 3. the masses at which two of those lengths coincide, or at which a quantity reaches a scale of the model, with a
    mark on those that fall within half a decade of the threshold;
 4. the binding criterion as a density and as a linear contrast, beside the cap, the turnaround and the collapse;
 5. the change of each quantity across the decade of mass round the threshold;
 6. the scale of the cap, the wavenumber at which the pattern's windowed contrast is one, as a radius and a mass.

It supports Paper II §2.3 (at a cap of one the pattern is the standard linear field out to 0.61 h/Mpc at redshift 0.2
and out to 12 h/Mpc at redshift 4; the criterion of Eq. (8) for a uniform excess at twice the critical density, a
linear contrast of 1.06 for matter alone at redshift 0.2 and 0.80 to 1.15 between high redshift and today; the
turnaround at 5.55 times the mean density) and §5.1 (a halo of 10^13 solar masses has an rms linear contrast of 1.41
on its own scale at redshift 0.2; the set point matches the squared circular speed of a halo of 10^13.3 solar masses
only for a catchment length of 3 kpc).

Inputs: the run base (stage 1). Output: web/scales-results.txt.
Command, from the repository root (under a minute):
    python -I -B web/scales.py
Needs numpy, scipy and camb.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
import law_common as lc  # noqa: E402
import binding as bnd  # noqa: E402
import runs  # noqa: E402

G, MSUN, MPC, KPC, PC, YR = lc.G, lc.MSUN, lc.MPC, lc.KPC, lc.PC, lc.YR
C = 299792458.0
A0, DELTA = lc.A0, lc.DELTA_FV
LAM = math.log1p(DELTA)
DEEP = DELTA / LAM
H0, HDS = bnd.H0, bnd.H_DS
OM, OB, FB = lc.OM, lc.OB, lc.FB
HH = lc.H_PLANCK
E_AMB = lc.E_WHOLE_FIELD * lc.A_MOND                  # the field of sessile mass at the lenses, 0.0100 a_MOND
BASE_CK = runs.checkpoints('halos', 'base')
OUTFILE = os.path.join(HERE, 'scales-results.txt')
Z = 0.2
BAND = (12.5, 13.5)                                   # half a decade to each side of the threshold of 10^13 solar masses
MU_KEV = 0.6 * 938272.088 / 2.0                       # mu m_p c^2 / 2 in keV, for kT = mu m_p v^2 / 2


def Hz(z):
    return math.sqrt(bnd.H2(z, 'H0'))


def rho_crit(z):
    """The critical density at the redshift z, in solar masses per cubic megaparsec (physical)."""
    return 3.0 * bnd.H2(z, 'H0') / (8.0 * math.pi * G) / MSUN * MPC ** 3


def nu_tot(X):
    return 1.0 + DELTA / np.expm1(np.minimum(LAM * np.maximum(X, 1e-12), 700.0))


def theta_of(delta_nl):
    """The development angle of a spherical region whose density stands at 1 + delta_nl of the mean (matter era)."""
    return brentq(lambda t: 4.5 * (t - math.sin(t)) ** 2 / (1.0 - math.cos(t)) ** 3 - (1.0 + delta_nl), 1e-3, 2.0 * math.pi - 1e-6)


def delta_lin(theta):
    return 0.15 * (6.0 * (theta - math.sin(theta))) ** (2.0 / 3.0)


def main():
    L = []

    def P(s=''):
        L.append(s)
        print(s, flush=True)

    P('The elements that turn the law on and off, as lengths, rates and contrasts (scales.py)')
    P(lc.banner())
    P(f'setup: {lc.bg.label()}; the law\'s scale {A0:.3e} m/s^2 and free volume {DELTA:g}; bodies of the run base at redshift {Z:g}')
    with np.load(os.path.join(BASE_CK, 'stage1.npz'), allow_pickle=False) as d:
        s1 = {k: d[k] for k in d.files}
    ZTAB, LOGM = s1['ztab'], s1['logm']
    iz = int(np.argmin(np.abs(ZTAB - Z)))
    iz0 = int(np.argmin(np.abs(ZTAB)))

    # ------------------------------------------------------------------ 1. the scales that the model holds
    eN = float(lc.newtonian_of_total(np.array([E_AMB]))[0])
    nu_ext = E_AMB / eN
    P('')
    P('1. The scales that the model holds')
    P(f'   the expansion rate today {H0 / bnd.KM_MPC:.2f} km/s/Mpc and its floor, the de Sitter rate, {HDS / bnd.KM_MPC:.2f} km/s/Mpc; at redshift {Z:g} the rate is {Hz(Z) / H0:.3f} of today\'s')
    P(f'   the Hubble length c/H0 {C / H0 / MPC:.0f} Mpc and the de Sitter length c/H_dS {C / HDS / MPC:.0f} Mpc')
    P(f'   the law\'s scale a0 {A0:.3e} m/s^2; c H_dS {C * HDS:.3e} m/s^2; their ratio c H_dS / a0 {C * HDS / A0:.2f}, against 1 / ln(1 + free volume) = {1 / LAM:.2f}')
    P(f'   the length c^2 / a0 {C * C / A0 / MPC:.0f} Mpc, {C * C / A0 / (C / H0):.2f} Hubble lengths; in the deep regime the field is sqrt({DEEP:.3f} a0 g_N)')
    P(f'   the field of sessile mass at the lenses {E_AMB:.2e} m/s^2 = {E_AMB / A0:.4f} a0, where the stretch is {nu_ext:.0f}')
    P(f'   the length over which a field of strength g meets the binding criterion, g / H^2: {A0 / H0 ** 2 / MPC:.0f} Mpc for a0 today and '
      f'{E_AMB / bnd.H2(Z, "H0") / MPC:.1f} Mpc for the ambient field at redshift {Z:g}')
    P(f'   the one mass that a0, H0 and G form, a0^3 / (G H0^4): {A0 ** 3 / (G * H0 ** 4) / MSUN:.2e} solar masses')
    P(f'   the sphere that holds a mass at the critical density over the sphere that holds it at the mean matter density, in radius: '
      f'{OM ** (1 / 3):.2f} today and {(OM * (1 + Z) ** 3 / (OM * (1 + Z) ** 3 + 1 - OM)) ** (1 / 3):.2f} at redshift {Z:g}')
    P(f'   the critical density today {rho_crit(0.0):.3e} Msun/Mpc^3; the mean density of matter {OM * rho_crit(0.0):.3e} and of the baryons {OB * rho_crit(0.0):.3e}; '
      f'baryon share {FB:.4f}, cosmic proportion {(1 - FB) / FB:.2f}')
    P('   the catchment length with its memory time, its set-point strain, the binding criterion\'s bound across it, and the speeds v at which v^2/c^2 is the')
    P('   set-point strain and its per-axis share:')
    for lc_pc in (58.0, 200.0, 3000.0):
        lcat = lc_pc * PC
        tau = lcat / C
        eps = 3.0 * HDS * tau
        P(f'      {lc_pc:6.0f} pc: memory time {tau / YR:7.0f} yr; set-point strain {eps:.2e}; bound H0^2 l_c {H0 ** 2 * lcat:.1e} m/s^2; '
          f'v {C * math.sqrt(eps) / 1e3:5.0f} km/s for the strain and {C * math.sqrt(eps / 3.0) / 1e3:5.0f} km/s for its per-axis share')

    # ------------------------------------------------------------------ 2. the bodies
    h2 = bnd.H2(Z, 'H0')
    rc = rho_crit(Z)
    rho_m, rho_b = OM * rho_crit(0.0) * (1.0 + Z) ** 3, OB * rho_crit(0.0) * (1.0 + Z) ** 3

    def body(lm, izz=None, z=Z):
        izz = iz if izz is None else izz
        f = lambda key: float(np.interp(lm, LOGM, s1[key][izz]))
        M = 10.0 ** lm
        hz2 = bnd.H2(z, 'H0')
        rm_, rb_ = OM * rho_crit(0.0) * (1.0 + z) ** 3, OB * rho_crit(0.0) * (1.0 + z) ** 3
        mb = f('mbar')
        cen = f('mstar') + f('mcold')
        vf = (DEEP * A0 * G * mb * MSUN) ** 0.25
        r200 = f('r200')
        v200 = math.sqrt(G * M * MSUN / (r200 * MPC))
        r_in = (2.0 * G * mb * MSUN / hz2) ** (1.0 / 3.0) / MPC
        r_deep = vf / math.sqrt(hz2) / MPC
        r_sat = math.sqrt(G * mb * MSUN / eN) / MPC
        r_ext = (2.0 * nu_ext * G * mb * MSUN / hz2) ** (1.0 / 3.0) / MPC
        rbind = r_deep if r_deep < r_sat else r_ext
        gN200 = G * mb * MSUN / (r200 * MPC) ** 2
        # law_common.internal_boost_unboosted_external at one radius, with the ambient field's Newtonian equivalent found once
        mags = np.sqrt(gN200 ** 2 + eN ** 2 - 2.0 * gN200 * eN * lc._XI)
        g200 = 0.5 * float(np.sum(lc._WXI * lc.nu_law(np.maximum(mags, 1e-40) / A0))) * gN200
        return dict(lm=lm, M=M, mb=mb, cen=cen, gas=f('mgas'), share=cen / mb, fcos=mb / (FB * M), sigma=f('sigma'), nu=1.686 / f('sigma'),
                    r200=r200, Rlag=(3.0 * M / (4.0 * math.pi * rm_)) ** (1.0 / 3.0), Rbar=(3.0 * mb / (4.0 * math.pi * rb_)) ** (1.0 / 3.0),
                    vf=vf / 1e3, v200=v200 / 1e3, rM=math.sqrt(G * mb * MSUN / A0) / KPC, r_in=r_in, r_deep=r_deep, r_sat=r_sat, r_ext=r_ext, rbind=rbind,
                    kT=MU_KEV * (v200 / C) ** 2, pot=(v200 / C) ** 2, law200=g200 * (r200 * MPC) ** 2 / G / MSUN / M)

    rows = [body(lm) for lm in (10.0, 11.0, 11.5, 12.0, 12.5, 12.8, 13.0, 13.5, 14.0, 14.5, 15.0)]
    P('')
    P(f'2. The bodies of the web\'s halo model at redshift {Z:g}. Masses in solar masses, lengths in physical Mpc unless marked.')
    P('   a. the baryons and the contrast on the body\'s own scale')
    P('      log M200c   baryons    central stars and cold gas   hot gas    central over baryons   baryons over f_b M200c   sigma    nu')
    for b in rows:
        P(f"      {b['lm']:6.1f}   {b['mb']:10.3e}   {b['cen']:10.3e}                 {b['gas']:10.3e}   {b['share']:6.3f}                 {b['fcos']:6.3f}                   {b['sigma']:5.3f}  {b['nu']:5.3f}")
    P('   b. the lengths: r200c; the Lagrangian radius of the halo and of the baryons; the radius at which the baryons\' Newtonian field is a0 (kpc);')
    P('      the inner radius, where the baryons\' own Newtonian gradient is H^2; the radius at which the boost saturates in the ambient field; the binding')
    P('      radius of the boosted field in the deep regime and with the saturated boost; the binding radius that applies; and it over the halo\'s Lagrangian radius')
    P('      log M200c   r200c    R_lag    R_bar    r(a0)/kpc   inner    saturates   binding deep binding saturated binding  binding / R_lag saturates / R_lag')
    for b in rows:
        P(f"      {b['lm']:6.1f}   {b['r200']:6.3f}  {b['Rlag']:6.3f}  {b['Rbar']:6.3f}  {b['rM']:8.1f}   {b['r_in']:6.3f}   {b['r_sat']:6.3f}     {b['r_deep']:6.3f}       {b['r_ext']:6.3f}          "
          f"{b['rbind']:6.3f}   {b['rbind'] / b['Rlag']:5.2f}           {b['r_sat'] / b['Rlag']:5.2f}")
    P('   c. the speeds and the depth of the well: the flat speed of the law on the baryons, the halo\'s circular speed at r200c, its square over c^2,')
    P('      the temperature of gas at that speed, and the law\'s mass within r200c on the baryons as a point, over M200c')
    P('      log M200c   flat speed (km/s)   v200 (km/s)   v200^2/c^2   kT (keV)   law\'s mass over M200c at r200c')
    for b in rows:
        P(f"      {b['lm']:6.1f}   {b['vf']:8.1f}            {b['v200']:8.1f}      {b['pot']:.2e}    {b['kT']:6.3f}     {b['law200']:6.3f}")

    # ------------------------------------------------------------------ 3. the crossings
    P('')
    P(f'3. The halo masses at which two lengths coincide or a quantity reaches a scale of the model, as log10 M200c in solar masses, at redshift {Z:g}')
    P(f'   and today. A star marks a mass between 10^{BAND[0]:g} and 10^{BAND[1]:g}.')
    grid = np.arange(10.0, 15.0001, 0.02)
    cache = {izz: [body(lm, izz, z) for lm in grid] for izz, z in ((iz, Z), (iz0, 0.0))}

    def crossing(fun, izz, z, target=0.0):
        v = np.array([fun(b) for b in cache[izz]]) - target
        out = []
        for i in range(v.size - 1):
            if v[i] == 0.0 or v[i] * v[i + 1] < 0.0:
                out.append(float(grid[i] - v[i] * (grid[i + 1] - grid[i]) / (v[i + 1] - v[i])))
        return out

    def show(lab, fun, target=0.0):
        cells = []
        for izz, z in ((iz, Z), (iz0, 0.0)):
            xs = crossing(fun, izz, z, target)
            cells.append(', '.join(f"{x:.2f}{'*' if BAND[0] <= x <= BAND[1] else ''}" for x in xs) if xs else 'none between 10 and 15')
        P(f'   {lab:86s} {cells[0]:>22s}   {cells[1]:>22s}')

    P(f"   {'':86s} {'at redshift ' + format(Z, 'g'):>22s}   {'today':>22s}")
    show('the binding radius equals the halo\'s Lagrangian radius', lambda b: math.log(b['rbind'] / b['Rlag']))
    show('the binding radius equals the baryons\' Lagrangian radius', lambda b: math.log(b['rbind'] / b['Rbar']))
    show('the boost saturates at the halo\'s Lagrangian radius', lambda b: math.log(b['r_sat'] / b['Rlag']))
    show('the boost saturates at r200c', lambda b: math.log(b['r_sat'] / b['r200']))
    show('the inner radius equals r200c', lambda b: math.log(b['r_in'] / b['r200']))
    show('the law\'s mass on the baryons within r200c equals M200c', lambda b: math.log(b['law200']))
    show('the baryons\' Newtonian field is a0 at 0.1 r200c', lambda b: math.log(b['rM'] * KPC / MPC / (0.1 * b['r200'])))
    for s in (1.0, 1.062, 1.15, 1.3, 1.4, 1.5, 1.583, 1.686):
        show(f'the rms linear contrast on the body\'s own scale is {s:g}', lambda b: b['sigma'], s)
    for lc_pc in (58.0, 200.0, 3000.0):
        eps = 3.0 * HDS * lc_pc * PC / C
        show(f'v200^2/c^2 is the set-point strain for a catchment length of {lc_pc:g} pc', lambda b: math.log(b['pot']), math.log(eps))
        show(f'(flat speed)^2/c^2 is that strain', lambda b: math.log((b['vf'] * 1e3 / C) ** 2), math.log(eps))
    for kt in (0.3, 1.0):
        show(f'gas at the halo\'s circular speed has kT = {kt:g} keV', lambda b: math.log(b['kT']), math.log(kt))
    show('the central galaxy holds half of the baryons', lambda b: b['share'], 0.5)
    show('the baryons within r200c are half of the cosmic share', lambda b: b['fcos'], 0.5)

    # ------------------------------------------------------------------ 4. the binding criterion as a density and as a contrast
    P('')
    P('4. The binding criterion, |dg/dr| > H^2, as a density and as a linear contrast')
    P('   for a point mass it is a mean enclosed density above 1.00 of the critical density, the sphere of the Lagrangian radius at the critical density;')
    P('   for the boosted field of the deep regime, v^2/r, it is a phantom density v^2/(4 pi G r^2) above 2/3 of the critical density;')
    P('   for a uniform excess it is an excess density above 2.00 of the critical density.')
    P('   The uniform excess as a contrast of the matter, and the linear contrast of a spherical region that has reached it (matter-era relation):')
    for z in (0.0, 0.2, 0.5, 1.0, 3.0, 20.0):
        omz = OM * (1.0 + z) ** 3 / (OM * (1.0 + z) ** 3 + 1.0 - OM)
        dn = 2.0 / omz
        th = theta_of(dn)
        P(f'      redshift {z:5.1f}: matter\'s share of the critical density {omz:.3f}; contrast {dn:5.2f}; linear contrast {delta_lin(th):.3f}; '
          f'radius over the largest radius {(1.0 - math.cos(th)) / 2.0:.2f}, {"before" if th < math.pi else "after"} the turnaround')
    P(f'   for comparison: the adopted cap 1; the turnaround {delta_lin(math.pi):.3f} (density {4.5 * math.pi ** 2 / 8.0:.2f} of the mean); the collapse to half the largest radius '
      f'{delta_lin(1.5 * math.pi):.3f}; the collapse {delta_lin(2.0 * math.pi):.3f}')
    for s in (1.4, 1.5):
        th = brentq(lambda t: delta_lin(t) - s, 0.1, 2.0 * math.pi)
        P(f'   a region at a linear contrast of {s:g} has passed the turnaround and stands at {(1.0 - math.cos(th)) / 2.0:.2f} of its largest radius')

    # ------------------------------------------------------------------ 5. the change across the threshold
    lo, hi = body(BAND[0]), body(BAND[1])
    P('')
    P(f'5. The change of each quantity across the decade of mass round the threshold, from 10^{BAND[0]:g} to 10^{BAND[1]:g} solar masses at redshift {Z:g}')
    for lab, key in (('the rms contrast on the body\'s own scale', 'sigma'), ('the halo\'s circular speed squared', 'pot'), ('the binding radius over the halo\'s Lagrangian radius', None),
                     ('the saturation radius over the halo\'s Lagrangian radius', 'sat'), ('the law\'s mass over M200c at r200c', 'law200'),
                     ('the central galaxy\'s share of the baryons', 'share'), ('the baryons over the cosmic share within r200c', 'fcos'), ('the hot gas over the baryons', 'gasshare')):
        if key is None:
            a, b_ = lo['rbind'] / lo['Rlag'], hi['rbind'] / hi['Rlag']
        elif key == 'sat':
            a, b_ = lo['r_sat'] / lo['Rlag'], hi['r_sat'] / hi['Rlag']
        elif key == 'gasshare':
            a, b_ = lo['gas'] / lo['mb'], hi['gas'] / hi['mb']
        else:
            a, b_ = lo[key], hi[key]
        P(f'   {lab:58s} {a:10.3g} -> {b_:10.3g}' + (f'   (a factor of {b_ / a:.2f})' if a > 0 else ''))

    # ------------------------------------------------------------------ 6. the scale of the cap
    P('')
    P('6. The scale of the cap: the comoving wavenumber at which the pattern\'s windowed rms contrast is one, the Gaussian radius of that window,')
    P('   the radius of the sphere with the same second moment, the mass that the sphere holds at the mean matter density, and the mass whose own')
    P('   sphere has an rms contrast of one in the stage-1 arrays')
    kk = np.geomspace(0.02, 300.0, 4000)
    for z in (0.0, 0.2, 0.5, 1.0, 2.0, 3.0, 4.0):
        s = lc.cap_sigma(kk, z)
        if s.max() < 1.0:
            P(f'      redshift {z:g}: the windowed contrast stays below one')
            continue
        kcap = float(np.exp(np.interp(0.0, np.log(s), np.log(kk))))
        rg = math.sqrt(2.0) / kcap / HH                                        # comoving Mpc
        rth = math.sqrt(5.0) * rg
        m = 4.0 / 3.0 * math.pi * OM * rho_crit(0.0) * rth ** 3
        izz = int(np.argmin(np.abs(ZTAB - z)))
        sg = s1['sigma'][izz]
        m1 = float(np.interp(-1.0, -sg, LOGM)) if sg.min() < 1.0 < sg.max() and abs(ZTAB[izz] - z) < 0.01 else float('nan')
        P(f'      redshift {z:g}: k {kcap:6.3f} h/Mpc; Gaussian radius {rg:5.2f} Mpc; sphere {rth:5.2f} Mpc; mass 10^{math.log10(m):.2f}; own contrast of one at 10^{m1:.2f}'
          f'; 1/k {1.0 / (kcap * HH) / (1.0 + z):5.2f} physical Mpc')

    with open(OUTFILE, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
