r"""The share of the field that the law would add in the acoustic era, under the two drives, if the baryons' linear
offset were boosted.

Paper II §4.1 states that before the first bodies form nothing holds together against the growth, so by the binding
clause of the rule nothing is boosted, and the acoustic peaks keep the standard model's equations. Before the baryons
decouple from the light they move through the material with the acoustic waves, and where their offset from the dark
sessile mass is positive it exceeds the cosmic proportion. This script gives the share of the field that the law would
add if that offset were boosted, by scale, under each drive: the whole field in the drive, or the field of gathered
mass alone, the rule's drive. It is the first step of the acoustic peaks under such a boost, which peaks_solver.py,
peaks_stretch.py and peaks_fit.py carry to the band powers.

The model. CAMB at the Planck 2018 parameters gives each species' density contrast by wavenumber k through the acoustic
era. At first order the gathered source is the baryons' offset from the amount in the cosmic proportion to the dark
sessile mass, rho_b (delta_b - delta_c), so its field per logarithmic interval of k is
    g_g(k) = 4 pi G rho_b(z) (a / k) |delta_b - delta_c| Delta_R(k),
with a / k the physical length of the mode and Delta_R the primordial amplitude. The whole field is the Poisson field
of every species, matter and radiation, checked against CAMB's Weyl potential on scales inside the horizon. The law's
stretch is l(X) = 1 + delta / (exp(lambda X) - 1), with delta = 0.19, lambda = ln(1 + delta) and X a field in units
of a0 = 0.976e-10 m/s^2. A place's field is a sum over all modes, so its magnitude follows the Maxwell distribution
of a Gaussian vector field with the summed variance.
    The drive on the whole field: l = l(|g| / a0), with |g| the whole field at the place.
    The rule's drive, on gathered mass: l solves X = l(X) |g_g| / a0, since the drive holds the boosted gathered field
    alone.
The law adds (l - 1) g_g, so its share of the whole field at scale k is S(k) = <l - 1> g_g(k) / g(k). The offset's
field is boosted with both signs, as the loss inside a body's edge is in Paper II's Eq. (7). If deficits stayed
unboosted, as the floor of Eq. (6) has it, the shares would be about half as large.

A variant takes the light as gathered as well. Its offset is rho_gamma (delta_gamma - 4 delta_c / 3) for the photons
and the same for the massless neutrinos.

The scale of comparison. Planck 2018 measures the physical matter density to 0.8 percent (0.1430 +- 0.0011), and the
acoustic peaks are set by the potential at decoupling, so a share of the field near a percent on the acoustic scales
is the size that the peaks would notice. The comparison is a clue: it is a value of the standard model's fit, and the
peaks under the law need the fabric's own equations, which peaks_solver.py solves.

Known answers, returned first. The transfer functions return CAMB's linear power of the baryons and the dark mass
within 2 percent at redshifts 0 and 1090. The Poisson field of all species agrees with the field of CAMB's Weyl
potential inside the horizon. The stretch is exactly 2 at a field of a0.

Inputs: none. Output: web/acoustic_offsets-results.txt.
Command, from the repository root (about a minute):
    python -I -B web/acoustic_offsets.py
Needs numpy and camb.
"""
import math
import os
import sys

import numpy as np

import camb

sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
OUTFILE = os.path.join(HERE, 'acoustic_offsets-results.txt')
THETA = 0.0104092          # 100 theta_MC = 1.04092, Planck 2018 TT,TE,EE+lowE+lensing
OMBH2, OMCH2, AS, NS, TAU, MNU = 0.02237, 0.1200, 2.1e-9, 0.9649, 0.0544, 0.06
KPIVOT = 0.05              # 1/Mpc
ZS = [3000.0, 2000.0, 1500.0, 1200.0, 1090.0, 1000.0, 800.0, 0.0]
G, C, MPC = 6.6743e-11, 2.99792458e8, 3.0856776e22
A0, DFV = 0.976e-10, 0.19
LAM = math.log1p(DFV)
KSHOW = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3)       # 1/Mpc
L = []


def P(s=''):
    L.append(s)
    print(s, flush=True)


def stretch(X):
    return 1.0 + DFV / np.expm1(np.minimum(LAM * np.maximum(X, 1e-30), 700.0))


def gathered_stretch(xg):
    """The stretch when the drive holds the boosted gathered field alone: X = l(X) xg, by bisection in log X."""
    xg = np.asarray(xg, float)
    lo, hi = xg.copy(), xg * 1e6 + 1e-300
    for _ in range(120):
        mid = np.sqrt(np.maximum(lo, 1e-300) * hi)
        up = stretch(mid) * xg > mid
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    X = np.sqrt(np.maximum(lo, 1e-300) * hi)
    return X / np.maximum(xg, 1e-300)


def maxwell_mean(fun, rms, n=4000):
    """The mean of fun(|g|) for a Gaussian vector field whose magnitude has the given rms."""
    s = rms / math.sqrt(3.0)
    u = np.linspace(1e-6, 8.0, n) * s
    pdf = math.sqrt(2.0 / math.pi) * u ** 2 / s ** 3 * np.exp(-u ** 2 / (2 * s ** 2))
    return float(np.trapezoid(fun(u) * pdf, u) / np.trapezoid(pdf, u))


def main():
    P('The share of the field that the law adds in the acoustic era, under the two drives (acoustic_offsets.py)')
    p = camb.CAMBparams()
    p.set_cosmology(cosmomc_theta=THETA, ombh2=OMBH2, omch2=OMCH2, mnu=MNU, tau=TAU)
    p.InitPower.set_params(As=AS, ns=NS)
    p.set_matter_power(redshifts=ZS, kmax=30.0)
    p.NonLinear = camb.model.NonLinear_none
    r = camb.get_results(p)
    tr = r.get_matter_transfer_data()
    h = p.H0 / 100.0
    H0 = p.H0 * 1e3 / MPC
    rho_crit0 = 3 * H0 ** 2 / (8 * math.pi * G)
    om = {s: float(r.get_Omega(s, z=0.0)) for s in ('cdm', 'baryon', 'photon', 'neutrino', 'nu')}
    der = r.get_derived_params()
    P(f"setup: CAMB {camb.__version__}, Planck 2018 template, H0 {p.H0:.2f} km/s/Mpc; last scattering at z = {der['zstar']:.1f}, "
      f"the drag epoch at {der['zdrag']:.1f}, equality at {der['zeq']:.0f}; law: free volume {DFV}, scale {A0:g} m/s^2")
    P(f"densities today over the critical density: dark mass {om['cdm']:.5f}, baryons {om['baryon']:.5f}, photons "
      f"{om['photon']:.3e}, massless neutrinos {om['neutrino']:.3e}, massive neutrinos {om['nu']:.3e}")
    # known answer: the stretch at a field of a0
    assert abs(float(stretch(1.0)) - 2.0) < 1e-9
    P('known answer: the stretch at a field of a0 is 2.000')
    kh2, zz, pk = r.get_matter_power_spectrum(minkh=1e-3, maxkh=10.0, npoints=80, var1='delta_nonu', var2='delta_nonu')
    rows = {}
    for iz, z in enumerate(ZS):
        kh = tr.transfer_data[camb.model.Transfer_kh - 1, :, iz]
        k = kh * h                                       # 1/Mpc
        D_R = np.sqrt(AS * (k / KPIVOT) ** (NS - 1.0))   # primordial amplitude per ln k
        T = {n: tr.transfer_data[getattr(camb.model, n) - 1, :, iz] for n in
             ('Transfer_cdm', 'Transfer_b', 'Transfer_g', 'Transfer_r', 'Transfer_nonu', 'Transfer_Weyl')}
        dlt = {n: k ** 2 * T[n] * D_R for n in ('Transfer_cdm', 'Transfer_b', 'Transfer_g', 'Transfer_r', 'Transfer_nonu')}
        # known answer: the power of the baryons and the dark mass returns CAMB's
        jz = int(np.argmin(abs(np.array(zz) - z)))
        sel = (kh > 2e-3) & (kh < 5.0)
        Prec = dlt['Transfer_nonu'] ** 2 * 2 * math.pi ** 2 / kh ** 3
        ratio = np.interp(np.log(kh[sel]), np.log(kh2), pk[jz]) / Prec[sel]
        assert abs(np.median(ratio) - 1.0) < 0.02, (z, np.median(ratio))
        a = 1.0 / (1.0 + z)
        rho = {'c': om['cdm'] * rho_crit0 / a ** 3, 'b': om['baryon'] * rho_crit0 / a ** 3,
               'g': om['photon'] * rho_crit0 / a ** 4, 'r': om['neutrino'] * rho_crit0 / a ** 4}
        lphys = a / (k / MPC)                            # m, the physical length of the mode over 2 pi
        src_all = (rho['c'] * dlt['Transfer_cdm'] + rho['b'] * dlt['Transfer_b'] + rho['g'] * dlt['Transfer_g']
                   + rho['r'] * dlt['Transfer_r'])
        g_all = 4 * math.pi * G * lphys * np.abs(src_all)
        g_off = 4 * math.pi * G * lphys * rho['b'] * np.abs(dlt['Transfer_b'] - dlt['Transfer_cdm'])
        rad_off = rho['g'] * (dlt['Transfer_g'] - 4 * dlt['Transfer_cdm'] / 3) + rho['r'] * (dlt['Transfer_r'] - 4 * dlt['Transfer_cdm'] / 3)
        g_off_rad = 4 * math.pi * G * lphys * np.abs(rho['b'] * (dlt['Transfer_b'] - dlt['Transfer_cdm']) + rad_off)
        # the Weyl potential's field, its normalization fixed at z = 0 inside the horizon, where the Poisson field holds
        g_weyl_raw = np.abs(T['Transfer_Weyl']) * D_R * k / a     # up to a constant; the physical gradient carries 1/a
        rows[z] = dict(k=k, g_all=g_all, g_off=g_off, g_off_rad=g_off_rad, g_weyl_raw=g_weyl_raw, ratio=float(np.median(ratio)))
    inside0 = (rows[0.0]['k'] > 0.05) & (rows[0.0]['k'] < 1.0)
    cw = float(np.median(rows[0.0]['g_all'][inside0] / rows[0.0]['g_weyl_raw'][inside0]))
    P('known answer: the transfer functions return CAMB\'s linear power of the baryons and the dark mass, the median ratio '
      + ', '.join(f'{rows[z]["ratio"]:.4f} at z = {z:g}' for z in (0.0, 1090.0)))
    P('the field of the Weyl potential over the Poisson field of all species, 0.1 to 1 per Mpc (the potential normalized at z = 0):')
    for z in ZS:
        kk = rows[z]['k']
        inside = (kk > 0.1) & (kk < 1.0)
        rw = rows[z]['g_weyl_raw'] * cw / rows[z]['g_all']
        P(f'   z = {z:6g}: median {np.median(rw[inside]):.3f}, from {np.min(rw[inside]):.3f} to {np.max(rw[inside]):.3f}')
        if z == 1090.0:
            assert abs(np.median(rw[inside]) - 1.0) < 0.1, np.median(rw[inside])
    P('')
    P('1. The fields: the rms magnitude summed over every mode, in units of a0, and the stretch each drive gives (the mean over')
    P('   the Maxwell distribution of a place\'s field), with the gathered source the baryons\' offset and then with the light as well')
    P(f"   {'z':>6s} {'whole':>9s} {'offset':>9s} {'+light':>9s} {'l-1, whole':>11s} {'l-1, gathered':>14s} {'+light':>9s}")
    stats = {}
    for z in ZS[:-1]:
        R = rows[z]
        dlnk = np.gradient(np.log(R['k']))
        rms = {n: math.sqrt(float(np.sum(R[n] ** 2 * dlnk))) for n in ('g_all', 'g_off', 'g_off_rad')}
        lA = maxwell_mean(lambda u: stretch(u / A0) - 1.0, rms['g_all'])
        lB = maxwell_mean(lambda u: gathered_stretch(u / A0) - 1.0, rms['g_off'])
        lBr = maxwell_mean(lambda u: gathered_stretch(u / A0) - 1.0, rms['g_off_rad'])
        lAr = lA                                            # the whole field in the drive is the same with the light gathered
        stats[z] = dict(lA=lA, lB=lB, lBr=lBr, lAr=lAr, rms=rms)
        P(f"   {z:6g} {rms['g_all'] / A0:9.2f} {rms['g_off'] / A0:9.3f} {rms['g_off_rad'] / A0:9.3f} {lA:11.4f} {lB:14.4f} {lBr:9.4f}")
    P('')
    P('2. The share of the whole field that the law adds, S(k) = <l - 1> g_g(k) / g(k), at the wavenumbers in 1/Mpc, the gathered')
    P('   source the baryons\' offset; and the largest share over 0.01 to 0.3 per Mpc')
    P(f"   {'z':>6s} {'drive':>14s}" + ''.join(f'{f"k {kk:g}":>9s}' for kk in KSHOW) + f"{'largest':>10s}")
    worst = {}
    for z in ZS[:-1]:
        R, s = rows[z], stats[z]
        for lab, lm, num in (('whole field', s['lA'], R['g_off']), ('gathered mass', s['lB'], R['g_off'])):
            Sk = lm * num / R['g_all']
            acou = (R['k'] >= 0.01) & (R['k'] <= 0.3)
            cells = [float(np.interp(math.log(kk), np.log(R['k']), Sk)) for kk in KSHOW]
            worst[(z, lab)] = float(np.max(Sk[acou]))
            P(f'   {z:6g} {lab:>14s}' + ''.join(f'{c:9.4f}' for c in cells) + f'{worst[(z, lab)]:10.4f}')
    P('')
    P('3. The same with the light gathered as well: the source is the offsets of the baryons, the photons and the massless')
    P('   neutrinos, and the drive on gathered mass holds their boosted field')
    P(f"   {'z':>6s} {'drive':>14s}" + ''.join(f'{f"k {kk:g}":>9s}' for kk in KSHOW) + f"{'largest':>10s}")
    for z in ZS[:-1]:
        R, s = rows[z], stats[z]
        for lab, lm in (('whole field', s['lAr']), ('gathered mass', s['lBr'])):
            Sk = lm * R['g_off_rad'] / R['g_all']
            acou = (R['k'] >= 0.01) & (R['k'] <= 0.3)
            cells = [float(np.interp(math.log(kk), np.log(R['k']), Sk)) for kk in KSHOW]
            P(f'   {z:6g} {lab:>14s}' + ''.join(f'{c:9.4f}' for c in cells) + f'{float(np.max(Sk[acou])):10.4f}')
    P('')
    zs_ = 1090.0
    P(f"At last scattering the largest share on the acoustic scales is {worst[(zs_, 'whole field')]:.4f} under the drive on the whole field "
      f"and {worst[(zs_, 'gathered mass')]:.4f} under the drive on gathered mass, beside the 0.008 to which Planck 2018 measures the "
      'physical matter density.')
    with open(OUTFILE, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
