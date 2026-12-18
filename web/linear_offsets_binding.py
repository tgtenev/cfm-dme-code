r"""Whether any linear offset of the baryons meets Paper II's binding criterion, Eq. (8).

The question. Paper II takes the edge of a body's boost at its binding radius, the largest radius at which the body's
boosted field meets |dg/dr| > H^2, with H the expansion rate at the redshift considered (Paper II §2.2, Eq. (8)).
Gathered mass is mass in excess of the cosmic proportion that holds together while the fabric grows through it
(Paper I §2.1, Paper II §2.2). If the boost acts only where gathered mass holds together, inside a region that meets Eq. (8), then a
linear offset that meets it nowhere is not boosted. This script asks whether the baryons' linear offset from the dark
sessile mass meets Eq. (8) anywhere, from last scattering to redshift 10.

The method. For a sphere of comoving radius R whose baryons stand Delta above the cosmic proportion to the dark sessile
mass at its place, the gathered field at its surface is g_N = (4 pi/3) G rho_b Delta R a, and the boosted field's
gradient there is at most 2 nu g_N/(R a), which overstates it in the deep regime by up to two. With H^2 = (8 pi G/3)
rho_tot, Eq. (8) reads nu Delta rho_b/rho_tot > 1. Delta is taken three standard deviations above the mean, from the
linear transfer functions of CAMB at the Planck 2018 parameters, with a top-hat window. The stretch nu is
that of the drive on gathered mass, solved with the boosted gathered field as its own drive, and that of the whole
field, set by the total field of a sphere three standard deviations dense in all matter; the first is the larger.
The density conventions follow peaks_stretch.py (d = k^2 T D_R per ln k).

Part B applies the criterion to the total field, as Paper II evaluates a binding radius, the body's boosted field with
the unboosted mass around it. On a sphere the dark sessile mass's contrast delta_c, the offset Delta and the light's
weighted contrast w = (rho_gamma delta_gamma + rho_nu delta_nu)/rho_tot are jointly Gaussian, with covariances from the
same transfer functions. Over the spheres within three standard deviations of that joint distribution, with Delta > 0
and delta_c at most 0.3, the script finds the largest total ratio (rho_m delta_c/rho_tot + w + nu Delta rho_b/rho_tot),
with the stretch solved self-consistently under each drive: on the boosted gathered field alone, or on the whole field,
the unboosted field of the mass around plus the boosted gathered field. Its known answer: with the mass around left out
and delta_c free, the largest ratio is Part A's ratio under the drive on gathered mass.

It supports Paper II §§2.2 and 4.1: no linear offset meets Eq. (8) before redshift 30, even counted alone and three
standard deviations high, at 0.024 of the required gradient at last scattering and 0.75 at redshift 30.

Inputs: none. Output: web/linear_offsets_binding-results.txt.
Command, from the repository root (under a minute):
    python -I -B web/linear_offsets_binding.py
Needs numpy and camb.
"""
import math
import os
import sys

import numpy as np

import camb

HERE = os.path.dirname(os.path.abspath(__file__))
G_SI, MPC_SI = 6.6743e-11, 3.0856776e22
A0, DFV = 0.976e-10, 0.19
LAM = math.log1p(DFV)
KPIVOT = 0.05
AS, NS = math.exp(3.044) * 1e-10, 0.9649
ZS = [1090.0, 300.0, 100.0, 30.0, 10.0]
RS = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
LINES = []


def P(s=''):
    LINES.append(s)
    print(s, flush=True)


def stretch(X):
    return 1.0 + DFV / np.expm1(np.minimum(LAM * np.maximum(X, 1e-30), 700.0))


def gathered_stretch(xg):
    """The stretch when the drive holds the boosted gathered field alone: X = l(X) xg, by bisection in log X."""
    lo, hi = xg, xg * 1e6 + 1e-300
    for _ in range(200):
        mid = math.sqrt(max(lo, 1e-300) * hi)
        if stretch(mid) * xg > mid:
            lo = mid
        else:
            hi = mid
    return math.sqrt(max(lo, 1e-300) * hi) / max(xg, 1e-300)


def tophat(x):
    x = np.maximum(x, 1e-8)
    return 3.0 * (np.sin(x) - x * np.cos(x)) / x ** 3


def nu_gathered_vec(xg):
    """The stretch under the drive on gathered mass, for arrays: X = nu(X) xg, by bisection in log X."""
    xg = np.maximum(xg, 1e-300)
    lo = xg.copy()
    hi = xg + np.sqrt(xg * DFV / LAM)
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        up = stretch(mid) * xg > mid
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    return stretch(np.sqrt(lo * hi))


def nu_whole_vec(xu, xg):
    """The stretch under the whole field, for arrays: X = xu + nu(X) xg, with xu the unboosted field of either sign."""
    xg = np.maximum(xg, 1e-300)
    lo = np.full_like(xg, 1e-300)
    hi = np.maximum(xu + xg, 0.0) + np.sqrt(xg * DFV / LAM) + 1e-300
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        up = xu + stretch(mid) * xg > mid
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    return stretch(np.sqrt(lo * hi))


def fib_dirs(n):
    """n directions spread evenly over the unit sphere, a Fibonacci lattice."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    th = math.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], axis=1)


def part_b(tr, zstored, h, om, rho_crit0, ratio_a):
    """The criterion on the total field: the boosted gathered offset with the unboosted mass around it."""
    P()
    P('Part B. The criterion on the total field, as Paper II evaluates a binding radius: the boosted field of the gathered')
    P('offset with the unboosted field of the mass around it, the dark sessile mass, the baryons in the cosmic proportion and the light.')
    P('Over the spheres within three standard deviations of the joint Gaussian of (delta_c, Delta, w), with Delta > 0 and')
    P('delta_c at most 0.3, the largest total ratio (rho_m delta_c/rho_tot + w + nu Delta rho_b/rho_tot); Eq. (8) needs above one.')
    P('r is the correlation of delta_c with Delta on the sphere. At each maximum: delta_c, Delta, the stretch, and the ratio with')
    P('the stretch set to one. The known answer, the gathered offset alone with delta_c free, should equal Part A\'s ratio.')
    radii = np.linspace(0.0, 3.0, 31)[1:]
    S = (radii[:, None, None] * fib_dirs(4000)[None, :, :]).reshape(-1, 3)
    best = {'g': (0.0, ''), 'w': (0.0, '')}
    for iz, z in enumerate(zstored):
        kh = tr.transfer_data[camb.model.Transfer_kh - 1, :, iz]
        k = kh * h
        D_R = np.sqrt(AS * (k / KPIVOT) ** (NS - 1.0))
        T = {n: tr.transfer_data[getattr(camb.model, n) - 1, :, iz] for n in ('Transfer_cdm', 'Transfer_b', 'Transfer_g', 'Transfer_r')}
        d = {n: k ** 2 * T[n] * D_R for n in T}
        a = 1.0 / (1.0 + z)
        rho = {'c': om['cdm'] * rho_crit0 / a ** 3, 'b': om['baryon'] * rho_crit0 / a ** 3,
               'g': om['photon'] * rho_crit0 / a ** 4, 'r': om['neutrino'] * rho_crit0 / a ** 4}
        rho_tot = sum(rho.values())
        rho_m = rho['c'] + rho['b']
        fm, fb = rho_m / rho_tot, rho['b'] / rho_tot
        dv = [d['Transfer_cdm'], d['Transfer_b'] - d['Transfer_cdm'],
              (rho['g'] * d['Transfer_g'] + rho['r'] * d['Transfer_r']) / rho_tot]
        lnk = np.log(k)
        P()
        P(f'z {z:g}: rho_m/rho_tot = {fm:.4f}, rho_b/rho_tot = {fb:.4f}')
        for R in RS:
            W2 = tophat(k * R) ** 2
            C = np.array([[np.trapezoid(dv[i] * dv[j] * W2, lnk) for j in range(3)] for i in range(3)])
            lam, V = np.linalg.eigh(C)
            M = V * np.sqrt(np.maximum(lam, 0.0))
            X = S @ M.T
            dc, D, w = X[:, 0], X[:, 1], X[:, 2]
            s_c, s_D = math.sqrt(C[0, 0]), math.sqrt(C[1, 1])
            r_cD = C[0, 1] / (s_c * s_D)
            fac = 4 * math.pi / 3 * G_SI * R * MPC_SI * a / A0
            pos = D > 0
            nu_known = nu_gathered_vec(fac * rho['b'] * D[pos])
            known = float(np.max(nu_known * fb * D[pos]))
            ok = pos & (dc <= 0.3)
            dc, D, w = dc[ok], D[ok], w[ok]
            xu = fac * (rho_m * dc + rho_tot * w)
            xg = fac * rho['b'] * D
            nug = nu_gathered_vec(xg)
            nuw = nu_whole_vec(xu, xg)
            base = fm * dc + w
            rg, rw, r0 = base + nug * fb * D, base + nuw * fb * D, base + fb * D
            ig, iw, i0 = int(np.argmax(rg)), int(np.argmax(rw)), int(np.argmax(r0))
            flag = '  (sigma_c above 0.3: not linear)' if s_c > 0.3 else ''
            P(f'   R {R:5.2f}: r {r_cD:+.3f}; gathered drive {rg[ig]:.3e} (delta_c {dc[ig]:+.3e}, Delta {D[ig]:.3e}, nu {nug[ig]:.3g}, '
              f'unboosted {r0[ig]:.3e}); whole field {rw[iw]:.3e} (delta_c {dc[iw]:+.3e}, Delta {D[iw]:.3e}, nu {nuw[iw]:.3g}, '
              f'unboosted {r0[iw]:.3e}); largest unboosted {r0[i0]:.3e}; known answer {known:.4e} against Part A {ratio_a[(z, R)]:.4e}{flag}')
            if s_c <= 0.3:
                where = f'z {z:g}, R {R:g} Mpc'
                if rg[ig] > best['g'][0]:
                    best['g'] = (float(rg[ig]), where)
                if rw[iw] > best['w'][0]:
                    best['w'] = (float(rw[iw]), where)
    P()
    P(f'The largest total ratio among the linear spheres (sigma_c up to 0.3): under the drive on gathered mass '
      f'{best["g"][0]:.3e} at {best["g"][1]}; under the whole field {best["w"][0]:.3e} at {best["w"][1]}.')
    top = max(best['g'][0], best['w'][0])
    if top < 1.0:
        P(f'Eq. (8) needs a ratio above one, so with the mass around counted no linear offset lies inside a binding radius; '
          f'the largest falls short by a factor of {1.0 / top:.3g}.')
    else:
        P('With the mass around counted some linear offset meets Eq. (8).')


def main():
    P('Linear offsets against the binding criterion of Paper II, Eq. (8) (linear_offsets_binding.py)')
    p = camb.CAMBparams()
    p.set_cosmology(cosmomc_theta=1.04092 / 100.0, ombh2=0.02237, omch2=0.1200, mnu=0.06, tau=0.0544, nnu=3.046)
    p.InitPower.set_params(As=AS, ns=NS)
    p.set_matter_power(redshifts=ZS, kmax=400.0)
    p.NonLinear = camb.model.NonLinear_none
    r = camb.get_results(p)
    tr = r.get_matter_transfer_data()
    h = p.H0 / 100.0
    H0 = p.H0 * 1e3 / MPC_SI
    rho_crit0 = 3 * H0 ** 2 / (8 * math.pi * G_SI)
    om = {s: float(r.get_Omega(s, z=0.0)) for s in ('cdm', 'baryon', 'photon', 'neutrino')}
    zstored = [float(z) for z in p.Transfer.PK_redshifts[:p.Transfer.PK_num_redshifts]]
    P(f'CAMB at the Planck 2018 parameters: H0 {p.H0:.2f}, transfer redshifts {", ".join(f"{z:g}" for z in zstored)}, kmax 400/Mpc')
    P('Columns: R (comoving Mpc); sigma_c, the dark sessile mass\'s contrast; sigma_D, the offset Delta = delta_b - delta_c;')
    P('nu, the stretch under the drive on gathered mass at Delta = 3 sigma_D; the ratio nu Delta rho_b/rho_tot, which Eq. (8)')
    P('needs above one; and the same ratio under the whole field, whose stretch the sphere\'s total field sets.')
    worst = 0.0
    ratio_a = {}
    for iz, z in enumerate(zstored):
        kh = tr.transfer_data[camb.model.Transfer_kh - 1, :, iz]
        k = kh * h
        D_R = np.sqrt(AS * (k / KPIVOT) ** (NS - 1.0))
        T = {n: tr.transfer_data[getattr(camb.model, n) - 1, :, iz] for n in ('Transfer_cdm', 'Transfer_b', 'Transfer_g', 'Transfer_r')}
        d = {n: k ** 2 * T[n] * D_R for n in T}
        a = 1.0 / (1.0 + z)
        rho = {'c': om['cdm'] * rho_crit0 / a ** 3, 'b': om['baryon'] * rho_crit0 / a ** 3,
               'g': om['photon'] * rho_crit0 / a ** 4, 'r': om['neutrino'] * rho_crit0 / a ** 4}
        rho_tot = sum(rho.values())
        Hz = math.sqrt(8 * math.pi * G_SI * rho_tot / 3.0)
        d_off = d['Transfer_b'] - d['Transfer_cdm']
        d_tot = (rho['c'] * d['Transfer_cdm'] + rho['b'] * d['Transfer_b'] + rho['g'] * d['Transfer_g'] + rho['r'] * d['Transfer_r']) / rho_tot
        P()
        P(f'z {z:g}: rho_b/rho_tot = {rho["b"] / rho_tot:.4f}, so Eq. (8) needs nu Delta > {rho_tot / rho["b"]:.2f}')
        for R in RS:
            W = tophat(k * R)
            lnk = np.log(k)
            s_c = math.sqrt(np.trapezoid((d['Transfer_cdm'] * W) ** 2, lnk))
            s_D = math.sqrt(np.trapezoid((d_off * W) ** 2, lnk))
            s_t = math.sqrt(np.trapezoid((d_tot * W) ** 2, lnk))
            D3 = 3.0 * s_D
            Rphys = R * MPC_SI * a
            gN = 4 * math.pi / 3 * G_SI * rho['b'] * D3 * Rphys
            nu_g = gathered_stretch(gN / A0)
            ratio_g = nu_g * D3 * rho['b'] / rho_tot
            ratio_a[(z, R)] = ratio_g
            gT =4 * math.pi / 3 * G_SI * rho_tot * 3.0 * s_t * Rphys
            nu_w = float(stretch(gT / A0))
            ratio_w = nu_w * D3 * rho['b'] / rho_tot
            flag = '  (sigma_c above 0.3: not linear)' if s_c > 0.3 else ''
            if s_c <= 0.3:
                worst = max(worst, ratio_g)
            P(f'   R {R:5.2f}: sigma_c {s_c:.3e}, sigma_D {s_D:.3e}, gathered field {gN / A0:.3e} a0, nu {nu_g:.3g}, '
              f'ratio {ratio_g:.3e}; whole field: total field {gT / A0:.3e} a0, nu {nu_w:.3g}, ratio {ratio_w:.3e}{flag}')
    P()
    P(f'The largest ratio among the linear spheres (sigma_c up to 0.3), under the drive on gathered mass: {worst:.3e}.')
    if worst < 1.0:
        P(f'Eq. (8) needs a ratio above one, so no linear offset of the baryons lies inside a binding radius at these redshifts; '
          f'the largest falls short by a factor of {1.0 / worst:.3g}.')
    else:
        P('Some linear offset meets Eq. (8): the criterion does not keep the boost out of the linear regime everywhere.')
    part_b(tr, zstored, h, om, rho_crit0, ratio_a)
    with open(os.path.join(HERE, 'linear_offsets_binding-results.txt'), 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
