r"""The mean stretch of the law through the acoustic era, under the two drives.

The question. The solver of peaks_solver.py needs the rule's coefficient as a function of time, the mean stretch less
one, <l> - 1, under the drive on the whole field and under the drive on gathered mass. This module computes it as
acoustic_offsets.py computes it, on a grid of redshifts from 20,000 to 0, and
then again from the solver's own evolved modes, so that the boost and the fields that set it agree.

The model. The law's stretch is l(X) = 1 + delta / (exp(lambda X) - 1), with delta = 0.19, lambda = ln(1 + delta)
and X a field in units of a0 = 0.976e-10 m/s^2. A place's field is a sum over all modes, so its magnitude follows the
Maxwell distribution of a Gaussian vector field with the summed variance. The field per logarithmic interval of k is
4 pi G rho (a / k) |delta| Delta_R(k), with a / k the physical length of the mode and Delta_R the primordial amplitude.
    The drive on the whole field: l = l(|g| / a0), with |g| the Poisson field of all species at the place.
    The drive on gathered mass: l solves X = l(X) |g_g| / a0, since the drive holds the boosted gathered field alone;
    g_g is the field of the baryons' offset from the dark sessile mass, rho_b (delta_b - delta_c), and with the
    light gathered as well it adds rho_gamma (delta_gamma - 4 delta_c / 3) and the same for the massless neutrinos.
The mean is over the Maxwell distribution. Two further coefficients are given for the drive on gathered mass. Half
the mean stretch less one approximates deficits left unboosted. The mean linear response,
<l - 1 + (1/3) x dl/dx>, is the coefficient that a mode-by-mode linear theory carries for the part of the boosted
field that is coherent with each mode: for a Gaussian field v and a function F(v), the cross-correlation of F(v)
with v is <dF/dv> times the auto-correlation of v, and for F(v) = (l(|v|) - 1) v the isotropic mean of dF/dv is that
expression.

Known answers, returned first. The stretch is exactly 2 at a field of a0. With the settings of acoustic_offsets.py, CAMB at the
Planck 2018 parameters with its default neutrino number, the mean stretch less one at redshift 1090 is 0.0276 under
the drive on the whole field, 0.3031 under the drive on gathered mass and 0.0723 with the light gathered.

peaks_fit.py and peaks_refit.py import this module for Paper II §4.1. Run directly, it runs the known answers and
writes web/peaks_stretch-results.txt, which the deposit does not hold.
Inputs: none. Command, from the repository root (about a minute):
    python -I -B web/peaks_stretch.py
Needs numpy, scipy and camb.
"""
import math
import os
import sys

import numpy as np

import camb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import peaks_solver as ps  # noqa: E402

G_SI, C_SI, MPC_SI = 6.6743e-11, 2.99792458e8, 3.0856776e22
A0, DFV = 0.976e-10, 0.19
LAM = math.log1p(DFV)
K_SPLIT = 0.35        # 1/Mpc: the solver's modes reach this far; CAMB supplies the rest of the variance
Z_GRID = np.unique(np.concatenate([np.geomspace(20001.0, 1001.0, 36) - 1.0, np.geomspace(1001.0, 101.0, 30) - 1.0,
                                   np.geomspace(101.0, 1.0, 30) - 1.0, [1090.0, 0.0]]))[::-1]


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


def gathered_response(xg, h=1e-3):
    """l - 1 + (1/3) x dl/dx for the drive on gathered mass."""
    xg = np.asarray(xg, float)
    l0 = gathered_stretch(xg)
    dl = (gathered_stretch(xg * math.exp(h)) - gathered_stretch(xg * math.exp(-h))) / (2 * h)
    return l0 - 1.0 + dl / 3.0


def maxwell_mean(fun, rms, n=4000):
    """The mean of fun(|g|) for a Gaussian vector field whose magnitude has the given rms."""
    s = rms / math.sqrt(3.0)
    u = np.linspace(1e-6, 8.0, n) * s
    pdf = math.sqrt(2.0 / math.pi) * u ** 2 / s ** 3 * np.exp(-u ** 2 / (2 * s ** 2))
    return float(np.trapezoid(fun(u) * pdf, u) / np.trapezoid(pdf, u))


def coefficients(rms_all, rms_off, rms_rad):
    """<l> - 1 under each drive and variant, for the rms fields (m/s^2) at one time."""
    return dict(
        whole=maxwell_mean(lambda u: stretch(u / A0) - 1.0, rms_all),
        gathered=maxwell_mean(lambda u: gathered_stretch(u / A0) - 1.0, rms_off),
        gathered_light=maxwell_mean(lambda u: gathered_stretch(u / A0) - 1.0, rms_rad),
        gathered_response=maxwell_mean(lambda u: gathered_response(u / A0), rms_off),
    )


# ---- the fields from CAMB's transfer functions, as the first step computes them -------------------------------
def camb_fields(theta=1.04092, ombh2=0.02237, omch2=0.1200, As=2.1e-9, ns=0.9649, tau=0.0544, mnu=0.06, nnu=None,
                zs=None, kmax=30.0):
    """Per-ln k fields (m/s^2) of all species, of the baryons' offset and of the offsets with the light, from CAMB."""
    zs = list(Z_GRID if zs is None else zs)
    p = camb.CAMBparams()
    kw = dict(cosmomc_theta=theta / 100.0, ombh2=ombh2, omch2=omch2, mnu=mnu, tau=tau)
    if nnu is not None:
        kw['nnu'] = nnu
    p.set_cosmology(**kw)
    p.InitPower.set_params(As=As, ns=ns)
    p.set_matter_power(redshifts=zs, kmax=kmax)
    p.NonLinear = camb.model.NonLinear_none
    r = camb.get_results(p)
    tr = r.get_matter_transfer_data()
    h = p.H0 / 100.0
    H0 = p.H0 * 1e3 / MPC_SI
    rho_crit0 = 3 * H0 ** 2 / (8 * math.pi * G_SI)
    om = {s: float(r.get_Omega(s, z=0.0)) for s in ('cdm', 'baryon', 'photon', 'neutrino')}
    # CAMB re-sorts the transfer redshifts, earliest first; key each by the requested value nearest to it
    zreq = np.array(zs, float)
    zstored = [float(z) for z in p.Transfer.PK_redshifts[:p.Transfer.PK_num_redshifts]]
    zsorted = [float(zreq[np.argmin(np.abs(zreq - zt))]) for zt in zstored]
    assert np.allclose(zsorted, zstored, rtol=1e-5, atol=1e-6) and len(zsorted) == len(zs)
    out = {}
    for iz, z in enumerate(zsorted):
        kh = tr.transfer_data[camb.model.Transfer_kh - 1, :, iz]
        k = kh * h
        D_R = np.sqrt(As * (k / ps.KPIVOT) ** (ns - 1.0))
        T = {n: tr.transfer_data[getattr(camb.model, n) - 1, :, iz] for n in
             ('Transfer_cdm', 'Transfer_b', 'Transfer_g', 'Transfer_r')}
        d = {n: k ** 2 * T[n] * D_R for n in T}
        a = 1.0 / (1.0 + z)
        rho = {'c': om['cdm'] * rho_crit0 / a ** 3, 'b': om['baryon'] * rho_crit0 / a ** 3,
               'g': om['photon'] * rho_crit0 / a ** 4, 'r': om['neutrino'] * rho_crit0 / a ** 4}
        lphys = a / (k / MPC_SI)
        src_all = rho['c'] * d['Transfer_cdm'] + rho['b'] * d['Transfer_b'] + rho['g'] * d['Transfer_g'] + rho['r'] * d['Transfer_r']
        off = rho['b'] * (d['Transfer_b'] - d['Transfer_cdm'])
        rad = off + rho['g'] * (d['Transfer_g'] - 4 * d['Transfer_cdm'] / 3) + rho['r'] * (d['Transfer_r'] - 4 * d['Transfer_cdm'] / 3)
        f = 4 * math.pi * G_SI * lphys
        out[float(z)] = dict(k=k, all=f * np.abs(src_all), off=f * np.abs(off), rad=f * np.abs(rad))
    return out


def variance(k, g, kmin=0.0, kmax=np.inf):
    sel = (k >= kmin) & (k <= kmax)
    if sel.sum() < 2:
        return 0.0
    return float(np.trapezoid(g[sel] ** 2, np.log(k[sel])))


def solver_fields(sol):
    """Per-ln k fields (m/s^2) at the solver's recorded times, from its own evolved modes (CDM frame)."""
    bg, R = sol.bg, sol.R
    b = bg.at(sol.trec)
    k = sol.k[None, :]
    a = b[:, ps.B['a']][:, None]
    H = b[:, ps.B['H']][:, None]
    Fc, Fb, Fg, Fn = (b[:, ps.B[n]][:, None] for n in ('Fc', 'Fb', 'Fg', 'Fn'))
    shift = 3 * H * R['tc'] / k ** 2          # to the frame of the dark sessile mass
    dc, db = R['dc'] + shift, R['db'] + shift
    dg, dn = R['dg'] + 4 * H * R['tc'] / k ** 2, R['dn'] + 4 * H * R['tc'] / k ** 2
    D_R = np.sqrt(bg.As * (k / ps.KPIVOT) ** (bg.ns - 1.0))
    f = C_SI ** 2 / (a * k * MPC_SI) * D_R
    return dict(all=f * np.abs(Fc * dc + Fb * db + Fg * dg + Fn * dn), off=f * Fb * np.abs(db - dc),
                rad=f * np.abs(Fb * (db - dc) + Fg * (dg - 4 * dc / 3) + Fn * (dn - 4 * dc / 3)))


def rms_from_camb(cf, z):
    c = cf[float(z)]
    return {n: math.sqrt(variance(c['k'], c[n])) for n in ('all', 'off', 'rad')}


def rms_model(cf, sol_std, sol_mod, zs=None):
    """The rms fields at the redshifts zs in a model: the solver's modes up to K_SPLIT, CAMB's beyond, scaled by the
    model's change of the variance per ln k at the top of the solver's range."""
    zs = Z_GRID if zs is None else zs
    fs, fm = solver_fields(sol_std), solver_fields(sol_mod)
    zrec = sol_std.bg.z_of_tau(sol_std.trec)
    k = sol_std.k
    lnk = np.log(k)
    top = (k >= 0.25) & (k <= K_SPLIT)
    res = {}
    for z in zs:
        if z > zrec.max() or z < zrec.min():
            continue
        j = np.searchsorted(-zrec, -z)
        j = min(max(j, 1), zrec.size - 1)
        # linear interpolation in ln(1 + z) between recorded times
        x0, x1 = math.log1p(zrec[j - 1]), math.log1p(zrec[j])
        wgt = (math.log1p(z) - x0) / (x1 - x0)
        row = {}
        for n in ('all', 'off', 'rad'):
            gs = (1 - wgt) * fs[n][j - 1] + wgt * fs[n][j]
            gm = (1 - wgt) * fm[n][j - 1] + wgt * fm[n][j]
            vs = float(np.trapezoid(gs ** 2, lnk))
            vm = float(np.trapezoid(gm ** 2, lnk))
            scale = float(np.sum(gm[top] ** 2) / max(np.sum(gs[top] ** 2), 1e-300))
            c = cf[float(z)]
            tail = variance(c['k'], c[n], kmin=K_SPLIT)
            low_camb = variance(c['k'], c[n], kmax=K_SPLIT)
            row[n] = math.sqrt(vm + tail * scale)
            row[n + '_std'] = math.sqrt(vs + tail)
            row[n + '_camb_low'] = math.sqrt(low_camb)
            row[n + '_solver_low'] = math.sqrt(vs)
        res[float(z)] = row
    return res


def lbar_table(rms_by_z):
    """<l> - 1 per drive on the redshift grid, from rms fields {z: {'all','off','rad'}}."""
    zs = np.array(sorted(rms_by_z.keys(), reverse=True))
    tab = {n: np.zeros(zs.size) for n in ('whole', 'gathered', 'gathered_light', 'gathered_response')}
    for i, z in enumerate(zs):
        r = rms_by_z[float(z)]
        c = coefficients(r['all'], r['off'], r['rad'])
        for n in tab:
            tab[n][i] = c[n]
    return zs, tab


LINES = []


def P(s=''):
    LINES.append(s)
    print(s, flush=True)


def main():
    P('The mean stretch of the law through the acoustic era, under the two drives (peaks_stretch.py)')
    assert abs(float(stretch(1.0)) - 2.0) < 1e-12
    P(f'(b) Known answer: the stretch at a field of a0 is {float(stretch(1.0)):.6f}')
    # the first step's settings: CAMB's default neutrino number
    cf1 = camb_fields(zs=[1090.0, 800.0], nnu=None)
    r = rms_from_camb(cf1, 1090.0)
    c = coefficients(r['all'], r['off'], r['rad'])
    P(f"(b) Known answer, the first step's settings at redshift 1090: rms fields {r['all'] / A0:.2f}, {r['off'] / A0:.3f} and "
      f"{r['rad'] / A0:.3f} times a0 (whole, baryons' offset, with the light); mean stretch less one {c['whole']:.4f} under "
      f"the whole field, {c['gathered']:.4f} under gathered mass and {c['gathered_light']:.4f} with the light gathered")
    P("   the first step gives 17.97, 2.810 and 9.468 times a0, and 0.0276, 0.3031 and 0.0723")
    okb = abs(c['whole'] - 0.0276) < 0.00051 and abs(c['gathered'] - 0.3031) < 0.00051 and abs(c['gathered_light'] - 0.0723) < 0.00051
    P(f"   reproduced: {'yes' if okb else 'NO'}")
    # the production settings: N_eff = 3.046
    P('')
    P('The coefficients at the Planck 2018 parameters with N_eff 3.046, from CAMB\'s transfer functions (iteration 0 of peaks_fit.py)')
    cf = camb_fields(nnu=3.046)
    P(f"   {'z':>7s} {'whole':>8s} {'offset':>8s} {'+light':>8s} {'whole':>8s} {'gathered':>9s} {'+light':>8s} {'response':>9s}")
    P(f"   {'':>7s} {'rms/a0':>8s} {'rms/a0':>8s} {'rms/a0':>8s} {'<l>-1':>8s} {'<l>-1':>9s} {'<l>-1':>8s} {'':>9s}")
    for z in (20000.0, 10000.0, 5000.0, 3000.0, 2000.0, 1500.0, 1200.0, 1090.0, 1000.0, 800.0, 500.0, 300.0, 100.0, 30.0, 10.0, 0.0):
        zz = Z_GRID[np.argmin(np.abs(Z_GRID - z))]
        r = rms_from_camb(cf, zz)
        c = coefficients(r['all'], r['off'], r['rad'])
        P(f"   {zz:7.0f} {r['all'] / A0:8.3f} {r['off'] / A0:8.4f} {r['rad'] / A0:8.4f} {c['whole']:8.4f} {c['gathered']:9.4f} "
          f"{c['gathered_light']:8.4f} {c['gathered_response']:9.4f}")
    P('   The response coefficient is smaller than the mean stretch less one, since the stretch falls as the field rises.')
    with open(os.path.join(HERE, 'peaks_stretch-results.txt'), 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
