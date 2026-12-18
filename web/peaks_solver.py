r"""A linear Boltzmann solver for the acoustic peaks under the rule of gathered mass.

The question. Paper II's rule boosts the field of gathered mass, which holds together (§2.2). Before decoupling the
baryons move through the fabric's material with the acoustic waves, and where their offset from the dark sessile mass
is positive it exceeds the cosmic proportion. Paper II §4.1 asks how far the acoustic peaks would move if the law
added (l - 1) times the field of that offset, a boost that the binding clause excludes. acoustic_offsets.py computes
the share of the field that the law would add. This module computes the microwave background's TT, TE and EE spectra
under that addition.

The model. A linear Boltzmann code in the conformal Newtonian gauge, after Ma and Bertschinger (1995): the dark
sessile mass obeys the equations of cold dark matter, the baryons couple to the photons by Thomson scattering, the
photon temperature and polarization hierarchies run to multipole 30, and the neutrinos to multipole 30, all with
the truncation of Ma and Bertschinger. A first-order tight-coupling approximation holds while the opacity exceeds
100 k and 333 times the conformal Hubble rate (a looser bound on the Hubble rate gives the low-k quadrupole an error
of 10 to 30 percent near the switch), and the radiation-streaming approximation of Blas, Lesgourgues and Tram (2011)
replaces the photons and neutrinos once k tau exceeds 45 after tau = 550 Mpc. The initial conditions are the
adiabatic mode of Ma and Bertschinger, Eq. (98), with the density contrasts shifted in the adiabatic ratio so that the
energy constraint holds exactly. The background, the ionization history, the opacity and the visibility come from
CAMB at the same parameters, so recombination is not re-implemented. The 0.06 eV neutrino is evolved with the
massless hierarchy and weighted by its own density and pressure. The spectra follow from the line-of-sight integral
of Seljak and Zaldarriaga (1996) and Zaldarriaga and Seljak (1997), with the potential term integrated by parts; the
scattering terms of the residual ionization after recombination are kept for k up to 0.05 per Mpc, since their E
source interferes with the recombination one at low multipoles.

The boost enters as an extra source of both potentials (Paper II, Eq. (5): lensing and orbits agree for each part,
so no extra anisotropic stress):
    k^2 phi = -4 pi G a^2 [ sum_i rho_i Delta_i ] - X,   X = C(tau) W(k, tau) G,
    G = 4 pi G a^2 rho_b (delta_b - delta_c)            (the baryons' offset, gauge invariant for two dusts),
with C = <l> - 1 the mean stretch less one (a function of time supplied by peaks_stretch.py), and W a window that
confines the quasi-static law inside the horizon, k^2 / (k^2 + (aH)^2) by default. The light variant adds
4 pi G a^2 [rho_gamma (delta_gamma - 4 delta_c / 3) + rho_nu (delta_nu - 4 delta_c / 3)] to G.
The potential phi is integrated with the exact time derivative of that modified constraint, which follows from the
conservation equations and the background:
    phi' + H psi = 4 pi G a^2 (rho + P) theta / k^2 - (X' + H X) / (k^2 + 12 pi G a^2 (rho + P)),
and psi = phi - 12 pi G a^2 (rho + P) sigma / k^2. Inside the horizon the last term is the derivative of the extra
potential, -X / k^2, so the scheme reduces to the naive split there.

Known answers, run when this file is executed:
 (a) with the boost off, the unlensed TT, TE and EE agree with CAMB within 2 percent over multipoles 30 to 2000 at
     the same parameters, and the ratio of the spectra at omega_c 0.122 and 0.120 agrees with CAMB's within 0.2
     percent; the ratio under the drive on gathered mass is unchanged, to 1e-3, when the time steps or the wavenumber
     grids are halved;
 (c) a constant boost of all matter's field inside the horizon from redshift 100 on enhances the growth of the dark
     mass as the growth equation delta'' + H delta' = (1 + C) 4 pi G a^2 rho_m delta does, integrated separately
     on the same background, and the integrated phi satisfies the modified constraint.

peaks_fit.py and peaks_refit.py import this module for Paper II §4.1. Run directly, it runs the known answers and
writes web/peaks_solver-results.txt, which the deposit does not hold.
Inputs: none. Command, from the repository root (about ten minutes, and three more on the first run, which computes
the spherical Bessel tables and caches them in the system's temporary folder):
    python -I -B web/peaks_solver.py
Needs numpy, scipy and camb.
"""
import math
import os
import sys
import tempfile
import time

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import spherical_jn

import camb

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
T_CMB = 2.7255                     # K, CAMB's default
KPIVOT = 0.05                      # 1/Mpc
G_SI, C_SI, MPC_SI = 6.6743e-11, 2.99792458e8, 3.0856776e22
A0_SI = 0.976e-10                  # m/s^2, the law's scale

# The Planck 2018 parameters of the first step (TT,TE,EE+lowE+lensing; 100 theta_MC = 1.04092)
TEMPLATE = dict(ombh2=0.02237, omch2=0.1200, theta=1.04092, ns=0.9649, As=2.1e-9, tau=0.0544)

LG, LP, LN = 30, 30, 30            # photon temperature, photon polarization and neutrino hierarchies
I_DC, I_TC, I_DB, I_TB, I_PHI, I_DG, I_TG = range(7)
I_FG = 7                           # F_gamma,l for l = 2..LG
I_GP = I_FG + LG - 1               # G_gamma,l for l = 0..LP
I_DN = I_GP + LP + 1               # delta_nu
I_TN = I_DN + 1                    # theta_nu
I_FN = I_DN + 2                    # F_nu,l for l = 2..LN
NV = I_FN + LN - 1

TCA_K, TCA_H = 0.01, 0.003          # tight coupling while tau_c k < 0.01 and tau_c aH < 0.003
RSA_KTAU, RSA_TAU_MIN = 45.0, 550.0
TAU_INI = 0.01                     # Mpc; CAMB's thermal tables start near here

_lG = np.arange(3, LG)[:, None]
_CMG, _CPG = _lG / (2 * _lG + 1.0), (_lG + 1) / (2 * _lG + 1.0)
_lP = np.arange(3, LP)[:, None]
_CMP, _CPP = _lP / (2 * _lP + 1.0), (_lP + 1) / (2 * _lP + 1.0)
_lN = np.arange(3, LN)[:, None]
_CMN, _CPN = _lN / (2 * _lN + 1.0), (_lN + 1) / (2 * _lN + 1.0)

# background quantities stored per time, by column
BQ = ['tau', 'a', 'H', 'Hp', 'Fc', 'Fb', 'Fg', 'Fn', 'Fm', 'wm', 'Mn', 'Mnp', 'kp', 'kpp', 'g', 'gp', 'emk',
      'cs2', 'cs2p', 'Rgb']
B = {n: i for i, n in enumerate(BQ)}


class Background:
    """The background and the thermal history from CAMB at one parameter set, tabulated in ln tau."""

    def __init__(self, ombh2=TEMPLATE['ombh2'], omch2=TEMPLATE['omch2'], theta=TEMPLATE['theta'], H0=None,
                 ns=TEMPLATE['ns'], As=TEMPLATE['As'], tau=TEMPLATE['tau'], mnu=0.06, nnu=3.046):
        p = camb.CAMBparams()
        kw = dict(ombh2=ombh2, omch2=omch2, mnu=mnu, nnu=nnu, tau=tau)
        if H0 is None:
            kw['cosmomc_theta'] = theta / 100.0
        else:
            kw['H0'] = H0
        p.set_cosmology(**kw)
        p.InitPower.set_params(As=As, ns=ns)
        self.pars, self.As, self.ns = p, As, ns
        self.label = dict(ombh2=ombh2, omch2=omch2, theta=theta, H0=p.H0, ns=ns, As=As, tau=tau, mnu=mnu, nnu=nnu)
        r = camb.get_background(p)
        self.camb = r
        self.tau0 = float(r.tau0)
        self.H0 = p.H0
        self.h = p.H0 / 100.0
        # a(tau) from CAMB's conformal time
        zz = np.expm1(np.linspace(np.log1p(1e10), 0.0, 30000))
        tt = np.asarray(r.conformal_time(zz), float)
        lt_tab, lna_tab = np.log(tt), -np.log1p(zz)
        lna_of_lt = CubicSpline(lt_tab, lna_tab)
        lt = np.linspace(math.log(1e-4), math.log(self.tau0), 60000)
        t = np.exp(lt)
        lna = lna_of_lt(lt)
        lna[-1] = 0.0
        a = np.exp(lna)
        dens = r.get_background_densities(a)          # 8 pi G a^4 rho_i in Mpc^-2
        F = {n: 0.5 * np.asarray(dens[n], float) / a ** 2 for n in ('cdm', 'baryon', 'photon', 'neutrino', 'nu', 'de')}
        # the massive neutrino's equation of state from its own density: a^4 rho ~ a^(1 - 3w)
        dlnD = np.gradient(np.log(np.maximum(dens['nu'], 1e-300)), lna)
        wm = np.clip((1.0 - dlnD) / 3.0, 0.0, 1.0 / 3.0)
        H = a * np.asarray(r.h_of_z(np.expm1(-lna)), float)       # conformal Hubble rate, 1/Mpc
        Ftot = F['cdm'] + F['baryon'] + F['photon'] + F['neutrino'] + F['nu'] + F['de']
        self.friedmann_check = float(np.max(np.abs(H ** 2 / ((2.0 / 3.0) * Ftot) - 1.0)))
        Hp = -(F['cdm'] + F['baryon'] + 2 * F['photon'] + 2 * F['neutrino'] + (1 + 3 * wm) * F['nu'] - 2 * F['de']) / 3.0
        Mn = (4.0 / 3.0) * F['neutrino'] + (1.0 + wm) * F['nu']
        Mnp = np.gradient(Mn, t)
        # thermal history; CAMB's tables start near tau = 0.01 Mpc, earlier values are extrapolated
        tth0 = 0.012
        sel = t >= tth0
        ev = r.get_background_time_evolution(t[sel], vars=['opacity', 'dopacity', 'visibility', 'dvisibility', 'cs2b'])
        kp = np.empty_like(t)
        kpp = np.empty_like(t)
        g = np.zeros_like(t)
        gp = np.zeros_like(t)
        cs2 = np.empty_like(t)
        kp[sel], kpp[sel], g[sel], gp[sel], cs2[sel] = (np.asarray(ev[n], float) for n in
                                                       ('opacity', 'dopacity', 'visibility', 'dvisibility', 'cs2b'))
        i0 = int(np.argmax(sel))
        early = ~sel
        kp[early] = kp[i0] * (t[i0] / t[early]) ** 2
        kpp[early] = -2.0 * kp[early] / t[early]
        cs2[early] = cs2[i0] * (t[i0] / t[early])
        emk = np.clip(np.where(kp > 0, g / np.maximum(kp, 1e-300), 0.0), 0.0, 1.0)
        emk[t < 50.0] = 0.0
        cs2p = np.gradient(cs2, t)
        Rgb = (4.0 / 3.0) * F['photon'] / F['baryon']
        self._tab = dict(a=a, H=H, Hp=Hp, Fc=F['cdm'], Fb=F['baryon'], Fg=F['photon'], Fn=F['neutrino'], Fm=F['nu'],
                         wm=wm, Mn=Mn, Mnp=Mnp, kp=kp, kpp=kpp, g=g, gp=gp, emk=emk, cs2=cs2, cs2p=cs2p, Rgb=Rgb)
        self._lt = lt
        self._spl = {}
        for n, v in self._tab.items():
            if n in ('a', 'kp', 'Fc', 'Fb', 'Fg', 'Fn', 'Fm', 'H', 'Rgb', 'Mn'):
                self._spl[n] = ('log', CubicSpline(lt, np.log(np.maximum(v, 1e-300))))
            else:
                self._spl[n] = ('lin', CubicSpline(lt, v))
        # optical depth from today: kappa(tau) = int_tau^tau0 kappa' dtau
        kap = np.zeros_like(t)
        dk = 0.5 * (kp[1:] + kp[:-1]) * np.diff(t)
        kap[:-1] = np.cumsum(dk[::-1])[::-1]
        self.kappa_tab = kap
        self.tau_vis_peak = float(t[np.argmax(g)])
        der = r.get_derived_params()
        self.zstar, self.rstar, self.zdrag = der['zstar'], der['rstar'], der['zdrag']

    def at(self, tau):
        """All background quantities at the conformal times tau (array), as a 2D array with columns BQ."""
        tau = np.atleast_1d(np.asarray(tau, float))
        lt = np.log(tau)
        out = np.empty((tau.size, len(BQ)))
        out[:, B['tau']] = tau
        for n in BQ[1:]:
            kind, s = self._spl[n]
            out[:, B[n]] = np.exp(s(lt)) if kind == 'log' else s(lt)
        return out

    def z_of_tau(self, tau):
        a = np.exp(self._spl['a'][1](np.log(np.asarray(tau, float))))
        return 1.0 / a - 1.0

    def tau_of_z(self, z):
        zz = np.asarray(z, float)
        out = np.asarray(self.camb.conformal_time(np.atleast_1d(zz)), float)
        return out if zz.ndim else float(out[0])

    def kappa(self, tau):
        return np.interp(np.log(tau), self._lt, self.kappa_tab)


class Boost:
    """The rule's coefficient C(tau) = factor * (<l> - 1), its window and its gathered source.

    lbar_minus1: (z_grid, values) of <l> - 1 on a grid of redshifts, or a constant for test (c);
    variant: 'baryon' (the baryons' offset), 'light' (the light's offsets as well) or 'matter' (test (c));
    window: (n, c) for W = k^n / (k^n + (c aH)^n), or None for W = 1;
    z_off: the boost is switched off smoothly below this redshift (None for never); z_on: on above (test (c)).
    """

    def __init__(self, lbar_minus1, variant='baryon', factor=1.0, window=(2, 1.0), z_off=None, z_on=None, label=''):
        self.variant, self.factor, self.window, self.z_off, self.z_on, self.label = variant, factor, window, z_off, z_on, label
        if np.isscalar(lbar_minus1):
            self.const = float(lbar_minus1)
            self.spl = None
        else:
            zg, v = (np.asarray(x, float) for x in lbar_minus1)
            o = np.argsort(np.log1p(zg))
            self.const = None
            self.spl = CubicSpline(np.log1p(zg[o]), v[o])
            self.zmin, self.zmax = float(zg.min()), float(zg.max())

    def coef(self, tau, H, bg):
        """C and dC/dtau at the conformal times tau (with conformal Hubble rates H)."""
        z = bg.z_of_tau(tau)
        x = np.log1p(z)
        if self.const is not None:
            C = np.full_like(x, self.const)
            dCdx = np.zeros_like(x)
        else:
            xc = np.clip(x, math.log1p(self.zmin), math.log1p(self.zmax))
            C = self.spl(xc)
            dCdx = np.where((x > math.log1p(self.zmin)) & (x < math.log1p(self.zmax)), self.spl(xc, 1), 0.0)
            # beyond the grid's earliest redshift the boost is negligible; taper it to zero over one e-fold
            hi = x > math.log1p(self.zmax)
            if np.any(hi):
                f = np.exp(-(x[hi] - math.log1p(self.zmax)) ** 2 / 0.1)
                C[hi] = C[hi] * f
                dCdx[hi] = C[hi] * (-2 * (x[hi] - math.log1p(self.zmax)) / 0.1)
        C = C * self.factor
        dCdx = dCdx * self.factor
        for zcut, sign in ((self.z_off, 1.0), (self.z_on, -1.0)):
            if zcut is None:
                continue
            s = 0.5 * (1.0 + np.tanh(sign * (x - math.log1p(zcut)) / 0.05))
            ds = sign * 0.5 / 0.05 / np.cosh((x - math.log1p(zcut)) / 0.05) ** 2
            dCdx = dCdx * s + C * ds
            C = C * s
        # d/dtau = -H d/dx, since x = ln(1 + z) and dx/dtau = -aH
        return C, -H * dCdx

    def W(self, k2, H, Hp):
        if self.window is None:
            return np.ones_like(k2 * H), np.zeros_like(k2 * H)
        n, c = self.window
        kn = k2 ** (n / 2.0)
        hn = (c * H) ** n
        W = kn / (kn + hn)
        Wp = -kn * n * c ** n * H ** (n - 1) * Hp / (kn + hn) ** 2
        return W, Wp


def default_kgrid(kmax=0.35):
    return np.concatenate([np.logspace(math.log10(4e-5), math.log10(0.008), 40),
                           np.arange(0.008, kmax + 1e-9, 0.0025)[1:]])


class Solver:
    """The evolution of the modes, their sources and the line-of-sight spectra."""

    def __init__(self, bg, k=None, boost=None, tau_end=None, ck=0.2, dlnt=0.04, drec=0.5, record_from=150.0):
        self.bg = bg
        self.k = default_kgrid() if k is None else np.sort(np.asarray(k, float))
        self.boost = boost
        self.tau_end = bg.tau0 if tau_end is None else tau_end
        self.ck, self.dlnt, self.drec, self.record_from = ck, dlnt, drec, record_from

    # ---- phases and time grid -------------------------------------------------------------------------------
    def phase_times(self):
        bg, k = self.bg, self.k
        t = np.exp(bg._lt)
        kp, H = bg._tab['kp'], bg._tab['H']
        ttca = np.empty_like(k)
        for i, kk in enumerate(k):
            bad = (kp < kk / TCA_K) | (kp < H / TCA_H)
            bad &= t > 1e-3
            ttca[i] = t[np.argmax(bad)] if np.any(bad) else bg.tau0
        trsa = np.maximum(RSA_TAU_MIN, RSA_KTAU / k)
        trsa[trsa > bg.tau0] = np.inf
        return ttca, trsa

    def time_grid(self):
        bg, k = self.bg, self.k
        ttca, trsa = self.phase_times()
        self.ttca, self.trsa = ttca, trsa
        tini = min(TAU_INI, 0.002 / k.max())
        t = tini
        ts = [t]
        lt, kp_tab, rgb_tab = bg._lt, bg._tab['kp'], bg._tab['Rgb']
        tfull0 = ttca.min()
        rec_lo, rec_hi = 150.0, 650.0
        while t < self.tau_end * (1 - 1e-12):
            dt = self.dlnt * t
            act = k[trsa > t]
            if act.size:
                dt = min(dt, self.ck / act.max())
            if t >= tfull0 and np.any((t >= ttca) & (t < trsa)):
                li = math.log(t)
                kpv = math.exp(np.interp(li, lt, np.log(kp_tab)))
                rgb = math.exp(np.interp(li, lt, np.log(rgb_tab)))
                dt = min(dt, 2.0 / ((1.0 + rgb) * kpv))
            if rec_lo <= t <= rec_hi:
                dt = min(dt, self.drec)
            t = min(t + dt, self.tau_end)
            ts.append(t)
        return np.array(ts)

    # ---- right-hand sides -----------------------------------------------------------------------------------
    def _gathered(self, y, b, phase, cw, cwp, rsa_phi=None):
        """X = C W G, the part of X' that does not hold phi', and the coefficient of phi' in X'."""
        v = self.boost.variant
        H = b[B['H']]
        Fb, Fc = b[B['Fb']], b[B['Fc']]
        dc, tc, db, tb = y[I_DC], y[I_TC], y[I_DB], y[I_TB]
        if v == 'matter':
            G = Fc * dc + Fb * db
            Gp0 = -H * G - Fc * tc - Fb * tb
            bG = 3.0 * (Fc + Fb)
        else:
            G = Fb * (db - dc)
            Gp0 = -H * G - Fb * (tb - tc)
            bG = 0.0
            if v == 'light':
                Fg = b[B['Fg']]
                Fnu = b[B['Fn']] + b[B['Fm']]
                Fnup = -2 * H * b[B['Fn']] - (1 + 3 * b[B['wm']]) * H * b[B['Fm']]
                if phase == 'rsa':
                    dg = dn = -4.0 * rsa_phi
                    G = G + Fg * (dg - 4 * dc / 3) + Fnu * (dn - 4 * dc / 3)
                    Gp0 = Gp0 - 2 * H * Fg * (dg - 4 * dc / 3) + Fnup * (dn - 4 * dc / 3) + (4.0 / 3.0) * (Fg + Fnu) * tc
                    bG = -8.0 * (Fg + Fnu)
                else:
                    dg, tg, dn, tn = y[I_DG], y[I_TG], y[I_DN], y[I_TN]
                    G = G + Fg * (dg - 4 * dc / 3) + Fnu * (dn - 4 * dc / 3)
                    Gp0 = (Gp0 - 2 * H * Fg * (dg - 4 * dc / 3) - (4.0 / 3.0) * Fg * (tg - tc)
                           + Fnup * (dn - 4 * dc / 3) - (4.0 / 3.0) * Fnu * (tn - tc))
        return cw * G, cwp * G + cw * Gp0, cw * bG

    def _rhs(self, t, y, b, s_tca, s_full, s_rsa, cwc, out, rec=None):
        """Derivatives of all modes; cwc = (C W, (C W)') per mode, or None."""
        k_all, k2_all = self.k, self.k ** 2
        H, Hp = b[B['H']], b[B['Hp']]
        Fc, Fb, Fg = b[B['Fc']], b[B['Fb']], b[B['Fg']]
        Mg, Mn = (4.0 / 3.0) * Fg, b[B['Mn']]
        kp, kpp = b[B['kp']], b[B['kpp']]
        cs2, cs2p, Rgb = b[B['cs2']], b[B['cs2p']], b[B['Rgb']]
        Msum = Fc + Fb + Mg + Mn
        out[:] = 0.0
        for phase, s in (('tca', s_tca), ('full', s_full), ('rsa', s_rsa)):
            if s.start >= s.stop:
                continue
            yy = y[:, s]
            o = out[:, s]
            k, k2 = k_all[s], k2_all[s]
            dc, tc, db, tb, phi = yy[I_DC], yy[I_TC], yy[I_DB], yy[I_TB], yy[I_PHI]
            Dq = k2 + 3.0 * Msum
            if phase == 'rsa':
                psi = phi
                if cwc is not None:
                    X, Xp0, beta = self._gathered(yy, b, 'rsa', cwc[0][s], cwc[1][s], rsa_phi=phi)
                else:
                    X = Xp0 = beta = 0.0
                Mth = Fc * tc + Fb * tb
                phip = (Mth / k2 - H * phi - (Xp0 + H * X) / Dq) / (1.0 - 6.0 * (Mg + Mn) / k2 + beta / Dq)
                o[I_DC] = -tc + 3 * phip
                o[I_TC] = -H * tc + k2 * psi
                o[I_DB] = -tb + 3 * phip
                o[I_TB] = -H * tb + cs2 * k2 * db + k2 * psi + Rgb * kp * (6 * phip - tb)
                o[I_PHI] = phip
                if rec is not None:
                    rec['dg'][s] = -4 * psi
                    rec['tg'][s] = 6 * phip
                    rec['dn'][s] = -4 * psi
                    rec['tn'][s] = 6 * phip
                    rec['psi'][s] = psi
                    rec['phip'][s] = phip
                    rec['psip'][s] = phip
                    rec['Pi'][s] = 0.0
                continue
            dg, tg = yy[I_DG], yy[I_TG]
            dn, tn = yy[I_DN], yy[I_TN]
            Fn = yy[I_FN:I_FN + LN - 1]
            sn = 0.5 * Fn[0]
            if phase == 'tca':
                tcau = 1.0 / kp
                sg = (16.0 / 45.0) * tcau * tg
            else:
                Fg_ = yy[I_FG:I_FG + LG - 1]
                Gp = yy[I_GP:I_GP + LP + 1]
                sg = 0.5 * Fg_[0]
            Sig = Mg * sg + Mn * sn
            psi = phi - 3.0 * Sig / k2
            Mth = Fc * tc + Fb * tb + Mg * tg + Mn * tn
            if cwc is not None:
                X, Xp0, beta = self._gathered(yy, b, phase, cwc[0][s], cwc[1][s])
            else:
                X = Xp0 = beta = 0.0
            phip = (Mth / k2 - H * psi - (Xp0 + H * X) / Dq) / (1.0 + beta / Dq)
            o[I_DC] = -tc + 3 * phip
            o[I_TC] = -H * tc + k2 * psi
            o[I_DB] = -tb + 3 * phip
            o[I_DG] = -(4.0 / 3.0) * tg + 4 * phip
            o[I_PHI] = phip
            if phase == 'tca':
                F_ = -H * tb + cs2 * k2 * db - 0.25 * k2 * dg
                tbp0 = (-H * tb + cs2 * k2 * db + Rgb * 0.25 * k2 * dg) / (1 + Rgb) + k2 * psi
                dbp = -tb + 3 * phip
                dgp0 = -(4.0 / 3.0) * tb + 4 * phip
                Fp = -Hp * tb - H * tbp0 + cs2p * k2 * db + cs2 * k2 * dbp - 0.25 * k2 * dgp0
                fac = tcau / (1 + Rgb)
                facp = (-kpp / kp ** 2) / (1 + Rgb) + tcau * H * Rgb / (1 + Rgb) ** 2
                slipp = facp * F_ + fac * Fp
                dtb = (-H * tb + cs2 * k2 * db + Rgb * k2 * (0.25 * dg - sg) + Rgb * slipp) / (1 + Rgb) + k2 * psi
                o[I_TB] = dtb
                o[I_TG] = dtb - slipp
                sgp = (16.0 / 45.0) * ((-kpp / kp ** 2) * tg + tcau * o[I_TG])
                Pi = 2.5 * 2.0 * sg
            else:
                o[I_TB] = -H * tb + cs2 * k2 * db + k2 * psi + Rgb * kp * (tg - tb)
                o[I_TG] = k2 * (0.25 * dg - sg) + k2 * psi + kp * (tb - tg)
                Pi = Fg_[0] + Gp[0] + Gp[2]
                o[I_FG] = (8.0 / 15.0) * tg - 0.6 * k * Fg_[1] - 0.9 * kp * Fg_[0] + 0.1 * kp * (Gp[0] + Gp[2])
                o[I_FG + 1:I_FG + LG - 2] = k * (_CMG * Fg_[0:LG - 3] - _CPG * Fg_[2:LG - 1]) - kp * Fg_[1:LG - 2]
                o[I_FG + LG - 2] = k * Fg_[LG - 3] - (LG + 1.0) / t * Fg_[LG - 2] - kp * Fg_[LG - 2]
                o[I_GP] = -k * Gp[1] + kp * (-Gp[0] + 0.5 * Pi)
                o[I_GP + 1] = (k / 3.0) * (Gp[0] - 2 * Gp[2]) - kp * Gp[1]
                o[I_GP + 2] = (k / 5.0) * (2 * Gp[1] - 3 * Gp[3]) + kp * (-Gp[2] + 0.1 * Pi)
                o[I_GP + 3:I_GP + LP] = k * (_CMP * Gp[2:LP - 1] - _CPP * Gp[4:LP + 1]) - kp * Gp[3:LP]
                o[I_GP + LP] = k * Gp[LP - 1] - (LP + 1.0) / t * Gp[LP] - kp * Gp[LP]
                sgp = 0.5 * o[I_FG]
            o[I_DN] = -(4.0 / 3.0) * tn + 4 * phip
            o[I_TN] = k2 * (0.25 * dn - sn) + k2 * psi
            o[I_FN] = (8.0 / 15.0) * tn - 0.6 * k * Fn[1]
            o[I_FN + 1:I_FN + LN - 2] = k * (_CMN * Fn[0:LN - 3] - _CPN * Fn[2:LN - 1])
            o[I_FN + LN - 2] = k * Fn[LN - 3] - (LN + 1.0) / t * Fn[LN - 2]
            if rec is not None:
                snp = 0.5 * o[I_FN]
                Sigp = -2.0 * H * Mg * sg + Mg * sgp + b[B['Mnp']] * sn + Mn * snp
                rec['dg'][s] = dg
                rec['tg'][s] = tg
                rec['dn'][s] = dn
                rec['tn'][s] = tn
                rec['psi'][s] = psi
                rec['phip'][s] = phip
                rec['psip'][s] = phip - 3.0 * Sigp / k2
                rec['Pi'][s] = Pi

    def initial(self, t0):
        """The adiabatic growing mode of Ma and Bertschinger (1995), Eq. (98), for a primordial curvature zeta = 1.

        The leading-order values satisfy the energy constraint only up to terms of order (aH tau - 1), which the matter
        makes of order omega tau. Integrating phi from the momentum constraint would carry that violation, which
        decays as 1/a in the constraint and so grows as tau in the comoving densities of the radiation era. A common
        shift of the density contrasts, in the adiabatic ratio, therefore makes the energy constraint hold exactly."""
        bg, k = self.bg, self.k
        k2 = k ** 2
        b = bg.at([t0])[0]
        Fc, Fb, Fg = b[B['Fc']], b[B['Fb']], b[B['Fg']]
        Fnu = b[B['Fn']] + b[B['Fm']]
        H = b[B['H']]
        Rnu = Fnu / (Fg + Fnu)
        psi = -10.0 / (15.0 + 4.0 * Rnu)
        phi = (1.0 + 0.4 * Rnu) * psi
        th = 0.5 * k2 * t0 * psi
        # delta_gamma = delta_nu = -2 psi + eps, delta_c = delta_b = (3/4)(-2 psi + eps)
        A = (Fg + Fnu) + 0.75 * (Fc + Fb)
        rest = k2 * phi + (Fg + Fnu) * (-2 * psi + 4 * H * th / k2) + (Fc + Fb) * (-1.5 * psi + 3 * H * th / k2)
        eps = -rest / A
        y = np.zeros((NV, k.size))
        y[I_DG] = -2 * psi + eps
        y[I_DN] = -2 * psi + eps
        y[I_DC] = 0.75 * (-2 * psi + eps)
        y[I_DB] = 0.75 * (-2 * psi + eps)
        y[I_TG] = y[I_TN] = y[I_TB] = y[I_TC] = th
        y[I_FN] = 2.0 * (k * t0) ** 2 * psi / 15.0
        y[I_PHI] = phi
        return y

    def evolve(self, verbose=False):
        bg, k = self.bg, self.k
        ts = self.time_grid()
        N = ts.size - 1
        tm = 0.5 * (ts[1:] + ts[:-1])
        bA = bg.at(ts)
        bM = bg.at(tm)
        cwA = cwM = None
        if self.boost is not None:
            k2 = k ** 2
            CA, CpA = self.boost.coef(ts, bA[:, B['H']], bg)
            CM, CpM = self.boost.coef(tm, bM[:, B['H']], bg)
            WA, WpA = self.boost.W(k2[None, :], bA[:, B['H']][:, None], bA[:, B['Hp']][:, None])
            WM, WpM = self.boost.W(k2[None, :], bM[:, B['H']][:, None], bM[:, B['Hp']][:, None])
            cwA = (CA[:, None] * WA, CpA[:, None] * WA + CA[:, None] * WpA)
            cwM = (CM[:, None] * WM, CpM[:, None] * WM + CM[:, None] * WpM)
            self.C_on_grid = (ts, CA)
        ttca, trsa = self.ttca, self.trsa
        nk = k.size
        y = self.initial(ts[0])
        irec = np.nonzero(ts >= self.record_from)[0]
        nrec = irec.size
        rec_names = ['dc', 'tc', 'db', 'tb', 'phi', 'dg', 'tg', 'dn', 'tn', 'psi', 'phip', 'psip', 'Pi']
        R = {n: np.zeros((nrec, nk)) for n in rec_names}
        rec_row = {n: np.zeros(nk) for n in rec_names}
        k1, k2_, k3, k4 = (np.zeros((NV, nk)) for _ in range(4))
        in_tca_prev = np.ones(nk, bool)
        j = 0
        t_start = time.time()

        def slices(tt):
            i1 = int(np.sum(tt < ttca))          # ttca decreases with k: the TCA modes come first
            i2 = nk - int(np.sum(tt >= trsa))    # trsa decreases with k: the RSA modes come last
            i1 = min(i1, i2)
            return slice(0, i1), slice(i1, i2), slice(i2, nk)

        for n in range(N + 1):
            t = ts[n]
            s_tca, s_full, s_rsa = slices(t)
            in_tca = np.zeros(nk, bool)
            in_tca[s_tca] = True
            sw = in_tca_prev & ~in_tca
            if np.any(sw):
                # leaving tight coupling: the slaved photon multipoles and polarization
                tcau = 1.0 / bA[n, B['kp']]
                kk = k[sw]
                F2 = (32.0 / 45.0) * tcau * y[I_TG, sw]
                y[I_FG, sw] = F2
                y[I_FG + 1, sw] = (3.0 / 7.0) * kk * tcau * F2
                y[I_GP, sw] = 1.25 * F2
                y[I_GP + 1, sw] = 0.25 * kk * tcau * F2
                y[I_GP + 2, sw] = 0.25 * F2
            in_tca_prev = in_tca
            want = n < N and ts[n] >= self.record_from or (n == N)
            rec = rec_row if (t >= self.record_from) else None
            cw1 = None if cwA is None else (cwA[0][n], cwA[1][n])
            self._rhs(t, y, bA[n], s_tca, s_full, s_rsa, cw1, k1, rec)
            if rec is not None:
                R['dc'][j], R['tc'][j], R['db'][j], R['tb'][j], R['phi'][j] = y[I_DC], y[I_TC], y[I_DB], y[I_TB], y[I_PHI]
                for nme in ('dg', 'tg', 'dn', 'tn', 'psi', 'phip', 'psip', 'Pi'):
                    R[nme][j] = rec_row[nme]
                j += 1
            if n == N:
                break
            h = ts[n + 1] - t
            cwm = None if cwM is None else (cwM[0][n], cwM[1][n])
            cw2 = None if cwA is None else (cwA[0][n + 1], cwA[1][n + 1])
            self._rhs(t + 0.5 * h, y + 0.5 * h * k1, bM[n], s_tca, s_full, s_rsa, cwm, k2_)
            self._rhs(t + 0.5 * h, y + 0.5 * h * k2_, bM[n], s_tca, s_full, s_rsa, cwm, k3)
            self._rhs(t + h, y + h * k3, bA[n + 1], s_tca, s_full, s_rsa, cw2, k4)
            y = y + (h / 6.0) * (k1 + 2 * k2_ + 2 * k3 + k4)
        self.ts, self.trec = ts, ts[irec]
        self.R = R
        self.nsteps = N
        self.evolve_time = time.time() - t_start
        if verbose:
            print(f'   evolved {nk} modes over {N} steps in {self.evolve_time:.1f} s', flush=True)
        return self

    # ---- sources and the line of sight ----------------------------------------------------------------------
    def sources(self):
        bg, R = self.bg, self.R
        b = bg.at(self.trec)
        g, emk = b[:, B['g']][:, None], b[:, B['emk']][:, None]
        k = self.k[None, :]
        S0 = g * (0.25 * R['dg'] + R['psi']) + emk * (R['phip'] + R['psip'])
        S1 = g * R['tb'] / k
        S2 = g * R['Pi'] / 8.0
        SE = (3.0 / 16.0) * g * R['Pi']
        return S0, S1, S2, SE


# ---- spherical Bessel tables -----------------------------------------------------------------------------------
BESSEL_DX = 0.05
BESSEL_XMAX = 5200.0


def default_lvals(lmax=3000):
    ls = list(range(2, 11)) + [12, 15, 18, 22, 26, 30, 35, 40, 45, 50] + list(range(60, 200, 10)) + \
         list(range(200, lmax + 1, 25))
    return np.array(sorted(set(ls)))


class BesselTables:
    """j_l(x) and j_l'(x) on a uniform grid, for cubic Hermite interpolation; cached in the temporary folder."""

    def __init__(self, lvals, xmax=BESSEL_XMAX, dx=BESSEL_DX, verbose=False):
        self.lvals = np.asarray(lvals, int)
        self.dx = dx
        self.x0 = {}
        self.J = {}
        self.Jp = {}
        tag = f'cfm-acoustic-peaks-bessel-{len(self.lvals)}-{int(self.lvals.max())}-{int(xmax)}-{dx:g}.npz'
        path = os.path.join(tempfile.gettempdir(), tag)
        if os.path.exists(path):
            d = np.load(path)
            if np.array_equal(d['lvals'], self.lvals):
                x0, nn, offs, Jall, Jpall = d['x0'], d['n'], d['off'], d['J'], d['Jp']
                for i, l in enumerate(self.lvals):
                    self.x0[int(l)] = float(x0[i])
                    self.J[int(l)] = Jall[int(offs[i]):int(offs[i]) + int(nn[i])]
                    self.Jp[int(l)] = Jpall[int(offs[i]):int(offs[i]) + int(nn[i])]
                return
        t0 = time.time()
        Js, Jps, x0s, ns, offs = [], [], [], [], []
        off = 0
        for l in self.lvals:
            l = int(l)
            xlo = max(0.0, l - 6.0 * l ** (1.0 / 3.0) - 10.0) if l > 30 else 0.0
            xlo = math.floor(xlo / dx) * dx
            x = xlo + dx * np.arange(int((xmax - xlo) / dx) + 2)
            J = spherical_jn(l, x).astype(np.float64)
            Jp = spherical_jn(l, x, derivative=True).astype(np.float64)
            self.x0[l], self.J[l], self.Jp[l] = xlo, J, Jp
            Js.append(J)
            Jps.append(Jp)
            x0s.append(xlo)
            ns.append(J.size)
            offs.append(off)
            off += J.size
        try:
            np.savez(path, lvals=self.lvals, x0=np.array(x0s), n=np.array(ns), off=np.array(offs),
                     J=np.concatenate(Js), Jp=np.concatenate(Jps))
        except OSError:
            pass
        if verbose:
            print(f'   Bessel tables for {len(self.lvals)} multipoles in {time.time() - t0:.0f} s', flush=True)

    def offset(self, l):
        """The table's first grid index on the common grid x = n dx."""
        return int(round(self.x0[l] / self.dx))


class HermiteBasis:
    """The cubic Hermite basis on a fixed array of arguments x, shared by all multipoles: since every table starts
    on the common grid x = n dx, only the integer offset of the table changes with l."""

    def __init__(self, x, dx=BESSEL_DX, deriv=True):
        u = x / dx
        self.I = np.floor(u).astype(np.int64)
        f = u - self.I
        f2 = f * f
        f3 = f2 * f
        self.h = ((2 * f3 - 3 * f2 + 1), (f3 - 2 * f2 + f) * dx, (-2 * f3 + 3 * f2), (f3 - f2) * dx)
        self.d = (((6 * f2 - 6 * f) / dx), (3 * f2 - 4 * f + 1), ((-6 * f2 + 6 * f) / dx), (3 * f2 - 2 * f)) if deriv else None

    def eval(self, tabs, l, cols=slice(None), deriv=True):
        T, Tp = tabs.J[l], tabs.Jp[l]
        i = self.I[:, cols] - tabs.offset(l)
        ok = (i >= 0) & (i < T.size - 1)
        i = np.clip(i, 0, T.size - 2)
        y0, y1, m0, m1 = T[i], T[i + 1], Tp[i], Tp[i + 1]
        h = [hh[:, cols] for hh in self.h]
        J = (h[0] * y0 + h[1] * m0 + h[2] * y1 + h[3] * m1) * ok
        if not deriv:
            return J, None
        d = [dd[:, cols] for dd in self.d]
        Jd = (d[0] * y0 + d[1] * m0 + d[2] * y1 + d[3] * m1) * ok
        return J, Jd


def los_grids(bg):
    """Uniform conformal-time grids of the line-of-sight integral, with Simpson weights."""
    kap = bg.kappa_tab
    t = np.exp(bg._lt)
    i = np.nonzero(kap < 15.0)[0][0]
    t_start = math.floor(t[i])
    t_a1 = 650.0
    t_a2 = float(bg.tau_of_z(50.0))

    def simpson(lo, hi, d):
        n = int(math.ceil((hi - lo) / d))
        n += n % 2
        tt = np.linspace(lo, hi, n + 1)
        h = (hi - lo) / n
        w = np.full(n + 1, 2.0)
        w[1::2] = 4.0
        w[0] = w[-1] = 1.0
        return tt, w * h / 3.0

    A1 = simpson(t_start, t_a1, 0.5)
    A2 = simpson(t_a1, t_a2, 1.5)
    Bg = simpson(t_a2, bg.tau0 - 1e-6, 8.0)
    return A1, A2, Bg


def compute_cls(solver, bessel, lvals, kmax_late=0.05, dk_fine=6e-5, verbose=False, threads=8):
    """Unlensed C_l (muK^2) of TT, EE and TE from the solver's sources, at the multipoles lvals.

    Theta_l(k) = int dtau [S0 j_l + S1 j_l' + S2 (3 j_l'' + j_l) / 2] and Delta_E,l(k) = sqrt((l+2)!/(l-2)!)
    int dtau SE j_l / x^2, with x = k (tau0 - tau); j_l'' follows from the Bessel equation, so that
    (3 j_l'' + j_l) / 2 = -3 j_l' / x + (1.5 l (l + 1) / x^2 - 1) j_l, and C_l = 4 pi int dk/k P_R Theta_l^2."""
    from concurrent.futures import ThreadPoolExecutor
    bg = solver.bg
    tau0 = bg.tau0
    S0, S1, S2, SE = solver.sources()
    trec = solver.trec
    (tA1, wA1), (tA2, wA2), (tB, wB) = los_grids(bg)
    kode = solver.k
    kf = np.concatenate([np.logspace(math.log10(kode.min()), math.log10(3e-3), 160)[:-1],
                         np.arange(3e-3, kode.max() * (1 - 1e-9), dk_fine)])
    t0 = time.time()

    def interp_tk(S, tt, kk):
        # cubic spline in tau at each ODE k, then in k at each tau
        St = CubicSpline(trec, S, axis=0)(tt)
        return CubicSpline(kode, St, axis=1)(kk)

    kl = kf[kf <= kmax_late]
    nkl = kl.size
    reg = {}
    # A1: recombination, every source; A2: the potentials' term for every mode, and (A2g) the scattering terms of
    # the residual ionization for the modes below kmax_late, whose late E source interferes with the recombination
    # one at low multipoles; B: after redshift 50, every source for the modes below kmax_late
    for name, tt, ww, kk, kind in (('A1', tA1, wA1, kf, 'all'), ('A2', tA2, wA2, kf, 'S0'), ('A2g', tA2, wA2, kl, 'g'),
                                   ('B', tB, wB, kl, 'all')):
        x = (tau0 - tt)[:, None] * kk[None, :]
        w = ww[:, None]
        if kind == 'S0':
            s0 = interp_tk(S0, tt, kk)
            reg[name] = dict(basis=HermiteBasis(x, deriv=False), P0=w * s0)
            continue
        s0 = interp_tk(S0, tt, kk) if kind == 'all' else 0.0
        s1, s2, sE = (interp_tk(S, tt, kk) for S in (S1, S2, SE))
        invx = 1.0 / np.maximum(x, 1e-8)
        reg[name] = dict(basis=HermiteBasis(x), P0=w * (s0 - s2), P2=w * s2 * invx ** 2,
                         P1=w * (s1 - 3.0 * s2 * invx), PE=w * sE * invx ** 2)
    if verbose:
        print(f'   sources interpolated in {time.time() - t0:.1f} s', flush=True)
    PR = bg.As * (kf / KPIVOT) ** (bg.ns - 1.0)
    wk = np.zeros_like(kf)
    dkf = np.diff(kf)
    wk[:-1] += 0.5 * dkf
    wk[1:] += 0.5 * dkf
    meas = 4.0 * math.pi * wk * PR / kf
    out = np.zeros((len(lvals), 3))
    t1 = time.time()

    def one(il):
        l = int(lvals[il])
        cl = 1.5 * l * (l + 1.0)
        # the first fine mode whose argument can reach the table's range
        ka = int(np.searchsorted(kf, bessel.x0[l] / (tau0 - tA1[0]) * 0.999))
        cols = slice(ka, None)
        R = reg['A1']
        J, Jd = R['basis'].eval(bessel, l, cols)
        th = (np.einsum('tk,tk->k', R['P0'][:, cols], J) + cl * np.einsum('tk,tk->k', R['P2'][:, cols], J)
              + np.einsum('tk,tk->k', R['P1'][:, cols], Jd))
        ee = np.einsum('tk,tk->k', R['PE'][:, cols], J)
        R = reg['A2']
        J, _ = R['basis'].eval(bessel, l, cols, deriv=False)
        th += np.einsum('tk,tk->k', R['P0'][:, cols], J)
        if ka < nkl:
            colsB = slice(ka, nkl)
            n = nkl - ka
            for rn in ('A2g', 'B'):
                R = reg[rn]
                J, Jd = R['basis'].eval(bessel, l, colsB)
                th[:n] += (np.einsum('tk,tk->k', R['P0'][:, colsB], J) + cl * np.einsum('tk,tk->k', R['P2'][:, colsB], J)
                           + np.einsum('tk,tk->k', R['P1'][:, colsB], Jd))
                ee[:n] += np.einsum('tk,tk->k', R['PE'][:, colsB], J)
        ee *= math.sqrt((l + 2.0) * (l + 1.0) * l * (l - 1.0))
        m = meas[ka:]
        out[il] = (np.sum(m * th * th), np.sum(m * ee * ee), np.sum(m * th * ee))

    with ThreadPoolExecutor(max_workers=threads) as ex:
        list(ex.map(one, range(len(lvals))))
    if verbose:
        print(f'   line of sight for {len(lvals)} multipoles in {time.time() - t1:.1f} s', flush=True)
    return out * (T_CMB * 1e6) ** 2


def interp_cls(lvals, cl, lmax):
    """C_l at every multipole 2..lmax by a cubic spline of l(l+1)C_l/2pi in l (TE included as is)."""
    L = np.arange(2, lmax + 1)
    fac = lvals * (lvals + 1.0) / (2 * math.pi)
    res = np.zeros((L.size, 3))
    for i in range(3):
        res[:, i] = CubicSpline(lvals, cl[:, i] * fac)(L) / (L * (L + 1.0) / (2 * math.pi))
    return L, res


def spectra(bg, boost=None, lvals=None, bessel=None, verbose=False, **kw):
    """Unlensed C_l (muK^2) of TT, EE, TE at every multipole 2..3000, from the solver."""
    lvals = default_lvals() if lvals is None else lvals
    if bessel is None:
        bessel = BesselTables(lvals, verbose=verbose)
    sol = Solver(bg, boost=boost, **kw).evolve(verbose=verbose)
    cl = compute_cls(sol, bessel, lvals, verbose=verbose)
    L, C = interp_cls(lvals, cl, int(lvals.max()))
    return L, C, sol


def camb_unlensed(bg, lmax=3000, boost_acc=1):
    p = bg.pars.copy()
    p.set_for_lmax(lmax, lens_potential_accuracy=0)
    if boost_acc != 1:
        p.set_accuracy(AccuracyBoost=boost_acc, lAccuracyBoost=boost_acc)
    p.WantTensors = False
    r = camb.get_results(p)
    cl = r.get_unlensed_scalar_cls(lmax=lmax, CMB_unit='muK', raw_cl=True)
    L = np.arange(2, lmax + 1)
    return L, np.stack([cl[2:, 0], cl[2:, 1], cl[2:, 3]], axis=1)


# ---- known answers ---------------------------------------------------------------------------------------------
LINES = []


def P(s=''):
    LINES.append(s)
    print(s, flush=True)


def growth_ode(bg, t_s, y0, C, z_on, k):
    """The two dusts inside the horizon: delta_i'' + H delta_i' = (1 + C s(z) W) 4 pi G a^2 (rho_c delta_c +
    rho_b delta_b) for i = c, b, on the solver's background, from the conformal time t_s to today."""
    from scipy.integrate import solve_ivp

    def f(t, y):
        b = bg.at([t])[0]
        z = 1.0 / b[B['a']] - 1.0
        s = 0.5 * (1.0 + np.tanh(-(math.log1p(z) - math.log1p(z_on)) / 0.05))
        H = b[B['H']]
        mu = 1.0 + C * s * k ** 2 / (k ** 2 + H ** 2)
        src = mu * (b[B['Fc']] * y[0] + b[B['Fb']] * y[2])
        return [y[1], -H * y[1] + src, y[3], -H * y[3] + src]

    return solve_ivp(f, (t_s, bg.tau0), y0, rtol=1e-10, atol=1e-14, dense_output=True, method='DOP853')


def comoving(sol, i, j, k):
    """Comoving contrasts and their derivatives of the two dusts at record i, mode j (Newtonian-gauge input)."""
    b = sol.bg.at([sol.trec[i]])[0]
    H, Hp = b[B['H']], b[B['Hp']]
    R = sol.R
    out = []
    for d, th in (('dc', 'tc'), ('db', 'tb')):
        D = R[d][i, j] + 3 * H * R[th][i, j] / k ** 2
        Dp = -R[th][i, j] + 3 * (R['phip'][i, j] + H * R['psi'][i, j]) + 3 * (Hp - H ** 2) * R[th][i, j] / k ** 2
        out += [D, Dp]
    return out


def constraint_residual(sol, i, j, k, C=0.0):
    """(k^2 phi + sum_i 4 pi G a^2 rho_i Delta_i + X) / (k^2 phi) at record i and mode j, all species counted."""
    b = sol.bg.at([sol.trec[i]])[0]
    H, R = b[B['H']], sol.R
    k2 = k ** 2
    s = sol.bg
    wm = b[B['wm']]
    tot = (b[B['Fc']] * (R['dc'][i, j] + 3 * H * R['tc'][i, j] / k2) + b[B['Fb']] * (R['db'][i, j] + 3 * H * R['tb'][i, j] / k2)
           + b[B['Fg']] * (R['dg'][i, j] + 4 * H * R['tg'][i, j] / k2)
           + b[B['Fn']] * (R['dn'][i, j] + 4 * H * R['tn'][i, j] / k2)
           + b[B['Fm']] * (R['dn'][i, j] + 3 * (1 + wm) * H * R['tn'][i, j] / k2))
    X = 0.0
    if sol.boost is not None and C != 0.0:
        W, _ = sol.boost.W(np.array(k2), np.array(H), np.array(b[B['Hp']]))
        X = C * float(W) * b[B['Fb']] * (R['db'][i, j] - R['dc'][i, j])
    return (k2 * R['phi'][i, j] + tot + X) / (k2 * R['phi'][i, j])


def main():
    T0 = time.time()
    P('A linear Boltzmann solver for the acoustic peaks under the rule of gathered mass (peaks_solver.py)')
    bg = Background()
    P(f"setup: CAMB {camb.__version__}; the Planck 2018 parameters omega_b {TEMPLATE['ombh2']}, omega_c {TEMPLATE['omch2']}, "
      f"100 theta_MC {TEMPLATE['theta']}, n_s {TEMPLATE['ns']}, A_s {TEMPLATE['As']:.3g}, tau {TEMPLATE['tau']}, "
      f"sum of neutrino masses 0.06 eV, N_eff 3.046; H0 {bg.H0:.3f} km/s/Mpc, tau0 {bg.tau0:.1f} Mpc")
    P(f'hierarchies to multipole {LG} (photon temperature), {LP} (polarization), {LN} (neutrinos); '
      f'tight coupling while tau_c k < {TCA_K} and tau_c aH < {TCA_H}; radiation streaming for k tau > {RSA_KTAU} '
      f'after tau = {RSA_TAU_MIN:.0f} Mpc')
    P(f'background: the Friedmann constraint holds on the tabulated densities to {bg.friedmann_check:.1e}; '
      f'the visibility peaks at tau = {bg.tau_vis_peak:.1f} Mpc')
    lvals = default_lvals()
    bes = BesselTables(lvals, verbose=True)

    # (a) the standard spectra against CAMB
    P('')
    P('(a) Known answer: with the boost off the solver returns CAMB\'s unlensed spectra')
    L, Cm, sol = spectra(bg, lvals=lvals, bessel=bes, verbose=True)
    P(f'   {sol.k.size} modes, {sol.nsteps} time steps, evolution {sol.evolve_time:.0f} s')
    Lc, Cc = camb_unlensed(bg, lmax=3000, boost_acc=2)
    sel = (L >= 30) & (L <= 2000)
    rTT = Cm[sel, 0] / Cc[sel, 0] - 1
    rEE = Cm[sel, 1] / Cc[sel, 1] - 1
    dTE = (Cm[sel, 2] - Cc[sel, 2]) / np.sqrt(Cc[sel, 0] * Cc[sel, 1])
    P('   solver over CAMB (accuracy boost 2), multipoles 30 to 2000: largest |ratio - 1| in TT and EE, and the largest TE '
      'difference over sqrt(TT EE)')
    P(f'   TT {np.max(np.abs(rTT)):.4f} (rms {np.sqrt(np.mean(rTT ** 2)):.4f}), EE {np.max(np.abs(rEE)):.4f} '
      f'(rms {np.sqrt(np.mean(rEE ** 2)):.4f}), TE {np.max(np.abs(dTE)):.4f} (rms {np.sqrt(np.mean(dTE ** 2)):.4f})')
    for lo, hi in ((30, 100), (100, 500), (500, 1000), (1000, 1500), (1500, 2000)):
        s2 = (L[sel] >= lo) & (L[sel] < hi)
        P(f'      l {lo:4d} to {hi:4d}: TT {np.mean(rTT[s2]):+.4f} mean, {np.max(np.abs(rTT[s2])):.4f} largest; '
          f'EE {np.mean(rEE[s2]):+.4f}, {np.max(np.abs(rEE[s2])):.4f}; TE {np.max(np.abs(dTE[s2])):.4f}')
    okA = max(np.max(np.abs(rTT)), np.max(np.abs(rEE)), np.max(np.abs(dTE))) < 0.02
    P(f"   within 2 percent: {'yes' if okA else 'NO'}")
    # the ratio at a nearby parameter set
    bg2 = Background(omch2=0.122)
    L2, Cm2, sol2 = spectra(bg2, lvals=lvals, bessel=bes, verbose=True)
    _, Cc2 = camb_unlensed(bg2, lmax=3000, boost_acc=2)
    rr = []
    for i, name in ((0, 'TT'), (1, 'EE')):
        mine = Cm2[sel, i] / Cm[sel, i]
        ref = Cc2[sel, i] / Cc[sel, i]
        rr.append(np.max(np.abs(mine / ref - 1)))
        P(f'   omega_c 0.122 over 0.120 at fixed theta, {name}: the ratio ranges {ref.min():.4f} to {ref.max():.4f} in CAMB, '
          f'and the solver\'s ratio departs from it by {np.max(np.abs(mine / ref - 1)):.5f} at most (rms '
          f'{np.sqrt(np.mean((mine / ref - 1) ** 2)):.5f})')
    dte = ((Cm2[sel, 2] - Cm[sel, 2]) - (Cc2[sel, 2] - Cc[sel, 2])) / np.sqrt(Cc[sel, 0] * Cc[sel, 1])
    P(f'   the change in TE departs from CAMB\'s by {np.max(np.abs(dte)):.5f} of sqrt(TT EE) at most')
    okR = max(rr) < 0.002 and np.max(np.abs(dte)) < 0.002
    P(f"   within 0.2 percent: {'yes' if okR else 'NO'}")

    # (c) a constant boost of all matter's field inside the horizon
    P('')
    P('(c) Known answer: a constant boost C = 0.10 of all matter\'s field inside the horizon from redshift 100 on, '
      'against the growth equation of the two dusts')
    kt = np.array([0.1, 0.2, 0.3])
    z_on = 100.0
    Ct = 0.10
    out = {}
    for C in (0.0, Ct):
        bst = Boost(C, variant='matter', window=(2, 1.0), z_on=z_on, label='test')
        out[C] = Solver(bg, k=kt, boost=bst, record_from=50.0).evolve()
    s0, s1 = out[0.0], out[Ct]
    zrec = bg.z_of_tau(s0.trec)
    i_s = int(np.argmin(np.abs(zrec - 200.0)))
    P(f'   the growth equation starts at z = {zrec[i_s]:.1f} from the solver\'s comoving contrasts of the dark mass and the '
      'baryons and their derivatives')
    P('      z      k   D(boost)/D(no boost), solver   growth equation   difference')
    worst = 0.0
    for j, kk in enumerate(kt):
        y0 = comoving(s0, i_s, j, kk)
        g0 = growth_ode(bg, s0.trec[i_s], y0, 0.0, z_on, kk)
        g1 = growth_ode(bg, s0.trec[i_s], y0, Ct, z_on, kk)
        b0 = bg.at(s0.trec)
        b1 = bg.at(s1.trec)
        d0 = s0.R['dc'][:, j] + 3 * b0[:, B['H']] * s0.R['tc'][:, j] / kk ** 2
        d1 = s1.R['dc'][:, j] + 3 * b1[:, B['H']] * s1.R['tc'][:, j] / kk ** 2
        for zz in (50.0, 10.0, 2.0, 0.0):
            tz = float(bg.tau_of_z(zz)) if zz > 0 else bg.tau0 * (1 - 1e-12)
            rs = float(CubicSpline(s1.trec, d1)(tz) / CubicSpline(s0.trec, d0)(tz))
            rg = float(g1.sol(tz)[0] / g0.sol(tz)[0])
            worst = max(worst, abs(rs / rg - 1))
            P(f'   {zz:4.0f} {kk:6.2f}   {rs:12.5f}                  {rg:12.5f}      {rs / rg - 1:+.6f}')
    pE = (-1 + math.sqrt(1 + 24 * (1 + Ct))) / 4
    P(f'   (in an Einstein-de Sitter universe the growth would go as a^{pE:.4f} with the boost, against a^1 without it)')
    okC = worst < 0.001
    P(f"   the solver's enhancement agrees with the growth equation to {worst:.6f}: {'yes' if okC else 'NO'}")
    # the modified constraint in the drive on gathered mass, all species counted
    P('')
    P('(c) Known answer: the integrated phi satisfies the modified energy constraint k^2 phi + sum 4 pi G a^2 rho_i Delta_i + X = 0')
    import peaks_stretch as pst
    cf = pst.camb_fields(nnu=3.046)
    zs_, tab = pst.lbar_table({z: pst.rms_from_camb(cf, z) for z in pst.Z_GRID})
    bst = Boost((zs_, tab['gathered']), variant='baryon')
    kt2 = np.array([0.01, 0.05, 0.1, 0.2])
    sg = Solver(bg, k=kt2, boost=bst, record_from=20.0).evolve()
    zr = bg.z_of_tau(sg.trec)
    worst_c = 0.0
    for zz in (3000.0, 1100.0, 700.0):
        i = int(np.argmin(np.abs(zr - zz)))
        Cv = float(np.interp(sg.trec[i], *sg.C_on_grid))
        res = [constraint_residual(sg, i, j, kk, Cv) for j, kk in enumerate(kt2)]
        res0 = [constraint_residual(sg, i, j, kk, 0.0) for j, kk in enumerate(kt2)]
        worst_c = max(worst_c, max(abs(x) for x in res))
        P(f"   z = {zr[i]:7.1f}, C = {Cv:.4f}: residual over k^2 phi at k = {', '.join(f'{x:g}' for x in kt2)}: "
          + ', '.join(f'{x:+.1e}' for x in res) + '; with X left out: ' + ', '.join(f'{x:+.1e}' for x in res0))
    okK = worst_c < 1e-3
    P(f"   the modified constraint holds to {worst_c:.1e} where the boost's term is of order C times the baryons' share: "
      f"{'yes' if okK else 'NO'}")

    # the numerical error of a boosted ratio, the quantity the fits use
    P('')
    P('(a) Known answer, continued: the ratio of the spectra under the drive on gathered mass to those without the boost is '
      'converged in the numerical settings')

    def boosted_ratio(sol_kw=None, kgrid=None, dk=6e-5):
        sol_kw = sol_kw or {}
        s0 = Solver(bg, k=kgrid, **sol_kw).evolve()
        sm = Solver(bg, k=kgrid, boost=bst, **sol_kw).evolve()
        L_, C0 = interp_cls(lvals, compute_cls(s0, bes, lvals, dk_fine=dk), int(lvals.max()))
        _, C1 = interp_cls(lvals, compute_cls(sm, bes, lvals, dk_fine=dk), int(lvals.max()))
        return L_, C1 / C0, (C1[:, 2] - C0[:, 2]) / np.sqrt(C0[:, 0] * C0[:, 1]), C0

    Lr, r0, d0, C00 = boosted_ratio()
    selr = (Lr >= 30) & (Lr <= 2508)
    P(f'   the ratio itself departs from 1 by up to {np.max(np.abs(r0[selr, 0] - 1)):.3f} in TT and '
      f'{np.max(np.abs(r0[selr, 1] - 1)):.3f} in EE over l 30 to 2508')
    fine_k = np.concatenate([np.logspace(math.log10(4e-5), math.log10(0.008), 60), np.arange(0.008, 0.35 + 1e-9, 0.00125)[1:]])
    worst_r = 0.0
    for name, kw in (('time steps halved', dict(sol_kw=dict(ck=0.1, dlnt=0.02, drec=0.25))),
                     ('ODE and line-of-sight k grids halved', dict(kgrid=fine_k, dk=3e-5))):
        _, r1, d1, C01 = boosted_ratio(**kw)
        ch = max(np.max(np.abs(r1[selr, 0] - r0[selr, 0])), np.max(np.abs(r1[selr, 1] - r0[selr, 1])),
                 np.max(np.abs(d1[selr] - d0[selr])))
        worst_r = max(worst_r, ch)
        P(f'   {name}: the ratio changes by {np.max(np.abs(r1[selr, 0] - r0[selr, 0])):.1e} in TT, '
          f'{np.max(np.abs(r1[selr, 1] - r0[selr, 1])):.1e} in EE and {np.max(np.abs(d1[selr] - d0[selr])):.1e} in the TE shift, '
          f'while the unboosted TT itself changes by {np.max(np.abs(C01[selr, 0] / C00[selr, 0] - 1)):.1e}')
    P(f"   converged to {worst_r:.1e}: {'yes' if worst_r < 1e-3 else 'NO'}")
    P('')
    P(f'Run time {time.time() - T0:.0f} s.')
    with open(os.path.join(HERE, 'peaks_solver-results.txt'), 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
