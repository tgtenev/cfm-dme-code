r"""The shear of the web's model of record with dark sessile mass held at the density of turnaround round each body.

The question. Paper II §6.2 sets aside a third candidate for the mass round a galaxy: dark sessile mass held at the
density of turnaround in a sphere to twice the virial radius round each body below the mass threshold, holding half
or all of the region's dark mass. The computed model leaves it out; this script gives its cost to the KiDS-1000 shear
on the model of record of §4.2.

The model of record. The run web-model of web_model.py: the bodies below 10^13 solar masses hold the boosted field of
their gathered mass to the binding radius under the rule's drive, on the grid of ambient fields extended to 1e-5
a_MOND; the systems above hold 7.6 times their baryons in the standard halo's shape, with no boost; the baryons
outside bodies follow the capped pattern. It gives the shear's chi2 of 420.9 on 225 points at the Planck amplitude and
279.5 at the fitted amplitude.

The spheres. Every body below the threshold gains a uniform sphere of dark sessile mass to s = 2 times its r_200c,
holding q of the region's dark mass, M_c = (1 - f_b) q M_200c, never boosted, and its mass is taken out of the smooth
pattern at every wavenumber,
    two-halo amplitude added:   F_sph(k) = sum_law n b M_c [u_sph(k) - A X(k)] / rho_m,
    one-halo term:              Q(k)     = sum_law n [u_eff(k) + M_c u_sph(k)]^2 / rho_m^2 + Q_std(k),
with u_sph(k) = 3 (sin x - x cos x) / x^3, x = k s r_200c, u_eff the body's own profile of the run, X the transfer of
the cap and Q_std the systems' part of the run's tables. Under the rule's drive dark sessile mass stays out of the
drive, so the spheres lens and leave the ambient field alone: the power is computed at the run's stored fixed point.
The chi2 at the best amplitude is the minimum of the parabola chi2(a) = (d - a v) W (d - a v), computed exactly from
the model's shear vector v, as in shear_fitted_amplitude.py.

It supports Paper II §6.2: the spheres raise the shear's chi2 by 42 to 98, or 4.5 to 10.1 with the amplitude fitted,
as half to all of that mass.

Known answers. With q = 0 the one-halo table of the spheres returns the run's table to 1e-9 (relative), and the power
returns the run's six stored statistics, the shear's chi2 of 420.9, and 279.5 at the fitted amplitude.

Inputs: the run web-model (stages 1 to 5); under the data folder given as the first argument (default data/ at the
repository root) those of samples.Web (planck2018-lensing/, act-dr6/v1.2/, kids1000/xipm_k1000.fits).
Output: web/web_turnaround_halos-results.txt; nothing is written into the run folder.
Command, from the repository root (about a minute):
    python -I -B web/web_turnaround_halos.py data
Needs numpy, scipy, astropy and camb.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = 'web-model'
VAR = 'gal13:none'                                   # the model of record's reading: no boost in the systems
THR, S = 13.0, 2.0
QS = (0.0, 0.5, 1.0)
OUTFILE = os.path.join(HERE, 'web_turnaround_halos-results.txt')
os.environ['RUN_NAME'] = RUN
sys.path.insert(0, HERE)
import web_bodies as wb  # noqa: E402
import samples as smp  # noqa: E402

np, lc, hm = wb.np, wb.lc, wb.hm
CAP_TRANSFER = lc.pattern_transfer                   # the transfer of the cap, for the dark sessile mass that the spheres take out
wb.capped_baryons()
STATE = dict(q=0.0)


class ModelT(hm.Model):
    """The run's model with, when STATE['q'] > 0, the spheres round the bodies below the threshold."""

    def __init__(self):
        super().__init__()
        self.s2 = hm.load_npz(hm.ck_path(2))
        self.sph = {}

    def spheres(self, q):
        if q in self.sph:
            return self.sph[q]
        s1, s2 = self.s1, self.s2
        w = hm.mass_weights()
        law = hm.LOGM < THR - 1e-9
        M = 10 ** hm.LOGM
        Mc = hm.FF * q * M
        im = hm.MODES.index(VAR.split(':')[1])
        nz, ne, nk = hm.ZTAB.size, hm.EGRID.size, hm.KTAB.size
        S1, s0, Qe = np.zeros((nz, nk)), np.zeros(nz), np.zeros((nz, ne, nk))
        share = np.zeros(nz)
        worst = 0.0
        g = self.tab['200c'][f'gal{THR:g}']
        for iz, z in enumerate(hm.ZTAB):
            kp = hm.KTAB * hm.H * (1.0 + z)
            x = np.outer(S * s1['r200'][iz], kp)
            usph = np.where(x < 1e-3, 1.0 - x * x / 10.0, 3.0 * (np.sin(x) - x * np.cos(x)) / np.maximum(x, 1e-30) ** 3)
            n, b = s1['n_t08'][iz], s1['bias'][iz]
            S1[iz] = (w * law * n * b * Mc * hm.H) @ usph / hm.RHO_M
            s0[iz] = float(np.sum(w * law * n * b * Mc * hm.H)) / hm.RHO_M
            share[iz] = float(np.sum(w * law * n * Mc * hm.H)) / (hm.FF * hm.RHO_M)
            u = s2['u'][im, iz]
            Q0 = np.einsum('m,emk->ek', w * law * n, (u * hm.H) ** 2) / hm.RHO_M ** 2
            worst = max(worst, float(np.max(np.abs(Q0 / np.maximum(g['Qe'][im, iz], 1e-300) - 1.0))))
            Qe[iz] = np.einsum('m,emk->ek', w * law * n, ((u + (Mc[:, None] * usph)[None]) * hm.H) ** 2) / hm.RHO_M ** 2
        self.sph[q] = dict(S1=S1, s0=s0, Qe=Qe, share=share, check=worst, Q0std=g['Q0'])
        return self.sph[q]

    def ratio_tab(self, var, iz, e, A):
        if STATE['q'] == 0.0:
            return super().ratio_tab(var, iz, e, A)
        p = self.parse(var)
        ee = e * p['escale']
        F, Q = self.parts(p['core'], p['tabset'], iz, ee)
        comp = hm.FB + hm.FF * A * hm.lc.pattern_transfer(hm.KTAB, hm.ZTAB[iz])
        t = self.spheres(STATE['q'])
        X = CAP_TRANSFER(hm.KTAB, hm.ZTAB[iz])
        F = F + t['S1'][iz] - A * X * t['s0'][iz]
        j, tt = self._ej(ee)
        Qe = np.exp((1 - tt) * np.log(np.maximum(t['Qe'][iz, j], 1e-300)) + tt * np.log(np.maximum(t['Qe'][iz, j + 1], 1e-300)))
        Q = Qe + t['Q0std'][iz]
        Pl = self.Plin[iz]
        Phm = (comp + F) ** 2 * Pl + Q
        I2, Ss = self.std[p['tabset']]
        Pstd = I2[iz] ** 2 * Pl + Ss[iz]
        D = comp ** 2 * Pl + Pstd - Pl
        return Phm / D, False


def exact(web, Ps):
    """The shear's chi2 at unit amplitude and at the best amplitude, as shear_fitted_amplitude.py computes it."""
    v = web.sm.vector(Ps)
    d, W = web.d, web.Cinv
    s, t, V = float(v @ W @ d), float(d @ W @ v), float(v @ W @ v)
    a = (s + t) / (2.0 * V)
    r, r1 = d - a * v, d - v
    return dict(a=a, best=float(r @ W @ r), chi1=float(r1 @ W @ r1))


def main():
    m = ModelT()
    web = smp.Web()
    wg = hm.WebGrid(web, m)
    s4, s5 = wb.load(hm.CK, 'stage4.json'), wb.load(hm.CK, 'stage5.json')
    key = f'{VAR}|{hm.KEY}'
    e = np.array(s4['fixed'][key]['e'])
    rec = s5['fixed'][key]
    L = ['The shear of the model of record with dark sessile mass at the density of turnaround round each body (web_turnaround_halos.py)',
         lc.banner(), f'setup: {lc.bg.label()}; {lc.pattern_label()}; the run {RUN}, its reading with no boost in the systems above the threshold,',
         'at its stored fixed point of the ambient field (the spheres stay out of the rule\'s drive); spheres to 2 r_200c round every body',
         'below 10^13 solar masses, holding q of the region\'s dark mass (1 - f_b) M_200c, their mass taken out of the smooth pattern.',
         'Model over data is the inverse of the fitted amplitude; chi2 at the Planck amplitude, then at the best amplitude of the shear.', '']
    rows = {}
    for q in QS:
        STATE['q'] = q
        if q > 0:
            t = m.spheres(q)
            L.append(f'  q = {q:g}: the spheres hold {t["share"][0]:.3f} of the dark sessile mass at z = 0 and {t["share"][hm.zi(1.0)]:.3f} at z = 1;'
                     f' the one-halo table without spheres returns the run\'s to {t["check"]:.1e} (relative)')
        Pc, Ps = wg.power(VAR, e, hm.A_REC)
        st = web.stats(Pc, Ps)
        x = exact(web, Ps)
        rows[q] = (st, x)
        if q == 0:
            dev = max(abs(st[k] - rec[k]) / abs(rec[k]) for k in ('pl_alpha', 'pl_chi2', 'act_alpha', 'act_chi2', 'sh_alpha', 'sh_chi2'))
            L.append(f'  known answer: with no sphere the six statistics return the run\'s stored ones to {dev:.1e} (relative)')
            assert dev < 1e-6, dev
    L.append('')
    L.append(f"  {'case':44s} {'Planck':>16s} {'ACT':>16s} {'shear':>18s}  shear at the best amplitude")
    for q in QS:
        st, x = rows[q]
        lab = 'no sphere, the model of record' if q == 0 else f'spheres holding {q:g} of the region\'s dark mass'
        L.append(f"  {lab:44s} {1 / st['pl_alpha']:6.3f} ({st['pl_chi2']:6.1f}) {1 / st['act_alpha']:6.3f} ({st['act_chi2']:6.1f})"
                 f" {1 / st['sh_alpha']:6.3f} ({st['sh_chi2']:7.1f})  {x['best']:7.1f} (model over data {1 / x['a']:.3f})")
    b = rows[0.0]
    L.append('')
    L.append('  the spheres\' cost to the shear, half and all of the region\'s dark mass: '
             + ', '.join(f"{rows[q][0]['sh_chi2'] - b[0]['sh_chi2']:+.1f}" for q in QS[1:]) + ' at the Planck amplitude, '
             + ', '.join(f"{rows[q][1]['best'] - b[1]['best']:+.1f}" for q in QS[1:]) + ' at the best amplitude')
    text = '\n'.join(L) + '\n'
    with open(OUTFILE, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
