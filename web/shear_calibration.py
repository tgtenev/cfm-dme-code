r"""The shear machinery of the web's tests at the Kilo-Degree Survey's own best fit.

The question. In the machinery of samples.Web the standard model at the Planck 2018 parameters lies at 1.47 times the
KiDS-1000 shear, at a chi2 of 342.4 on 225 points, with the intrinsic alignment off and no baryonic feedback. This
script calibrates that machinery at KiDS-1000's own best fit and gives the size of the nuisance terms.

What it computes.
  1. The checks: the standard model, and the readings of the run base (common/halo_model.py) with the law on the bodies
     below 10^13 solar masses ended at the binding radius, the capped pattern with standard halos on every body, the
     threshold at 10^12.5 solar masses, the pattern alone, the spread of the ambient fields and the two other
     constructions of the halo model, each solved to its fixed point of the ambient field here.
  2. The machinery at KiDS-1000's best fit for the correlation functions (Asgari et al. 2021, A&A 645, A104, Table A.2,
     column '2PCFs, best fit'): h = 0.666, omega_c = 0.079, omega_b = 0.019, n_s = 0.927, sigma_8 = 0.887 (A_s rescaled
     to give it), one neutrino of 0.06 eV, HMcode-2016 with A_bary = 2.816 and eta = 0.98 - 0.12 A_bary, the non-linear
     alignment model with A_IA = 0.387, on that cosmology's own distances. KiDS-1000 reports chi2 = 260.3 on the 225
     points there (its Table 3). The shifts of the redshift distributions enter as a sensitivity only, with both
     signs, since the table does not fix their convention here; the additive term delta_c is left out (-6e-7).
  3. The same nuisance terms at the Planck 2018 parameters: the standard model with the alignment on, with the
     feedback on, and with both.
  4. The readings of section 1 with the alignment on, the alignment's power taken as the reading's own effective power,
     and as a bracket for the feedback, each power times the ratio of HMcode-2016 with and without feedback.
For each case: the model over the data (the inverse of the fitted amplitude), chi2 at unit amplitude, and chi2 with
the amplitude free, which measures the shape alone.

It supports Paper II Appendix A and §4.2: at KiDS-1000's best fit, with its feedback, alignment and shifts of the
redshift distributions, the machinery returns 260.2 on the 225 points, where the survey reports 260.3, with the model
4 percent above the data; with the survey's alignment the standard model at the Planck 2018 parameters stands at 1.43
times the data, and the survey's feedback lowers it to 1.40.

Inputs: the run base (stages 1 to 4); under the data folder given as the first argument (default data/ at the
repository root) those of samples.Web (planck2018-lensing/, act-dr6/v1.2/, kids1000/xipm_k1000.fits).
Output: web/shear_calibration-results.txt.
Command, from the repository root (a few minutes, most of it the CAMB runs):
    python -I -B web/shear_calibration.py data
Needs numpy, scipy, astropy and camb.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['RUN_NAME'] = 'base'
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
import numpy as np  # noqa: E402
import camb  # noqa: E402
import law_common as lc  # noqa: E402
import halo_model as hm  # noqa: E402
import samples as smp  # noqa: E402
import lensing_common as lens  # noqa: E402
import runs  # noqa: E402

OUTFILE = os.path.join(HERE, 'shear_calibration-results.txt')

KIDS = dict(H0=66.6, ombh2=0.019, omch2=0.079, mnu=0.06, ns=0.927, As=4.300e-9, sigma8=0.887, A_IA=0.387, A_bary=2.816,
            dz=(0.002, 0.009, -0.018, -0.014, 0.007), S8=0.764, chi2=260.3)
P18 = dict(H0=lens.P18['H0'], ombh2=lens.P18['ombh2'], omch2=lens.P18['omch2'], mnu=lens.P18['mnu'], ns=lens.P18['ns'],
           As=math.exp(lens.P18['ln10As']) * 1e-10)


def template(cos, halofit, Abary=None, zs=None, kmax=100.0):
    """A CAMB run with the interface of lens.Template, at the parameters cos."""
    t = lens.Template.__new__(lens.Template)
    zs = lens.default_z_shear() if zs is None else zs
    pars = camb.set_params(H0=cos['H0'], ombh2=cos['ombh2'], omch2=cos['omch2'], mnu=cos['mnu'], omk=0.0, tau=0.0544,
                           As=cos['As'], ns=cos['ns'], WantCls=False, lmax=4000, lens_potential_accuracy=0)
    kw = dict(halofit_version=halofit)
    if Abary is not None:
        kw['HMCode_A_baryon'] = Abary
        kw['HMCode_eta_baryon'] = 0.98 - 0.12 * Abary
    pars.NonLinearModel.set_params(**kw)
    pars.set_matter_power(redshifts=np.sort(np.asarray(zs))[::-1], kmax=kmax, nonlinear=True)
    t.pars = pars
    t.res = camb.get_results(pars)
    t.PK = t.res.get_matter_power_interpolator(nonlinear=True, var1='delta_tot', var2='delta_tot', hubble_units=True,
                                               k_hunit=True, extrap_kmax=1e4)
    t.PL = t.res.get_matter_power_interpolator(nonlinear=False, var1='delta_tot', var2='delta_tot', hubble_units=True,
                                               k_hunit=True, extrap_kmax=1e4)
    t.sigma8 = float(t.res.get_sigma8_0())
    t.h = pars.H0 / 100.0
    t.om = (pars.ombh2 + pars.omch2 + pars.omnuh2) / t.h ** 2
    t.zmax = float(np.max(zs))
    return t


def shifted(sd, dz, sign):
    """The shear data with each bin's redshift distribution moved by sign * dz_i."""
    out = dict(sd)
    z = sd['zmid']
    out['nzs'] = [np.interp(z - sign * d, z, n, left=0.0, right=0.0) for n, d in zip(sd['nzs'], dz)]
    return out


def main():
    L = []

    def P(s=''):
        L.append(s)
        print(s, flush=True)

    P("The shear machinery of the web's tests at KiDS-1000's own best fit (shear_calibration.py)")
    P(lc.banner())
    P(f"setup: {lc.bg.label()}; {lc.pattern_label()}; the stages read from {os.path.relpath(hm.CK, runs.ROOT).replace(os.sep, '/')}")
    web = smp.Web()
    sd, Cinv, d = web.sm.sd, web.Cinv, web.d
    dCd = float(d @ Cinv @ d)

    def stat(v):
        a = float((v @ Cinv @ d) / (v @ Cinv @ v))
        r = d - v
        return 1.0 / a, float(r @ Cinv @ r), dCd - float(v @ Cinv @ d) ** 2 / float(v @ Cinv @ v)

    def row(lab, v):
        s = stat(v)
        P(f'  {lab:92s} {s[0]:6.3f}   {s[1]:8.1f}   {s[2]:8.1f}')
        return s

    HEAD = f"  {'case':92s} model/data  chi2 at 1   chi2, amplitude free"
    # ------------------------------------------------------------------ 1. the checks
    m = hm.Model()
    with open(hm.ck_path(4, 'json'), encoding='utf-8') as f:
        R = json.load(f)['R']
    wg = hm.WebGrid(web, m)
    A_RUN = lc.A_PATTERN
    growth = web.tpl.growth(web.sm.z)
    om = web.sm.geom.om
    P(f'\n1. The checks against the run base (intrinsic alignment off; the amplitude of the pattern {A_RUN:g}); the 225 points alone give d C^-1 d = {dCd:.1f}')
    P(HEAD)
    row('the standard model, HMcode-2020 without feedback, Planck 2018 parameters', web.sm.vector(web.Ps))
    models = {}
    for var, lab in (('gal13:point-wise', 'the run base: the law below 10^13 Msun ended at the binding radius'),
                     ('std-bodies', 'the capped pattern with standard halos on every body'),
                     ('gal12.5:point-wise', 'the model with the threshold at 10^12.5 Msun'),
                     ('faults', 'the capped pattern alone, no bodies'),
                     ('spread:gal13:point-wise', 'the model with the ambient fields spread (Maxwell)'),
                     ('lit:gal13:point-wise', "the model in the ratio to the standard halo model's power"),
                     ('lit:std-bodies', "standard halos on every body in the ratio to the standard halo model's power"),
                     ('m200:gal13:point-wise', 'the model in the direct construction at 200 times the mean density'),
                     ('m200:std-bodies', 'standard halos on every body in the direct construction')):
        try:
            fp = m.fixed_point(var, A_RUN, R)
            _, Ps = wg.power(var, fp['e'], A_RUN)
        except Exception as exc:  # noqa: BLE001
            P(f'  {lab}: not available ({type(exc).__name__}: {exc})')
            continue
        models[var] = (lab, Ps)
        row(lab, web.sm.vector(Ps))

    # ------------------------------------------------------------------ 2. KiDS-1000's own best fit
    P(f"\n2. The machinery at KiDS-1000's best fit for the correlation functions (S_8 = {KIDS['S8']}; KiDS-1000 reports chi2 = {KIDS['chi2']} there)")
    cos = dict(KIDS)
    t0 = template(cos, 'mead2016', Abary=KIDS['A_bary'])
    cos['As'] = KIDS['As'] * (KIDS['sigma8'] / t0.sigma8) ** 2
    P(f"  the table's rounded parameters give sigma_8 = {t0.sigma8:.4f} at A_s = {KIDS['As']:.3e}; A_s is rescaled to {cos['As']:.3e} for sigma_8 = {KIDS['sigma8']}")
    tk = template(cos, 'mead2016', Abary=KIDS['A_bary'])
    P(f"  the run: sigma_8 = {tk.sigma8:.4f}, Omega_m = {tk.om:.4f}, S_8 = {tk.sigma8 * math.sqrt(tk.om / 0.3):.4f}")
    gk = lens.PlanckGeometry(tk)
    P(HEAD)

    def kids_case(lab, tpl, geom, A_ia, sdx=None):
        sm = lens.ShearModel(sd if sdx is None else sdx, geom)
        Ps, _ = sm.grid.arrays(tpl)
        v = sm.vector(Ps, P_ia=Ps, A_ia=A_ia, growth=tpl.growth(sm.z), om_ia=tpl.om) if A_ia else sm.vector(Ps)
        return row(lab, v)

    kids_case('KiDS best fit: feedback A_bary = 2.816, alignment A_IA = 0.387', tk, gk, KIDS['A_IA'])
    kids_case('the same with the alignment off', tk, gk, 0.0)
    for sign, name in ((1.0, 'moved by +dz'), (-1.0, 'moved by -dz')):
        kids_case(f'the same as the first row with the redshift distributions {name}', tk, gk, KIDS['A_IA'], shifted(sd, KIDS['dz'], sign))
    tk0 = template(cos, 'mead2016', Abary=3.13)
    kids_case('KiDS cosmology without feedback (A_bary = 3.13), alignment on', tk0, lens.PlanckGeometry(tk0), KIDS['A_IA'])
    tk20 = template(cos, 'mead2020')
    kids_case('KiDS cosmology with HMcode-2020 without feedback, alignment on', tk20, lens.PlanckGeometry(tk20), KIDS['A_IA'])
    kids_case('KiDS cosmology with HMcode-2020 without feedback, alignment off', tk20, lens.PlanckGeometry(tk20), 0.0)

    # ------------------------------------------------------------------ 3. the Planck 2018 parameters with the nuisance terms
    P('\n3. The standard model at the Planck 2018 parameters with the nuisance terms of KiDS-1000, on the distances of the run')
    P(HEAD)
    geom = web.sm.geom
    row('HMcode-2020 without feedback, alignment off (the run)', web.sm.vector(web.Ps))
    row(f"HMcode-2020 without feedback, alignment A_IA = {KIDS['A_IA']}", web.sm.vector(web.Ps, P_ia=web.Ps, A_ia=KIDS['A_IA'], growth=growth, om_ia=om))
    tp16 = template(P18, 'mead2016', Abary=KIDS['A_bary'], zs=lens.default_z_shear())
    Ps16, _ = web.sm.grid.arrays(tp16)
    g16 = tp16.growth(web.sm.z)
    row(f"HMcode-2016 with feedback A_bary = {KIDS['A_bary']}, alignment off", web.sm.vector(Ps16))
    s_ref = row(f"HMcode-2016 with feedback A_bary = {KIDS['A_bary']}, alignment A_IA = {KIDS['A_IA']}",
                web.sm.vector(Ps16, P_ia=Ps16, A_ia=KIDS['A_IA'], growth=g16, om_ia=om))
    tp16d = template(P18, 'mead2016', Abary=3.13, zs=lens.default_z_shear())
    Ps16d, _ = web.sm.grid.arrays(tp16d)
    row('HMcode-2016 without feedback (A_bary = 3.13), alignment off', web.sm.vector(Ps16d))
    for a_ia in (0.0, 1.0):
        if a_ia:
            row(f'HMcode-2020 without feedback, alignment A_IA = {a_ia:g}', web.sm.vector(web.Ps, P_ia=web.Ps, A_ia=a_ia, growth=growth, om_ia=om))

    # ------------------------------------------------------------------ 4. the readings of the run base with the alignment on
    P(f"\n4. The readings of the run base with the alignment on (A_IA = {KIDS['A_IA']}, the alignment's power the reading's own)")
    P(HEAD)
    res = {}
    s_std = stat(web.sm.vector(web.Ps, P_ia=web.Ps, A_ia=KIDS['A_IA'], growth=growth, om_ia=om))
    P(f"  {'the standard model, HMcode-2020 without feedback (from section 3)':92s} {s_std[0]:6.3f}   {s_std[1]:8.1f}   {s_std[2]:8.1f}")
    for var, (lab, Ps) in models.items():
        res[var] = row(lab, web.sm.vector(Ps, P_ia=Ps, A_ia=KIDS['A_IA'], growth=growth, om_ia=om))
    if 'gal13:point-wise' in res:
        P(f"\n  With the alignment on, the run base's model below the threshold lies {res['gal13:point-wise'][1] - s_std[1]:+.1f} in chi2 from the standard model at unit amplitude"
          f" and {res['gal13:point-wise'][2] - s_std[2]:+.1f} with the amplitude free.")
    # the feedback acts on the standard halos' small scales; as a bracket, the model's power times the feedback's ratio
    ratio = Ps16 / np.maximum(Ps16d, 1e-300)
    P('\n  As a bracket for the feedback, each power times the ratio of HMcode-2016 with and without feedback at the Planck 2018 parameters:')
    P(HEAD)
    row('the standard model (HMcode-2020) times the ratio, alignment on',
        web.sm.vector(web.Ps * ratio, P_ia=web.Ps * ratio, A_ia=KIDS['A_IA'], growth=growth, om_ia=om))
    for var, (lab, Ps) in models.items():
        if var in ('gal13:point-wise', 'std-bodies', 'gal12.5:point-wise'):
            row(lab + ', times the ratio', web.sm.vector(Ps * ratio, P_ia=Ps * ratio, A_ia=KIDS['A_IA'], growth=growth, om_ia=om))
    with open(OUTFILE, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
