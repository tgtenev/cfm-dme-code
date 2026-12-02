"""The law against the dark-matter fractions and the circular velocities of disks at redshift 0.5 to 2.5.

RESULTS SUPPORTED
  Paper I, Sect. 4.3 and Tables 2 and 5: the dark-matter fractions within the effective radius lie 0.07 to 0.08 above
  the law's in the 33 RC100 disks at redshift 0.6 to 1.2, at 2.6 to 3.5 standard errors, and 0.05 to 0.08 above in the
  67 beyond, at 2.6 to 4.6 (part 1, the three forms of the baryons); the Tully-Fisher velocities of the KMOS3D survey
  at redshift 0.9 lie 0.07 to 0.09 dex above the law's (part 3, thin and thick disk); in the disks of the MSA-3D survey
  the excess of the fraction is 0.20 +- 0.03 against that paper's decomposition (part 2, 0.203 in the golden sample
  and 0.189 in the whole).

WHAT IT COMPUTES
  The law at the working pair (disks_high_z.py) at a disk's effective radius R_e, from the baryons' Newtonian field
  there. Three forms of the baryons' V_b^2(R_e): the RC100 baryonic mass and bulge fraction in a thin exponential disk
  with a bulge; the same in a thick disk; and the paper's own decomposition, V_b^2 = (1 - f_DM) V_c^2.
  Part 1, RC100 (Nestor Shachar et al. 2023, Table B1): per disk the measured f_DM minus the law's 1 - 1/nu, then the
  mean, its standard error (sample standard deviation over sqrt(N)) and their ratio, for z <= 1.2 and z > 1.2.
  Part 2, MSA-3D: the same in the paper's decomposition, for its golden sample and for all its disks.
  Part 3, KMOS3D: the 135 galaxies of Ubler et al. (2017) matched to the KMOS3D catalogue (Wisnioski et al. 2019) on
  redshift and stellar mass for their H-band radii; for the unambiguous matches at z < 1.1 the measured v_circ,max
  against the law's V at 2.2 R_d, R_d = R_e/1.68, with Ubler et al.'s baryonic mass and their bulge fraction of 0.11
  at z ~ 0.9, thin and thick disk: the mean of log V_obs - log V_law and its standard error.

INPUTS
  The data folder (default data), with the four tables that disks_high_z.py reads; data/README.md gives their sources.

OUTPUTS AND COMMANDS, from the repository root (about 1 min)
  python high-redshift/fractions_and_velocities.py data
  writes high-redshift/fractions_and_velocities-results.txt. Needs numpy, scipy and astropy.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import disks_high_z as hz  # noqa: E402

OUT = os.path.join(HERE, 'fractions_and_velocities-results.txt')
L = []


def P(s=''):
    L.append(s)
    print(s, flush=True)


def stats(r):
    r = np.asarray(r, float)
    n = r.size
    sc = float(np.std(r, ddof=1))
    sem = sc / math.sqrt(n)
    return n, float(np.mean(r)), sem, sc


def line(lab, r, unit=''):
    n, m, sem, sc = stats(r)
    P(f'  {lab:46s} N {n:3d}: mean {m:+.3f} +- {sem:.3f}{unit} ({m / sem:+.1f} standard errors), scatter {sc:.3f}')


def main():
    hz.DATA = sys.argv[1] if len(sys.argv) > 1 else 'data'
    P('The law against the dark-matter fractions and circular velocities of disks at redshift 0.5 to 2.5')
    P(f'law: free volume {hz.DELTA}, scale a0 = {hz.A0:.3e} m/s^2; offsets are measured minus the law\'s, with standard errors')
    P('')
    P('1. RC100: the dark-matter fraction within R_e, measured minus the law\'s 1 - 1/nu')
    rows = hz.parse_rc100_journal()
    for lo, hi, lab in ((0.0, 1.2, 'z 0.6 to 1.2'), (1.2, 9.0, 'z 1.2 to 2.5')):
        G = [d for d in rows if lo < d['z'] <= hi]
        P(f' {lab}')
        for model, name in (('thin', 'thin disk with a bulge'), ('thick', 'thick disk (q0 = 0.25) with a bulge')):
            r = []
            for d in G:
                BT = min(1.0, 10 ** (d['logMbulge'] - d['logMbar']))
                v2b = float(hz.vb2_model(model, d['logMbar'], BT, d['Re']))
                nu = float(hz.law_nu(v2b, d['Re']))
                r.append(d['fDM'] - (1.0 - 1.0 / nu))
            line(name, r)
        r = []
        for d in G:
            v2b0 = max((1.0 - d['fDM']) * d['Vc'] ** 2, 1e-6)
            nu0 = float(hz.law_nu(v2b0, d['Re']))
            r.append(d['fDM'] - (1.0 - 1.0 / nu0))
        line("the paper's decomposition", r)
    P('')
    P('2. MSA-3D: the dark-matter fraction within R_e in the paper\'s decomposition, measured minus the law\'s')
    ms = hz.parse_msa3d()
    for name, sel in (('golden sample', lambda d: d['sample'] == 'golden'), ('all disks', lambda d: True)):
        r = []
        for d in ms:
            if not sel(d):
                continue
            v2b0 = max((1.0 - d['fDM']) * d['Vc'] ** 2, 1e-6)
            nu0 = float(hz.law_nu(v2b0, d['Re']))
            r.append(d['fDM'] - (1.0 - 1.0 / nu0))
        line(name, r)
    P('')
    P('3. KMOS3D at z ~ 0.9: log v_circ,max measured minus the law\'s log V at 2.2 R_d, with the KMOS3D radii')
    ub = hz.parse_ubler()
    k3d = hz.parse_kmos3d()
    match = hz.match_ubler_kmos3d(ub, k3d)
    kby = {k['ID']: k for k in k3d}
    sel = []
    for u in ub:
        m = match.get(u['seq'])
        if u['z'] >= 1.1 or m is None or m['ambiguous']:
            continue
        k = kby[m['id']]
        if not math.isfinite(k['reh']) or k['reh'] <= 0:
            continue
        sel.append(dict(u, Re=k['reh'] * hz.kpc_per_arcsec(k['z'])))
    n09 = sum(1 for u in ub if u['z'] < 1.1)
    P(f'  matched without ambiguity and with a radius: {len(sel)} of the {n09} galaxies at z < 1.1;'
      f' median R_e {np.median([s["Re"] for s in sel]):.2f} kpc')
    BT = 0.11                                       # the bulge fraction of Ubler et al. at z ~ 0.9
    for model, name in (('thin', 'thin disk with a bulge'), ('thick', 'thick disk (q0 = 0.25) with a bulge')):
        r = []
        for s in sel:
            R22 = 2.2 * s['Re'] * hz.RD_OVER_RE
            v2b = float(hz.vb2_model(model, s['logMbar'], BT, s['Re'], R22))
            nu = float(hz.law_nu(v2b, R22))
            r.append(math.log10(s['Vc']) - math.log10(math.sqrt(nu * v2b)))
        line(name, r, ' dex')
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
