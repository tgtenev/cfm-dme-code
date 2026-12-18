r"""The 21 RC100 disks that the standard stellar-to-halo relation places above the mass threshold.

What it computes. The tests of the law at high redshift (Paper I §5.3, frozen_scale.py) keep all 100 disks of Nestor
Shachar et al. (2023), since RC100's own halo masses place every disk below the mass threshold of 10^13 solar masses.
The relation of Moster et al. (2013) places 21 of them above it (5 of the 33 at z <= 1.2 and 16 of the 67 beyond).
Under the rule of gathered mass a system above the threshold holds dark mass at 6.6 times its baryons in the shape of a
standard halo, unboosted (Paper II §5.1), and its central galaxy keeps the boost of its gathered mass with the dark
mass's field out of its drive. If the 21 disks are such systems, the dark mass adds its field at the effective radius
to the law's. This script gives how much, and what the measured kinematics say.

The model. At the effective radius R_e the measured circular velocity V_c sets the total field g = V_c^2 / R_e. A halo
field g_h = G M_h(<R_e) / R_e^2 is a share f_h = g_h / g of it. The law acts on the rest, the field of the gathered
mass, so the baryons' field is g_N = mu((g - g_h) / a0) (g - g_h), and the baryons' predicted share of the squared
velocity is
    s = mu(X (1 - f_h)) (1 - f_h),    X = g / a0,
with f_h = 0 for a body below the threshold, the law of the tests of Paper I §5.3. The residual of a disk is
    rho = log10(V_b^2 / V_c^2) - log10 s,
with the three forms of V_b^2 and the errors of frozen_scale.py. The standard model's own reading, the same halo with
no boost, has s = 1 - f_h.

The halo. The dark mass of a system above the threshold, 6.6 times its baryons, in the shape of a Navarro-Frenk-White
halo with the concentration of Duffy et al. (2008): its mass within r_200c is 6.6/7.6 of the halo mass M_200c that
the relation of Moster et al. gives the disk's stars, so that the system's total within r_200c is that halo mass.
The standard model's halo holds (1 - f_b) M_200c, 0.844 of it, so the two differ by 3 percent. For comparison the same
is computed at RC100's own tabulated halo masses (logMvir, taken as M_200c).

It supports Paper II §5.1: RC100's own halo masses of 10^11.35 to 10^12.8 solar masses; the 21 disks that the
relation of Moster et al. places above the threshold, at 10^13.0 to 10^15.7 solar masses; a standard halo at those
masses supplying more than half of the squared circular velocity at the effective radius in 13 of the 21 and more
than all of it in 4; RC100's median dark fraction of 0.16 for them; and the law on the 21 at chi2 = 26.2, 1.25 per
disk, against 1.65 per disk for the other 79.

Known answers. With f_h = 0 the 21 disks' chi2 and the 79 disks' chi2 sum to those of all 100 in
frozen_scale-results.txt (156.2, 65.4 and 65.8 for the three forms), and the 79 return the 130.0, 55.3 and 57.5 of
frozen_scale_below_threshold-results.txt.

Inputs, under the data folder given as the first argument (default data/ at the repository root):
    nestorshachar2023-rc100-journal-tables-2026-11-07/tableB1_as_pasted.tsv   (read by disks_high_z.py)
Output: high-redshift/disks_above_threshold-results.txt, also printed.
Command, from the repository root (a few seconds):
    python -I -B high-redshift/disks_above_threshold.py data
Needs numpy and scipy.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
sys.stdout.reconfigure(encoding='utf-8')
import frozen_scale as fs  # noqa: E402
import law_common as lc  # noqa: E402
import runs  # noqa: E402

TH = 1e13
DARK_SHARE = 6.6 / 7.6            # the system's dark mass within r_200c over its total there
G_KPC = 4.30091e-6                # G in kpc (km/s)^2 per solar mass
OUT = os.path.join(HERE, 'disks_above_threshold-results.txt')
KNOWN_ALL = (156.2, 65.4, 65.8)
KNOWN_BELOW = (130.0, 55.3, 57.5)


def halo_share(M200, z, Re, Vc):
    """The share of the squared circular velocity at R_e that the system's dark mass supplies."""
    out = np.zeros(M200.size)
    for i, (m, zz, re_, vc) in enumerate(zip(M200, z, Re, Vc)):
        r200, c, _ = lc.nfw_params(m, zz)
        Mh = DARK_SHARE * float(lc.nfw_mass(re_ / 1000.0, m, r200, c))
        out[i] = G_KPC * Mh / (re_ * vc * vc)
    return out


def main():
    data = runs.data_folder(sys.argv)
    g, forms = fs.load(data)
    rows = fs.hd.parse_rc100_journal()
    z = g['z']
    mstar = np.array([10 ** r['logMstar'] for r in rows])
    m_moster = np.array([lc.moster_halo(ms, zz) for ms, zz in zip(mstar, z)])
    m_rc100 = np.array([10 ** r['logMvir'] for r in rows])
    above = m_moster >= TH
    below = ~above
    f_moster = halo_share(m_moster, z, g['Re'], g['Vc'])
    f_rc100 = halo_share(m_rc100, z, g['Re'], g['Vc'])
    L = []

    def P(s=''):
        L.append(s)
        print(s, flush=True)

    P('The RC100 disks that the relation of Moster et al. (2013) places above the mass threshold (disks_above_threshold.py)')
    P(f'above 10^13 solar masses: {int(above.sum())} of 100 disks; at z <= 1.2 {int((above & (z <= 1.2)).sum())} of {int((z <= 1.2).sum())}, '
      f'beyond {int((above & (z > 1.2)).sum())} of {int((z > 1.2).sum())}')
    P(f'their halo masses by Moster et al.: 10^{np.log10(m_moster[above].min()):.2f} to 10^{np.log10(m_moster[above].max()):.2f}, median 10^{np.median(np.log10(m_moster[above])):.2f}; '
      f'by RC100: 10^{np.log10(m_rc100[above].min()):.2f} to 10^{np.log10(m_rc100[above].max()):.2f}, median 10^{np.median(np.log10(m_rc100[above])):.2f}')
    P(f'their redshifts {z[above].min():.2f} to {z[above].max():.2f}; effective radii {g["Re"][above].min():.1f} to {g["Re"][above].max():.1f} kpc; '
      f'circular velocities at R_e {g["Vc"][above].min():.0f} to {g["Vc"][above].max():.0f} km/s')
    P(f'RC100\'s own dark fraction at R_e for these disks: median {np.median(g["fDM"][above]):.2f}, range {g["fDM"][above].min():.2f} to {g["fDM"][above].max():.2f}; '
      f'for the other 79 median {np.median(g["fDM"][below]):.2f}')
    P('')
    P(f'The share of the squared circular velocity at R_e that a system\'s dark mass would supply, 6.6/7.6 of the halo mass in the')
    P('shape of a Navarro-Frenk-White halo with the concentration of Duffy et al. (2008):')
    P(f'   at the halo masses of Moster et al., the 21 disks: median {np.median(f_moster[above]):.2f}, range {f_moster[above].min():.2f} to {f_moster[above].max():.2f}')
    P(f'      of them more than half in {int((f_moster[above] > 0.5).sum())} and more than all of it in {int((f_moster[above] > 1.0).sum())}'
      f' (RC100\'s own halo masses over all 100 disks: 10^{np.log10(m_rc100).min():.2f} to 10^{np.log10(m_rc100).max():.2f})')
    P(f'   at RC100\'s own halo masses, the same disks:      median {np.median(f_rc100[above]):.2f}, range {f_rc100[above].min():.2f} to {f_rc100[above].max():.2f}')
    P(f'   at the halo masses of Moster et al., the other 79: median {np.median(f_moster[below]):.2f}')
    P('')
    for k, (lab, (y, sig)) in enumerate(forms.items()):
        P(f'V_b^2 from {lab}')
        X = g['X']

        def chi(sel, f, boost=True):
            s = fs.mu(X[sel] * (1.0 - f[sel])) * (1.0 - f[sel]) if boost else (1.0 - f[sel])
            r = y[sel] - np.log10(np.clip(s, 1e-6, None))
            return float(np.sum(r ** 2 / sig[sel] ** 2)), float(np.mean(r))

        zero = np.zeros(100)
        c_all, _ = chi(np.ones(100, bool), zero)
        c_ab, m_ab = chi(above, zero)
        c_be, m_be = chi(below, zero)
        assert abs(c_all - KNOWN_ALL[k]) < 0.06 and abs(c_be - KNOWN_BELOW[k]) < 0.06, (lab, c_all, c_be)
        assert abs(c_ab + c_be - c_all) < 1e-6
        c_rule, m_rule = chi(above, f_moster)
        c_rule_rc, m_rule_rc = chi(above, f_rc100)
        c_std, m_std = chi(above, f_moster, boost=False)
        c_std_rc, m_std_rc = chi(above, f_rc100, boost=False)
        n_ab, n_be = int(above.sum()), int(below.sum())
        P(f'   the law, every disk a body below the threshold: the 21 above give chi2 {c_ab:6.1f} ({c_ab / n_ab:.2f} per disk), mean rho {m_ab:+.3f} dex;'
          f' the 79 below {c_be:6.1f} ({c_be / n_be:.2f} per disk), mean rho {m_be:+.3f} dex')
        P(f'   the 21 as systems above the threshold, the law on the gathered mass and the dark mass unboosted:')
        P(f'       halo masses of Moster et al.  chi2 {c_rule:6.1f}, mean rho {m_rule:+.3f} dex, against the law alone by {c_rule - c_ab:+.1f}')
        P(f'       RC100\'s halo masses          chi2 {c_rule_rc:6.1f}, mean rho {m_rule_rc:+.3f} dex, against the law alone by {c_rule_rc - c_ab:+.1f}')
        P(f'   the standard model\'s halo with no boost, for reference:')
        P(f'       halo masses of Moster et al.  chi2 {c_std:6.1f}, mean rho {m_std:+.3f} dex')
        P(f'       RC100\'s halo masses          chi2 {c_std_rc:6.1f}, mean rho {m_std_rc:+.3f} dex')
        P('')
    P('Known answers returned: with no halo the 21 and the 79 sum to the chi2 of all 100 of frozen_scale-results.txt, and the 79 return')
    P('frozen_scale_below_threshold-results.txt.')
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
