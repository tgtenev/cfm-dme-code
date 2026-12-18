r"""The two lightest GAMA group bins, L1 and M1, as bodies below the mass threshold under the rule of gathered mass.

What it computes. Below the mass threshold the rule gives a system neither a dark mass at a multiple of its baryons
nor the law on all its baryons. It is a body: its gathered mass is its baryons less a uniform loss inside its binding
radius (Paper II's Eq. (7)), boosted with the drive on that mass's own field in the web's ambient field, and the boost
ends at the binding radius. Round it the dark sessile mass under its cap and the baryons in the cosmic proportion to
it stand unboosted, as round an isolated lens (Paper II §3.2). For each bin, on the radial grid of the stacks
(galaxies.R_GRID):
- the baryons, stars and hot gas to r_200c, as dark_mass_proportion.py takes them (groups_common.baryons);
- the surroundings, as round a lens of the bin's halo mass M_200c (law_common.standard_pattern_mass at redshift 0.2):
  the dark sessile mass under its cap, f1h + f2h, and the baryons in the cosmic proportion to it, f2h f_b / ((1 - f_b)
  A), unboosted;
- for each of the 41 quantiles of a Maxwell distribution of the ambient field, with its median at the web's own field
  at redshift 0.2, 4.05e-5 a_MOND (Paper II §3.1): the binding radius r_e of the boosted baryons with the surroundings
  (binding.binding_radius at the bin's redshift), the gathered mass max(M_b(<r) - M_b(r_200c) min(1, (r/r_e)^3), 0)
  and its field boosted by the law in that ambient field (law_common.internal_boost_unboosted_external), averaged over
  the quantiles;
- the excess surface density at the stack's 12 radii through the stack's conversion (law_common.esd_from_mass), and
  chi2 with the stack's errors, with the surroundings as above (the rule's profile) and, for comparison, with the
  surroundings replaced by the stack's standard two-halo term, as the dark mass at 6.6 and the law on all the
  baryons take it.
The dark mass at 6.6 times the baryons in the shape of the bin's fitted halo continued beyond r_200c and the law on
all the baryons with no dark mass are recomputed alongside as known answers (dark_mass_proportion-results.txt).

It supports Paper II §5.1: the two bins as bodies under the rule, with their boost ended at binding radii of 4.9 and
4.7 Mpc, fit at 16.0 and 14.8 on 12 points each, against 14.7 and 14.4 for the law on all their baryons and 4.5 and
8.6 for a dark mass at 6.6 times their baryons; L1 has M_200c of 1.07e13 and M1 of 7.4e12 solar masses.

Inputs: groups-clusters/group_stack-figdata.json.
Output: groups-clusters/light_groups-results.txt, also printed.
Command, from the repository root (about 1.5 min):
    python -I -B groups-clusters/light_groups.py data
Needs numpy, scipy and camb.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dark_mass_proportion as dmp  # noqa: E402
from scipy.stats import maxwell  # noqa: E402

np, lc, gal, gs = dmp.np, dmp.lc, dmp.gal, dmp.gs
bnd = gs.bnd
OUT = os.path.join(HERE, 'light_groups-results.txt')
E_WEB = 4.05e-5                     # the web's own ambient field at redshift 0.2, units of a_MOND = 1.2e-10 m/s^2
NSHARE = 41
KNOWN = {'L1': (4.5, 14.7), 'M1': (8.6, 14.4)}     # the dark mass at 6.6, the law on all the baryons


def main():
    L = []

    def P(s=''):
        L.append(s)
        print(s, flush=True)

    P('The two lightest GAMA group bins as bodies below the mass threshold under the rule (light_groups.py)')
    P(lc.banner())
    P(f'setup: {lc.bg.label()}; the drive on the field of gathered mass, its median ambient field {E_WEB:g} of 1.2e-10 m/s^2, '
      f'a Maxwell distribution over {NSHARE} quantiles')
    gr = dmp.load_groups()
    r = gal.R_GRID
    rm = r * lc.MPC
    lp = lc.LinearPower(gal.Z_LENS)
    scales = maxwell.ppf((np.arange(NSHARE) + 0.5) / NSHARE) / maxwell.ppf(0.5)

    def boosted(M, e):
        gN = lc.G * M * lc.MSUN / rm ** 2
        return lc.internal_boost_unboosted_external(gN, e) * rm ** 2 / lc.G / lc.MSUN

    for bname in ('L1', 'M1'):
        m = gr['models'][bname]
        b, halo = gs.halo_dict(m['M200m_single'], m['z'], m['Mc'], bname, m['Mstar_tot'])
        R, d, err, two = (np.array(m[k], float) for k in ('R', 'esd', 'err', 'esd_standard_two'))
        Mb = gs.grp.baryons(b, fgas=1.0, fstar=1.0, trunc='r200c')['M']
        Mtot = float(np.interp(b['r200c'], r, Mb))
        z = float(m['z'])
        # the known answers: the dark mass at 6.6 times the baryons in the shape of the fitted halo, continued beyond
        # r_200c, and the law on all the baryons, each with the stack's standard two-halo term
        Mn = np.asarray(halo.mass(r), float)
        dark66 = 6.6 * Mn / float(np.interp(b['r200c'], r, Mn)) * Mtot
        chi = lambda M, add: float(np.sum(((d - (lc.esd_from_mass(R, r, M) / 1e12 + add)) / err) ** 2))
        c66 = chi(Mb + dark66, two)
        claw = chi(dmp.total_mass(r, Mb, np.zeros_like(r), 'on'), two)
        assert abs(c66 - KNOWN[bname][0]) < 0.06 and abs(claw - KNOWN[bname][1]) < 0.06, (bname, c66, claw)
        # the surroundings of a body of the bin's halo mass, as round a lens
        f1h, f2h, _ = lc.standard_pattern_mass(r, b['M200c'], gal.Z_LENS, lp, f2h=1.0)
        b2h = f2h * lc.FB / ((1.0 - lc.FB) * lc.A_PATTERN)
        surr = f1h + f2h + b2h
        own, radii = np.zeros_like(r), []
        for sc in scales:
            e = E_WEB * sc * lc.A_MOND
            M0 = boosted(Mb, e)
            re_ = bnd.binding_radius(r, M0 + surr, 'H0', z)
            dep = Mtot * np.minimum(1.0, (r / re_) ** 3)
            own += boosted(np.maximum(Mb - dep, 0.0), e)
            radii.append(re_)
        own /= NSHARE
        re_med = float(np.median(radii))
        c_rule = chi(own + surr, 0.0)
        c_rule_two = chi(own, two)
        c_noloss = chi(boosted(Mb, E_WEB * lc.A_MOND) + surr, 0.0)
        P('')
        P(f'{bname}: redshift {z:.3f}, M_500c {b["M500c"]:.3g} and M_200c {b["M200c"]:.3g} solar masses, baryons within r_200c '
          f'({b["r200c"]:.2f} Mpc) {Mtot:.3g}; the median binding radius {re_med:.2f} Mpc')
        P(f'   surroundings inside 0.3, 1 and 3 Mpc: ' + ', '.join(f'{float(np.interp(x, r, surr)) / Mtot:.1f}' for x in (0.3, 1.0, 3.0))
          + ' times the bin\'s baryons')
        P(f'   chi2 on the 12 points:')
        P(f'      the rule\'s body: the gathered mass boosted, ended at the binding radius, the surroundings unboosted   {c_rule:6.1f}')
        P(f'      the same body with the stack\'s standard two-halo term in place of the surroundings                    {c_rule_two:6.1f}')
        P(f'      the baryons boosted with no loss and no end, the surroundings unboosted                                {c_noloss:6.1f}')
        P(f'      a dark mass at 6.6 times the baryons in the fitted halo\'s shape, unboosted                             {c66:6.1f}')
        P(f'      the law on all the baryons, no dark mass                                                               {claw:6.1f}')
        bands = []
        for lo, hi in ((0.1, 0.3), (0.3, 1.0), (1.0, 3.0)):
            sel = (R >= lo) & (R < hi)
            mod = lc.esd_from_mass(R, r, own + surr) / 1e12
            w = 1.0 / err[sel] ** 2
            bands.append(f'{float(np.sum(w * mod[sel] * d[sel]) / np.sum(w * d[sel] ** 2)):.2f}')
        P(f'   the rule\'s body over the data in the bands 0.1 to 0.3, 0.3 to 1 and 1 to 3 Mpc: {", ".join(bands)}')
    P('')
    P('Known answers returned: the dark mass at 6.6 gives 4.5 for L1 and 8.6 for M1, and the law on all the baryons 14.7 and 14.4,')
    P('as dark_mass_proportion-results.txt gives them.')
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
