r"""The mass round a KiDS-1000 isolated lens inside its binding radius, and the stretch there, under each drive:
Paper II §§2.2, 2.3 and 3.2.

Paper II §3.2 states how much dark sessile mass and how many other baryons stand round a lens inside the edge of its
boost, as the measure of what the rule keeps out of the law's source: "Within the binding radius the excess of the
dark sessile mass over its mean is 101 to 144 times the lens's baryons. The baryons in excess of the mean that are not
the lens's own are 19 to 27 times them." It states how large the stretch is there, as the measure of how tight the
premise of gas in the cosmic proportion is: "At the lenses' binding radii the stretch of their own field is 210 to
320, far below the 22,000 that the web's own ambient field at their redshift, 0.00004 a_MOND, gives alone" (§2.2).
§2.3 states that a mass at the density of turnaround would be 0.4 to 2.9 percent of the baryons within 30 kpc.

What it computes. For each of the four bins of the stack of Brouwer et al. (samples.Kids().halos), the lens of
lens_stacks.py: the median binding radius over the Maxwell distribution of the ambient field, evaluated on the lens's
boosted field with the unboosted mass round it and before the loss is taken, exactly as lens_stacks.py does; the
excess of the dark sessile mass over its mean and the other baryons inside 30 kpc, 0.3 Mpc and that radius, each over
the lens's baryons; and the stretch of the lens's own field, with no loss, at 0.3 Mpc, at 1 Mpc and at the binding
radius, at the median ambient field. The drive on the whole field takes its ambient field of 0.0100 a_MOND, and the
rule's drive 0.0000405 a_MOND, the web's own field at redshift 0.2, and as a check 0.00005, the top of the range of
the web's field at redshifts 0 to 1 (Paper II §3.1), all with no cap on the stretch. Then the dark sessile mass at the
density of turnaround, a uniform sphere to twice r_200 that holds the region's dark mass, as lens_stacks.py adds it.

Inputs, under the data folder given as the first argument (default data/ at the repository root): brouwer2021-rar/
(the lenses' masses and the linear power, through samples.Kids). Output: lenses/mass_round_lenses-results.txt, also
printed. Command, from the repository root (a few minutes):
    python -I -B lenses/mass_round_lenses.py data
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8')
import lens_model as lm  # noqa: E402
import numpy as np  # noqa: E402

lc, gal, bnd = lm.lc, lm.gal, lm.bnd
import samples as smp  # noqa: E402

R, NSHARE = lm.R, lm.NSHARE
RM = R * lc.MPC
OUTFILE = os.path.join(HERE, 'mass_round_lenses-results.txt')
DRIVES = (('the drive on the whole field, ambient field 0.0100', lm.E_WHOLE),
          ("the rule's drive, ambient field 0.00005", 0.00005),
          ("the rule's drive, ambient field 0.0000405, the web's own at redshift 0.2", 0.0000405))


def boosted(M, e):
    """The enclosed mass whose Newtonian field is the law's boost of the field of M in the ambient field e."""
    gN = lc.G * M * lc.MSUN / RM ** 2
    g = lc.internal_boost_unboosted_external(gN, e)
    return g * RM ** 2 / lc.G / lc.MSUN


def at(r, prof):
    return float(np.interp(math.log(r), np.log(R), prof))


def main():
    kids = smp.Kids()
    lp = kids.lp
    scales = lm.maxwell_scales()
    L = ['The mass round a KiDS-1000 isolated lens inside its binding radius, and the stretch there (mass_round_lenses.py)',
         lc.banner(), f'setup: {lc.bg.label()}; {lc.pattern_label()}; fields in units of 1.2e-10 m/s^2; no cap on the stretch', '']
    for label, e0 in DRIVES:
        X = e0 * lc.A_MOND / lc.A0
        L.append(f'{label}; the stretch that the ambient field alone gives, at X = {X:.5f} of the law\'s scale: '
                 f'{1.0 + lc.DELTA_FV / math.expm1(math.log1p(lc.DELTA_FV) * X):.0f}')
        L.append('   baryons    halo       binding   dark sessile mass over the lens\'s baryons   other baryons over them      stretch of the lens\'s own field')
        L.append('                         radius    30 kpc   0.3 Mpc   binding radius        30 kpc  0.3 Mpc  binding     0.3 Mpc   1 Mpc   binding')
        for Mgal, Mh in kids.halos:
            c = lm.comps_of(Mh, lp)
            b2h = c['f2h'] * lc.FB / ((1.0 - lc.FB) * lc.A_PATTERN)
            dark = c['f1h'] + c['f2h']
            surr = dark + b2h
            full = np.full_like(R, Mgal)
            rbs = []
            for sc in scales:
                M0 = boosted(full, e0 * sc * lc.A_MOND)
                rbs.append(bnd.binding_radius(R, M0 + surr, 'H0', gal.Z_LENS))
            rb = float(np.median(rbs))
            nu = boosted(full, e0 * lc.A_MOND) / Mgal
            L.append(f'   10^{math.log10(Mgal):5.2f}  10^{math.log10(Mh):5.2f}   {rb:5.2f}     '
                     f'{at(0.03, dark) / Mgal:6.3f}   {at(0.3, dark) / Mgal:6.2f}    {at(rb, dark) / Mgal:7.1f}             '
                     f'{at(0.03, b2h) / Mgal:6.3f}  {at(0.3, b2h) / Mgal:6.2f}  {at(rb, b2h) / Mgal:6.1f}      '
                     f'{at(0.3, nu):6.1f}  {at(1.0, nu):6.1f}  {at(rb, nu):7.1f}')
        L.append('')
    # dark sessile mass at the density of turnaround, as lens_stacks.py adds it: a uniform sphere to 2 r_200
    # that holds the region's dark mass, (1 - f_b) M_200c
    L.append('Dark sessile mass at the density of turnaround, a uniform sphere to 2 r_200 holding the region\'s dark mass (1 - f_b) M_200c,')
    L.append('as lens_stacks.py adds it: within 30 kpc over the lens\'s baryons, and its density over today\'s mean matter density')
    rho_m0 = lc.RHO_CRIT0_H2 * 0.30 * 0.70 ** 2   # the background of law_common.nfw_params, which sets r_200
    shares = []
    for Mgal, Mh in kids.halos:
        r200 = lc.nfw_params(Mh, gal.Z_LENS)[0]
        m30 = (1.0 - lc.FB) * Mh * min(1.0, (0.03 / (2.0 * r200)) ** 3)
        rho = (1.0 - lc.FB) * Mh / (4.0 / 3.0 * math.pi * (2.0 * r200) ** 3)
        shares.append(m30 / Mgal)
        L.append(f'   10^{math.log10(Mgal):5.2f}  10^{math.log10(Mh):5.2f}   within 30 kpc {100 * m30 / Mgal:5.2f} percent of the baryons;'
                 f' density {rho / rho_m0:.0f} times the mean; twice r_200, the sphere\'s radius, {2.0 * r200:.3f} Mpc')
    L.append(f'   range over the four bins: {100 * min(shares):.2f} to {100 * max(shares):.2f} percent')
    L.append('')
    text = '\n'.join(L) + '\n'
    with open(OUTFILE, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
