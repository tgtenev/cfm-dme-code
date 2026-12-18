r"""The isolation criteria of the lens papers applied to the KiDS-bright catalogue itself, and the share of satellites
among the lenses so isolated inside the GAMA regions: Paper II §3.2 and Appendix C.

satellite_shares.py measures the satellite share on the GAMA galaxies with photometric errors
emulated or taken from KiDS, but with GAMA (r < 19.8) as the catalogue of neighbours. The lenses of Brouwer et al.
(2021) and Mistele et al. (2024) were isolated within the KiDS-bright catalogue (r < 20), at its own photometric
redshifts and with its own masses. This script applies both criteria to that catalogue as the papers state them,
checks the result against the counts the papers publish, and then asks G3C which of the selected lenses that lie in
the GAMA regions are satellites.

The method. The KiDS-bright galaxies at their ANNz2 redshifts, with the stellar masses of Brouwer et al. rebuilt as
gama_groups.py states. Lenses are the galaxies of the default selection (masked = 0) at photometric redshifts 0.1 to
0.5; Brouwer et al. keep stellar masses below 10^11 solar masses and Mistele et al. set no cut. A lens is isolated if
no other galaxy with more than 0.1 of its mass lies within 3 Mpc (Brouwer et al.) or 4 Mpc (Mistele et al., who
isolate with the masses of Brouwer et al., their footnote 5), in the background of the papers. The papers do not say
how the 3D distance is formed or which galaxies may be neighbours, so the run forms the sphere three ways: at
angular-diameter distances with a fixed radius ('da'), at comoving distances with a proper radius ('proper', as
satellite_catalogue.py does) and with a comoving radius ('comoving'); and takes the neighbours from the whole catalogue or
from the default selection. The known answers below select one choice, 'da' with the whole catalogue, which the
satellite shares and mass_conventions.py then use.
The masses of Mistele et al. (their Sect. 2): the stellar masses of Brouwer et al., those of early types (observed
u - r above 2.5) times 1.4, all corrected for their H0 of 73 km/s/Mpc, with the hot gas of their Eq. (1) for early
types and the cold gas of their Eqs. (2) and (3) for late types; their bins of baryonic mass have the edges 10^9.0,
10^10.5, 10^10.8, 10^11.1 and 10^11.5 solar masses.
Satellites: an isolated lens inside G09, G12 or G15, at least 1.5 Mpc (proper, at its spectroscopic redshift) from
the region's edge, is matched within 1 arcsec to G3C; it is a satellite if G3C makes it a member of a group of two or
more that is not the group's iterative central. A lens with no G3C counterpart (r_petro > 19.8 or no GAMA redshift)
has no known status and is left out, and the share left out is reported.

Known answers, from the papers:
- Brouwer et al. (2021), Sect. 3.3: the criterion leaves 259,383 isolated lenses; Appendix A: 32.0 percent of the
  lenses brighter than r = 17.5 and 36.8 percent of the fainter are isolated; the isolated sample has
  log <M*> = 10.61 and log <M_gal> = 10.69 (stars and cold gas);
- Mistele et al. (2024), Sect. 2: the four bins hold 24,297, 17,183, 22,083 and 11,570 isolated late types and
  1,795, 5,439, 14,220 and 32,440 early types; the criterion keeps 8, 18, 30 and 42 percent of the late types and
  9, 14 and 22 percent of the early types of the upper three bins, and 16 percent of all lenses.
The run gives these numbers for each frame and catalogue of neighbours, so that the choice that reproduces them is
visible. The rebuilt u - r is bluer than the GAaP colour (gama_groups.py), so the run also finds the shift of the
rebuilt colour whose early-type shares of the isolated lenses, bin by bin, come nearest Mistele et al.'s, and uses it
for their masses; this is a calibration on their counts, not a test. The same run supports Paper II Appendix C: the
sphere of fixed proper radius of the catalogue of satellites calls 0.42 of the real lenses isolated.
It also gives the scatter of the KiDS-bright photometric redshifts against GAMA's, beside the 0.02 (1 + z) of the
emulation in satellite_shares.py.

Inputs: those of gama_groups.py. Outputs: lenses/kids_bright_isolation-results.txt, also printed, and the table of
the isolated lenses runs/base/gama-groups/kids_bright_isolation.npz, which mass_conventions.py reads (no deposited file
corresponds to it).
Command, from the repository root (about a minute):
    python -I -B lenses/kids_bright_isolation.py data
Needs numpy, scipy and astropy.
"""
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np  # noqa: E402
import gama_groups as gc  # noqa: E402
import runs  # noqa: E402

TABLE = os.path.join(runs.folder('gama-groups', 'base'), 'kids_bright_isolation.npz')

Z_LO, Z_HI = 0.1, 0.5
B_BINS = (8.5, 10.3, 10.6, 10.8, 11.0)                 # Brouwer et al., log10 M* (h70^-2 Msun)
MOCK_BINS_B = (9.5, 10.3, 10.6, 10.8, 11.0)            # the model catalogue's bins for the 3 Mpc criterion
MOCK_BINS_M = (9.5, 10.39, 10.73, 11.06, 11.48)        # the model catalogue's bins for the 4 Mpc criterion (stars)
M_BINS = (9.0, 10.5, 10.8, 11.1, 11.5)                 # Mistele et al., log10 Mb (Msun, H0 = 73)
H_M = 0.73
RED_CUT = 2.5
COLOUR_SHIFTS = (0.0, 0.06, 0.14)                      # added to the rebuilt u - r (gama_groups.py)
EDGE_MARGIN = 1.5                                       # Mpc, proper: a lens's group must lie inside its GAMA region
FRAMES = ('da', 'proper', 'comoving')
PRIMARY_M = ('M', 'da', 'whole catalogue')
PUB_B = dict(n_iso=259383, f_bright=0.320, f_faint=0.368, logmean_mstar=10.61, logmean_mgal=10.69)
PUB_M_LTG = (24297, 17183, 22083, 11570)
PUB_M_ETG = (1795, 5439, 14220, 32440)
PUB_M_FRAC_LTG = (0.08, 0.18, 0.30, 0.42)
PUB_M_FRAC_ETG = (None, 0.09, 0.14, 0.22)


def brouwer_mgal(logm):
    """Stars and cold gas, Brouwer et al. (2021) Eq. (23): log f_cold = -0.69 log M* + 6.63."""
    return logm + np.log10(1.0 + 10.0 ** (-0.69 * logm + 6.63))


def mistele_mb(logm_b, red, h=H_M):
    """The baryonic mass of Mistele et al. (2024) from the stellar mass of Brouwer et al. (h70^-2 Msun): early types
    times 1.4 with the hot gas of Eq. (1), late types with the cold gas of Eqs. (2) and (3), all for H0 = 100 h."""
    lm = logm_b + np.where(red, math.log10(1.4), 0.0) + 2.0 * math.log10(0.7 / h)
    ms = 10.0 ** lm
    hot = 10.0 ** -5.414 * ms ** 0.47
    x = 0.75 - 38.2 * (ms / 1.5e24) ** 0.22
    cold = (11550.0 * ms ** -0.46 + 0.07) / x
    return lm + np.log10(1.0 + np.where(red, hot, cold))


def main():
    data_dir = runs.data_folder(sys.argv)
    t0 = time.time()
    lines = []

    def say(s):
        lines.append(s)
        print(s, flush=True)

    say('The isolation criteria applied to the KiDS-bright catalogue, and the share of satellites among the isolated lenses in the GAMA regions (kids_bright_isolation.py)')
    kb = gc.read_kids_bright(data_dir)
    n = kb['ra'].size
    good = kb['good'] & np.isfinite(kb['logm_b'])
    sel0 = good & (kb['masked'] == 0)
    z = np.maximum(kb['zph'], 1e-4)
    lm = np.where(good, kb['logm_b'], -99.0)
    say(f'   {n:,} KiDS-bright galaxies, {int(sel0.sum()):,} in the default selection with a mass; lenses at 0.1 <= z < 0.5: '
        f'{int((sel0 & (z >= Z_LO) & (z < Z_HI)).sum()):,}; median log M* of those {np.median(lm[sel0 & (z >= Z_LO) & (z < Z_HI)]):.2f}')

    lens_b = np.where(sel0 & (z >= Z_LO) & (z < Z_HI) & (lm < 11.0))[0]
    lens_m = np.where(sel0 & (z >= Z_LO) & (z < Z_HI))[0]
    iso = {}
    for frame in FRAMES:
        pos = gc.xyz(kb['ra'], kb['dec'], gc.place(z, frame))
        for nbname, nbmask in (('whole catalogue', good), ('default selection', sel0)):
            for crit, r_isol, lens in (('B', 3.0, lens_b), ('M', 4.0, lens_m)):
                iso[(crit, frame, nbname)] = gc.isolated(pos, lm, lens, gc.sphere_radius(r_isol, z[lens], frame), None, nb_mask=nbmask)
            say(f'   [{time.time() - t0:.0f} s] isolation done: frame {frame}, neighbours from the {nbname}')
        del pos

    # known answers of Brouwer et al.
    say('')
    say('Known answers of Brouwer et al. (2021): 259,383 isolated lenses; 32.0 and 36.8 percent isolated brighter and fainter than r = 17.5; '
        'log <M*> = 10.61 and log <M_gal> = 10.69 for the isolated sample')
    mag = kb['mag_auto']
    for key in [k for k in iso if k[0] == 'B']:
        ib = iso[key]
        li = lens_b[ib]
        fb = ib[mag[lens_b] < 17.5].mean()
        ff = ib[mag[lens_b] >= 17.5].mean()
        say(f'   frame {key[1]:8s}, neighbours from the {key[2]:17s}: {li.size:8,d} isolated of {lens_b.size:,} ({ib.mean():.3f}), '
            f'{li.size / PUB_B["n_iso"]:.3f} of the published count; isolated share {fb:.3f} brighter and {ff:.3f} fainter than r = 17.5; '
            f'log <M*> {np.log10(np.mean(10 ** lm[li])):.2f}, log <M_gal> {np.log10(np.mean(10 ** brouwer_mgal(lm[li]))):.2f}')

    # known answers of Mistele et al., and the colour shift that their counts of types select
    say('')
    say('Known answers of Mistele et al. (2024): isolated late types 24,297, 17,183, 22,083, 11,570 and early types 1,795, 5,439, 14,220, 32,440 '
        'in the bins of log Mb 9.0, 10.5, 10.8, 11.1, 11.5; isolated shares 8, 18, 30, 42 and -, 9, 14, 22 percent; 16 percent of all lenses')
    ur = kb['u_r']
    pub_e = np.array(PUB_M_ETG, float)
    pub_l = np.array(PUB_M_LTG, float)
    pub_share = pub_e / (pub_e + pub_l)

    def type_cells(im, dc):
        red = (ur + dc) > RED_CUT
        jb = np.digitize(mistele_mb(lm, red)[lens_m], M_BINS) - 1
        nl = np.array([int(im[(jb == b) & ~red[lens_m]].sum()) for b in range(4)], float)
        ne = np.array([int(im[(jb == b) & red[lens_m]].sum()) for b in range(4)], float)
        fl = np.array([im[(jb == b) & ~red[lens_m]].mean() for b in range(4)])
        fe = np.array([im[(jb == b) & red[lens_m]].mean() for b in range(4)])
        inr = (jb >= 0) & (jb < 4)
        return nl, ne, fl, fe, float(im[inr].mean())

    shifts = np.round(np.arange(-0.10, 0.42, 0.02), 2)
    for key in [k for k in iso if k[0] == 'M']:
        im = iso[key]
        for dc in COLOUR_SHIFTS:
            nl, ne, fl, fe, fall = type_cells(im, dc)
            say(f'   frame {key[1]:8s}, neighbours from the {key[2]:17s}, u - r shifted by {dc:+.2f}: overall {fall:.3f}; late types '
                + ', '.join(f'{int(a):,} ({b:.2f})' for a, b in zip(nl, fl)) + '; early types ' + ', '.join(f'{int(a):,} ({b:.2f})' for a, b in zip(ne, fe)))
    im0 = iso[PRIMARY_M]
    dev = []
    for dc in shifts:
        nl, ne, fl, fe, fall = type_cells(im0, dc)
        dev.append(float(np.sum((ne / (ne + nl) - pub_share) ** 2)))
    best = float(shifts[int(np.argmin(dev))])
    nl, ne, fl, fe, fall = type_cells(im0, best)
    say(f'   the shift of the rebuilt u - r whose early-type shares of the isolated lenses come nearest the published ones '
        f'({", ".join(f"{x:.3f}" for x in pub_share)}), frame da, neighbours from the whole catalogue: {best:+.2f} mag, giving '
        f'{", ".join(f"{x:.3f}" for x in ne / (ne + nl))}; counts late {", ".join(f"{int(x):,}" for x in nl)}, early {", ".join(f"{int(x):,}" for x in ne)}')

    # the photometric redshifts of the lenses against GAMA's
    g = gc.read_g3c(data_dir)
    gi, gsep = gc.sky_match(kb['ra'], kb['dec'], g['RA'], g['Dec'], 1.0)
    zs = np.where(gi >= 0, g['Z'][np.maximum(gi, 0)], np.nan)
    s = (gi >= 0) & sel0 & (zs >= Z_LO) & (zs < Z_HI)
    dz = (z[s] - zs[s]) / (1.0 + zs[s])
    q = np.percentile(dz, [16, 50, 84])
    say('')
    say(f'   the KiDS-bright photometric redshifts of {int(s.sum()):,} galaxies with GAMA redshifts 0.1 to 0.5: (z_ph - z)/(1 + z) median {q[1]:+.4f}, '
        f'half the 16-84 percent width {0.5 * (q[2] - q[0]):.4f}, rms {np.std(dz):.4f}, beyond 0.06 {np.mean(np.abs(dz) > 0.06):.4f}, beyond 0.1 {np.mean(np.abs(dz) > 0.1):.4f}')

    # the satellites among the isolated lenses inside the GAMA regions
    reg, edge = gc.region_edge(kb['ra'], kb['dec'])
    da = gc.chi(np.nan_to_num(zs, nan=0.3)) / (1.0 + np.nan_to_num(zs, nan=0.3))
    inside = (reg >= 0) & (edge > np.degrees(EDGE_MARGIN / da))
    sat = np.where(gi >= 0, g['sat_iter'][np.maximum(gi, 0)], False)
    nfof = np.where(gi >= 0, g['Nfof'][np.maximum(gi, 0)], 0)
    red0 = (ur + best) > RED_CUT
    save = dict(lens_b=lens_b, lens_m=lens_m, gi=gi, inside=inside, best_shift=np.array(best))
    for (crit, frame, nbname), v in iso.items():
        save[f'iso_{crit}_{frame}_{nbname.split()[0]}'] = v
    for frame in ('da', 'proper'):
        say('')
        say(f'The share of satellites (G3C, iterative central) among the KiDS-bright lenses inside G09, G12 and G15, all and isolated; '
            f'frame {frame}, neighbours from the whole catalogue')
        for crit, lens, bins_list in (('B', lens_b, (('Brouwer et al.', B_BINS, 'stars'), ('the model catalogue', MOCK_BINS_B, 'stars'))),
                                      ('M', lens_m, (('the model catalogue', MOCK_BINS_M, 'stars'), ('Mistele et al.', M_BINS, 'Mb')))):
            im = iso[(crit, frame, 'whole catalogue')]
            ins = inside[lens]
            known = ins & (gi[lens] >= 0)
            say(f'   criterion {"3 Mpc (Brouwer et al.)" if crit == "B" else "4 Mpc (Mistele et al.)"}: {int(ins.sum()):,} lenses inside the regions, '
                f'{known.sum() / max(ins.sum(), 1):.3f} of them with a G3C counterpart; isolated {int((im & ins).sum()):,}, '
                f'{(im & known).sum() / max((im & ins).sum(), 1):.3f} of them with a counterpart')
            for title, bins, kind in bins_list:
                val = lm[lens] if kind == 'stars' else mistele_mb(lm, red0)[lens]
                jb = np.digitize(val, bins) - 1
                say(f'      bins of {title} ({"log M*" if kind == "stars" else "log Mb of Mistele et al."} {", ".join(f"{b:g}" for b in bins)}):')
                rows = list(range(len(bins) - 1)) + ['10-11']
                for b in rows:
                    inb = (jb == b) if b != '10-11' else ((lm[lens] >= 10.0) & (lm[lens] < 11.0))
                    s_all = known & inb
                    s_iso = s_all & im
                    ka, na = int(sat[lens][s_all].sum()), int(s_all.sum())
                    ki, ni = int(sat[lens][s_iso].sum()), int(s_iso.sum())
                    pa, ea = gc.share(ka, na)
                    pi, ei = gc.share(ki, ni)
                    k3 = int((sat[lens][s_iso] & (nfof[lens][s_iso] >= 3)).sum())
                    p3, e3 = gc.share(k3, ni)
                    fi, efi = gc.share(int((im & ins & inb).sum()), int((ins & inb).sum()))
                    lab = f'{bins[b]:g}-{bins[b + 1]:g}' if b != '10-11' else 'stars 10-11'
                    say(f'         {lab:12s}: {na:6,d} lenses with a counterpart, satellites {pa:.3f} +- {ea:.3f}; isolated share {fi:.3f} +- {efi:.3f}; '
                        f'of the {ni:,} isolated, satellites {pi:.3f} +- {ei:.3f}, in hosts of 3 or more members {p3:.3f} +- {e3:.3f}')
    os.makedirs(os.path.dirname(TABLE), exist_ok=True)
    np.savez(TABLE, **save)
    say(f'[{time.time() - t0:.0f} s]')
    with open(os.path.join(HERE, 'kids_bright_isolation-results.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
