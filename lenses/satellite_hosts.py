r"""The catalogues of satellites that the lens stacks of Paper II §3.2 read, with one share of the subhalos kept and the
hosts under the rule of gathered mass: Paper II Appendix C.

The catalogue is that of satellite_catalogue.py, in a box of 300 Mpc/h with 384^3 cells at redshift 0.2, with an
eighth, 0.18 or a quarter of the subhalos kept, and the isolation of Brouwer et al. (2021), a sphere of 3 h70^-1 Mpc
and their four bins of stellar mass, or that of Mistele et al. (2024), a sphere of 4 h70^-1 Mpc and the edges of their
four bins of baryonic mass taken to the stars through the lens model's relation between the stars and the cold gas,
with the first at the flux limit (--risol 4 --bins 9.5,10.39,10.73,11.06,11.48 --tag mistele). The hosts below the
mass threshold hold the boosted field of their gathered mass in the web's own ambient field at redshift 0.2, 4.05e-5
a_MOND under the rule's drive (the run edges), and the hosts above it 7.6 times their baryons in the shape of their
standard halo. The catalogue supports Paper II §3.2 and Appendix C: with an eighth to a quarter kept, 5 to 18 percent
of the lenses that the survey calls isolated are satellites, and the catalogue calls 0.33 to 0.37 of its lenses
isolated.

Inputs: the runs base (stage 1, the inventory of bodies) and edges (stage 2 and stage 4, the hosts' binding radii
and ambient field), in runs/<run>/halos/checkpoints/. Outputs: the table runs/boxes/satellites-z0.2-L300-N384-s1-
thin<share>[-mistele]-gathered.npz, which lens_stacks.py reads, and the summary lenses/satellite_hosts-thin<share>
[-mistele]-results.txt, also printed.
Commands, from the repository root (about two minutes each; the box takes some 4 GB of memory):
    python -I -B lenses/satellite_hosts.py --thin 0.125
    python -I -B lenses/satellite_hosts.py --thin 0.125 --risol 4 --bins 9.5,10.39,10.73,11.06,11.48 --tag mistele
and likewise with --thin 0.18 and --thin 0.25.
Option: --drive whole (or DRIVE=whole in the environment) puts the hosts under the drive on the whole field, at the
fixed point of the run edges-whole-field, with the binding radii of the run base; the table then ends in -whole.npz,
for lens_stacks_drives.py, and the summary goes to the run boxes, runs/boxes/satellite_hosts-thin<share>[-mistele]-
whole-results.txt. Needs numpy, scipy, astropy and camb.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8')
import satellite_catalogue as sc  # noqa: E402

TITLE = 'Satellites among the lenses that the surveys call isolated: the catalogue (satellite_catalogue.py), with the hosts under the rule of gathered mass (satellite_hosts.py)'


def main():
    ap = argparse.ArgumentParser()
    sc.arguments(ap)
    args = ap.parse_args()
    bins = tuple(float(x) for x in args.bins.split(','))
    if len(bins) != 5:
        raise SystemExit('--bins takes five edges')
    if (args.risol != sc.R_SAT or bins != sc.BINS) and not args.tag:
        raise SystemExit('a run with another radius or other bins needs --tag, so that its files are its own')
    lines, res = sc.catalogue(args.thin, args.risol, bins, args.drive, title=TITLE)
    sc.save(args, res)
    name = f'satellite_hosts-thin{args.thin:g}' + (f'-{args.tag}' if args.tag else '')
    folder = HERE if args.drive == 'gathered' else sc.BOXES
    with open(os.path.join(folder, name + ('' if args.drive == 'gathered' else '-whole') + '-results.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
