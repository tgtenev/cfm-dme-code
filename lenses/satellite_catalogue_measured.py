r"""The catalogues of satellites with the share of the subhalos kept set bin by bin of the satellites' stars, so that
their satellite shares match those measured on the GAMA groups: Paper II §3.2, Appendix C.

The catalogue of satellite_catalogue.py keeps one share of the subhalos for every satellite mass, and the lens data
select that share (an eighth to 0.18). satellite_shares.py measures, on the GAMA groups and with the catalogue's own
convention of isolation, the share of satellites among the lenses that a photometric isolation calls isolated: 0.245,
0.263, 0.255 and 0.238 in the catalogue's four bins of stars within 3 Mpc (0.148, 0.173, 0.170, 0.162 counting only
hosts of three or more members), and 0.223, 0.240, 0.222 and 0.180 within 4 Mpc (0.130, 0.151, 0.140, 0.114). Those
shares fall with mass in the catalogue at one kept share and stay flat on GAMA, so no single kept share matches them.
Here the kept share depends on the satellite's stars: the subhalos are drawn with the share --thin, and each
satellite then stays with the share of the bin of its stars over --thin (--thins, one per bin between the edges
--thin-edges, the first share below the first edge and the last above the last edge). The four catalogues below
match the measured shares (Paper II §3.2: the satellite fractions measured on the GAMA groups, 15 to 26 percent by
bin; Appendix C: 24 to 26 percent by bin, or 15 to 17 percent); lens_stacks_measured_shares.py and
lens_stacks_drives.py read them.

The hosts follow the rule's drive (the default) or, with --drive whole, the drive on the whole field, as in
satellite_hosts.py; the drive changes the hosts' profiles alone, not the selections or the shares. With every bin's
share equal to --thin the table equals that of satellite_hosts.py with the same arguments.

Inputs: the runs base and edges (or edges-whole-field), as for satellite_hosts.py. Outputs, in the run boxes: the table
runs/boxes/satellites-z0.2-L300-N384-s1-thin<share>-<tag>-<drive>.npz and its summary
runs/boxes/satellite_catalogue_measured-thin<share>-<tag>-<drive>-results.txt (no deposited file corresponds to them).
Commands, from the repository root (about two minutes each), for the rule's drive and again with --drive whole:
    python -I -B lenses/satellite_catalogue_measured.py --thin 1 --tag g3c-every --thins 0.38,0.58,0.76,1 --thin-edges 10.3,10.6,10.8
    python -I -B lenses/satellite_catalogue_measured.py --thin 0.6 --tag g3c-3plus --thins 0.193,0.323,0.41,0.6 --thin-edges 10.3,10.6,10.8
    python -I -B lenses/satellite_catalogue_measured.py --thin 1 --risol 4 --bins 9.5,10.39,10.73,11.06,11.48 --tag mistele-g3c-every \
        --thins 0.37,0.62,1,1 --thin-edges 10.39,10.73,11.06
    python -I -B lenses/satellite_catalogue_measured.py --thin 1 --risol 4 --bins 9.5,10.39,10.73,11.06,11.48 --tag mistele-g3c-3plus \
        --thins 0.181,0.334,0.486,1 --thin-edges 10.39,10.73,11.06
The tags g3c-every and g3c-3plus count every satellite of the GAMA group catalogue G3C, or only those in hosts of three
or more members. Needs numpy, scipy, astropy and camb.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8')
import satellite_catalogue as sc  # noqa: E402

TITLE = ('Satellites among the lenses that the surveys call isolated: the catalogue (satellite_catalogue.py), with the hosts under the rule '
         'of gathered mass and the share kept set by the bin of the satellites\' stars (satellite_catalogue_measured.py)')


def main():
    ap = argparse.ArgumentParser()
    sc.arguments(ap)
    ap.add_argument('--thins', required=True, help='the kept share of each bin of the satellites\' stars')
    ap.add_argument('--thin-edges', required=True, help='the edges between those bins, log10 of the stars (h70^-2 Msun)')
    args = ap.parse_args()
    bins = tuple(float(x) for x in args.bins.split(','))
    thins = [float(x) for x in args.thins.split(',')]
    edges = [float(x) for x in args.thin_edges.split(',')]
    if len(bins) != 5:
        raise SystemExit('--bins takes five edges')
    if len(thins) != len(edges) + 1:
        raise SystemExit('--thins takes one share more than --thin-edges has edges')
    if not args.tag:
        raise SystemExit('a run of this script needs --tag, so that its files are its own')
    lines, res = sc.catalogue(args.thin, args.risol, bins, args.drive, kept=(thins, edges), title=TITLE)
    sc.save(args, res)
    with open(os.path.join(sc.BOXES, f'satellite_catalogue_measured-thin{args.thin:g}-{args.tag}-{args.drive}-results.txt'), 'w',
              encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
