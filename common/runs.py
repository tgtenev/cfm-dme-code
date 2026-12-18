r"""Where the scripts find the data and where the staged computations keep their stages.

The data. Every script takes the data folder as its first argument; without one it reads data/ at the repository
root, which data/README.md describes.

The runs. The halo model of the web (halo_model.py), the stacks of the groups (../groups-clusters/group_stack.py) and
the tests at high redshift compute in stages and keep each stage's arrays in
runs/<run>/<stage folder>/checkpoints/ at the repository root, so that a later stage, a report, or another script reads
them without recomputing them. The run's name is the environment variable RUN_NAME, 'base' when it is unset. A script
that makes a run of its own sets RUN_NAME before it imports the staged modules, and the worker processes that
multiprocessing starts inherit it. The folder runs/ is not part of the deposit; the README gives the order in which
the runs are made and the time each takes.

The runs, all at the working pair on the Planck 2018 background with the dark sessile mass's pattern capped at 1:
  base                    halo_model.py with the law on the baryons of every body, and the stacks of the groups
                          (../groups-clusters/group_stack.py)
                          gama-groups: the KiDS-bright lenses that ../lenses/kids_bright_isolation.py isolates
  boxes                   the simulated boxes of the lenses' surroundings and the catalogue of satellites
  edges-whole-field       the web with every body's edge at 0.75, 1 and 1.25 binding radii, the drive on the whole field
  edges                   the same under the drive on gathered mass, on the grid of ambient fields extended to 1e-5
                          a_MOND (halo_model.extend_ambient_grid)
  edges-constructions     the same with the three constructions of the halo model
  lagrangian-edges        the web with every body's edge at 0.75, 1 and 1.5 Lagrangian radii, under the drive on
                          gathered mass
  web-model               the web's model of record: bodies below the mass threshold to their binding radii, the
                          systems above it at their fitted multiple of the baryons
  web-model-cosmic, web-model-standard, web-model-cap0.8, web-model-cap1.2, web-model-linear-baryons
                          the model of record with the systems at the cosmic proportion or with standard halos, the
                          cap at 0.8 or 1.2, or the baryons outside bodies on their linear pattern
  web-model-whole-field, web-model-standard-whole-field
                          the model of record, and the same with standard halos above the threshold, under the drive
                          on the whole field, with the bodies below the threshold from the run edges-whole-field
  web-threshold-mass, web-threshold-contrast
                          the model of record with the mass threshold at three masses or three contrasts
  web-sources-boosted     the web with a share of the dark sessile mass inside each body's edge in the law's source
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
RUNS = os.path.join(ROOT, 'runs')
NAME = os.environ.get('RUN_NAME', 'base')


def data_folder(argv):
    """The data folder: the first command-line argument unless it is an option, or data/ at the repository root."""
    return argv[1] if len(argv) > 1 and not argv[1].startswith('-') else DATA


def folder(stage_folder, run=None):
    """runs/<run>/<stage folder>, the run named by RUN_NAME unless another is given."""
    return os.path.join(RUNS, run or NAME, stage_folder)


def checkpoints(stage_folder, run=None):
    """runs/<run>/<stage folder>/checkpoints."""
    return os.path.join(folder(stage_folder, run), 'checkpoints')
