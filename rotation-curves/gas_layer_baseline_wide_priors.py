"""The gas-layer test of gas_layer_baseline.py with the mass-to-light priors widened to 0.25 dex.

RESULTS SUPPORTED
  Paper II, Sect. 6.1: with priors widened to 0.25 dex the regression against the gas-averaged accelerations disfavors
  the full offset at 1.3 to 1.9 SD (line "Slope test" of part 2, both inputs), and the observed Delta chi^2 sits 3.4 to
  3.5 SD from its value for noiseless rotation curves made by the full solution (line "observed"). Between that
  regression and the comparison of chi2 the curves show 0.26 to 0.68 of the empirical function's own departure at the
  wide priors, against 0.1 to 0.45 at the narrow ones of gas_layer_baseline-*-results.txt.

WHAT IT COMPUTES
  It loads gas_layer_baseline.py unchanged, sets the width of the priors on the disk and bulge mass-to-light ratios
  (the fit machinery's PRIOR, 0.10 dex in gas_layer_baseline.py) to the value given with --prior, and runs its main().
  The priors stay centred at 0.5 and 0.7. The reference values that the output quotes in brackets are those of the
  test with priors of 0.10 dex.

INPUTS
  As gas_layer_baseline.py: the SPARC data and the tables that gas_layer_solve.py writes.

OUTPUTS AND COMMANDS, from the repository root (about 1.5 min each; the two can run at the same time)
  python rotation-curves/gas_layer_baseline_wide_priors.py --input model --prior 0.25
  python rotation-curves/gas_layer_baseline_wide_priors.py --input sparc --prior 0.25
  write rotation-curves/gas_layer_baseline_wide_priors-model-prior0.25-results.txt and -sparc-prior0.25-results.txt.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


INP = arg("--input", "model")
PRIOR = float(arg("--prior", "0.25"))
OUTNAME = os.path.join(HERE, f"gas_layer_baseline_wide_priors-{INP}-prior{PRIOR:.2f}-results.txt")

sys.argv = [os.path.join(HERE, "gas_layer_baseline.py"), "--input", INP]
sys.path.insert(0, HERE)
_spec = importlib.util.spec_from_file_location("gas_layer_baseline", os.path.join(HERE, "gas_layer_baseline.py"))
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

M.RC.PRIOR = PRIOR
M.out(f"THE TEST WITH WIDER PRIORS (gas_layer_baseline_wide_priors.py): priors of {PRIOR:.2f} dex on the disk and bulge mass-to-light")
M.out("ratios, centred at 0.5 and 0.7. The reference values that the lines below quote in brackets are those of the")
M.out("test with priors of 0.10 dex. Nothing else differs from gas_layer_baseline.py.")
M.out("")
M.main()
with open(OUTNAME, "w", newline="\n", encoding="utf-8") as fh:
    fh.write("\n".join(M._lines) + "\n")
