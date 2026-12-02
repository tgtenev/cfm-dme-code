"""The test of the direction of a new layer, with the galaxies' speeds taken relative to the local flow.

RESULTS SUPPORTED
  Paper II, Sect. 3.1, Table 1 and Appendix A.5: with each galaxy's speed through the fabric taken relative to the
  Local Group's flow, the speeds are 160 to 320 km/s (line "flow speed over the wide sample"), and the slope of the
  innermost residuals on the gradient rule's central prediction is -0.05 +- 0.38, 2.8 standard deviations below the
  rule's 1, or 3.2 with 200 km/s for each transverse component (the run with --sigma 200). The nine galaxies boosted by
  more than 10 still exclude the central prediction and disfavor the least one at two standard deviations at most, and
  the rank-order test over the 32 galaxies no longer excludes the central one.

WHAT IT COMPUTES
  It loads layer_direction_test.py unchanged and replaces the result of its function speeds():
    the flow speed  ->  sqrt(w_los^2 + 2 sigma^2), where w_los = u_los minus the Local Group's motion along the line of
                        sight is the galaxy's line-of-sight velocity relative to the Local Group's flow, and sigma is the
                        rms of one component of the relative velocity;
    u_los           ->  w_los, so that the case "least at the line-of-sight component" takes |w_los|;
    the Monte Carlo ->  w_los with its error and two transverse components drawn with sigma.
  sigma is 112 km/s, the rms of w_los over the 14 galaxies with distances from the tip of the red giant branch once
  their errors are removed, or the value given with --sigma. In the output every line that says "flow speed" or
  "u_los" therefore holds the speed relative to the local flow and w_los. Nothing else differs from
  layer_direction_test.py, whose own output is the test in the frame of the microwave background.

INPUTS
  As layer_direction_test.py: the data folder data/sparc-velocities-2026-11-22 (not redistributed; data/README.md)
  and the SPARC data in data/sparc/.

OUTPUTS AND COMMANDS, from the repository root (6 to 8 min each)
  python rotation-curves/layer_direction_test_local_flow.py data/sparc-velocities-2026-11-22 --sigma 112
  python rotation-curves/layer_direction_test_local_flow.py data/sparc-velocities-2026-11-22 --sigma 200
  write rotation-curves/layer_direction_test_local_flow-sigma112-results.txt and -sigma200-results.txt.
"""
import importlib.util
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIGMA = float(sys.argv[sys.argv.index("--sigma") + 1]) if "--sigma" in sys.argv else 112.0
DATA = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else os.path.join("data", "sparc-velocities-2026-11-22")
OUTNAME = os.path.join(HERE, f"layer_direction_test_local_flow-sigma{SIGMA:.0f}-results.txt")

# layer_direction_test.py reads the data folder and the output's name from sys.argv
sys.argv = [os.path.join(HERE, "layer_direction_test.py"), DATA, "--out", OUTNAME]
_spec = importlib.util.spec_from_file_location("layer_direction_test", os.path.join(HERE, "layer_direction_test.py"))
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

_orig = M.speeds


def speeds_relative(g, D, eD, h0=M.H0, sig_t=M.SIG_T, rng=None):
    """The speed relative to the local flow in place of the speed in the frame of the microwave background."""
    sp = dict(_orig(g, D, eD, h0=h0, sig_t=sig_t, rng=rng))
    w = sp["w_los"]
    ul = rng.normal(w, sp["s_los"], M.NMC)
    w1, w2 = rng.normal(0.0, SIGMA, M.NMC), rng.normal(0.0, SIGMA, M.NMC)
    vmc = np.sqrt(ul ** 2 + w1 ** 2 + w2 ** 2)
    sp.update(u_los_cmb=sp["u_los"], v_flow_cmb=sp["v_flow"], u_los=w, v_flow=math.sqrt(w * w + 2.0 * SIGMA ** 2),
              v16=float(np.percentile(vmc, 16)), v50=float(np.percentile(vmc, 50)), v84=float(np.percentile(vmc, 84)))
    return sp


M.speeds = speeds_relative
M.out("THE TEST WITH THE SPEEDS RELATIVE TO THE LOCAL FLOW (layer_direction_test_local_flow.py)")
M.out(f"In every line below, 'flow speed' is sqrt(w_los^2 + 2 sigma^2) with sigma = {SIGMA:.0f} km/s per component, and 'u_los' is")
M.out("w_los, the line-of-sight velocity relative to the Local Group's motion along the same line. The Monte Carlo draws w_los")
M.out("with its error and two transverse components with sigma. Nothing else differs from layer_direction_test.py.")
M.out("")
M.main()
