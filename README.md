# Code and data for the dark-matter effect in the Cosmic Fabric Model, Papers I and II

This repository holds the code and the outputs behind two papers by T. G. Tenev:

- Paper I: *The Dark-Matter Effect in the Cosmic Fabric Model. I. A Derived Law for Galaxies with One Fitted Constant*;
- Paper II: *The Dark-Matter Effect in the Cosmic Fabric Model. II. The Field Theory and the Kinetics of the Law for Galaxies*.

Each release is archived on Zenodo with its own DOI.
Release 1.0.0 holds the code and outputs that Paper I cites.
Release 1.0.1 adds the test of the stellar normalization of Paper II, Sect. 6.1, the option `--ml-centres` of three scripts with its outputs, and takes the empirical function's upper divisor as 5.60 in the catalogue of unit shapes; every other output is that of 1.0.0.
Release 1.0.2 adds the tests of the law on disks at redshift 0.5 to 2.5 that Paper I reports in Sect. 4.3, in `high-redshift/`, and two results of Paper II: the test of the direction of a new layer with the speeds relative to the local flow, and the test against the gas layer with the mass-to-light priors widened to 0.25 dex; every output of 1.0.1 is unchanged.
Release 1.0.3 changes this README only: its tables give the sections of the versions of the papers that cite it, and four entries that pointed to text the papers do not hold are corrected. Every file of code and every output of 1.0.2 is unchanged.
Release 1.0.4 changes this README only, for the versions of the papers that cite it: the full solution with catalog distances is listed under Paper II, the papers' results and open problems are given in their sections rather than in tables, the points of Paper I's Figure 7 are named, and the numbers that the papers derive by hand from the outputs are listed in full. Every file of code and every output of 1.0.2 is unchanged.

## Layout

| Folder | What it computes |
|---|---|
| `rotation-curves/` | The fits of the law to the SPARC rotation curves, the exact AQUAL solutions in the disks and their refits, and the tests on disks |
| `mond-classes/` | MOND's algebraic law against the globular clusters, the groups, the cluster cores and the cosmic web, with the stacked lensing profiles of the groups, on the Planck 2018 background of `background.py` |
| `kinetics/` | The kinetic windows, the residence screen, the stability margins and the stored axis with its trail behind a moving body |
| `field/` | Checks of the field theory: the layers' uneven excess, conduction on the scale of the layers, the two potentials, the bending, the ordering threshold and the Eshelby partition |
| `globular-clusters/` | The globular-cluster tests at the adopted floor of the catchment length, 58 pc |
| `avalanche/` | The mean-field model of the avalanche kinetics, the lattice simulation and the unit shapes |
| `high-redshift/` | The law on disks at redshift 0.5 to 2.5: the test of the frozen scale on the RC100 disks, and the dark-matter fractions and velocities of the RC100, MSA-3D and KMOS3D disks |
| `data/` | The SPARC data, and the sources and checksums of the datasets that are not redistributed (`data/README.md`) |

Every script is run from the root of this repository.
Its opening lines state what it computes, which results of the papers it supports, its inputs and outputs, its command and its run time.
Its outputs are committed beside it, and a run writes them again.
The `.py` scripts run under Python 3 with the packages of `requirements.txt`, and the `.pl` scripts under Perl 5.20 or later with its core modules.
The commands are written with `python`; on Windows, `py -3` serves.

## Paper I

| Result | Paper I | Code | Outputs |
|---|---|---|---|
| The constrained fit of the 153 SPARC galaxies with one constant, in sixteen treatments, beside MOND's simple and standard functions and the empirical function at equal freedom; the scales of the comparison functions | §§4.1 to 4.3, Eq. (14), Appendix D | `rotation-curves/constrained_fit.py`, with `constrained_core.py` and `constrained_solve.py` | `constrained_fit-results.txt` |
| The fits at each value of the counting factor | §§4.2 and 4.3, Appendix A | `rotation-curves/counting_factor_menu.py` | `counting_factor_menu-results.txt` |
| The two-constant fit, a test of the relation between the free volume and the scale; the median shifts of distance and inclination; the bootstrap of the product | §§4.1 to 4.3 and 5.4, Figures 5 and 6, Appendix D | `rotation-curves/two_constant_fit.pl` | `two_constant_fit-results.txt`, `two_constant_fit-frozen-results.txt` |
| A second implementation of the fit machinery, which reproduces the Perl fit | Data and code availability | `rotation-curves/aqual-refit-fit.py --part machinery` | `aqual-refit-machinery-results.txt` |
| The data points inside 1 kpc and 0.5 kpc | §4.1 | `rotation-curves/inner_points.py` | `inner_points-results.txt` |
| The data of Figure 4 | Figure 4 | `rotation-curves/rar_figure_data.py` | `rar-law.tsv`, `rar-simple.tsv`, `rar_figure_data-results.txt` |
| The data of Figures 5 and 6 | Figures 5 and 6 | `rotation-curves/constrained_fit.py` and `two_constant_fit.pl` | `constrained_fit-valley.csv`; the node table of `two_constant_fit-results.txt` |
| The layers' mean excess and the share of layers without excess | §3.4 | `field/layer_variation.py` | `layer_variation-results.txt` |
| Lensing against dynamics | §5.2 | `field/two_potentials_checks.py` | `two_potentials_checks-results.txt` |
| The kinetic values that Paper I quotes, the fiducial divisor, slope and onset among them | §§3.4, 3.5 | `kinetics/kinetic_windows.py` | `kinetic_windows-results.txt` |
| Table 1's MOND column for the globular clusters | Table 1, §3.7 | `globular-clusters/gc_dynamical.py`, then `mond-classes/mond_gc.py` | `mond_gc-results.txt` |
| Table 1's MOND column for the groups, the cluster cores and the cosmic web | Table 1, §2.2 | `mond-classes/groups_stack.py`, then `mond-classes/mond_classes.py` | `groups-stack-profiles.json`, `groups_stack-results.txt`, `mond_classes-results.txt` |
| The scale at high redshift: a scale that tracks the expansion rate against the frozen one on the 100 RC100 disks, with a common shift of the baryonic masses, in three decompositions, with bootstrap ranges; the points of Figure 7 | §4.3, Figure 7 | `high-redshift/frozen_scale.py` | `frozen_scale-results.txt` |
| The same without the disks that the standard stellar-to-halo relation places above the mass threshold | §4.3 | `high-redshift/frozen_scale_below_threshold.py` | `frozen_scale_below_threshold-results.txt` |
| The dark-matter fractions of the RC100 and MSA-3D disks and the Tully–Fisher velocities of KMOS3D against the law | §§4.3, 5.1 and 5.4 | `high-redshift/fractions_and_velocities.py` | `fractions_and_velocities-results.txt` |

## Paper II

| Result | Paper II | Code | Outputs |
|---|---|---|---|
| The constrained fit and its full field solution | §§2, 5, 6.1 | `rotation-curves/constrained_fit.py` | `constrained_fit-results.txt` |
| The full solution with catalog distances | §6.1 | `rotation-curves/catalog_distances_nodes.py`, `catalog_distances.py` | `catalog_distances-results.txt` |
| The exact AQUAL solutions in the disks and QUMOND's agreement, with the solver's check on a Kuzmin disk | §6.1 | `rotation-curves/aqual-disk-densities.py`, `aqual-disk-solver.py` | `aqual-disk-solver-results.txt`, `aqual-disk-solver-validate-results.txt` |
| The full solution against the algebraic relation, with catalog distances and wider priors, the slope tests, and the free volume of the two-constant fit | §6.1 | `rotation-curves/aqual-refit-solve.py`, `aqual-refit-fit.py` | `aqual-refit-main-*-results.txt`, `aqual-refit-kuzmin-results.txt` |
| The same solutions coarse-grained at the catchment length | §6.1 | `rotation-curves/coarse_grained_solve.py`, `coarse_grained_merge.py`, `coarse_grained_fit.py` | `coarse_grained_fit-*-results.txt` |
| The full solution against the relation averaged over the gas layer: the slope test and the distance from noiseless rotation curves of the full solution; the share of AQUAL's own departure that the data show | §§6.1, 7.3 | `rotation-curves/gas_layer_solve.py`, `gas_layer_baseline.py` | `gas_layer_baseline-model-results.txt`, `gas_layer_baseline-sparc-results.txt` |
| The disk results with the stellar mass-to-light priors centred 10 and 20 percent higher: the constrained fit against MOND's functions, the full solution against the algebraic relation, the slope tests and the test against the gas layer | §6.1 | `rotation-curves/constrained_fit.py`, `aqual-refit-fit.py` and `gas_layer_baseline.py`, each with `--ml-centres` | `constrained_fit-ml0.55-results.txt` and `-ml0.60-`, `aqual-refit-main-T11-ml0.55-results.txt` and `-ml0.60-`, `gas_layer_baseline-model-ml0.55-results.txt` and the three others |
| The test against the gas layer with the mass-to-light priors widened to 0.25 dex | §6.1 | `rotation-curves/gas_layer_baseline_wide_priors.py` | `gas_layer_baseline_wide_priors-model-prior0.25-results.txt`, `-sparc-prior0.25-results.txt` |
| The direction of a new layer, tested on the inner rotation curves of the 32 galaxies that the law boosts by more than 5 | §3.1, Table 1 | `rotation-curves/fetch_*.py`, `layer_direction_test.py` | `layer_direction_test-results.txt` |
| The same test with the speeds relative to the local flow, with 112 and 200 km/s for each transverse component | §3.1, Table 1, Appendix A.5 | `rotation-curves/layer_direction_test_local_flow.py` | `layer_direction_test_local_flow-sigma112-results.txt`, `-sigma200-results.txt` |
| The quality split of disturbed galaxies | §6.5 | `rotation-curves/quality_split.pl` | `quality_split-results.txt` |
| The kinetic windows, the relaxation time, the residence screen, the stability margins, the domains, the tilt of the layers and where the boosts of 28 and 90 fall | §§2, 3.1, 4.1, 4.2, 5, 7.3, Appendix B, Tables 1 and 2 | `kinetics/kinetic_windows.py` | `kinetic_windows-results.txt` |
| The stored axis: its lifetime, its buildup and its lag behind a moving body | §§3.1, 4.1 | `kinetics/stored_axis_kinetics.py` | `stored_axis_kinetics-results.txt` |
| The trail behind a moving body under the flux rule (rule C in the scripts) and the two other rules, its linear response, its full relaxation, and the tilt by a uniform axis | §3.1, Appendix A.3 | `kinetics/steady_dipole.py`, `linear_response.py`, `moving_body.py`, `uniform_axis_point_mass.py` | the four `-results.txt` files |
| The variation that the layers' uneven excess gives the field | §3.1, Appendix A.2, Appendix B | `field/layer_variation.py` | `layer_variation-results.txt` |
| The loss of boost under conduction on the scale of the layers, and the effective medium | Appendix A.2 | `field/conduction_checks.py` | `conduction_checks-results.txt` |
| The equality of the two potentials, and the bending | §§3.3, 7.3, Appendix A.4 | `field/two_potentials_checks.py`, `bending_checks.py` | the two `-results.txt` files |
| The ordering threshold of the stability check | §5, Appendix B | `field/stability_ordering.py`, `stability_threshold_mc.py`, `stability_threshold_calc.py` | `stability_ordering-results.txt`, `stability_threshold_mc-sc0.txt`, `-fcc0.txt`, `stability_threshold_calc-results.txt` |
| The partition of the Eshelby energy | §5, Eq. (11) | `field/eshelby_partition.py` | `eshelby_partition-results.txt` |
| The globular-cluster tests at the adopted floor of 58 pc | §§6.3, 7.1 and 7.3, Figure 3, Table 4 | `globular-clusters/gc_dynamical.py`, `gc_radial_trends.py` | `gc_dynamical-results.txt`, `gc_radial_trends-results.txt` |
| MOND's algebraic law on the globular clusters | §7.1, Table 4 | `mond-classes/mond_gc.py` | `mond_gc-results.txt` |
| The mean-field model of the avalanche kinetics | §5, Appendix B | `avalanche/mean_field_toy.pl` | `mean-field-scan.tsv`, `mean-field-scan-signed-modulus.tsv` |
| The lattice simulation of the avalanche kinetics | Appendix B, Table 1 | `avalanche/lattice/lattice_sim.pl`, `lattice_analyze.py`, `rebuild_crossings.py` | the runs `run-*.tsv`, `lattice_analyze-results.txt`, `crossings.tsv`, `rebuild_crossings-results.txt` |
| The rod of four sites and the catalog of unit shapes, with the checks of the trigger scale, the activation and the laying rule | §5, Appendix B, Table 1 | `avalanche/unit-shapes/latticebricks.py`, `avalanche/lattice/lattice_sim.pl`, `catalogue/` (`polycubes.py`, `build_results.py`, `rebuild/rebuild_catalogue.py`), `pair-holes/` (`gen_holes.py`, `lattice_sim_pair.pl`, `summarize.py`) | the runs in `rod/`, `checks/`, `catalogue/` and `pair-holes/`, `catalogue-results.tsv`, `rebuild_catalogue-results.txt`, `summary.txt`, `pair-holes-results.tsv` |

Paper II's Figure 3 is drawn from `globular-clusters/gc_dynamical-figdata.tsv`, which `gc_dynamical.py` writes.
That file copies values from the globular-cluster database, which is not redistributed, so it is not in the repository.
The other figures of the two papers are diagrams or curves of their equations.

## Run order

Some scripts read what others write.
The committed outputs let each script run on its own, except where an input is not redistributed or is rebuilt in seconds.

- `rotation-curves/`:
  - `aqual-disk-densities.py`, then `aqual-disk-solver.py` (its parts validate, galaxies and summary);
  - `aqual-refit-solve.py`, then `aqual-refit-fit.py`;
  - `constrained_solve.py` (gamma, upsvar), then `constrained_fit.py --parts main`, then `constrained_solve.py --part atopt`, then `constrained_fit.py` and `counting_factor_menu.py`;
  - `coarse_grained_solve.py`, then `coarse_grained_merge.py`, then `coarse_grained_fit.py`;
  - `gas_layer_solve.py` (its parts gamma, upsvar and relvar), then `gas_layer_baseline.py`;
  - for the test of the stellar normalization, `constrained_fit.py --parts main`, `aqual-refit-fit.py --part main --law T11` and `gas_layer_baseline.py` (both inputs), each with `--ml-centres 0.55,0.77` and with `--ml-centres 0.6,0.84`;
  - `catalog_distances_nodes.py`, then `catalog_distances.py`;
  - the four `fetch_*.py`, then `layer_direction_test.py` and `layer_direction_test_local_flow.py`;
  - `gas_layer_baseline_wide_priors.py` after `gas_layer_solve.py`, as `gas_layer_baseline.py`.
- `high-redshift/`: each script on its own, in any order; `frozen_scale_below_threshold.py` imports `frozen_scale.py`.
- `globular-clusters/gc_dynamical.py`, then `globular-clusters/gc_radial_trends.py` and `mond-classes/mond_gc.py`.
- `mond-classes/groups_stack.py`, then `mond-classes/mond_classes.py`.
- `field/stability_threshold_mc.py` (jobs sc0 and fcc0), then `field/stability_threshold_calc.py`.
- `avalanche/`: the runs, then the analyses (`lattice_analyze.py`, then `rebuild_crossings.py`; `build_results.py`, then `rebuild_catalogue.py`; `gen_holes.py` and the pair runs, then `summarize.py`).

The long runs are the solutions of the AQUAL equation in the disks (hours), the constrained and two-constant fits (under 1.5 hours each), the moving body (about 1.5 hours) and the avalanche runs (about 35 hours of run time in all).
The rest take seconds to minutes.

## Numbers derived from the outputs by hand

- Paper I §4.2, the product of the two-constant fit, 1.52 ± 0.60 and 1.64 ± 0.65 at 67.4 and 73 km/s/Mpc: `two_constant_fit-results.txt` gives 1.832 and 1.985, with bootstrap standard deviations of 0.7217 and 0.7817, for the rate cH₀; with the de Sitter rate, every value is multiplied by √Ω_Λ = 0.8275.
- Paper I §4.2, the product's span of 0.3 to 2.9: (cH_dS/a₀) ln(1 + δ) over the two-constant columns of the sixteen treatments in `constrained_fit-results.txt`, at both Hubble constants, runs from 0.318 to 2.851.
- Paper I, Appendix D, the free volume of 0.25 at a scale of 1.20 × 10⁻¹⁰ m s⁻²: exp(1.20/5.4185) − 1 = 0.248, with cH_dS = 5.4185 × 10⁻¹⁰ m s⁻² from `constrained_fit-results.txt`.
- Paper I §4.3, the costs of a scale that tracks the expansion rate and the gains of the index: differences of the χ² lines of `frozen_scale-results.txt` (413.0 − 156.2 in the paper's decomposition, 64 and 47 in the thin and thick disks, 252 beyond z = 1.2 and 4 below it; 147.0 − 131.6 with the shift free, and 4.9 and 4.4 in the two disks) and of `frozen_scale_below_threshold-results.txt` (165, 46 and 32).
- Paper I §4.3, 2.7 to 3.6 and 2.6 to 4.6 standard errors: the ratios that `fractions_and_velocities-results.txt` prints for the three forms in each redshift bin.
- Paper I §4.3, the median error of 0.11 dex on RC100's baryonic masses and its halo masses of 10^11.35 to 10^12.8 solar masses: the median of the column e_logMbar and the range of logMvir over the 100 disks of RC100's Table B1, which is not redistributed; `data/README.md` records its source.
- Paper I §4.2, the onsets of 2.7 ± 0.7 and 2.3 ± 0.5 with the stellar priors centred 10 and 20 percent higher, 1.4σ and 2.7σ below the predicted 3.8: the fits of X_sat in `constrained_fit-ml0.55-results.txt` and `-ml0.60-`, 2.725 ± 0.744 and 2.307 ± 0.549, against 3.778.
- Paper II §3.1, three to four standard deviations: the slope of 0.143 ± 0.197 in `layer_direction_test-results.txt` lies 4.35 formal errors and 3.7 bootstrap standard deviations from 1.
- Paper II, Appendix A.5, 2.8 and 3.2 standard deviations: the slopes of `layer_direction_test_local_flow-sigma112-results.txt` and `-sigma200-results.txt` lie (1 − slope)/error below 1.
- Paper II, Appendix B, the scales 0.951 and 0.948 × 10⁻¹⁰ m s⁻² at the edges of the divisor's window: cH_dS divided by the divisor, 5.42/5.70 and 5.87/6.19, with cH_dS = 5.42 and 5.87 × 10⁻¹⁰ m s⁻² at 67.4 and 73 km/s/Mpc.
- Paper II §5, the window's scale 0.3 to 0.4 clustered standard deviations below Paper I's: (0.9726 − 0.951)/0.0735 = 0.29 and (0.9807 − 0.948)/0.0746 = 0.44, with the constrained scales and their bootstrap standard deviations of `constrained_fit-results.txt`.
- Paper II §4.1 and Table 2, the slow edge of 5.1 × 10⁴ yr and the outer-limb relaxation time of 2.9 × 10⁵ yr: [S2.3] and [S3.4] of `kinetic_windows-results.txt`, 9,784.7 yr / 0.19 = 51,498 yr and 294,991 yr at full precision; the file's lines of comparison quote the 5.2 × 10⁴ and 3.0 × 10⁵ yr of Paper II v39 and earlier.
- Paper II §4.1 and Table 2, the time to 90 percent of the steady excess in the broad window, 1.0 × 10⁴ to 5.4 × 10⁵ yr at 20 kpc and 1.1 × 10⁶ to 5.7 × 10⁷ yr at 1 Mpc: the 55 and 5,804 re-layings of `stored_axis_kinetics-results.txt` times the re-laying time, 190 yr at the floor and the memory time's ceiling of 9,784.7 yr, [S2.1] of `kinetic_windows-results.txt`, at the slow edge.
- Paper II §7.3, F-II.3, the free volumes of 0.174 and 0.205 at the trigger scales 0.003 and 0.03: the lines L4-th0.003 and L4-th0.03 of `rebuild_catalogue-results.txt`, d_emit 0.1744 and 0.2050.
- Paper II §7.3, the 55 to 90 percent of AQUAL's own departure that the data do not show, and the scale's increase of 17 to 28 percent: `gas_layer_baseline-*-results.txt` give the share that the data show as 0.395 and 0.447 by the slope test and 0.106 and 0.180 by the comparison of χ², (E_R − observed)/(E_R − E_F), so that 0.553 to 0.894 is not shown; the increase is 2 × 0.0601 dex times that fraction, 0.0665 to 0.1075 dex, or 16.5 to 28.1 percent, and with the mean departure of 0.0301 dex in place of the rms it is 0.0333 to 0.0538 dex, or 8.0 to 13.2 percent.
- Paper II §6.1, the mean departure of 0.03 dex with 0.06 dex rms at the refitted mass-to-light ratios: the lines "Gamma at the full solution's fit" of `aqual-refit-main-T11-results.txt` give a mean of −0.0301 and −0.0303 dex and an rms of 0.0601 and 0.0575 dex on the model's own field and on SPARC's, where Gamma is the logarithm of the full solution's field over the algebraic relation's.

## Data

`data/README.md` lists the fifteen datasets the scripts read, with their sources, the dates they were fetched and their checksums.

## Licences

The code is licensed under the MIT License, in `LICENSE`.
The outputs and the documents are licensed under the Creative Commons Attribution 4.0 International License, in `LICENSE-CC-BY-4.0`.
The SPARC data in `data/sparc/` are redistributed under their authors' own CC BY 4.0 license.
