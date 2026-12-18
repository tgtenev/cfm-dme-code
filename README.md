# Code and data for the dark-matter effect in the Cosmic Fabric Model, Papers I and II

This repository holds the code and the outputs behind two papers by T. G. Tenev:

- Paper I: *The Dark-Matter Effect in the Cosmic Fabric Model. I. A Derived Renewal Law for Galaxies, Its Field Theory, and Small-Scale Screening*;
- Paper II: *The Dark-Matter Effect in the Cosmic Fabric Model. II. The Outer Limit of the Law for Galaxies and the Dark Mass Beyond It*.

Each release is archived on Zenodo with its own DOI.
Releases 1.0.0 to 1.0.4 served an earlier pair of papers: a Paper I on the law for galaxies (concept DOI 10.5281/zenodo.24533985) and a Paper II on the field theory and the kinetics of the law (concept DOI 10.5281/zenodo.24533993), whose results today's Paper I holds.
Their release lines below name those papers' sections.
Release 1.0.0 holds the code and outputs that Paper I cites.
Release 1.0.1 adds the test of the stellar normalization of Paper II, Sect. 6.1, the option `--ml-centres` of three scripts with its outputs, and takes the empirical function's upper divisor as 5.60 in the catalogue of unit shapes; every other output is that of 1.0.0.
Release 1.0.2 adds the tests of the law on disks at redshift 0.5 to 2.5 that Paper I reports in Sect. 4.3, in `high-redshift/`, and two results of Paper II: the test of the direction of a new layer with the speeds relative to the local flow, and the test against the gas layer with the mass-to-light priors widened to 0.25 dex; every output of 1.0.1 is unchanged.
Release 1.0.3 changes this README only: its tables give the sections of the versions of the papers that cite it, and four entries that pointed to text the papers do not hold are corrected. Every file of code and every output of 1.0.2 is unchanged.
Release 1.0.4 changes this README only, for the versions of the papers that cite it: the full solution with catalog distances is listed under Paper II, the papers' results and open problems are given in their sections rather than in tables, the points of Paper I's Figure 7 are named, and the numbers that the papers derive by hand from the outputs are listed in full. Every file of code and every output of 1.0.2 is unchanged.
Release 1.0.5 serves the two papers named above.
It adds the code and outputs behind Paper II in the folders `common/`, `lenses/`, `web/`, `groups-clusters/` and `accounts/`, with one script in `high-redshift/` and one in `rotation-curves/`.
It removes `avalanche/`, the lattice simulation of the avalanche kinetics, which Paper I no longer holds.
It runs the kinetics of `kinetics/` at the working pair's scale of 0.976 × 10⁻¹⁰ m s⁻², and adds to `globular-clusters/gc_dynamical.py` the ambient factor P computed on Paper I's Eq. (8).
The released scripts and outputs name the sections of today's Paper I, and quote its values where they compare with them; every other number of their outputs is that of 1.0.4.
Release 1.0.6 changes the data of Paper II's Figure 6 only: in the row of the GAMA lenses the standard model's marker takes the row's band of 0.3 to 2 Mpc, as the papers' figure now draws it, and every other file of code and output of 1.0.5 is unchanged.

## Layout

| Folder | What it computes |
|---|---|
| `rotation-curves/` | The fits of the law to the SPARC rotation curves, the exact AQUAL solutions in the disks and their refits, and the tests on disks |
| `kinetics/` | The kinetic windows, the residence screen, the stability margins and the stored axis with its trail behind a moving body |
| `field/` | Checks of the field theory: the layers' uneven excess, conduction on the scale of the layers, the two potentials, the bending, the ordering threshold and the Eshelby partition |
| `globular-clusters/` | The globular-cluster tests at the adopted floor of the catchment length, 58 pc |
| `high-redshift/` | The law on disks at redshift 0.5 to 2.5: the test of the frozen scale on the RC100 disks, and the dark-matter fractions and velocities of the RC100, MSA-3D and KMOS3D disks |
| `mond-classes/` | MOND's algebraic law against the globular clusters, the groups, the cluster cores and the cosmic web, for Paper I's Table 1, on the Planck 2018 background of `background.py` |
| `common/` | The modules that Paper II's computations share: the law at the working pair, the Planck 2018 background, the capped pattern of the dark sessile mass, the binding radius, the halo model of the web, the lensing machinery, and `runs.py`, which names the data folder and the run folders |
| `lenses/` | The isolated lenses to 3 Mpc: the ambient field and its ceilings, the lens stacks under the rule of gathered mass, the catalogue of satellites, the shares of satellites measured on the GAMA groups, the isolation on a box of the web, and the departures of the gas from the cosmic proportion |
| `web/` | The dark sessile mass and the cosmic web: the inherent curvature in numbers, the acoustic peaks, the lensing of the web in the halo model, the window of the web's lensing, the Lyman-α forest and the dark sessile mass's momentum |
| `groups-clusters/` | Groups and clusters above the mass threshold: the Chandra clusters, the groups stacked in the KiDS-1000 shear, the dark mass in one proportion to the baryons, the member galaxies, the ultra-diffuse galaxies and the cores of the Bullet Cluster |
| `accounts/` | MOND on the isolated lenses, the groups, the clusters and the web, computed as the scripts of Paper II compute the law, for Paper II's comparison of the three accounts |
| `data/` | The SPARC data and the table of Mistele et al., and the sources and checksums of the datasets that are not redistributed (`data/README.md`) |

Every script is run from the root of this repository.
Its opening lines state what it computes, which results of the papers it supports, its inputs and outputs, its command and its run time.
Its outputs are committed beside it, and a run writes them again.
A script that reads data takes the data folder as its first argument, `data` in the commands below.
The `.py` scripts run under Python 3 with the packages of `requirements.txt`, and the `.pl` scripts under Perl 5.20 or later with its core modules.
The commands are written with `python`; on Windows, `py -3` serves.

Paper II's computations run at the working pair, a free volume of 0.19 with a scale of 0.976 × 10⁻¹⁰ m s⁻², on the background of the Planck 2018 fit, with the dark sessile mass's pattern under a cap of 1 on its contrast: these are the constants and defaults of `common/law_common.py`, and no setting is needed to reproduce an output.
The halo model of the web, the groups' stacks and the web's runs compute in stages and keep each stage in `runs/<run>/` at the root of the repository, which the repository does not hold; the run order below makes them, and `common/runs.py` names them.
A script that reads a stage of another run says so in its opening lines.

## Paper I

| Result | Paper I | Code | Outputs |
|---|---|---|---|
| The constrained fit of the 153 SPARC galaxies with one constant, in sixteen treatments, beside MOND's simple and standard functions and the empirical function at equal freedom; the scales of the comparison functions; the fits with the stellar priors centred 10 and 20 percent higher | §5.1, Eq. (20), Table 3, §6.1, Appendix B.1 | `rotation-curves/constrained_fit.py`, with `constrained_core.py` and `constrained_solve.py` | `constrained_fit-results.txt`, `constrained_fit-ml0.55-results.txt`, `constrained_fit-ml0.60-results.txt` |
| The fits at each value of the counting factor | §§3.1, 3.2 and 5.1, Table 3 | `rotation-curves/counting_factor_menu.py` | `counting_factor_menu-results.txt` |
| The two-constant fit, a test of the relation between the free volume and the scale; the median shifts of distance and inclination; the bootstrap of the product | §§5.1 and 6.2, Figures 6 and 7, Appendix B.1 | `rotation-curves/two_constant_fit.pl` | `two_constant_fit-results.txt`, `two_constant_fit-frozen-results.txt` |
| A second implementation of the fit machinery, which reproduces the Perl fit | Data and code availability | `rotation-curves/aqual-refit-fit.py --part machinery` | `aqual-refit-machinery-results.txt` |
| The data points inside 1 kpc and 0.5 kpc | §5.1 | `rotation-curves/inner_points.py` | `inner_points-results.txt` |
| The data of Figure 5 | Figure 5 | `rotation-curves/rar_figure_data.py` | `rar-law.tsv`, `rar-simple.tsv`, `rar_figure_data-results.txt` |
| The data of Figures 6 and 7 | Figures 6 and 7 | `rotation-curves/constrained_fit.py` and `two_constant_fit.pl` | `constrained_fit-valley.csv`; the node table of `two_constant_fit-results.txt` |
| The exact AQUAL solutions in the disks and QUMOND's agreement, with the solver's check on a Kuzmin disk | §5.1 | `rotation-curves/aqual-disk-densities.py`, `aqual-disk-solver.py` | `aqual-disk-solver-results.txt`, `aqual-disk-solver-validate-results.txt` |
| The full solution against the algebraic relation, with catalog distances, wider priors and the stellar priors centred higher; the slope tests; the free volume of the two-constant fit | §5.1, Table 3, Appendix B.1 | `rotation-curves/aqual-refit-solve.py`, `aqual-refit-fit.py` | `aqual-refit-main-*-results.txt` |
| The full solution with catalog distances | §5.1 | `rotation-curves/catalog_distances_nodes.py`, `catalog_distances.py` | `catalog_distances-results.txt` |
| The same solutions coarse-grained at the catchment length | §§3.2 and 5.1 | `rotation-curves/catchment.py`, `coarse_grained_solve.py`, `coarse_grained_merge.py`, `coarse_grained_fit.py` | `coarse_grained_fit-*-results.txt` |
| The full solution against the relation averaged over the gas layer: the slope test and the distance from noiseless rotation curves of the full solution; the share of AQUAL's own departure that the data show; the same with the stellar priors centred higher and with the priors widened to 0.25 dex | §§5.1 and 6.2, Table 3 | `rotation-curves/gas_layer_solve.py`, `gas_layer_baseline.py`, `gas_layer_baseline_wide_priors.py` | `gas_layer_baseline-*-results.txt`, `gas_layer_baseline_wide_priors-*-results.txt` |
| The direction of a new layer, tested on the inner rotation curves of the 32 galaxies that the law boosts by more than 5; the same with the speeds relative to the local flow, at 112 and 200 km/s for each transverse component | §5.2, Appendix B.2 | `rotation-curves/fetch_*.py`, `boost_left.py`, `layer_direction_test.py`, `layer_direction_test_local_flow.py` | `layer_direction_test-results.txt`, `layer_direction_test_local_flow-sigma112-results.txt`, `-sigma200-results.txt` |
| The quality split of disturbed galaxies | §5.2, Table 4 | `rotation-curves/quality_split.pl` | `quality_split-results.txt` |
| The kinetic windows, the relaxation time, the residence screen, the stability margins, the domains, the tilt of the layers and where the boosts of 28 and 90 fall | §§3.2, 4.1, 4.2, 5.2 and 6.2, Tables 2 and 4, Figure 1 | `kinetics/kinetic_windows.py` | `kinetic_windows-results.txt` |
| The stored axis: its lifetime, its buildup and its lag behind a moving body | §§4.1 and 5.2, Table 2 | `kinetics/stored_axis_kinetics.py` | `stored_axis_kinetics-results.txt` |
| The trail behind a moving body under the flux rule (rule C in the scripts) and the two other rules, its linear response, its full relaxation, and the tilt by a uniform axis | §§3.3 and 5.2, Appendix A.2 | `kinetics/steady_dipole.py`, `linear_response.py`, `moving_body.py`, `uniform_axis_point_mass.py`, with `axfem.py`, `kinetics.py` and `l1.py` | their `-results.txt` files |
| The variation that the layers' uneven excess gives the field | §§4.1 and 4.2 | `field/layer_variation.py` | `layer_variation-results.txt` |
| Other threshold laws, and the loss of boost under conduction on the scale of the layers | §§3.2 and 4.2 | `field/conduction_checks.py` | `conduction_checks-results.txt` |
| Lensing against dynamics, the equality of the two potentials, and the bending | §§3.4 and 6.2, Appendix A.3 | `field/two_potentials_checks.py`, `bending_checks.py` | the two `-results.txt` files |
| The ordering threshold of the stability check | §4.2 | `field/stability_ordering.py`, `stability_threshold_mc.py`, `stability_threshold_calc.py` | `stability_ordering-results.txt`, `stability_threshold_mc-sc0.txt`, `-fcc0.txt`, `stability_threshold_calc-results.txt` |
| The partition of the Eshelby energy | §4.2, Eq. (19) | `field/eshelby_partition.py` | `eshelby_partition-results.txt` |
| The globular-cluster tests at the adopted floor of the catchment length, 58 pc, and the ambient factor P on Eq. (8) | §5.4, Figure 9, Tables 2 and 4 | `globular-clusters/gc_dynamical.py`, with `figread.py`; `gc_radial_trends.py`, with `popmodel.py` | `gc_dynamical-results.txt`, `gc_radial_trends-results.txt` |
| Table 1's MOND column for the globular clusters | Table 1, §§4.1 and 5.4, Figure 9 | `globular-clusters/gc_dynamical.py`, then `mond-classes/mond_gc.py` | `mond_gc-results.txt` |
| Table 1's MOND column for the groups, the cluster cores and the cosmic web | Table 1, §1 | `mond-classes/groups_stack.py`, then `mond-classes/mond_classes.py` | `groups-stack-profiles.json`, `groups_stack-results.txt`, `mond_classes-results.txt` |
| Table 1's window of the web's lensing, 13 to 500 Mpc/h, and the boost that the web's lensing needs | Table 1 | `lenses/structure_field.py`, `web/lensing_window.py` | `structure_field-results.txt`, `lensing_window-results.txt` |
| The scale at high redshift: a scale that tracks the expansion rate against the frozen one on the 100 RC100 disks, with a common shift of the baryonic masses, in three decompositions, with bootstrap ranges; the points of Figure 8 | §5.3, Figure 8 | `high-redshift/frozen_scale.py` | `frozen_scale-results.txt` |
| The same without the disks that the standard stellar-to-halo relation places above the mass threshold | §5.3 | `high-redshift/frozen_scale_below_threshold.py` | `frozen_scale_below_threshold-results.txt` |
| The dark-matter fractions of the RC100 and MSA-3D disks and the Tully–Fisher velocities of KMOS3D against the law | §5.3 | `high-redshift/fractions_and_velocities.py`, with `disks_high_z.py` | `fractions_and_velocities-results.txt` |

Paper I's Figure 9 is drawn from `globular-clusters/gc_dynamical-figdata.tsv`, which `gc_dynamical.py` writes.
That file copies values from the globular-cluster database, which is not redistributed, so it is not in the repository.
The other figures of Paper I are diagrams or curves of its equations.

## Paper II

| Result | Paper II | Code | Outputs |
|---|---|---|---|
| The binding radius of Eq. (8); the excess of the capped pattern within 30 kpc of the isolated lenses and its rms contrast on the web | §§2.2 and 2.3 | `common/binding.py` | `binding-results.txt` |
| The inherent curvature in numbers: its amount, its share of the scalar curvature by system, its variation, and the gas of a region at the mass threshold | §§2.2, 2.3 and 5.1 | `web/sessile_mass_numbers.py` | `sessile_mass_numbers-results.txt` |
| The curvature that matter adds to a slice, the division of the curvature between sessile and gathered mass, and bends under the open-system constraints | §§2.2, 2.3 and 6.2 | `web/acquired_curvature.py`, `constraint_derivations.py`, `curvature_constraints.py` | their `-results.txt` files |
| The scales that turn the law on and off, and the scale of the cap; the turnaround of a region at redshift 0.2 | §§2.3 and 4.3 | `web/scales.py`, `turnaround.py` | `scales-results.txt`, `turnaround-results.txt` |
| No linear offset of the baryons meets Eq. (8) before redshift 30 | §§2.2 and 4.1 | `web/linear_offsets_binding.py` | `linear_offsets_binding-results.txt` |
| The data of Figure 1: the binding radius, the Lagrangian radius and the sphere of the baryons against the baryonic mass | §2.2, Figure 1 | `lenses/edge_curves.py` | `edge_curves-results.txt`, `edge_curves-figdata.json` |
| The ambient field at the isolated lenses from the field of structure, at redshifts 0.2 and 0.25, and the ceilings that the flat lensing profiles set on it | §3.1 | `lenses/ambient_at_lenses.py`, `structure_field.py`, `ambient_ceiling.py` | their `-results.txt` files |
| The isolated lens samples under the rule of gathered mass: the edge at multiples of the binding radius and of the Lagrangian radius, the satellites at three shares, the drive on gathered mass and on the whole field, the standard halo, and the data of Figure 2 | §§3.1 and 3.2, Figure 2, Appendix B, Table B1 | `lenses/lens_stacks.py`, with `lens_model.py` and `satellite_catalogue.py` | `lens_stacks-<sample>-results.txt`, `lens_stacks-<sample>-figdata.json` |
| The same with the shares of satellites measured on the GAMA groups, under each drive | §3.2 | `lenses/lens_stacks_measured_shares.py`, `lens_stacks_drives.py` | `lens_stacks_measured_shares-*-results.txt`, `lens_stacks_drives-*-results.txt` |
| The gas inside a body's edge departing from the cosmic proportion, and the bounds the samples set on it | §3.2, Appendix B, Table B2 | `lenses/gas_departures.py`, `gas_departure_bounds.py` | `gas_departures-<sample>-results.txt`, `gas_departure_bounds-results.txt` |
| The mass round the isolated lenses inside their binding radii, and the stretch there | §§2.2, 2.3 and 3.2 | `lenses/mass_round_lenses.py` | `mass_round_lenses-results.txt` |
| The lensing velocities of Mistele et al. as surface densities, against the lens model | Appendix B | `lenses/mistele_lenses.py` | `mistele_lenses-results.txt` |
| The catalogue of satellites among the isolated lenses, with the hosts under the rule | §3.2, Appendix C | `lenses/satellite_hosts.py`, `satellite_catalogue_measured.py`, with `satellite_catalogue.py` and `pattern_box.py` | `satellite_hosts-*-results.txt` |
| The shares of satellites measured on the GAMA groups, the isolation of the KiDS bright sample, and the two releases' baryonic masses | §3.2, Appendix C | `lenses/satellite_shares.py`, `gama_spectroscopic_shares.py`, `kids_bright_isolation.py`, `mass_conventions.py`, with `gama_groups.py` | their `-results.txt` files |
| The surroundings of isolated lenses on a box of the web, and their ratios over the lenses' own profiles | §3.2 | `lenses/isolation_box.py`, `isolation_surroundings.py` | `isolation_box-s1-results.txt`, `-s2-results.txt`, `isolation_surroundings-results.txt` |
| A background field in the law's drive against the SPARC rotation curves | §3.1 | `rotation-curves/ambient_in_drive.py` | `ambient_in_drive-results.txt` |
| The acoustic peaks under the rule of gathered mass, refitted to the Planck 2018 spectra, and under further closures of the boost | §4.1 | `web/peaks_fit.py`, `peaks_refit.py`, with `peaks_solver.py`, `peaks_stretch.py` and `peaks_likelihood.py`; `acoustic_offsets.py` | `peaks_fit-results.txt`, `peaks_refit-*-results.txt`, `peaks_likelihood-results.txt`, `acoustic_offsets-results.txt` |
| The law as written on the lensing of the web | §4.2 | `common/structure.py` | `structure-figdata.json` |
| The boost that the measured lensing of the web needs, and MOND's | §§1 and 4.2 | `web/lensing_window.py` | `lensing_window-results.txt` |
| The web's lensing in the halo model of Appendix A: each body's boost ended at its binding radius or at Lagrangian radii, under each drive and in three constructions | §4.2, Appendix A | `web/web_edges.py`, `web_bodies.py`, with `common/halo_model.py` | `web_edges-results.txt`, `web_edges-variants-results.txt`, `web_bodies-lagrangian-results.txt` |
| The web's model of record, and the same with the systems at the cosmic proportion or with standard halos, with the cap at 0.8 or 1.2, with the baryons outside bodies on their linear pattern, and under the drive on the whole field; the data of Figure 3 | §4.2, Table 1, Figure 3, §4.3, Appendix A | `web/web_model.py` | `web_model-*-results.txt`, `web_model-figdata.json` |
| The mass threshold at three masses and at three contrasts | §4.2 | `web/web_threshold.py` | `web_threshold-mass-results.txt`, `-contrast-results.txt` |
| A share of the dark sessile mass inside each body's edge boosted | §4.2 | `web/web_sources_boosted.py` | `web_sources_boosted-results.txt` |
| The shear's χ² at the fitted amplitude for every web run; the costs of the bodies below the threshold under each drive | §4.2, Table 1, Appendix A | `web/shear_fitted_amplitude.py` | `shear_fitted_amplitude-results.txt` |
| The spread of the ambient fields and the constructions of the halo model, and the shear machinery at KiDS's own fit | Appendix A | `web/construction_spread.py`, `shear_calibration.py` | their `-results.txt` files |
| The model dependence of the data reductions | Appendix A | `web/model_dependence.py` | `model_dependence-results.txt` |
| The standard halos of the systems above the threshold as multiples of their baryons, and the web's ambient field at its fixed point | §4.2, Table 1, Appendix A | `web/systems_dark_multiple.py` | `systems_dark_multiple-results.txt` |
| The derived quantities of the law as written and of the run `base` | §§4.2, 5.1 and 6.1 | `web/law_as_written.py` | `law_as_written-results.txt` |
| The Lyman-α forest under the capped pattern and under a cutoff | §4.3 | `web/lyman_alpha.py`, `lyman_alpha_cutoff.py` | their `-results.txt` files |
| The momentum of the dark sessile mass, read from the microwave background's temperature | §§2.3 and 4.3 | `web/momentum.py` | `momentum-results.txt` |
| The shear with dark sessile mass at the density of turnaround round each body | §6.2 | `web/web_turnaround_halos.py` | `web_turnaround_halos-results.txt` |
| The seven relaxed Chandra clusters: the hydrostatic field, the law's field of the baryons and MOND's, and the data of Figure 5 | §5.1, Figure 5, Table 2 | `groups-clusters/chandra_clusters.py` | `chandra_clusters-results.txt`, `chandra_clusters-figdata.json` |
| The GAMA groups stacked in the KiDS-1000 shear, validated against Viola et al., and the data of Figure 4 | §5.1, Figure 4 | `groups-clusters/group_stack.py`, with `common/groups_common.py` | `group_stack-results.txt`, `group_stack-figdata.json` |
| The groups and clusters with a dark mass in one proportion to their baryons, by stack and by system | §§5.1 and 5.3, Figure 5 | `groups-clusters/dark_mass_proportion.py`, `proportion_by_system.py` | their `-results.txt` and `-figdata.json` files |
| The cores and the baryons in excess of the cosmic proportion; the member galaxies with tidal edges, at the cosmic proportion and on grids of proportions; the two lightest group bins as bodies | §§5.1 to 5.3 | `groups-clusters/cores.py`, `members.py`, `light_groups.py` | `cores-results.txt`, `members-*-results.txt`, `light_groups-results.txt` |
| The ultra-diffuse members of Coma, Perseus and Hydra I under each drive | §5.2 | `groups-clusters/coma_udgs.py`, `cluster_udgs.py` | their `-results.txt` files |
| The three cores of the Bullet Cluster | §5.3 | `groups-clusters/bullet_cores.py` | `bullet_cores-results.txt` |
| The disks of RC100 that the stellar-to-halo relation places above the mass threshold | §5.1 | `high-redshift/disks_above_threshold.py` | `disks_above_threshold-results.txt` |
| MOND on the isolated lenses, the groups, the clusters and the web, and on the group stacks and clusters in the machinery of the dark mass's proportion | §§3.1 and 6.1, Table 2 | `accounts/mond_lenses_groups_clusters.py`, `mond_groups_clusters.py` | their `-results.txt` files and `mond_lenses_groups_clusters-figdata.json` |
| The data of Figure 6, the three accounts by class | §6.1, Figure 6, Table 2 | `accounts/accounts_by_class.py` | `accounts_by_class-results.txt`, `accounts_by_class-figdata.json` |

The figure data of Paper II are the `-figdata.json` files named above.

## Run order

Some scripts read what others write.
The committed outputs let each script run on its own, except where an input is not redistributed, is rebuilt in seconds, or is a stage of a run.

Paper I:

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

The long runs of Paper I are the solutions of the AQUAL equation in the disks (hours), the constrained and two-constant fits (under 1.5 hours each) and the moving body (about 1.5 hours).
The rest take seconds to minutes.

Paper II, from the root, with the times of one machine of 16 cores:

1. The runs of the web, each a folder of `runs/`:
   - `python -I -B common/halo_model.py data --workers 8`: the run `base`, about 25 minutes;
   - `python -I -B web/web_bodies.py data --workers 6`: the run `lagrangian-edges`, about an hour;
   - `python -I -B web/web_edges.py data --workers 6`: the run `edges`, about an hour; then `CONSTRUCTIONS=all` for `edges-constructions` (minutes) and `DRIVE=whole` for `edges-whole-field` (about an hour);
   - `python -I -B web/web_model.py data --workers 6`: the run `web-model`, minutes; then with `SYSTEMS=cosmic`, `SYSTEMS=standard`, `SESSILE_CAP=0.8`, `SESSILE_CAP=1.2`, `BARYONS_OUTSIDE=linear`, `DRIVE=whole`, and `SYSTEMS=standard DRIVE=whole`, minutes each; then `python -I -B web/web_model.py data --curves` for the figure data;
   - `python -I -B web/web_threshold.py data --workers 6`, and the same with `THRESHOLD=contrast`, minutes each;
   - `python -I -B web/web_sources_boosted.py data --workers 6`, about 15 minutes.

   Each of these scripts with `--report` rewrites its results file from its run's stages in seconds.
2. After the runs: `web/shear_fitted_amplitude.py data`, `construction_spread.py data`, `web_turnaround_halos.py data`, `systems_dark_multiple.py` and `scales.py`, seconds each; `shear_calibration.py data`, 13 seconds.
3. The groups and clusters: `groups-clusters/chandra_clusters.py data` (a second), then `groups-clusters/group_stack.py data` (its five stages in `runs/base/groups-stack/`, about 10 minutes with 12 processes, the first reading the 17.7 GB shear catalogue; `--stage 5` rewrites the results from the stages in a second). After both: `dark_mass_proportion.py data`, `proportion_by_system.py data`, `cores.py data` and `light_groups.py data`, under 1.5 minutes each; `members.py data`, and the same with `MEMBERS_PROPORTIONS=interval` and `MEMBERS_PROPORTIONS=small`, about 25 minutes each; `coma_udgs.py`, then `cluster_udgs.py data`; `bullet_cores.py`.
4. The accounts, after step 3: `accounts/mond_lenses_groups_clusters.py data` and `mond_groups_clusters.py data`, then `accounts/accounts_by_class.py`.
5. `common/structure.py data` and `common/binding.py data`, seconds each; then `web/law_as_written.py`, after `common/structure.py`, `group_stack.py` and `accounts/mond_lenses_groups_clusters.py`.
6. The lenses, after the runs `base`, `edges` and `edges-whole-field`:
   - the catalogues of satellites, a minute or so each: `lenses/satellite_hosts.py --thin t` and `lenses/satellite_hosts.py --thin t --risol 4 --bins 9.5,10.39,10.73,11.06,11.48 --tag mistele`, for t = 0.125, 0.18 and 0.25, each also with `--drive whole`; then the four commands of `satellite_catalogue_measured.py`'s opening lines, for each drive;
   - `lenses/lens_stacks.py data <sample>` for the samples `brouwer`, `gama`, `mistele`, `wide-gama`, `wide-all` and `all`, 8 to 50 minutes each;
   - `lenses/lens_stacks_measured_shares.py data brouwer` and `mistele`; `lenses/lens_stacks_drives.py data <sample>` with `DRIVE=whole` for `brouwer`, `mistele`, `gama` and `wide-gama`, and without it for `gama` and `wide-gama`, 1 to 10 minutes each;
   - `lenses/gas_departures.py data <sample>` for the five samples of `lens_stacks.py` but `all`, 13 to 35 minutes each, then `gas_departure_bounds.py`;
   - `lenses/mistele_lenses.py data`, `mass_round_lenses.py data`, and `edge_curves.py data` after `lens_stacks.py data brouwer`;
   - `lenses/isolation_box.py --seed 1` and `--seed 2`, then `isolation_surroundings.py`;
   - `lenses/structure_field.py`, `ambient_at_lenses.py` and `ambient_ceiling.py data`;
   - `lenses/satellite_shares.py data`, and the same with `ISOLATION_FRAME=proper`; `gama_spectroscopic_shares.py data`; `kids_bright_isolation.py data`, then `mass_conventions.py data`.
7. On their own: `web/model_dependence.py data`, `lensing_window.py data`, `lyman_alpha_cutoff.py data --workers 8` (about 8 minutes), `lyman_alpha.py data`, `peaks_likelihood.py data`, `peaks_fit.py data` (about 3 hours), `peaks_refit.py data <variant>` for the variants `ref`, `iii-msc`, `iii-rsc` and `ii-msc` (8 to 24 minutes each), `acoustic_offsets.py`, `linear_offsets_binding.py`, `momentum.py`, `curvature_constraints.py`, `acquired_curvature.py`, `constraint_derivations.py`, `turnaround.py` and `sessile_mass_numbers.py`; `high-redshift/disks_above_threshold.py data`; `rotation-curves/ambient_in_drive.py`.

## Numbers derived from the outputs by hand

Many numbers of both papers are differences or ratios of two values that one output prints, such as the change of χ² between two rows; they are not listed.
The others follow.

Paper I:

- §5.1, the product of the two-constant fit, 1.52 ± 0.60 and 1.64 ± 0.65 at 67.4 and 73 km/s/Mpc: `two_constant_fit-results.txt` gives 1.832 and 1.985, with bootstrap standard deviations of 0.7217 and 0.7817, for the rate cH₀; with the de Sitter rate, every value is multiplied by √Ω_Λ = 0.8275.
- §5.1, the product's span of 0.3 to 2.9: (cH_dS/a₀) ln(1 + δ) over the two-constant columns of the sixteen treatments in `constrained_fit-results.txt`, at both Hubble constants, runs from 0.318 to 2.851.
- §5.1, about cH₀/7: the divisors cH_dS/a₀ of 5.571 and 5.984 in `constrained_fit-results.txt` over √Ω_Λ = 0.8275 give 6.73 and 7.23.
- Appendix B.1, the free volume of 0.25 at a scale of 1.20 × 10⁻¹⁰ m s⁻²: exp(1.20/5.4185) − 1 = 0.248, with cH_dS = 5.4185 × 10⁻¹⁰ m s⁻² from `constrained_fit-results.txt`.
- §6.1, twice the de Sitter acceleration is 9.0 to 9.8 times 1.2 × 10⁻¹⁰ m s⁻²: 2 × 5.4185/1.2 and 2 × 5.8687/1.2, with cH_dS of `constrained_fit-results.txt`.
- §5.3, the costs of a scale that tracks the expansion rate and the gains of the index: differences of the χ² lines of `frozen_scale-results.txt` (413.0 − 156.2 in the paper's decomposition, 64 and 47 in the thin and thick disks, 252 beyond z = 1.2 and 4 below it; 147.0 − 131.6 with the shift free, and 4.9 and 4.4 in the two disks) and of `frozen_scale_below_threshold-results.txt` (165, 46 and 32).
- §5.3, 2.7 to 3.6 and 2.6 to 4.6 standard errors: the ratios that `fractions_and_velocities-results.txt` prints for the three forms in each redshift bin.
- §5.3, the median error of 0.11 dex on RC100's baryonic masses and its halo masses of 10^11.35 to 10^12.8 solar masses: the median of the column e_logMbar and the range of logMvir over the 100 disks of RC100's Table B1, which is not redistributed; `data/README.md` records its source. `high-redshift/disks_above_threshold-results.txt` prints the range.
- §5.3, an expansion rate twice today's at redshift 1.2: E(1.2) = [0.3152 × 2.2³ + 0.6848]^½ = 2.01, with Ω_m of `frozen_scale-results.txt`.
- §5.1, the onsets of 2.7 ± 0.7 and 2.3 ± 0.5 with the stellar priors centred 10 and 20 percent higher, 1.4σ and 2.7σ below the predicted 3.8: the fits of X_sat in `constrained_fit-ml0.55-results.txt` and `-ml0.60-`, 2.725 ± 0.744 and 2.307 ± 0.549, against 3.778.
- §5.1, the free volume within 0.5σ of vitreous silica's 0.20 at 67.4 km/s/Mpc and 1.3σ to 1.5σ below it at 73: (0.2045 − 0.1966)/0.0162 and (0.2013 to 0.2045 − 0.1819)/0.0150, with the free volumes and their errors of `constrained_fit-results.txt` and silica's free volume over quartz from the densities of 2.200 to 2.206 and 2.65 g/cm³.
- §5.1, the mean departure of 0.03 dex with 0.06 dex rms at the refitted mass-to-light ratios: the lines "Gamma at the full solution's fit" of `aqual-refit-main-T11-results.txt` give a mean of −0.0301 and −0.0303 dex and an rms of 0.0601 and 0.0575 dex on the model's own field and on SPARC's, where Gamma is the logarithm of the full solution's field over the algebraic relation's.
- §5.2, three to four standard deviations: the slope of 0.143 ± 0.197 in `layer_direction_test-results.txt` lies 4.35 formal errors and 3.7 bootstrap standard deviations from 1.
- §5.2 and Appendix B.2, 2.8 and 3.2 standard deviations: the slopes of `layer_direction_test_local_flow-sigma112-results.txt` and `-sigma200-results.txt` lie (1 − slope)/error below 1.
- §4.1 and Table 2, the slow edge of 5.1 × 10⁴ yr and the outer-limb relaxation time of 2.9 × 10⁵ yr: [S2.3] and [S3.4] of `kinetic_windows-results.txt`, 9,784.7 yr / 0.19 = 51,498 yr and 294,991 yr at full precision.
- §4.1 and Table 2, the time to 90 percent of the steady excess in the broad window, 1.1 × 10⁴ to 5.5 × 10⁵ yr at 20 kpc and 1.1 × 10⁶ to 5.8 × 10⁷ yr at 1 Mpc: the 56 and 5,920 renewal events of `stored_axis_kinetics-results.txt` times the re-laying time, 190 yr at the floor and the memory time's ceiling of 9,784.7 yr, [S2.1] of `kinetic_windows-results.txt`, at the slow edge. At 1 Mpc the drive's rise about doubles the time: 5,920 events against 2,929 at the final drive, with the guided share φ = δ/(ν − 1 + δ) at ν = 143.9.
- §4.2, about 10^112 and 10^110 J m⁻³: μ₀ = 3c⁴/(4πGL²) is 1.2 × 10^112 J m⁻³ for a hyperplate L of three Planck lengths, and (2/3)μ₀δ_fv² at δ_fv = 0.19 is 2.9 × 10^109 J m⁻³, of order 10^110.
- §5.4, the Milky Way's field of about 2 × 10⁻¹⁰ m s⁻² at the Sun: 1.123 × 1.5679 × 1.2 × 10⁻¹⁰ m s⁻² from `gc_dynamical-results.txt`.
- §6.2, the 55 to 90 percent of AQUAL's own departure that the data do not show, and the scale's increase of 17 to 28 percent: `gas_layer_baseline-*-results.txt` give the share that the data show as 0.395 and 0.447 by the slope test and 0.106 and 0.180 by the comparison of χ², (E_R − observed)/(E_R − E_F), so that 0.553 to 0.894 is not shown; the increase is 2 × 0.0601 dex times that fraction, 0.0665 to 0.1075 dex, or 16.5 to 28.1 percent, and with the mean departure of 0.0301 dex in place of the rms it is 0.0333 to 0.0538 dex, or 8.0 to 13.2 percent.

Paper II:

- §§1 and 4.2, a boost of the web's baryons' field of 12 to 38 where the data need 6.4, about 2 to 6 times what the web needs: `web/lensing_window-results.txt` computes the boost of 11.91 to 38.18 with MOND's functions at a_MOND, which §4.2 takes for the law at the working scale to within 1 percent, as Paper II's data statement says, against the needed 6.364 that the same file prints.
- §2.2, the 5.1 to 6.1 of the expansion history: 0.25/0.0493 and 0.30/0.0493, with Ω_b = 0.0493 of `common/planck2018_background.py`.
- §2.2, a_MOND is 1.23 times the law's scale: 1.2/0.976.
- §2.2, the binding radius within 7 to 26 percent of the Lagrangian radius: the four bins' radii in `lenses/lens_stacks-brouwer-figdata.json`, 1.258, 1.226, 1.069 and 0.825 times the Lagrangian radius.
- §2.3, the large-angle temperature anisotropy of 0.9 × 10⁻⁵: a fifth of the rms of 4.58 × 10⁻⁵ in `web/momentum-results.txt`.
- §2.3, an eighth of a standard halo's dark mass: a region collapsed to half its radius at the density of turnaround, (1/2)³.
- §3.1, the fields 3 to 5 percent lower at redshift 0.2: the ratios of the fields at 0.2 and 0.25 in `lenses/ambient_at_lenses-results.txt`.
- §3.2, a tenth to a fifth of a lens's own baryons, and 0.25 to 0.36 for a share of 0.01: the bounds of `lenses/gas_departure_bounds-results.txt` and the shares of 0.01 times the ratios of the gas in the cosmic proportion to the lens's baryons, 24.56 and 36.16, in `lenses/gas_departures-brouwer-results.txt` and `-mistele-results.txt`.
- §3.2, 0.96 with the survey's correction for isolation: 0.740 × 1.3, with 0.740 of `lenses/lens_stacks-brouwer-results.txt`.
- §4.2, the web's lensing at 1.00 of the Planck fit's field with the amplitude free, at a χ² of 22.8 on the 19 bandpowers: `web/web_model-results.txt` prints the model over the data, the inverse of the fitted amplitude, as 1.001 for Planck and 0.995 for ACT, and their χ² as 9.0 and 13.8.
- §5.1, the interval of 6.36 to 6.82 of the best proportion at a rise of one in χ²: interpolated in the grid of `groups-clusters/members-proportion-grid-results.txt`.
- §5.3, 0.52 to 0.86 of each Bullet Cluster core's strong-lensing mass within 250 kpc: the ratios of the rows of Zhang et al.'s tables that `groups-clusters/bullet_cores-results.txt` prints.

## Data

`data/README.md` lists the datasets the scripts read, with their sources, the dates they were fetched and their checksums.

## Licences

The code is licensed under the MIT License, in `LICENSE`.
The outputs and the documents are licensed under the Creative Commons Attribution 4.0 International License, in `LICENSE-CC-BY-4.0`.
The SPARC data in `data/sparc/` and the table of Mistele et al. in `data/mistele2024-lensing-vc-2026-11-27/` are redistributed under their authors' own CC BY 4.0 licenses.
