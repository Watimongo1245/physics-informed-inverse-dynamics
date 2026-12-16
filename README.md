# Inverse dynamics under model uncertainty

Jude Watimongo · MPhil in Mechatronics Engineering · Supervisor review · 16 December 2026

This is the numerical supplement for *Physics-Informed Learning for Robotic Manipulator Inverse Dynamics under Model Uncertainty: A Comparative Study*. The original experiment logs are the basis for Tables 4.1–4.8. The independent reruns are labelled separately. Use a freshly extracted copy and open a terminal in the folder containing this README.

## Check the submitted evidence

The first command uses the Python standard library. It verifies SHA-256 fingerprints, validates the two sets of 40 numerical checks, reconstructs the historical weight choices and checks the coverage of the supplied replays. It does not train any networks.

```sh
python verify.py
```

To rebuild the original summary statistics, plots and checks in a separate folder, use Anaconda Prompt. The commands below create an isolated environment if needed. The pinned versions describe the rerun environment. The original software versions were not available for every experiment.

```sh
conda create -n watimongo-audit python=3.12 -y
conda activate watimongo-audit
python -m pip install -r requirements.txt
python reproduce.py
```

The results go to `rebuilt/`. This command uses the historical CSVs and the pendulum notebook outputs, checks the identification models, reproduces an integration-step comparison, regenerates Chapter 4 figures, runs both independent 6-DOF references and recomputes trajectory coverage. The validation can take several minutes. The stored figures and original measurements remain untouched. Platform differences can affect floating-point results and plot files.

## Find the evidence

| Question | Primary files | Interpretation |
| --- | --- | --- |
| Did the printed values match the study records? | `derived/manuscript_tables.csv` | 306 printed statistics in Tables 4.1–4.8 checked to displayed precision against the original logs or saved notebook summaries. |
| What supports the 2R comparisons? | `sweep_results_merged.csv`, `sweep_sysid.csv`, `sysid_params.csv`, `derived/2r_selected_summary.csv`, `derived/selected_weights.csv` | 273 analytical and neural rows, 90 identification rows. The saved validation scores determine the nine original choices. |
| What did the models receive? | `derived/resource_information.csv`, `derived/2r_recorded_durations.csv`, `recheck/training_clock.csv` | Legacy times include inference and tracking. The timing probe measures the training loop with diagnostic logging under a shared workload. |
| How variable are the paired comparisons? | `derived/2r_paired_*.csv`, `derived/paired_tracking_*.png`, `derived/6dof_summary.csv` | Five seeds. Quartiles are descriptive. |
| Are coefficients physically meaningful? | `derived/2r_regressor_conditioning.csv`, `derived/2r_identification_consistency.csv`, `derived/sysid_coefficient_quartiles.csv`, `recheck/spatial_parameters.csv` | Rank and predictive accuracy do not enforce physical feasibility. |
| How were the 6-DOF equations checked? | `validation/my_validation_results/`, `recheck/validation/`, `validation/supplementary_analysis/` | Original and independent rerun results, tolerances and source hashes. Both references use the same assigned parameters. This is numerical verification only. |
| Which spatial results are primary? | `sweep_6dof_iid.csv`, `validation/run_6dof_iid.py` | The 140-row benchmark evaluates all physics weights separately. There is no 6-DOF tracking experiment in these tables. |
| Which diagnostic is separate? | `res_friction_diag.csv`, `res_friction_summary.csv`, `validation/run_6dof_res_friction_diag.py` | Fifteen fits on trajectory data. Only the two extended variants isolate the initialisation change. |
| Where are the sources? | `derived/source_register.csv` | The 28 bibliographic records, source links and their use in the text. This index is a reading aid. It does not certify a full-text audit of every source. |
| Which bounds were exceeded? | `derived/2r_joint_bounds.csv`, `validation/supplementary_analysis/ood_joint_ranges.csv` | Joint counts can overlap. A strictly outside state exceeds at least one bound. |
| Was any single seed decisive? | `derived/selection_stability.csv`, `derived/omit_one_seed.csv` | All 45 four-seed selections recovered the corresponding five-seed choice using the archived scores. |
| Did a reported error reach the cap? | `derived/original_controls.csv` | All 726 original values were below 10 rad. Historical saturation flags were never recorded. |
| Did the choice of basis matter? | `compare_basis.py`, `derived/basis_by_seed.csv`, `derived/basis_medians.csv` | The supplementary nine-coefficient model appends u and u³ per joint, with u equal to that joint’s velocity divided by 3 rad/s. It assumes an odd velocity dependence. Coefficients and scoring use exactly the same data as SysID5f. No controller evaluation was performed for the polynomial. |
| Did the pendulum scores repeat? | `phase1[M_Simulator-validation].ipynb`, `recheck/pendulum.csv`, `recheck/pendulum_comparison.csv`, `recheck/pendulum_seeds.png` | All 90 new fits are distinct from the original aggregate results. Compare individual cells before drawing conclusions. |
| How were the additional tests done? | `recheck/kinematic_noise.csv`, `recheck/training_trace.csv`, `recheck/training_trace.png`, `recheck/target_count.csv` | Noisy training regressors, one gradient trace, and paired nominal-target counts. The 500 states are sampled with the same seeds but are not a nested subset of the 2,000 joint-state vectors. |

## Interpretation of the reruns

The saved 2R validation datasets use NumPy state seed 777, a separate PyTorch noise seed 20261215 and Gaussian torque noise with a standard deviation of 0.1 N·m. All five training seeds use the same targets within a scenario. The recovered historical scores are sufficient to reproduce the original choices. The exact historical noise vectors were not archived.

The supplied fixed-noise reruns cover N = 50 in S1, S2 and S3. Each includes all four nonzero physics weights and all five seeds. See `recheck/table_impact.csv` for a direct comparison of the affected entries of Tables 4.2–4.5, including both sets of scores. `fixed_validation.csv` gives every candidate median. `neural_comparison.csv` includes the MLP and residual fits, elapsed times and errors outside and inside the training box. The larger sample sizes retain their logged validation results. No conclusion about a change in selection is drawn for an untested sample size.

`recheck/control_comparison.csv` covers the three nominal models, all 90 archived identification fits and the 90 new 2R neural fits at N = 50 under each gain setting. The telemetry fields describe replayed commands, not recovered historical command traces. The original scores are supplied for comparison. `control_summary.csv` includes all weights. The plots use the fixed-validation primary choices. The raw command is measured before the ±100 N·m limit. A step counts as clipped if either component exceeds the limit. Non-finite rollouts are flagged separately from the 10 rad reporting cap. The timestep check in `derived/2r_control_analytic_sysid_timestep.csv` is a separate experiment.

`recheck/reference_sensitivity.csv` contains 90 neural rollouts in S3 at N = 50 with the MLP, residual model and PINN at weight 10. Each paired comparison uses the same quintic path and a 3 s simulation. The move lasts 2 s in the reference case and 1.25 s in the faster case. The displaced case keeps the 2 s duration and adds (+0.05, −0.05) rad to the initial joint positions. Only one condition is varied per test.

`recheck/spatial_optimiser.csv` and `spatial_coefficients.csv` report the two optimiser calls and fitted parameters for every Diff-SysID combination. The final gradient alone cannot reveal which stopping condition fired. The 5 × 5 crossed comparison varies training and test seeds separately for these fits. The reported spread is the median of five conditional population standard deviations. `spatial_domains.csv` reports strict outside and overlap results for all analytical and Diff-SysID cases, with the five neural configurations replayed under omitted friction at N = 200. The two subgroup RMSEs recombine through weighted mean squares for each seed. The medians of the subgroups cannot be combined this way.

## Finish the missing reruns only

Activate the environment above, then use the following command from the folder containing this file.

```sh
python remaining.py
```

This creates `extension/`, copies the existing scores and controller records, and fits the missing larger 2R samples and remaining 6-DOF neural models. It preserves the submitted records. Use the same command to resume after a normal interruption. Leave the prompt open and allow several hours. The 2R selections and controls are summarised before the remaining spatial fits start. The final file is `extension/extension_results.zip`. Check the `weight_changed` column of `table_impact.csv` before revising the text or the tables.

This extension combines the submitted N = 50 fits and existing identification checks with new local runs. At N = 200 and 1,000, all 2R neural fits are local. The 6-DOF neural fits under omitted friction at N = 200 come from the supplied recheck. All other spatial neural fits are local. Runtime details for the two sources are in `recheck/environment.json` and `extension/local_runtime.json`. The validation input arrays are checked against the stored values before training. To repeat every fit in a single environment, use the alternative below.

## Optional full training run

The computationally intensive command below repeats the training on this machine. It is independent of verification of the supplied package. It can take several hours. Start with an empty `rerun/` directory, keep the environment consistent, and rerun the same command to resume. In Anaconda Prompt use the environment above.

```sh
python complete_checks.py
```

The command runs the full 2R grid, both controllers, the motion sensitivity, pendulum, spatial identification, all spatial neural configurations, crossed tests and loss traces. The 2R fit code starts from the original script, replacing the validation targets before scoring. The spatial neural loop uses the archived fit function. Compare `rerun/table_impact.csv` with Table 4.5 and examine `rerun/control_comparison.csv` and `rerun/spatial_domains.csv`. The training scripts save newly computed weights locally for control evaluation. The distributed ZIP stores metrics and validation arrays. Trained weights are excluded to keep the archive small.

The raw runners `sweep_run.py` and `sweep_sysid.py` write to the current directory. Use the wrapper above to protect the archived data. For the separate historical spatial diagnostic, copy the four Python files from `validation/` beginning with `rnea_` or `run_` into a clean folder and run `python run_6dof_res_friction_diag.py`. Its new results go to `sweeps/`.

## Release notes

This package has no public repository link or assigned DOI. For a future GitHub release, preserve the raw data and the manifest together. Check rights and any institutional restrictions before publication. The supplied Git attributes preserve the exact bytes of text files across operating systems. Re-run the integrity check after a fresh clone. A release tag or archival DOI can then identify the exact version referred to by the thesis.
