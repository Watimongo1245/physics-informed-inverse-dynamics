# Inverse dynamics under model uncertainty

Jude Watimongo · MPhil in Mechatronics Engineering · Supervisor review · 17 December 2026

This is the numerical supplement for *Physics-Informed Learning for Robotic Manipulator Inverse Dynamics under Model Uncertainty: A Comparative Study*. The original experiment logs are the basis for Tables 4.1–4.8. The independent reruns are labelled separately. Use a freshly extracted copy and open a terminal in the folder containing this README.

## Getting started
The repository supports three levels of reproduction.

1. Verify the archived evidence. Run python verify.py to check file integrity and the consistency of the supplied numerical records.

2. Reproduce the reported results. Install the specified dependencies and run python reproduce.py to regenerate summary statistics, figures and numerical validation results. Run python check_tables.py to independently compare the archived manuscript values against the experimental records.

3. Repeat the experiments. Run python complete_checks.py to retrain the principal models and repeat the supplementary comparisons. This is computationally intensive and may require several hours.

Readers interested primarily in verifying the thesis results can complete the first two levels without retraining the neural networks.

## Check the submitted evidence

The first command uses the Python standard library. It verifies SHA-256 fingerprints, validates the two sets of 40 numerical checks, reconstructs the historical weight choices and checks the coverage of the supplied replays. It does not train any networks.

```sh
python verify.py
```

To rebuild the original summary statistics, plots and checks in a separate folder, use Anaconda Prompt. The commands below create an isolated environment if needed. The pinned versions describe the rerun environment. The original software versions were unavailable for some experiments.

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

### Completed comparison

The completed audit covers all nine 2R validation grids, both controller settings for all 363 model evaluations and all 140 spatial evaluations. The original Chapter 4 tables remain the reference. Under fixed noise the same weights were selected in all nine cases. This establishes agreement of the selections across these two runs, without reconstructing the original noise or estimating performance on new training seeds.

| Evidence | File | What to check |
| --- | --- | --- |
| Original and repeated PINN medians | `completed/table_impact.csv` | Largest absolute changes of 0.00080 N·m IID and 0.00737 N·m expanded. |
| Four candidate weights at three sample sizes in each scenario | `completed/fixed_validation.csv`, `completed/neural_comparison.csv` | 36 candidate medians and 270 neural fits, including 180 PINN fits. |
| Outside and overlap error for 2R | `derived/domains_2r.csv`, `derived/2r_strict_ood_analytic_sysid.csv`, `completed/neural_comparison.csv` | 1,766 outside and 234 inside. N = 0 is the deterministic nominal model. The primary flag identifies the selected PINN or a non-PINN comparator. |
| Tracking | `completed/control_by_fit.csv`, `completed/control_comparison.csv`, `completed/control_summary.csv` | All 726 repeated rollouts completed. The peak pre-limit magnitude was 24.25 N·m. No steps exceeded ±100 N·m. The historical logs retained scalar errors only. |
| Tracking figures | `completed/peak_torque.png`, `completed/tracking_checks.png` | Both gains and all sample sizes. Only the selected weight is plotted for PINNs. CSVs include every candidate. |
| Spatial subsets | `completed/spatial_domains.csv`, `completed/spatial_comparison.csv` | 28 five-seed groups. Across the expanded trajectories, 866 of 2,500 states were outside. |
| Platforms | `recheck/environment.json`, `completed/local_runtime.json`, `completed/provenance.txt` | Software records, source ZIP fingerprint and scope. |

The initial Linux results in `recheck/` are included in the completed set. Do not add their row counts to the completed counts. For 2R, the combined files retain the 90 N = 50 neural fits and their controller records, plus records for three nominal models and 90 stored identification fits. Windows supplied 180 additional neural fits at N = 200 and 1,000 and their controller records. For 6-DOF, the combined files retain 40 analytical and identification records and 25 N = 200 neural fits under omitted friction. Windows supplied 75 additional neural fits. Independent state and trajectory test sets differ across spatial seeds. For each run, the two subgroup mean squared errors recombine with their state counts before taking the square root. Medians do not obey this identity.

The 90 duration and initial-offset rollouts in `recheck/reference_sensitivity.csv` and 54 time-step checks in `derived/2r_control_analytic_sysid_timestep.csv` are separate sensitivity tests. Each duration and offset comparison keeps the same endpoints. The faster move takes 1.25 s in place of 2 s. The displaced start adds (+0.05, −0.05) rad at the original duration. The two optimiser calls for all 20 identification fits are recorded in `recheck/spatial_optimiser.csv`. The crossed comparison in `recheck/crossed_scores.csv` varies training and evaluation seeds separately.

### Recheck the combined results without training

With the packages installed, run the following command.

```sh
python audit_completion.py --regenerate --export
```

This compares the combined files against the archived logs and retained baseline subsets, recalculates weight selection and checks paired tracking records, state counts and subgroup errors. It regenerates the validation data from the recorded seeds and writes `rebuilt/domains_2r.csv`. The script checks numerical records. It cannot recover original network weights or the historical command traces.

The supplied combined results were generated with `python remaining.py`. That command is retained for optional reproduction from the earlier subset. It creates a local `extension/` directory and may take several hours. No additional fitting is needed to review this package.

## Optional full training run

The computationally intensive command below repeats the training on this machine. It is independent of verification of the supplied package. It can take several hours. Start with an empty `rerun/` directory, keep the environment consistent, and rerun the same command to resume. In Anaconda Prompt use the environment above.

```sh
python complete_checks.py
```

The command runs the full 2R grid, both gain settings, the motion sensitivity, pendulum, spatial identification, all spatial neural configurations, crossed tests and loss traces. The 2R fit code starts from the original script, replacing the validation targets before scoring. The spatial neural loop uses the archived fit function. Compare `rerun/table_impact.csv` with Table 4.5 and examine `rerun/control_comparison.csv` and `rerun/spatial_domains.csv`. The training scripts save newly computed weights locally for control evaluation. The distributed ZIP stores metrics and validation arrays. Trained weights are excluded to keep the archive small.

The raw runners `sweep_run.py` and `sweep_sysid.py` write to the current directory. Use the wrapper above to protect the archived data. For the separate historical spatial diagnostic, copy the four Python files from `validation/` beginning with `rnea_` or `run_` into a clean folder and run `python run_6dof_res_friction_diag.py`. Its new results go to `sweeps/`.

## Release notes

This repository accompanies the MPhil thesis Physics-Informed Learning for Robotic Manipulator Inverse Dynamics under Model Uncertainty: A Comparative Study, by Jude Watimongo, Ashesi University.

The repository contains the experimental scripts, archived numerical results, supplementary validation evidence and utilities for reproducing the reported comparisons.

Repository: https://github.com/Watimongo1245/physics-informed-inverse-dynamics

Researchers reproducing or extending this work are encouraged to record the repository commit or release version used, together with their software environment.

The original experimental records and subsequent numerical reruns are retained separately to preserve their provenance.
