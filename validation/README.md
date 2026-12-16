# 6-DOF numerical verification — supplementary evidence

This archive combines the author's uploaded Colab validation results with the exact validation source files. No training experiment is rerun by the validation script.

## Reproduce
Extract this archive; open a terminal in the extracted directory.
Use a Python environment with the dependencies in requirements.txt.
Run:
    python -m pip install -r requirements.txt
    python validate_6dof.py --require-modern-robotics --out reproduced_results
    python audit_trajectory_coverage.py

Do not run run_6dof_experiments.py directly: it is included as a dependency for the trajectory generator, not as a validation command.
The validation script compares the archived simulator to independent world-frame Lagrangian calculations and the Modern Robotics library using identical assigned physical parameters; the manufacturer comparison is for nominal flange kinematics only.
The user's original outputs are preserved unmodified under my_validation_results/. metadata.json records the software versions, seed and hashes. All 40 recorded checks passed. Exact source hashes match the originals in the validation package. Floating-point differences across environments may affect the last digits.

## Supplementary coverage
The separately generated state_coverage.csv in supplementary_analysis/ counts a state once per quantity if any of its six coordinates exceeds the corresponding training bound; the union is counted once in any_outside. The included audit script reproduces these counts and detailed joint ranges. This is additional analysis of the trajectory generator, not a new trained-model evaluation.

## Scope and limitations
The tests verify the implemented mathematical model at the sampled states and the short frictionless RK4 test. They do not establish a physically calibrated UR5, resolve the provenance of every COM/inertia value, prove global numerical correctness or validate closed-loop tracking. The model parameter provenance and frame mapping remain to be investigated. No existing experimental results were altered.
