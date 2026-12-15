# Clinical Harm and Hardware Malfunction in Liver-Directed Therapies: A Multi-Country Regulatory Safety Study

Reproducible statistical code, plotting routines, and frozen aggregate summary tables for the study above, based solely on open-access public datasets.

## Contents

### `code/`
- `code/stage1a_pull_all_public_data.py`
- `code/stage1b_master_analysis.py`
- `code/stage2_generate_figures.py`
- `code/tnr_nogrid_mpl.py`

### `results/`
- `results/adjudication_hepatic_cases.csv`
- `results/master_results.json`
- `results/stage1c_r_survival.json`
- `results/survival_cohort_ge2003.csv`
- `results/tri_national_recall_matches.csv`

### `environment/`
- `environment/raw_data_sha256.json`
- `environment/python_requirements.lock`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and/or R dependencies listed in `environment/`.
2. Retrieve the public source datasets using the acquisition scripts in `code/`.
3. Execute the analytical and statistical scripts in `code/` to regenerate `results/master_results.json` and derived summary tables.
4. Run the figure-generation script(s) in `code/` to reproduce the publication figures in `figures/`.
