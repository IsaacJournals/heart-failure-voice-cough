# Heart failure detection from voice and cough recordings

Code for: "An Optimized Multi Scale Rolling CNN TCN Acoustic Biomarker Fusion Network for Non Invasive Voice and Cough Based Heart Failure Detection".

Archived release: https://doi.org/10.5281/zenodo.25635577


## Files
- `HF_voice_cough_patient_level.ipynb`: main run (audit, features, baselines, proposed network, ablations, tables, figures).
- `HF_augmentation_test.ipynb`: exploratory augmentation experiment; needs the outputs of the main run.
- `make_figures.py`, `extra_figures_and_tables.py`: manuscript figures from the saved run outputs (`results/` holds the summary tables only; the scripts also need the patient-level predictions and audio check file from your own run, which are not published).
- `requirements.txt`: package versions.

- `results/`: summary tables of the reported run (pooled and per-fold metrics, comparisons, subgroups).

## Data
The recordings are patient data and are not included. The notebooks expect a zip file with `VOICE` and `COUGH` folders, each split into normal and heart failure folders, on a private Google Drive.

## Running
Open a notebook in Google Colab, choose a GPU runtime and run all cells. `RUN_MODE = "FULL_PAPER_RUN"`, seed 42.

## Notes
- `LABEL_DEFINITION` was left empty in the reported run, so the notebook's own audit file says "not for publication". The labels are cardiologist diagnoses; record the definition before any new run.
- The post hoc age and sex matched analysis reported in the manuscript was run separately and its script is not in this folder.
- The exact revisions of the pretrained models were not recorded by the run.

## Licence
MIT, see `LICENSE`.
