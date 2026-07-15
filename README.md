# PRSM — Proactive Risk Scoring Metric for Host-Based Threat Detection

Reproduction package for "A Proactive Risk Scoring Metric for Host-Based
Threat Detection in Distributed NGFW Environments" (Hafis. V.C. and K. F. Rahman).

## Contents
- prsm_pipeline_final.py — leakage-controlled evaluation pipeline
  (weights/thresholds tuned on validation, reported once on test; seed 42)
- lead_time_analysis.py — per-incident lead-time measurement
- prsm_results_v2_no_leakage.json — exact numbers reported in the paper
- split_indices.json — saved validation/test row indices

## Data
CICIDS2017 must be obtained from https://www.unb.ca/cic/datasets/ids-2017.html
(not redistributed here).

## Usage
python prsm_pipeline_final.py --data_dir <path to CICIDS2017 CSVs>
python lead_time_analysis.py --data_dir <same path> --work_dir prsm_v2_work
