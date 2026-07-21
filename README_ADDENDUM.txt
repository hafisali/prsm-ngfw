v2 addendum: baseline fix + lead-time check (paper Sect. 6.4)

Adds two follow-up analyses referenced in Section 6.4 of the paper. Both were
run on a lightweight scikit-learn reproduction (no TensorFlow/GPU available
in the environment used), so absolute numbers differ slightly from Table 3's
Keras-trained figures; they establish direction, not replacement values.

Requires the CICIDS2017 GeneratedLabelledFlows distribution in addition
to MachineLearningCSV (for Flow ID / Source IP / Timestamp, which
MachineLearningCSV does not carry).

- host_baseline.py, host_lstm_train.py, host_lstm_eval.py -- rebuilds
  the LSTM-only baseline ordered by (source IP, timestamp) instead of raw
  file order. Test AUC improves from 0.49 (published, interleaved) to 0.67
  (host-ordered), confirming the original weak result was a construction
  artifact, not a limitation of sequence models on this task.
  Result: hostlstm_result.json.
- lead_time_v2.py -- groups test-partition attack flows into per-category
  incidents (>30-min gaps) and compares first-alert time across PRSM,
  equal-weight, and AE-only. Finds no consistent temporal-lead advantage
  (ties on 13-14/17 incidents depending on comparator, trails by 1 minute
  on one incident, ahead only where a comparator misses an incident
  entirely). Result: lead_time_results.json.
